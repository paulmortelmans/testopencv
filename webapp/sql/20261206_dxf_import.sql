-- DXF opladen vanuit de web-app (testopencv/webapp, tab "DXF opladen").
-- Additief: bestaande tabellen en rechten blijven, er komen alleen schrijfrechten voor beheerders bij.
--
--   private.is_beheerder(klant) / private.is_beheerder_code(code)   hulpfuncties voor RLS en de importfunctie
--   storage: beheerders mogen DXF's opladen in bronbestanden/<klantcode>/...
--   public.importeer_dxf_profiel(...)                                alles in één transactie wegschrijven

-- 1. Hulpfuncties
create or replace function private.is_beheerder(p_klant_id uuid)
returns boolean language sql stable security definer set search_path to '' as $$
  select coalesce((select auth.role()), '') = 'service_role' or exists (
    select 1 from public.klant_gebruiker kg
    where kg.klant_id = p_klant_id and kg.user_id = (select auth.uid()) and kg.rol = 'beheerder');
$$;

create or replace function private.is_beheerder_code(p_code text)
returns boolean language sql stable security definer set search_path to '' as $$
  select exists (
    select 1 from public.klant_gebruiker kg join public.klant k on k.id = kg.klant_id
    where k.code = p_code and kg.user_id = (select auth.uid()) and kg.rol = 'beheerder');
$$;

revoke all on function private.is_beheerder(uuid), private.is_beheerder_code(text) from public, anon;
grant execute on function private.is_beheerder(uuid), private.is_beheerder_code(text) to authenticated;

-- 2. Storage: een beheerder mag een DXF opladen onder de map van zijn klant (lezen kon al)
drop policy if exists "bronbestanden opladen als beheerder" on storage.objects;
create policy "bronbestanden opladen als beheerder" on storage.objects
  for insert to authenticated
  with check (bucket_id = 'bronbestanden' and private.is_beheerder_code((storage.foldername(name))[1]));

-- 3. Importfunctie: bronbestand, profiel, geometrie, onderdelen, kenmerken en descriptor in één transactie.
--    Geometrie als GeoJSON in mm (SRID 0, zoals de bestaande rijen). Geeft de geschreven rijen terug.
--    p_vervang: een bestaande actieve geometrie van hetzelfde profiel wordt inactief (anders: fout).
create or replace function public.importeer_dxf_profiel(
  p_klant_id uuid,
  p_bron jsonb,
  p_profiel jsonb,
  p_geometrie jsonb,
  p_onderdelen jsonb,
  p_kenmerken jsonb,
  p_descriptor jsonb,
  p_vervang boolean default true)
returns jsonb
language plpgsql security definer
set search_path to ''
as $$
declare
  v_bron public.bronbestand;
  v_bron_nieuw boolean := false;
  v_profiel public.profiel;
  v_profiel_nieuw boolean := false;
  v_oud uuid[];
  v_geom_id uuid;
  v_samen extensions.geometry;
  v_ond jsonb := '[]'::jsonb;
  o jsonb;
  v_o public.profiel_onderdeel;
  v_kenm public.profiel_kenmerken;
  v_versie text := coalesce(p_descriptor->>'versie', 'vorm_v1_ocv');
  v_dim integer;
  v_desc_id bigint;
  v_geo jsonb;
begin
  if not private.is_beheerder(p_klant_id) then
    raise exception 'alleen een beheerder van deze klant (of de service role) mag DXF''s importeren'
      using errcode = '42501';
  end if;
  if v_versie = 'vorm_v1' then
    raise exception 'de prototypeversie vorm_v1 wordt niet door de web-app geschreven; gebruik vorm_v1_ocv';
  end if;
  select dim into v_dim from public.descriptor_versie where code = v_versie;
  if v_dim is null then
    raise exception 'onbekende descriptorversie %', v_versie;
  end if;

  -- bronbestand: hetzelfde bestand (sha256) wordt hergebruikt
  select * into v_bron from public.bronbestand where klant_id = p_klant_id and sha256 = p_bron->>'sha256';
  if not found then
    insert into public.bronbestand (klant_id, soort, leverancier, serie, artikelnummer, bestandsnaam, opslag_bucket,
                                    opslag_pad, sha256, grootte_bytes, dxf_eenheid, dxf_aantal_entiteiten,
                                    ontvangen_van, opmerking, geupload_door)
    values (p_klant_id, 'dxf', p_bron->>'leverancier', nullif(p_bron->>'serie', ''), nullif(p_bron->>'artikelnummer', ''),
            p_bron->>'bestandsnaam', coalesce(p_bron->>'opslag_bucket', 'bronbestanden'), p_bron->>'opslag_pad',
            p_bron->>'sha256', (p_bron->>'grootte_bytes')::bigint, p_bron->>'dxf_eenheid',
            (p_bron->>'dxf_aantal_entiteiten')::integer, nullif(p_bron->>'ontvangen_van', ''),
            nullif(p_bron->>'opmerking', ''), nullif(p_bron->>'geupload_door', ''))
    returning * into v_bron;
    v_bron_nieuw := true;
  end if;

  -- profiel: op artikelnummer; lege velden overschrijven bestaande waarden niet
  select * into v_profiel from public.profiel where klant_id = p_klant_id and artikelnummer = p_profiel->>'artikelnummer';
  if not found then
    insert into public.profiel (klant_id, artikelnummer, leverancier, serie, omschrijving, variant, status)
    values (p_klant_id, p_profiel->>'artikelnummer', p_profiel->>'leverancier', nullif(p_profiel->>'serie', ''),
            nullif(p_profiel->>'omschrijving', ''), nullif(p_profiel->>'variant', ''),
            coalesce(nullif(p_profiel->>'status', ''), 'concept'))
    returning * into v_profiel;
    v_profiel_nieuw := true;
  else
    update public.profiel set
      leverancier  = coalesce(nullif(p_profiel->>'leverancier', ''), leverancier),
      serie        = coalesce(nullif(p_profiel->>'serie', ''), serie),
      omschrijving = coalesce(nullif(p_profiel->>'omschrijving', ''), omschrijving),
      variant      = coalesce(nullif(p_profiel->>'variant', ''), variant)
    where id = v_profiel.id
    returning * into v_profiel;
  end if;

  -- geometrie: de nieuwe wordt de actieve
  select array_agg(id) into v_oud from public.profiel_geometrie where profiel_id = v_profiel.id and actief;
  if v_oud is not null then
    if not p_vervang then
      raise exception 'profiel % heeft al een actieve geometrie; kies "bestaande geometrie vervangen"', v_profiel.artikelnummer;
    end if;
    update public.profiel_geometrie set actief = false where id = any(v_oud);
  end if;
  v_samen := extensions.st_multi(extensions.st_setsrid(extensions.st_geomfromgeojson(p_geometrie->'samengesteld'), 0));
  insert into public.profiel_geometrie (klant_id, profiel_id, bronbestand_id, pipeline_versie, samengesteld, kwaliteit, actief)
  values (p_klant_id, v_profiel.id, v_bron.id, p_geometrie->>'pipeline_versie', v_samen,
          coalesce(p_geometrie->'kwaliteit', '{}'::jsonb), true)
  returning id into v_geom_id;

  -- onderdelen
  for o in select * from jsonb_array_elements(coalesce(p_onderdelen, '[]'::jsonb)) loop
    insert into public.profiel_onderdeel (klant_id, geometrie_id, bloknaam, rol, vorm, oppervlakte_mm2)
    values (p_klant_id, v_geom_id, nullif(o->>'bloknaam', ''), o->>'rol',
            extensions.st_multi(extensions.st_setsrid(extensions.st_geomfromgeojson(o->'vorm'), 0)),
            coalesce((o->>'oppervlakte_mm2')::double precision,
                     extensions.st_area(extensions.st_geomfromgeojson(o->'vorm'))))
    returning * into v_o;
    v_ond := v_ond || jsonb_build_object('id', v_o.id, 'bloknaam', v_o.bloknaam, 'rol', v_o.rol,
                                         'oppervlakte_mm2', round(v_o.oppervlakte_mm2::numeric, 2),
                                         'st_area_mm2', round(extensions.st_area(v_o.vorm)::numeric, 2),
                                         'punten', extensions.st_npoints(v_o.vorm));
  end loop;

  -- kenmerken (aspect en gewicht_alu_kg_m rekent de database zelf uit)
  insert into public.profiel_kenmerken (geometrie_id, klant_id, breedte_mm, hoogte_mm, oppervlakte_alu_mm2,
                                        oppervlakte_pa_mm2, omtrek_mm, wanddikte_min_mm, wanddikte_med_mm,
                                        wanddikte_max_mm, n_kamers, n_polyamide, kamergraaf)
  values (v_geom_id, p_klant_id, (p_kenmerken->>'breedte_mm')::double precision, (p_kenmerken->>'hoogte_mm')::double precision,
          (p_kenmerken->>'oppervlakte_alu_mm2')::double precision, coalesce((p_kenmerken->>'oppervlakte_pa_mm2')::double precision, 0),
          (p_kenmerken->>'omtrek_mm')::double precision, (p_kenmerken->>'wanddikte_min_mm')::double precision,
          (p_kenmerken->>'wanddikte_med_mm')::double precision, (p_kenmerken->>'wanddikte_max_mm')::double precision,
          (p_kenmerken->>'n_kamers')::integer, coalesce((p_kenmerken->>'n_polyamide')::integer, 0),
          coalesce(p_kenmerken->'kamergraaf', '{}'::jsonb))
  returning * into v_kenm;

  -- descriptor
  if extensions.vector_dims((p_descriptor->>'vector')::extensions.vector) <> v_dim then
    raise exception 'vector heeft % waarden, versie % verwacht er %',
      extensions.vector_dims((p_descriptor->>'vector')::extensions.vector), v_versie, v_dim;
  end if;
  insert into public.profiel_descriptor (klant_id, geometrie_id, descriptor_versie, vector, blokken)
  values (p_klant_id, v_geom_id, v_versie, (p_descriptor->>'vector')::extensions.vector, p_descriptor->'blokken')
  returning id into v_desc_id;

  select jsonb_build_object(
      'id', g.id, 'profiel_id', g.profiel_id, 'bronbestand_id', g.bronbestand_id, 'pipeline_versie', g.pipeline_versie,
      'actief', g.actief, 'aangemaakt_op', g.aangemaakt_op,
      'samengesteld', extensions.st_geometrytype(g.samengesteld) || ', ' || extensions.st_numgeometries(g.samengesteld)
                      || ' delen, ' || extensions.st_npoints(g.samengesteld) || ' punten',
      'st_area_mm2', round(extensions.st_area(g.samengesteld)::numeric, 2),
      'kader', extensions.st_astext(extensions.st_envelope(g.samengesteld)),
      'vervangen', coalesce(to_jsonb(v_oud), '[]'::jsonb))
    into v_geo
  from public.profiel_geometrie g where g.id = v_geom_id;

  return jsonb_build_object(
    'bronbestand', to_jsonb(v_bron) || jsonb_build_object('nieuw', v_bron_nieuw),
    'profiel', to_jsonb(v_profiel) || jsonb_build_object('nieuw', v_profiel_nieuw),
    'profiel_geometrie', v_geo,
    'profiel_onderdeel', v_ond,
    'profiel_kenmerken', (to_jsonb(v_kenm) - 'kamergraaf') || jsonb_build_object(
        'kamergraaf', jsonb_build_object('kamers', jsonb_array_length(coalesce(v_kenm.kamergraaf->'kamers', '[]'::jsonb)),
                                         'verbindingen', jsonb_array_length(coalesce(v_kenm.kamergraaf->'verbindingen', '[]'::jsonb)))),
    'profiel_descriptor', jsonb_build_object('id', v_desc_id, 'descriptor_versie', v_versie, 'dim', v_dim,
                                             'geometrie_id', v_geom_id));
end;
$$;

revoke execute on function public.importeer_dxf_profiel(uuid, jsonb, jsonb, jsonb, jsonb, jsonb, jsonb, boolean) from public, anon;
grant execute on function public.importeer_dxf_profiel(uuid, jsonb, jsonb, jsonb, jsonb, jsonb, jsonb, boolean) to authenticated, service_role;

comment on function public.importeer_dxf_profiel(uuid, jsonb, jsonb, jsonb, jsonb, jsonb, jsonb, boolean) is
  'Web-app (testopencv/webapp, tab DXF opladen): bronbestand, profiel, profiel_geometrie, profiel_onderdeel, '
  'profiel_kenmerken en profiel_descriptor (vorm_v1_ocv) in een transactie. Alleen beheerder van de klant of service role.';
comment on function private.is_beheerder(uuid) is 'Waar als de aangemelde gebruiker beheerder is van de klant, of de service role.';
comment on function private.is_beheerder_code(text) is 'Waar als de aangemelde gebruiker beheerder is van de klant met deze code (voor Storage-policies).';
