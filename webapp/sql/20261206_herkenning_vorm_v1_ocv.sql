-- Herkenning vanuit foto's (testopencv/webapp): eigen descriptorversie, index en functies.
-- Toegepast op provision-dev op 2026-12-06. Additief: de bestaande vorm_v1-vectoren blijven ongemoeid.

-- 1. Descriptorversie: dezelfde blokken en gewichten als vorm_v1, maar berekend met
--    onderzoek/descriptor.py (zelfde code voor DXF en foto, raster 10 px/mm).
insert into public.descriptor_versie (code, dim, blokken, schaalvrij, beschrijving, actief)
select 'vorm_v1_ocv', dim, blokken, true,
       'vorm_v1 berekend met testopencv/onderzoek/descriptor.py op een raster van 10 px/mm. '
       || 'Zelfde code voor DXF-geometrie en fotosegmenten, dus onderling vergelijkbaar.',
       false
from public.descriptor_versie where code = 'vorm_v1'
on conflict (code) do nothing;

-- 2. HNSW-index op cosinusafstand, alleen voor deze versie
create index if not exists profiel_descriptor_vorm_v1_ocv_hnsw
  on public.profiel_descriptor
  using hnsw ((vector::extensions.vector(232)) extensions.vector_cosine_ops)
  where descriptor_versie = 'vorm_v1_ocv';

-- 3. Zoeken: kandidaten op vector, met optionele filters op beeldverhouding, maat en kamers.
--    De maten komen uit blokken.kenmerken van de descriptor (zelfde meetwijze als op de foto: kleinste
--    omsluitende rechthoek); zonder die kenmerken uit profiel_kenmerken (grootste/kleinste zijde).
select extensions.vector_dims('[1,2]'::extensions.vector);  -- laadt pgvector, zodat hnsw.iterative_scan bekend is

create or replace function public.zoek_profielen_vorm_v1_ocv(
  p_klant_id uuid,
  p_vector extensions.vector,
  p_aantal integer default 20,
  p_aspect double precision default null,
  p_aspect_tol double precision default 0.15,
  p_breedte_mm double precision default null,
  p_hoogte_mm double precision default null,
  p_maat_tol double precision default 0.08,
  p_n_kamers integer default null,
  p_kamer_tol integer default 1)
returns table(profiel_id uuid, artikelnummer text, omschrijving text, variant text, geometrie_id uuid,
              afstand double precision)
language sql stable
set search_path to ''
set "hnsw.iterative_scan" to 'relaxed_order'
as $$
  select p.id, p.artikelnummer, p.omschrijving, p.variant, g.id,
         (d.vector::extensions.vector(232)) operator(extensions.<=>) (p_vector::extensions.vector(232)) as afstand
  from public.profiel_descriptor d
  join public.profiel_geometrie g on g.id = d.geometrie_id and g.actief
  join public.profiel p           on p.id = g.profiel_id and p.status <> 'vervallen'
  left join public.profiel_kenmerken k on k.geometrie_id = g.id
  cross join lateral (select
      coalesce((d.blokken->'kenmerken'->>'breedte_mm')::double precision, greatest(k.breedte_mm, k.hoogte_mm)) as b,
      coalesce((d.blokken->'kenmerken'->>'hoogte_mm')::double precision, least(k.breedte_mm, k.hoogte_mm)) as h,
      coalesce((d.blokken->'kenmerken'->>'n_kamers')::integer, k.n_kamers) as n) m
  where d.descriptor_versie = 'vorm_v1_ocv'
    and d.klant_id = p_klant_id
    and (p_aspect is null or m.b / nullif(m.h, 0) between p_aspect * (1 - p_aspect_tol) and p_aspect * (1 + p_aspect_tol))
    and (p_breedte_mm is null or m.b between p_breedte_mm * (1 - p_maat_tol) and p_breedte_mm * (1 + p_maat_tol))
    and (p_hoogte_mm is null or m.h between p_hoogte_mm * (1 - p_maat_tol) and p_hoogte_mm * (1 + p_maat_tol))
    and (p_n_kamers is null or m.n between p_n_kamers - p_kamer_tol and p_n_kamers + p_kamer_tol)
  order by afstand
  limit p_aantal;
$$;

-- 4. Bibliotheek: alles wat de app nodig heeft per actieve geometrie, met de geometrie als GeoJSON (mm).
--    Security invoker: RLS bepaalt wat de gebruiker ziet.
create or replace function public.profiel_bibliotheek(p_klant_id uuid, p_versie text default 'vorm_v1_ocv')
returns table(profiel_id uuid, artikelnummer text, omschrijving text, leverancier text, serie text,
              variant text, status text, geometrie_id uuid, pipeline_versie text, geometrie jsonb,
              onderdelen jsonb, kwaliteit jsonb, kenmerken jsonb, bronbestand jsonb,
              vector text, descriptor_op timestamptz)
language sql stable
set search_path to ''
as $$
  select p.id, p.artikelnummer, p.omschrijving, p.leverancier, p.serie, p.variant, p.status,
         g.id, g.pipeline_versie,
         extensions.st_asgeojson(g.samengesteld, 4)::jsonb,
         (select jsonb_agg(jsonb_build_object('rol', o.rol, 'bloknaam', o.bloknaam,
                                              'vorm', extensions.st_asgeojson(o.vorm, 4)::jsonb))
            from public.profiel_onderdeel o where o.geometrie_id = g.id),
         g.kwaliteit,
         to_jsonb(k) - 'klant_id' - 'geometrie_id',
         case when b.id is null then null else
           jsonb_build_object('bestandsnaam', b.bestandsnaam, 'bucket', b.opslag_bucket, 'pad', b.opslag_pad) end,
         d.vector::text,
         d.aangemaakt_op
  from public.profiel p
  join public.profiel_geometrie g on g.profiel_id = p.id and g.actief
  left join public.profiel_kenmerken k on k.geometrie_id = g.id
  left join public.bronbestand b on b.id = g.bronbestand_id
  left join public.profiel_descriptor d on d.geometrie_id = g.id and d.descriptor_versie = p_versie
  where p.klant_id = p_klant_id and p.status <> 'vervallen'
  order by p.artikelnummer;
$$;

-- 5. Bewaren van een vector: alleen voor beheerders van de klant (of de service role),
--    en nooit voor de prototypeversie vorm_v1.
create or replace function public.bewaar_profiel_descriptor(
  p_geometrie_id uuid, p_versie text, p_vector extensions.vector, p_blokken jsonb default null)
returns bigint
language plpgsql security definer
set search_path to ''
as $$
declare
  v_klant uuid;
  v_dim integer;
  v_id bigint;
begin
  if p_versie = 'vorm_v1' then
    raise exception 'de prototypeversie vorm_v1 wordt niet via deze functie overschreven';
  end if;
  select dim into v_dim from public.descriptor_versie where code = p_versie;
  if v_dim is null then
    raise exception 'onbekende descriptorversie %', p_versie;
  end if;
  if extensions.vector_dims(p_vector) <> v_dim then
    raise exception 'vector heeft % waarden, versie % verwacht er %', extensions.vector_dims(p_vector), p_versie, v_dim;
  end if;
  select klant_id into v_klant from public.profiel_geometrie where id = p_geometrie_id;
  if v_klant is null then
    raise exception 'geometrie % bestaat niet', p_geometrie_id;
  end if;
  if coalesce((select auth.role()), '') <> 'service_role' and not exists (
      select 1 from public.klant_gebruiker kg
      where kg.klant_id = v_klant and kg.user_id = (select auth.uid()) and kg.rol = 'beheerder') then
    raise exception 'alleen een beheerder van deze klant mag descriptors bewaren';
  end if;
  insert into public.profiel_descriptor (klant_id, geometrie_id, descriptor_versie, vector, blokken)
  values (v_klant, p_geometrie_id, p_versie, p_vector, p_blokken)
  on conflict (geometrie_id, descriptor_versie)
  do update set vector = excluded.vector, blokken = excluded.blokken, aangemaakt_op = now()
  returning id into v_id;
  return v_id;
end;
$$;

revoke execute on function public.zoek_profielen_vorm_v1_ocv(uuid, extensions.vector, integer, double precision, double precision, double precision, double precision, double precision, integer, integer) from public, anon;
revoke execute on function public.profiel_bibliotheek(uuid, text) from public, anon;
revoke execute on function public.bewaar_profiel_descriptor(uuid, text, extensions.vector, jsonb) from public, anon;
grant execute on function public.zoek_profielen_vorm_v1_ocv(uuid, extensions.vector, integer, double precision, double precision, double precision, double precision, double precision, integer, integer) to authenticated, service_role;
grant execute on function public.profiel_bibliotheek(uuid, text) to authenticated, service_role;
grant execute on function public.bewaar_profiel_descriptor(uuid, text, extensions.vector, jsonb) to authenticated, service_role;
