"""DXF opladen: inlezen, vorm_v1 en kenmerken berekenen, en wegschrijven naar Supabase.

De berekening loopt in stappen (zoals de herkenning) en vult tegelijk een overzicht van de databasevelden,
tabel per tabel. Elk veld krijgt eerst de status 'berekend' (waarde klaar, nog niet in Supabase) en na het
wegschrijven 'opgeslagen', met de waarden die Supabase teruggeeft (id's, berekende kolommen).

Wegschrijven gebeurt in twee delen:
  1. het DXF-bestand in Storage (bucket bronbestanden, map <klantcode>/dxf/<leverancier>/<serie>/), tenzij
     hetzelfde bestand (sha256) er al staat;
  2. public.importeer_dxf_profiel(): bronbestand, profiel, profiel_geometrie, profiel_onderdeel,
     profiel_kenmerken en profiel_descriptor in één transactie. Mislukt die, dan wordt het net opgeladen
     bestand weer verwijderd.

De vector is vorm_v1 uit onderzoek/descriptor.py (zelfde code als voor fotosegmenten, raster 10 px/mm) en wordt
bewaard als descriptorversie vorm_v1_ocv; de prototypevectoren (versie vorm_v1) blijven ongemoeid.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import traceback
import unicodedata

import cv2 as cv
import numpy as np

from . import ROOT  # noqa: F401  (zet de paden)
from . import bibliotheek as bb
from . import dxf_lezer as dl
from .taak import Taak
import descriptor as ds  # noqa: E402
import herkenning as hk  # noqa: E402

VERSIE = bb.VERSIE                 # vorm_v1_ocv
PIPELINE = "webapp_dxf_1"
BUCKET = "bronbestanden"
MARGE_MM = 4.0                     # zelfde marge als hk.rasteriseer_profiel

STAPPEN = [
    ("bestand", "DXF-bestand ontvangen"),
    ("lezen", "DXF lezen: blokken, lagen en contouren"),
    ("onderdelen", "Onderdelen en rollen (klant_dxf_regel)"),
    ("raster", "Samengestelde doorsnede rasteren (10 px/mm)"),
    ("kenmerken", "Kenmerken in mm"),
    ("vector", "Vormvector vorm_v1 (232 waarden, 10 blokken)"),
    ("controle", "Vergelijken met de bibliotheek"),
    ("opslag", "DXF bewaren in Supabase Storage"),
    ("database", "Databasevelden wegschrijven (importeer_dxf_profiel)"),
]

TABELLEN = [
    ("storage", "Storage · bronbestanden"),
    ("bronbestand", "bronbestand"),
    ("profiel", "profiel"),
    ("profiel_geometrie", "profiel_geometrie"),
    ("profiel_onderdeel", "profiel_onderdeel"),
    ("profiel_kenmerken", "profiel_kenmerken"),
    ("profiel_descriptor", "profiel_descriptor"),
]

ROLKLEUR = {"aluminium_buiten": (215, 170, 70), "aluminium_binnen": (90, 160, 225), "aluminium": (170, 170, 170),
            "polyamide": (40, 40, 40), "andere": (160, 110, 200)}  # BGR


# ---------------------------------------------------------------------------
# Hulpjes
# ---------------------------------------------------------------------------

def slug(t: str) -> str:
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-") or "x"


def artikelnummer_uit_naam(bestandsnaam: str) -> str:
    """0080192a_-_5.dxf -> 008.0192.XX (Reynaers-notatie, zoals de bestaande profielen). Anders de naam zelf."""
    stam = re.sub(r"\.dxf$", "", bestandsnaam, flags=re.I)
    m = re.match(r"^(\d{3})(\d{4})", stam)
    return f"{m.group(1)}.{m.group(2)}.XX" if m else stam


def opslagpad(klantcode: str, leverancier: str, serie: str | None, bestandsnaam: str, sha: str) -> str:
    stam = slug(re.sub(r"\.dxf$", "", bestandsnaam, flags=re.I))
    stam = re.sub(rf"-{sha[:8]}$", "", stam)  # naam bevat de sha al (bv. een eerder gedownload bronbestand)
    return f"{klantcode}/dxf/{slug(leverancier)}/{slug(serie) if serie else 'zonder-serie'}/{stam}-{sha[:8]}.dxf"


def _r(x, n=2):
    return None if x is None else round(float(x), n)


def _toon(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1e-2 and v else f"{v:,.2f}".replace(",", " ").rstrip("0").rstrip(".")
    if isinstance(v, (dict, list)):
        t = json.dumps(v, ensure_ascii=False)
        return t if len(t) <= 160 else t[:157] + "…"
    return str(v)


# ---------------------------------------------------------------------------
# Berekening
# ---------------------------------------------------------------------------

def onderdelen_als_rij(res: dl.Resultaat) -> dict:
    """Zelfde vorm als een rij uit profiel_bibliotheek(), zodat de bibliotheek en de herkenning precies
    hetzelfde raster krijgen (bibliotheek.profiel_uit_rij)."""
    return {"onderdelen": [{"rol": o.rol, "bloknaam": o.blok, "vorm": dl.als_geojson([o.vorm])}
                           for o in res.onderdelen]}


def naar_dxf_mm(px: float, py: float, hoogte: float) -> tuple[float, float]:
    """Rastercoördinaat (y naar beneden) -> mm in het DXF-kader (oorsprong linksonder)."""
    return px / hk.RES - MARGE_MM, hoogte + MARGE_MM - py / hk.RES


def kamergraaf(mat, R, lab, kamers, stats, hoogte) -> dict:
    """Kamers (oppervlakte, zwaartepunt in mm) en welke kamers aan elkaar grenzen (gescheiden door één wand)."""
    _, d = ds._skelet_dikte(mat)
    wand = float(np.median(d)) if len(d) else 2.0
    straal = int(np.ceil(1.5 * wand)) + 1
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * straal + 1, 2 * straal + 1))
    lijst, verb = [], []
    for nr, kid in enumerate(kamers, start=1):
        ys, xs = np.nonzero(lab == kid)
        x, y = naar_dxf_mm(xs.mean(), ys.mean(), hoogte)
        lijst.append({"nr": nr, "opp_mm2": _r(stats[kid, cv.CC_STAT_AREA] / hk.RES ** 2, 2),
                      "x_mm": _r(x, 2), "y_mm": _r(y, 2)})
    idx = {kid: i for i, kid in enumerate(kamers)}
    for kid in kamers:
        km = (lab == kid).astype(np.uint8)
        buren = (set(np.unique(lab[cv.dilate(km, k) > 0])) & set(kamers)) - {kid}
        dt = cv.distanceTransform(1 - km, cv.DIST_L2, 3)
        for b in sorted(buren):
            if idx[b] > idx[kid]:
                verb.append({"van": idx[kid] + 1, "naar": idx[b] + 1,
                             "wand_mm": _r(float(dt[lab == b].min()) / hk.RES, 2)})
    return {"kamers": lijst, "verbindingen": verb, "methode": f"raster {hk.RES:g} px/mm, buren binnen 1,5 x wanddikte"}


def kenmerken_db(res: dl.Resultaat, mat, pa) -> tuple[dict, dict]:
    """Kenmerken voor profiel_kenmerken (DXF-exact waar het kan) en tussenresultaten."""
    m, buiten, gevuld, R, lab, kamers, stats, _ = ds.basis(mat)
    alu = ((mat > 0) & (pa == 0)).astype(np.uint8)
    _, d = ds._skelet_dikte(alu)
    d = d / hk.RES
    rand = cv.approxPolyDP(buiten, 0.5, True)  # buitencontour, 0,05 mm afwijking
    omtrek = cv.arcLength(rand, True) / hk.RES
    w, h = res.breedte, res.hoogte
    n_pa = sum(1 for o in res.onderdelen if o.rol == "polyamide")
    kenm = {
        "breedte_mm": _r(max(w, h), 3), "hoogte_mm": _r(min(w, h), 3),
        "oppervlakte_alu_mm2": _r(res.oppervlakte(False), 2), "oppervlakte_pa_mm2": _r(res.oppervlakte(True), 2),
        "omtrek_mm": _r(omtrek, 2),
        "wanddikte_min_mm": _r(np.percentile(d, 5), 2) if len(d) else None,
        "wanddikte_med_mm": _r(np.median(d), 2) if len(d) else None,
        "wanddikte_max_mm": _r(np.percentile(d, 95), 2) if len(d) else None,
        "n_kamers": len(kamers), "n_polyamide": n_pa,
        "kamergraaf": kamergraaf(mat, R, lab, kamers, stats, res.hoogte),
    }
    tussen = {"R_mm": R / hk.RES, "gevuld_mm2": float(gevuld.sum()) / hk.RES ** 2, "lab": lab, "kamers": kamers,
              "buiten": buiten}
    return kenm, tussen


def voorbeeld(res: dl.Resultaat, mat, pa, tussen, rollen_raster) -> np.ndarray:
    """Gekleurd raster: rol per onderdeel, kamers lichtblauw met nummer, buitencontour rood."""
    h, w = mat.shape
    img = np.full((h, w, 3), 255, np.uint8)
    lab, kamers = tussen["lab"], tussen["kamers"]
    for kid in kamers:
        img[lab == kid] = (250, 225, 190)
    for rol, masker in rollen_raster:
        img[masker > 0] = ROLKLEUR.get(rol, (170, 170, 170))
    cv.drawContours(img, [tussen["buiten"]], -1, (40, 40, 220), 2, cv.LINE_AA)
    f = 1 if max(h, w) >= 700 else 2
    if f > 1:
        img = cv.resize(img, (w * f, h * f), interpolation=cv.INTER_NEAREST)
    for nr, kid in enumerate(kamers, start=1):
        ys, xs = np.nonzero(lab == kid)
        c = (int(xs.mean() * f), int(ys.mean() * f))
        cv.putText(img, str(nr), (c[0] - 6, c[1] + 6), cv.FONT_HERSHEY_SIMPLEX, 0.6, (120, 60, 0), 2, cv.LINE_AA)
    return img


def _rol_rasters(res: dl.Resultaat, vorm) -> list[tuple[str, np.ndarray]]:
    """Per onderdeel zijn eigen raster (voor de kleuren in het voorbeeld)."""
    uit = []
    for o in res.onderdelen:
        rij = {"onderdelen": [{"rol": "aluminium", "vorm": dl.als_geojson([o.vorm])}]}
        lo = np.array([0.0, -res.hoogte])
        p = bb.profiel_uit_rij(rij, o.blok)
        m = np.full(vorm, 255, np.uint8)
        for mat, v in p.lagen:
            pts = np.round(((v - lo) + MARGE_MM) * hk.RES * 16).astype(np.int32)
            cv.fillPoly(m, [pts], 254 if mat == 0 else mat, lineType=cv.LINE_8, shift=4)
        uit.append((o.rol, (m < 254).astype(np.uint8)))
    return uit


# ---------------------------------------------------------------------------
# De taak
# ---------------------------------------------------------------------------

class DxfTaak(Taak):
    soort = "dxf"

    def __init__(self, titel: str = ""):
        super().__init__(titel=titel, stappen=STAPPEN)
        self.velden = {t: {"tabel": t, "titel": titel_, "status": "wacht", "velden": {}, "opmerking": None}
                       for t, titel_ in TABELLEN}
        self.vector: list | None = None

    # -- databasevelden --------------------------------------------------------
    def veld(self, tabel: str, naam: str, waarde, uitleg: str = "", status: str = "berekend") -> None:
        with self._lock:
            t = self.velden[tabel]
            t["velden"][naam] = {"naam": naam, "waarde": _toon(waarde), "uitleg": uitleg, "status": status}
            if t["status"] == "wacht":
                t["status"] = "berekend"

    def tabelstatus(self, tabel: str, status: str, opmerking: str | None = None) -> None:
        with self._lock:
            t = self.velden[tabel]
            t["status"] = status
            if opmerking is not None:
                t["opmerking"] = opmerking
            if status in ("opgeslagen", "overgeslagen", "fout"):
                for v in t["velden"].values():
                    if v["status"] == "berekend":
                        v["status"] = status

    def als_json(self) -> dict:
        d = super().als_json()
        with self._lock:
            d["soort"] = "dxf"
            d["velden"] = [dict(t, velden=list(t["velden"].values())) for t in self.velden.values()]
            d["vector"] = self.vector
            d["blokken"] = [{"blok": n, "dim": dim, "gewicht": g} for n, dim, g in ds.BLOKKEN]
        return d

    # -- uitvoeren -------------------------------------------------------------
    def voer_uit_dxf(self, data: bytes, bestandsnaam: str, meta: dict, ctx: dict) -> None:
        self.status = "bezig"
        try:
            self._dxf(data, bestandsnaam, meta, ctx)
            self.status = "klaar"
        except Exception as e:
            self.status, self.fout = "fout", f"{type(e).__name__}: {e}"
            traceback.print_exc()
            with self._lock:
                for s in self.stappen.values():
                    if s["status"] == "bezig":
                        s["status"] = "fout"
                for t in self.velden.values():
                    if t["status"] == "berekend":
                        t["status"] = "niet opgeslagen"
        finally:
            self.einde = time.time()
            with self._lock:
                for s in self.stappen.values():
                    if s["status"] == "bezig":
                        s["status"] = "klaar"
                    elif s["status"] == "wacht":
                        s["status"] = "overgeslagen"

    def _dxf(self, data: bytes, bestandsnaam: str, meta: dict, ctx: dict) -> None:
        db, klant, regels, bib = ctx.get("db"), ctx.get("klant") or {}, ctx.get("regels"), ctx.get("bib")
        schrijven = bool(db) and not meta.get("alleen_berekenen")
        M = lambda stap: (lambda t: self.melding(stap, t))  # noqa: E731

        # 1. bestand ---------------------------------------------------------
        sha = hashlib.sha256(data).hexdigest()
        leverancier = meta.get("leverancier") or "Reynaers"
        serie = meta.get("serie") or None
        artikel = meta.get("artikelnummer") or artikelnummer_uit_naam(bestandsnaam)
        klantcode = klant.get("code") or "test"
        pad = opslagpad(klantcode, leverancier, serie, bestandsnaam, sha)
        self.melding("bestand", f"{bestandsnaam} · {len(data):,} bytes".replace(",", " "))
        self.melding("bestand", f"sha256 {sha}")
        self.melding("bestand", f"klant: {klant.get('naam') or '-'} ({klantcode})")
        bestaand = None
        if db:
            rijen = db.select("bronbestand", f"select=id,bestandsnaam,opslag_pad&klant_id=eq.{klant['id']}&sha256=eq.{sha}")
            bestaand = rijen[0] if rijen else None
            if bestaand:
                pad = bestaand["opslag_pad"]
                self.melding("bestand", f"dit bestand staat al in Supabase (bronbestand {bestaand['id'][:8]}…, "
                                        f"{bestaand['bestandsnaam']}): het wordt hergebruikt, niet opnieuw opgeladen")
        for naam, w, u in (("soort", "dxf", ""), ("bestandsnaam", bestandsnaam, "naam bij het opladen"),
                           ("grootte_bytes", len(data), ""), ("sha256", sha, "controle op dubbels (uniek per klant)"),
                           ("leverancier", leverancier, ""), ("serie", serie, ""),
                           ("artikelnummer", re.sub(r"\.dxf$", "", bestandsnaam, flags=re.I), "uit de bestandsnaam"),
                           ("opslag_bucket", BUCKET, ""), ("opslag_pad", pad, "<klant>/dxf/<leverancier>/<serie>/<naam>-<sha8>.dxf"),
                           ("ontvangen_van", meta.get("ontvangen_van") or None, ""),
                           ("opmerking", meta.get("opmerking") or None, ""),
                           ("geupload_door", ctx.get("gebruiker"), "aangemelde gebruiker")):
            self.veld("bronbestand", naam, w, u)
        self.veld("storage", "bucket", BUCKET)
        self.veld("storage", "pad", pad)
        self.veld("storage", "content-type", "application/dxf")
        if bestaand:
            self.tabelstatus("bronbestand", "bestaat al", f"bronbestand {bestaand['id']} wordt hergebruikt")
            self.tabelstatus("storage", "bestaat al", "zelfde sha256: niet opnieuw opgeladen")
        self.melding("bestand", "", "klaar")

        # 2. lezen -----------------------------------------------------------
        eenheid = meta.get("eenheid")
        res = dl.analyseer(data, regels, None if eenheid in (None, "", "auto") else int(eenheid), melding=M("lezen"))
        st = res.stats
        self.melding("lezen", f"{len(res.onderdelen)} gesloten vorm(en) · {st['gekoppeld']} uit losse stukken gekoppeld · "
                              f"{st['dubbel']} dubbele punten en {st['klein']} minilijntjes genegeerd · {st['open']} open")
        self.melding("lezen", f"kader {res.breedte:.3f} x {res.hoogte:.3f} mm")
        if res.maten:
            self.melding("lezen", "maten in de tekening: " + ", ".join(f"{m['waarde_mm']:.2f}" for m in res.maten[:12]) + " mm")
        self.veld("bronbestand", "dxf_eenheid", res.eenheid, f"$INSUNITS; gerekend in mm (x {res.schaal:g})")
        self.veld("bronbestand", "dxf_aantal_entiteiten", res.aantal_entiteiten, "entiteiten in de modelruimte")
        self.melding("lezen", "", "klaar")

        # 3. onderdelen ------------------------------------------------------
        dl.naar_oorsprong(res)
        for o in res.onderdelen:
            self.melding("onderdelen", f"{o.blok}: {o.rol} ({o.reden}) · {o.vorm.netto:.2f} mm² · "
                                       f"{len(o.vorm.gaten)} gat(en) · {len(o.vorm.buiten)} punten")
        self.melding("onderdelen", f"aluminium {res.oppervlakte(False):.2f} mm² · polyamide {res.oppervlakte(True):.2f} mm²")
        for i, o in enumerate(res.onderdelen, start=1):
            self.veld("profiel_onderdeel", f"#{i} {o.blok}",
                      f"rol={o.rol} · oppervlakte_mm2={o.vorm.netto:.2f} · vorm=MultiPolygon({1 + len(o.vorm.gaten)} ringen)",
                      o.reden)
        omschrijving = meta.get("omschrijving") or f"Uit DXF {re.sub(r'[_-].*$', '', re.sub(r'.dxf$', '', bestandsnaam, flags=re.I))}"
        for naam, w, u in (("klant_id", klant.get("id"), klant.get("code") or ""),
                           ("artikelnummer", artikel, "uit het formulier" if meta.get("artikelnummer") else "uit de bestandsnaam (008.0192.XX)"),
                           ("leverancier", leverancier, ""), ("serie", serie, ""), ("omschrijving", omschrijving, ""),
                           ("variant", meta.get("variant") or None, ""), ("status", "concept", "nieuw profiel")):
            self.veld("profiel", naam, w, u)
        if bib is not None and any(p.artikelnummer == artikel for p in bib.profielen):
            self.tabelstatus("profiel", "bestaat al", f"{artikel} staat al in de bibliotheek: velden worden bijgewerkt, "
                             + ("de nieuwe geometrie wordt de actieve" if meta.get("vervang", True) else "maar vervangen staat uit"))
        self.melding("onderdelen", "", "klaar")

        # 4. raster ----------------------------------------------------------
        rij = onderdelen_als_rij(res)
        prof = bb.profiel_uit_rij(rij, artikel)
        mat, pa = hk.rasteriseer_profiel(prof)
        self.melding("raster", f"raster {mat.shape[1]} x {mat.shape[0]} px ({hk.RES:g} px/mm, marge {MARGE_MM:g} mm)")
        self.melding("raster", f"materiaal {int(mat.sum()):,} px · polyamide {int(pa.sum()):,} px".replace(",", " "))
        samengesteld = dl.als_geojson([o.vorm for o in res.onderdelen])
        npunten = sum(len(r) for poly in samengesteld["coordinates"] for r in poly)
        self.veld("profiel_geometrie", "pipeline_versie", PIPELINE, "webapp/dxf_lezer.py + descriptor.py")
        self.veld("profiel_geometrie", "samengesteld",
                  f"MultiPolygon, {len(res.onderdelen)} delen, {npunten} punten, kader 0 0 {res.breedte:.3f} {res.hoogte:.3f}",
                  "mm, oorsprong linksonder, SRID 0")
        self.veld("profiel_geometrie", "actief", True, "de vorige actieve geometrie van dit profiel wordt inactief")
        self.melding("raster", "", "klaar")

        # 5. kenmerken -------------------------------------------------------
        kenm, tussen = kenmerken_db(res, mat, pa)
        kenm_ocv = ds.kenmerken(mat, pa, 1 / hk.RES)
        kw = {"lezer": "webapp/dxf_lezer.py", "R_mm": round(tussen["R_mm"], 3), "koordefout_mm": dl.KOORDEFOUT_MM,
              "vangafstand_mm": dl.VANG_MM, "eenheid": res.eenheid, "schaal_naar_mm": res.schaal,
              "dxf_versie": res.versie, "profiellagen": sorted(res.profiellagen),
              "onderdelen": [[o.blok, o.rol] for o in res.onderdelen], "lussen": res.stats,
              "raster_px_per_mm": hk.RES, "omtrek": "buitencontour van de samengestelde doorsnede",
              "wanddikte": "aluminium, skelet x 2 (5e percentiel, mediaan, 95e percentiel)"}
        self.veld("profiel_geometrie", "kwaliteit", kw, "hoe de geometrie gemaakt is")
        uitleg = {"breedte_mm": "grootste zijde van het DXF-kader", "hoogte_mm": "kleinste zijde van het DXF-kader",
                  "oppervlakte_alu_mm2": "exact uit de veelhoeken", "oppervlakte_pa_mm2": "exact uit de veelhoeken",
                  "omtrek_mm": "buitencontour (raster, 0,05 mm)", "wanddikte_min_mm": "5e percentiel",
                  "wanddikte_med_mm": "mediaan", "wanddikte_max_mm": "95e percentiel",
                  "n_kamers": "gesloten holtes ≥ 5e-4·R²", "n_polyamide": "onderdelen met rol polyamide",
                  "kamergraaf": "kamers en aangrenzende kamers"}
        for k, v in kenm.items():
            self.veld("profiel_kenmerken", k, v, uitleg.get(k, ""))
            if k != "kamergraaf":
                self.melding("kenmerken", f"{k} = {_toon(v)}")
        self.veld("profiel_kenmerken", "aspect", "(berekend door de database)", "breedte / hoogte")
        self.veld("profiel_kenmerken", "gewicht_alu_kg_m", "(berekend door de database)", "oppervlakte_alu × 0,0027")
        self.melding("kenmerken", f"R = √(oppervlakte binnen buitencontour) = {tussen['R_mm']:.3f} mm")
        self.melding("kenmerken", f"{len(kenm['kamergraaf']['verbindingen'])} verbinding(en) tussen kamers")
        self._bewaar("dxf_voorbeeld.png", voorbeeld(res, mat, pa, tussen, _rol_rasters(res, mat.shape)),
                     "Doorsnede (raster 10 px/mm)")
        self.melding("kenmerken", "", "klaar")

        # 6. vector ----------------------------------------------------------
        t0 = time.time()
        v, blokken = ds.vorm_v1(mat, pa)
        self.vector = [round(float(x), 5) for x in v]
        self.melding("vector", f"vorm_v1 berekend in {time.time() - t0:.2f} s · ‖v‖ = {np.linalg.norm(v):.4f}")
        start = 0
        for naam, dim, gew in ds.BLOKKEN:
            b = np.asarray(blokken[naam], float)
            self.melding("vector", f"{naam} ({dim}, gewicht {gew:g}): ‖ruw‖ = {np.linalg.norm(b):.3f} · "
                                   f"eerste waarden {', '.join(f'{x:.3f}' for x in b[:4])}")
            start += dim
        self.veld("profiel_descriptor", "descriptor_versie", VERSIE, "vorm_v1 berekend met onderzoek/descriptor.py")
        self.veld("profiel_descriptor", "vector", f"[{', '.join(f'{x:.4f}' for x in v[:6])}, …] ({len(v)} waarden)",
                  "genormaliseerd, cosinusafstand")
        blokjson = {"bron": "testopencv/webapp/dxf", "raster_px_per_mm": hk.RES,
                    "kenmerken": {k: (float(x) if isinstance(x, (int, float, np.integer, np.floating)) else x)
                                  for k, x in kenm_ocv.items()},
                    **{n: [round(float(x), 4) for x in blokken[n]] for n, _, _ in ds.BLOKKEN}}
        self.veld("profiel_descriptor", "blokken", {"bron": blokjson["bron"], "kenmerken": blokjson["kenmerken"],
                                                    "B1..B10": "ruwe blokwaarden"},
                  "kenmerken zoals de herkenning ze meet (voor het maatfilter)")
        self.melding("vector", "", "klaar")

        # 7. controle --------------------------------------------------------
        if bib is not None and len(bib):
            afst = sorted(((ds.afstand(v, p.item.vector), p) for p in bib.profielen), key=lambda x: x[0])
            for a, p in afst[:3]:
                self.melding("controle", f"{p.artikelnummer}: vectorafstand {a:.4f}"
                                         + (" (zelfde vorm)" if a < bb.ACTUEEL_TOL else ""))
            if afst and afst[0][0] < bb.ACTUEEL_TOL and afst[0][1].artikelnummer != artikel:
                self.melding("controle", f"let op: deze vorm staat al in de bibliotheek als {afst[0][1].artikelnummer}")
            self.melding("controle", "", "klaar")
        else:
            self.melding("controle", "geen bibliotheek geladen", "overgeslagen")

        inhoud = {"bron": {"bestandsnaam": bestandsnaam, "sha256": sha, "grootte_bytes": len(data),
                             "leverancier": leverancier, "serie": serie,
                             "artikelnummer": re.sub(r"\.dxf$", "", bestandsnaam, flags=re.I),
                             "opslag_bucket": BUCKET, "opslag_pad": pad, "dxf_eenheid": res.eenheid,
                             "dxf_aantal_entiteiten": res.aantal_entiteiten, "ontvangen_van": meta.get("ontvangen_van"),
                             "opmerking": meta.get("opmerking"), "geupload_door": ctx.get("gebruiker")},
                    "profiel": {"artikelnummer": artikel, "leverancier": leverancier, "serie": serie,
                                "omschrijving": omschrijving, "variant": meta.get("variant") or None},
                    "geometrie": {"pipeline_versie": PIPELINE, "samengesteld": samengesteld, "kwaliteit": kw},
                    "onderdelen": [{"bloknaam": o.blok if o.blok != "(modelruimte)" else None, "rol": o.rol,
                                    "vorm": dl.als_geojson([o.vorm]), "oppervlakte_mm2": round(o.vorm.netto, 4)}
                                   for o in res.onderdelen],
                    "kenmerken": kenm,
                    "descriptor": {"versie": VERSIE, "vector": bb.vector_als_tekst(v), "blokken": blokjson}}
        self.resultaat = {"artikelnummer": artikel, "breedte_mm": kenm["breedte_mm"], "hoogte_mm": kenm["hoogte_mm"],
                          "n_kamers": kenm["n_kamers"], "opgeslagen": False}

        # 8. opslag ----------------------------------------------------------
        if not schrijven:
            reden = "alleen berekenen gekozen" if db else "offline: geen Supabase"
            for s in ("opslag", "database"):
                self.melding(s, reden, "overgeslagen")
            for t in self.velden:
                if self.velden[t]["status"] == "berekend":
                    self.tabelstatus(t, "niet opgeslagen", reden)
            self.resultaat["inhoud"] = inhoud
            return
        nieuw_bestand = bestaand is None
        if nieuw_bestand:
            self.melding("opslag", f"opladen naar {BUCKET}/{pad}")
            db.upload(BUCKET, pad, data, "application/dxf")
            self.veld("storage", "pad", pad, status="opgeslagen")
            self.tabelstatus("storage", "opgeslagen", f"{len(data):,} bytes opgeladen".replace(",", " "))
            self.melding("opslag", "opgeladen", "klaar")
        else:
            self.melding("opslag", "bestand stond er al: niets opgeladen", "klaar")

        # 9. database --------------------------------------------------------
        self.melding("database", "importeer_dxf_profiel() aanroepen: alles in één transactie")
        try:
            uit = db.rpc("importeer_dxf_profiel", p_klant_id=klant["id"], p_bron=inhoud["bron"],
                         p_profiel=inhoud["profiel"], p_geometrie=inhoud["geometrie"],
                         p_onderdelen=inhoud["onderdelen"], p_kenmerken=inhoud["kenmerken"],
                         p_descriptor=inhoud["descriptor"], p_vervang=bool(meta.get("vervang", True)))
        except Exception:
            if nieuw_bestand:
                try:
                    db.verwijder(BUCKET, pad)
                    self.melding("database", "mislukt: het opgeladen bestand is weer verwijderd uit Storage")
                    self.tabelstatus("storage", "teruggedraaid", "verwijderd omdat de import mislukte")
                except Exception as e2:  # opruimen mag de eigenlijke fout niet verbergen
                    self.melding("database", f"opruimen in Storage mislukte ook: {e2}")
            raise
        self._verwerk_antwoord(uit)
        self.resultaat.update({"opgeslagen": True, "geometrie_id": uit["profiel_geometrie"]["id"],
                               "profiel_id": uit["profiel"]["id"]})
        self.melding("database", "", "klaar")

    def _verwerk_antwoord(self, uit: dict) -> None:
        b, p, g = uit["bronbestand"], uit["profiel"], uit["profiel_geometrie"]
        self.veld("bronbestand", "id", b["id"], "nieuw" if b.get("nieuw") else "bestond al", "opgeslagen")
        self.veld("bronbestand", "aangemaakt_op", b.get("aangemaakt_op"), "", "opgeslagen")
        self.tabelstatus("bronbestand", "opgeslagen" if b.get("nieuw") else "bestaat al",
                         "nieuwe rij" if b.get("nieuw") else "bestaande rij hergebruikt (zelfde sha256)")
        self.melding("database", f"bronbestand {b['id']} ({'nieuw' if b.get('nieuw') else 'bestond al'})")
        self.veld("profiel", "id", p["id"], "nieuw" if p.get("nieuw") else "bestond al: bijgewerkt", "opgeslagen")
        for k in ("artikelnummer", "omschrijving", "status"):
            self.veld("profiel", k, p.get(k), "", "opgeslagen")
        self.tabelstatus("profiel", "opgeslagen", "nieuw profiel" if p.get("nieuw") else "bestaand profiel bijgewerkt")
        self.melding("database", f"profiel {p['artikelnummer']} {p['id']} ({'nieuw' if p.get('nieuw') else 'bijgewerkt'})")
        self.veld("profiel_geometrie", "id", g["id"], "", "opgeslagen")
        self.veld("profiel_geometrie", "samengesteld", f"{g['samengesteld']}, ST_Area {g['st_area_mm2']} mm²",
                  g.get("kader") or "", "opgeslagen")
        self.veld("profiel_geometrie", "bronbestand_id", g["bronbestand_id"], "", "opgeslagen")
        vervangen = g.get("vervangen") or []
        self.tabelstatus("profiel_geometrie", "opgeslagen",
                         f"{len(vervangen)} oudere geometrie(ën) inactief gezet" if vervangen else "eerste geometrie van dit profiel")
        self.melding("database", f"profiel_geometrie {g['id']}" + (f" · {len(vervangen)} oude inactief" if vervangen else ""))
        for i, o in enumerate(uit.get("profiel_onderdeel") or [], start=1):
            self.veld("profiel_onderdeel", f"#{i} {o.get('bloknaam') or '-'}",
                      f"id={o['id'][:8]}… · rol={o['rol']} · oppervlakte_mm2={o['oppervlakte_mm2']} · "
                      f"ST_Area={o['st_area_mm2']} · {o['punten']} punten", "", "opgeslagen")
        self.tabelstatus("profiel_onderdeel", "opgeslagen", f"{len(uit.get('profiel_onderdeel') or [])} rijen")
        self.melding("database", f"{len(uit.get('profiel_onderdeel') or [])} onderdelen")
        k = uit["profiel_kenmerken"]
        self.veld("profiel_kenmerken", "geometrie_id", k["geometrie_id"], "", "opgeslagen")
        self.veld("profiel_kenmerken", "aspect", k.get("aspect"), "berekend door de database", "opgeslagen")
        self.veld("profiel_kenmerken", "gewicht_alu_kg_m", k.get("gewicht_alu_kg_m"), "berekend door de database", "opgeslagen")
        self.tabelstatus("profiel_kenmerken", "opgeslagen")
        self.melding("database", f"kenmerken: aspect {_toon(k.get('aspect'))} · gewicht {_toon(k.get('gewicht_alu_kg_m'))} kg/m")
        d = uit["profiel_descriptor"]
        self.veld("profiel_descriptor", "id", d["id"], "", "opgeslagen")
        self.veld("profiel_descriptor", "geometrie_id", d["geometrie_id"], "", "opgeslagen")
        self.tabelstatus("profiel_descriptor", "opgeslagen", f"{d['descriptor_versie']}, {d['dim']} waarden, in de HNSW-index")
        self.melding("database", f"profiel_descriptor {d['id']} ({d['descriptor_versie']})")
