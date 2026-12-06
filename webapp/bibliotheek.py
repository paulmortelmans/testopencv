"""De profielbibliotheek uit Supabase: geometrie -> profiel -> herkenningsitem, vectoren en zoeken.

De geometrie komt uit profiel_bibliotheek() (GeoJSON in mm, de verwerkte DXF). Per profiel rekent de app
dezelfde vector vorm_v1 uit als voor een fotosegment (onderzoek/descriptor.py) en bewaart die in Supabase
als descriptorversie vorm_v1_ocv. Zoeken gebeurt met zoek_profielen_vorm_v1_ocv (HNSW-index op
cosinusafstand, met filters op beeldverhouding en maat).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import ROOT  # noqa: F401  (zet de paden)
import descriptor as ds  # noqa: E402
import herkenning as hk  # noqa: E402
import profielen as pf  # noqa: E402

VERSIE = "vorm_v1_ocv"
ZOEKFUNCTIE = "zoek_profielen_vorm_v1_ocv"
ACTUEEL_TOL = 0.002  # cosinusafstand: daaronder is de vector in Supabase dezelfde als de lokaal berekende


# ---------------------------------------------------------------------------
# Geometrie -> profiel
# ---------------------------------------------------------------------------

def _polygonen(geo: dict | None) -> list[list]:
    if not geo:
        return []
    if geo["type"] == "Polygon":
        return [geo["coordinates"]]
    if geo["type"] == "MultiPolygon":
        return list(geo["coordinates"])
    if geo["type"] == "GeometryCollection":
        return [p for g in geo["geometries"] for p in _polygonen(g)]
    return []


def _opp(ring) -> float:
    a = np.asarray(ring, float)[:, :2]
    return 0.5 * float(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))


def _materiaal(rol: str | None) -> int | None:
    if rol == "polyamide":
        return pf.PA
    if rol == "andere":
        return None
    return pf.ALU


def profiel_uit_rij(rij: dict, naam: str | None = None) -> pf.Profiel:
    """Profiel (lagen in mm, y naar beneden zoals in een foto) uit een rij van profiel_bibliotheek().

    De rol van elk deel (aluminium of polyamide) komt uit profiel_onderdeel als die gevuld is; anders uit
    kwaliteit.onderdelen, in dezelfde volgorde als de delen van de samengestelde geometrie; anders is alles
    aluminium. Gaten in een deel zijn kamers."""
    delen = []
    if rij.get("onderdelen"):
        for o in rij["onderdelen"]:
            mat = _materiaal(o.get("rol"))
            if mat is not None:
                delen += [(mat, poly) for poly in _polygonen(o.get("vorm"))]
    else:
        polys = _polygonen(rij.get("geometrie"))
        rollen = [r[1] if isinstance(r, (list, tuple)) else r.get("rol")
                  for r in ((rij.get("kwaliteit") or {}).get("onderdelen") or [])]
        if len(rollen) != len(polys):
            rollen = ["aluminium"] * len(polys)
        delen = [(_materiaal(r), p) for p, r in zip(polys, rollen) if _materiaal(r) is not None]
    if not delen:
        raise ValueError(f"profiel {rij.get('artikelnummer')}: geen geometrie")
    p = pf.Profiel(naam or rij.get("artikelnummer") or "?")
    # grootste delen eerst: een deel dat in het gat van een ander ligt, wordt daarna geschilderd
    for mat, ringen in sorted(delen, key=lambda d: -abs(_opp(d[1][0]))):
        p.voeg(mat, np.asarray(ringen[0], float)[:, :2] * [1, -1])
        for gat in ringen[1:]:
            p.voeg(pf.LEEG, np.asarray(gat, float)[:, :2] * [1, -1])
    return p


def vector_uit_tekst(t) -> np.ndarray | None:
    if t is None:
        return None
    v = np.asarray(json.loads(t) if isinstance(t, str) else t, float)
    return v if v.shape == (ds.DIM,) else None


def vector_als_tekst(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in np.asarray(v, float)) + "]"


# ---------------------------------------------------------------------------
# Bibliotheek
# ---------------------------------------------------------------------------

@dataclass
class Profielinfo:
    naam: str                 # unieke naam in de herkenning (artikelnummer, eventueel met variant)
    rij: dict                 # de rij uit Supabase
    item: hk.Item
    vector_db: np.ndarray | None

    @property
    def artikelnummer(self) -> str:
        return self.rij.get("artikelnummer") or self.naam

    @property
    def omschrijving(self) -> str:
        return self.rij.get("omschrijving") or ""

    @property
    def geometrie_id(self) -> str:
        return self.rij["geometrie_id"]

    @property
    def vector_actueel(self) -> bool:
        return self.vector_db is not None and ds.afstand(self.vector_db, self.item.vector) < ACTUEEL_TOL


class Bibliotheek:
    def __init__(self, rijen: list[dict], klant: dict | None = None):
        self.klant = klant or {}
        self.profielen: list[Profielinfo] = []
        self.fouten: list[str] = []
        gezien = set()
        for rij in rijen:
            naam = rij.get("artikelnummer") or str(rij.get("geometrie_id"))[:8]
            if rij.get("variant"):
                naam += f" {rij['variant']}"
            basis, n = naam, 2
            while naam in gezien:
                naam, n = f"{basis} ({n})", n + 1
            try:
                p = profiel_uit_rij(rij, naam)
                it = hk.maak_item(naam, *hk.rasteriseer_profiel(p), dxf=p)
            except Exception as e:  # een kapotte geometrie mag de rest niet tegenhouden
                self.fouten.append(f"{naam}: {e}")
                continue
            gezien.add(naam)
            self.profielen.append(Profielinfo(naam, rij, it, vector_uit_tekst(rij.get("vector"))))
        self.items = [p.item for p in self.profielen]
        self.op_geometrie = {p.geometrie_id: i for i, p in enumerate(self.profielen)}
        self.op_naam = {p.naam: p for p in self.profielen}

    def __len__(self):
        return len(self.profielen)

    @property
    def te_bewaren(self) -> list[Profielinfo]:
        return [p for p in self.profielen if not p.vector_actueel]

    def overzicht(self) -> list[dict]:
        uit = []
        for p in self.profielen:
            k = p.item.kenm
            uit.append({"artikelnummer": p.artikelnummer, "omschrijving": p.omschrijving,
                        "naam": p.naam, "variant": p.rij.get("variant"), "leverancier": p.rij.get("leverancier"),
                        "maat": f"{k['breedte_mm']:.1f} x {k['hoogte_mm']:.1f} mm", "kamers": k["n_kamers"],
                        "polyamide": bool(p.item.pa.sum()),
                        "vector": "actueel" if p.vector_actueel else ("verouderd" if p.vector_db is not None
                                                                     else "ontbreekt"),
                        "dxf": (p.rij.get("bronbestand") or {}).get("bestandsnaam")})
        return uit


def laad(db, klant_code: str | None = None) -> Bibliotheek:
    """Klant kiezen (code uit .env of de eerste waar je toegang toe hebt) en de bibliotheek ophalen."""
    klanten = db.select("klant", "select=id,code,naam&order=code")
    if not klanten:
        raise RuntimeError("geen klant zichtbaar: heeft deze gebruiker klanttoegang (tabel klant_gebruiker)?")
    klant = next((k for k in klanten if k["code"] == klant_code), None) if klant_code else klanten[0]
    if klant is None:
        raise RuntimeError(f"klant '{klant_code}' niet gevonden; zichtbaar: {', '.join(k['code'] for k in klanten)}")
    rijen = db.rpc("profiel_bibliotheek", p_klant_id=klant["id"], p_versie=VERSIE) or []
    return Bibliotheek(rijen, klant)


def bewaar_vectoren(db, bib: Bibliotheek, alles: bool = False) -> list[str]:
    """Vectoren die ontbreken of verouderd zijn, bewaren in Supabase. Geeft meldingen terug."""
    meldingen = []
    for p in (bib.profielen if alles else bib.te_bewaren):
        db.rpc("bewaar_profiel_descriptor", p_geometrie_id=p.geometrie_id, p_versie=VERSIE,
               p_vector=vector_als_tekst(p.item.vector),
               p_blokken={"bron": "testopencv/webapp", "raster_px_per_mm": hk.RES,
                          "kenmerken": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                        for k, v in p.item.kenm.items()}})
        p.vector_db = p.item.vector.copy()
        meldingen.append(f"{p.naam}: vector bewaard")
    return meldingen


# ---------------------------------------------------------------------------
# Zoeken via Supabase
# ---------------------------------------------------------------------------

class SupabaseZoeker:
    """Kandidaten via de HNSW-index in Supabase (zoek_profielen_vorm_v1_ocv).

    Profielen waarvan de vector in Supabase ontbreekt of verouderd is, zitten niet (juist) in de index;
    die worden lokaal vergeleken, met dezelfde filters, en samengevoegd."""

    def __init__(self, db, bib: Bibliotheek, top_k: int = 5, aspect_tol: float = 0.15, maat_tol: float = 0.08):
        self.db, self.bib = db, bib
        self.top_k, self.aspect_tol, self.maat_tol = top_k, aspect_tol, maat_tol
        self.lokaal = [i for i, p in enumerate(bib.profielen) if not p.vector_actueel]
        self.aanroepen = 0

    def _rpc(self, v, aantal, **filters) -> dict[int, float]:
        self.aanroepen += 1
        rijen = self.db.rpc(ZOEKFUNCTIE, p_klant_id=self.bib.klant["id"], p_vector=vector_als_tekst(v),
                            p_aantal=aantal, **filters) or []
        uit = {}
        for r in rijen:
            i = self.bib.op_geometrie.get(r["geometrie_id"])
            if i is not None and i not in self.lokaal:
                uit[i] = float(r["afstand"])
        return uit

    def _lokaal(self, v, filter_) -> dict[int, float]:
        return {i: ds.afstand(v, self.bib.items[i].vector) for i in self.lokaal if filter_(self.bib.items[i].kenm)}

    def op_vorm(self, v: np.ndarray, aspect: float):
        tol = self.aspect_tol
        gevonden = self._rpc(v, self.top_k, p_aspect=float(aspect), p_aspect_tol=tol)
        gevonden.update(self._lokaal(v, lambda k: abs(k["breedte_mm"] / k["hoogte_mm"] / aspect - 1) < tol))
        if not gevonden:  # zoals lokaal: zonder filter op beeldverhouding
            gevonden = self._rpc(v, self.top_k)
            gevonden.update(self._lokaal(v, lambda k: True))
        volgorde = sorted(gevonden, key=gevonden.get)[:self.top_k]
        afst = np.full(len(self.bib), np.inf)
        for i, a in gevonden.items():
            afst[i] = a
        return volgorde, afst

    def op_maat(self, v: np.ndarray, breedte_mm: float, hoogte_mm: float):
        tol = self.maat_tol
        gevonden = self._rpc(v, self.top_k, p_breedte_mm=float(breedte_mm), p_hoogte_mm=float(hoogte_mm),
                             p_maat_tol=tol)
        gevonden.update(self._lokaal(v, lambda k: abs(k["breedte_mm"] / breedte_mm - 1) < tol
                                     and abs(k["hoogte_mm"] / hoogte_mm - 1) < tol))
        return sorted(gevonden.items(), key=lambda x: x[1])[:self.top_k]
