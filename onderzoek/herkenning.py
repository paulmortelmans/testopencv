"""Profielen op een foto herkennen met de descriptor, een gedeelde schaal en randparen in mm.

Werkwijze (voorstel 5 december):
  1. Segmenten uit de beste segmentatie (4 lampen 45° + lege werkbank + naden).
  2. Per segment de schaalvrije vector vorm_v1 -> kandidaten uit de bibliotheek (cosinusafstand,
     beeldverhouding +-15 %).
  3. Controle met overlay: de bibliotheekgeometrie op de foto leggen (schaal uit de oppervlakte,
     8 oriënteringen). Een segment met een zekere overlay wordt een ankerpunt; zijn schaal is mm/pixel.
  4. Schaal: consensus over alle ankerpunten (meerdere maten van dezelfde vorm geven meerdere
     hypothesen; de schaal waar de meeste ankerpunten het over eens zijn, wint).
  5. Met de schaal bekend: elk volledig segment controleren op absolute maten (+-8 %).
  6. Onvolledige of samengevoegde segmenten: hoeken (twee randen met hun lengte en de hoek ertussen)
     in mm vergelijken met de bibliotheek, stemmen voor een positie, overlay controleren, het herkende
     profiel aftrekken en de rest opnieuw zoeken.

    python onderzoek/herkenning.py [--uit map] [--seed 0]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
sys.path.insert(0, os.path.dirname(HIER))

import descriptor as ds  # noqa: E402
import meerdere_fotos as mf  # noqa: E402
import profielen as pf  # noqa: E402
import profielen_testen as pt  # noqa: E402
from fotolab.operations import write_image  # noqa: E402

RES = 10.0  # px per mm voor de bibliotheek (gerasterde "DXF")


# ---------------------------------------------------------------------------
# Bibliotheek
# ---------------------------------------------------------------------------

@dataclass
class Item:
    naam: str
    mat: np.ndarray            # aluminium + polyamide, uint8 0/1, RES px/mm
    pa: np.ndarray
    vector: np.ndarray = None
    kenm: dict = None
    hoeken: np.ndarray = None  # zie _hoeken()
    zwaartepunt: np.ndarray = None  # in mm, in het rasterkader
    opp_mm2: float = 0.0
    gevuld_mm2: float = 0.0  # oppervlakte binnen de buitencontour (kamers meegeteld)
    randpunten: np.ndarray = None  # punten op alle contouren (buiten en kamers), in mm
    dxf: pf.Profiel = None         # vectorgeometrie (None als het item alleen als raster bestaat)
    dxf_verschuiving: np.ndarray = None  # vector-mm + verschuiving = mm in het rasterkader


def _geschaald(p: pf.Profiel, f: float, naam: str) -> pf.Profiel:
    q = pf.Profiel(naam)
    q.lagen = [(m, v * f) for m, v in p.lagen]
    return q


def _koker(h: float, naam: str) -> pf.Profiel:
    p = pf.Profiel(naam)
    p.voeg(pf.ALU, pf.rect(0, 0, 60, h))
    p.voeg(pf.LEEG, pf.rect(2.5, 2.5, 29, h - 2.5), pf.rect(31, 2.5, 57.5, h - 2.5))
    for cx, cy in ((6.5, 6.5), (53.5, h - 6.5)):
        p.voeg(pf.ALU, pf.cirkel(cx, cy, 5.0))
        sleuf = pf.rect(cx - 0.8, cy - 2, cx + 0.8, cy + 5.5) if cy < 20 else pf.rect(cx - 0.8, cy - 5.5, cx + 0.8, cy + 2)
        p.voeg(pf.LEEG, pf.cirkel(cx, cy, 2.2), sleuf)
    return p


def _hoek_ongelijk() -> pf.Profiel:
    p = pf.Profiel("hoekprofiel 40x20")
    p.voeg(pf.ALU, pf.rect(0, 0, 40, 3), pf.rect(0, 0, 3, 20))
    return p


def rasteriseer_profiel(p: pf.Profiel, res: float = RES, marge: float = 4.0):
    lo, hi = p.bbox()
    w, h = (hi - lo + 2 * marge) * res
    vorm = (int(np.ceil(h)), int(np.ceil(w)))
    pl = pf.Plaatsing(p, tuple((hi - lo) / 2 + marge), 0.0, 0.0)
    m = pf.rasteriseer(pl, vorm, res)
    mat = ((m == pf.ALU) | (m == pf.PA)).astype(np.uint8)   # zoals in een DXF: zonder dichtingen
    pa = (m == pf.PA).astype(np.uint8)
    return mat, pa


def _gevuld(m: np.ndarray) -> np.ndarray:
    cont, _ = cv.findContours(m.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    g = np.zeros(m.shape, np.uint8)
    cv.drawContours(g, cont, -1, 1, -1)
    return g


def maak_item(naam, mat, pa, dxf: pf.Profiel | None = None, marge: float = 4.0) -> Item:
    it = Item(naam, mat, pa)
    if dxf is not None:
        it.dxf, it.dxf_verschuiving = dxf, marge - dxf.bbox()[0]
    it.vector, _ = ds.vorm_v1(mat, pa)
    it.kenm = ds.kenmerken(mat, pa, 1 / RES)
    it.opp_mm2 = mat.sum() / RES ** 2
    it.gevuld_mm2 = _gevuld(mat).sum() / RES ** 2
    ys, xs = np.nonzero(mat)
    it.zwaartepunt = np.array([xs.mean(), ys.mean()]) / RES
    it.hoeken = _hoeken(mat, 1 / RES)
    cont, _ = cv.findContours(mat, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    pts = np.vstack([c.reshape(-1, 2) for c in cont]).astype(float) / RES
    it.randpunten = pts[np.random.default_rng(0).permutation(len(pts))[:1500]]
    return it


def bibliotheek() -> list[Item]:
    """De acht profielen van de testscène plus zes lastige varianten."""
    basis = [pf.kaderprofiel(), pf.vleugelprofiel(), pf.glaslat(), pf.tussenstijl(), pf.koker(), pf.dorpel(),
             pf.u_profiel(), pf.hoekprofiel()]
    items = []
    for p in basis:
        items.append(maak_item(p.naam, *rasteriseer_profiel(p), dxf=p))
    # varianten
    for p, f, naam in ((pf.kaderprofiel(), 1.05, "kader 105%"), (pf.dorpel(), 0.95, "dorpel 95%"),
                       (pf.u_profiel(), 4 / 3, "U-profiel 40x35")):
        q = _geschaald(p, f, naam)
        items.append(maak_item(naam, *rasteriseer_profiel(q), dxf=q))
    mat, pa = rasteriseer_profiel(pf.vleugelprofiel())
    dun = cv.erode(mat, np.ones((7, 7), np.uint8))  # 0,3 mm per kant: wanden 1,4 mm i.p.v. 2 mm
    items.append(maak_item("vleugel dunne wand", dun, pa & dun))
    k45, h20 = _koker(45, "koker 60x45"), _hoek_ongelijk()
    items.append(maak_item("koker 60x45", *rasteriseer_profiel(k45), dxf=k45))
    items.append(maak_item("hoekprofiel 40x20", *rasteriseer_profiel(h20), dxf=h20))
    return items


# ---------------------------------------------------------------------------
# Hoeken (twee randen + hoek ertussen), in mm
# ---------------------------------------------------------------------------

def _hoeken(mat: np.ndarray, mm_per_px: float, min_mm: float = 2.5, eps_mm: float = 0.3) -> np.ndarray:
    """Alle hoekpunten van de contouren: rij = [x, y, richting1, lengte1, richting2, lengte2] (mm, graden).
    richting1/2 wijzen van het hoekpunt weg langs de twee aansluitende randen."""
    cont, _ = cv.findContours(mat.astype(np.uint8), cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    uit = []
    for c in cont:
        a = cv.approxPolyDP(c, eps_mm / mm_per_px, True).reshape(-1, 2).astype(float) * mm_per_px
        n = len(a)
        if n < 3:
            continue
        for i in range(n):
            p, vorig, volg = a[i], a[i - 1], a[(i + 1) % n]
            u, v = vorig - p, volg - p
            lu, lv = np.hypot(*u), np.hypot(*v)
            if lu < min_mm or lv < min_mm:
                continue
            hoek = abs((np.degrees(np.arctan2(u[1], u[0]) - np.arctan2(v[1], v[0])) if False else
                        np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))))
            if hoek < 20 or hoek > 160:
                continue
            uit.append([p[0], p[1], np.degrees(np.arctan2(u[1], u[0])), lu, np.degrees(np.arctan2(v[1], v[0])), lv])
    return np.array(uit) if uit else np.zeros((0, 6))


def _spiegel(h: np.ndarray) -> np.ndarray:
    """Hoeken van het gespiegelde profiel (x -> -x); de twee randen wisselen van plaats."""
    s = h.copy()
    s[:, 0] = -h[:, 0]
    s[:, 2], s[:, 3] = (180 - h[:, 4]) % 360, h[:, 5]
    s[:, 4], s[:, 5] = (180 - h[:, 2]) % 360, h[:, 3]
    return s


def stem_houding(lib: np.ndarray, foto: np.ndarray, hoek_tol=4.0, lengte_rel=(0.5, 1.25)) -> list[tuple]:
    """Elke overeenkomende hoek geeft een houding (draaiing, verschuiving); stem in een rooster.
    Geeft de beste houdingen terug als (stemmen, theta_graden, tx_mm, ty_mm)."""
    if not len(lib) or not len(foto):
        return []
    da_lib = (lib[:, 4] - lib[:, 2]) % 360
    da_foto = (foto[:, 4] - foto[:, 2]) % 360
    verschil = np.abs((da_foto[:, None] - da_lib[None, :] + 180) % 360 - 180)
    r1 = foto[:, 3][:, None] / lib[:, 3][None, :]
    r2 = foto[:, 5][:, None] / lib[:, 5][None, :]
    ok = (verschil < hoek_tol) & (r1 > lengte_rel[0]) & (r1 < lengte_rel[1]) & (r2 > lengte_rel[0]) & (r2 < lengte_rel[1])
    fi, li = np.nonzero(ok)
    if not len(fi):
        return []
    th = (foto[fi, 2] - lib[li, 2]) % 360
    t = np.deg2rad(th)
    c, s = np.cos(t), np.sin(t)
    tx = foto[fi, 0] - (c * lib[li, 0] - s * lib[li, 1])
    ty = foto[fi, 1] - (s * lib[li, 0] + c * lib[li, 1])
    gew = np.minimum(np.minimum(r1[fi, li], 1 / r1[fi, li]), np.minimum(r2[fi, li], 1 / r2[fi, li]))
    sleutel = np.stack([np.round(th / 3).astype(int) % 120, np.round(tx / 2).astype(int), np.round(ty / 2).astype(int)], 1)
    uniek, inv = np.unique(sleutel, axis=0, return_inverse=True)
    stemmen = np.bincount(inv.ravel(), weights=gew)
    beste = []
    for b in np.argsort(-stemmen)[:6]:
        sel = inv.ravel() == b
        hoekgem = np.degrees(np.angle(np.exp(1j * t[sel]).mean())) % 360
        beste.append((float(stemmen[b]), float(hoekgem), float(tx[sel].mean()), float(ty[sel].mean())))
    return beste


# ---------------------------------------------------------------------------
# Overlay: bibliotheekprofiel op de foto leggen
# ---------------------------------------------------------------------------

def plaats(it: Item, schaal: float, theta: float, t_mm: np.ndarray, spiegel: bool, vorm,
           roi: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Masker van het bibliotheekprofiel in fotopixels. Houding: p_foto_mm = R(theta) * (S p_lib_mm) + t.
    roi = (x0, y0): linkerbovenhoek van het uitsnijdsel waarin getekend wordt."""
    t = np.deg2rad(theta)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    S = np.diag([-1.0, 1.0]) if spiegel else np.eye(2)
    A = schaal * R @ S / RES
    b = schaal * np.asarray(t_mm, float) - np.asarray(roi, float)
    M = np.hstack([A, b[:, None]]).astype(np.float32)
    uit = cv.warpAffine(it.mat.astype(np.float32), M, (int(vorm[1]), int(vorm[0])), flags=cv.INTER_LINEAR)
    return (uit > 0.5).astype(np.uint8)


def verwacht(it: Item, schaal: float) -> float:
    """Aantal fotopixels dat het profiel bij deze schaal zou moeten beslaan."""
    return it.mat.sum() * (schaal / RES) ** 2


def dekking(a: np.ndarray, b: np.ndarray, tol: int = 2) -> tuple[float, float]:
    """(deel van a binnen tol px van b, deel van b binnen tol px van a)."""
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    na, nb = a.sum(), b.sum()
    if na == 0 or nb == 0:
        return 0.0, 0.0
    return float((a & cv.dilate(b, k)).sum() / na), float((b & cv.dilate(a, k)).sum() / nb)


def _hoofdhoek(m: np.ndarray) -> float:
    ys, xs = np.nonzero(m)
    (_, _), (_, _), a = cv.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    return a


def _uitsnede(m: np.ndarray, marge: float = 0.25):
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    d = int(marge * max(x1 - x0, y1 - y0)) + 5
    x0, y0 = max(x0 - d, 0), max(y0 - d, 0)
    x1, y1 = min(x1 + d, m.shape[1] - 1), min(y1 + d, m.shape[0] - 1)
    return m[y0:y1 + 1, x0:x1 + 1], (int(x0), int(y0))


def _score(it, seg_roi, roi, schaal, th, t_mm, spiegel):
    m = plaats(it, schaal, th, t_mm, spiegel, seg_roi.shape, roi)
    k = np.ones((5, 5), np.uint8)
    lib_in = (m & cv.dilate(seg_roi, k)).sum() / max(verwacht(it, schaal), 1)
    seg_in = (seg_roi & cv.dilate(m, k)).sum() / max(seg_roi.sum(), 1)
    return min(lib_in, seg_in)


def _rand_dt(m: np.ndarray) -> np.ndarray:
    """Afstand (px) tot de dichtstbijzijnde rand van het masker (buiten- en kamercontouren)."""
    rand = cv.morphologyEx(m, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return cv.distanceTransform((rand == 0).astype(np.uint8), cv.DIST_L2, 5)


def _chamfer(it, dt, roi, schaal, th, t_mm, spiegel):
    t = np.deg2rad(th)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    p = it.randpunten * ([-1, 1] if spiegel else [1, 1])
    q = (p @ R.T + t_mm) * schaal - roi
    x, y = q[:, 0], q[:, 1]
    binnen = (x >= 0) & (y >= 0) & (x < dt.shape[1] - 1) & (y < dt.shape[0] - 1)
    if binnen.mean() < 0.9:
        return 99.0
    v = cv.remap(dt, x[binnen].astype(np.float32).reshape(1, -1), y[binnen].astype(np.float32).reshape(1, -1),
                 cv.INTER_LINEAR)
    return float(np.mean(np.minimum(v, 6.0)))  # afgetopt: een ontbrekend stuk weegt niet onbeperkt


def verfijn(it, seg_roi, roi, h, schaal_vrij=True, rondes=3):
    """Chamfer-verfijning: gemiddelde afstand van de profielranden tot de segmentranden minimaliseren
    over schaal, hoek en verschuiving (coördinaat per coördinaat). Binnen- en buitenranden samen, zodat
    een gelijkmatig te dun of te dik segment de schaal niet scheeftrekt."""
    dt = _rand_dt(seg_roi)
    roi = np.asarray(roi, float)
    s_, th, t_mm, sp = h["schaal"], h["theta"], np.asarray(h["t_mm"], float), h["spiegel"]
    kost = _chamfer(it, dt, roi, s_, th, t_mm, sp)
    for r in range(rondes):
        stap = 0.5 ** r
        for _ in range(2):
            if schaal_vrij:
                # schalen rond het zwaartepunt van het profiel, zodat het niet tegelijk verschuift
                t_r = np.deg2rad(th)
                Rm = np.array([[np.cos(t_r), -np.sin(t_r)], [np.sin(t_r), np.cos(t_r)]])
                zp = Rm @ (it.zwaartepunt * ([-1, 1] if sp else [1, 1]))
                beste_f = None
                for f in 1 + stap * np.linspace(-0.03, 0.03, 13):
                    t2 = (zp + t_mm) / f - zp
                    c = _chamfer(it, dt, roi, s_ * f, th, t2, sp)
                    if c < kost:
                        kost, beste_f = c, f
                if beste_f is not None:
                    t_mm = (zp + t_mm) / beste_f - zp
                    s_ = s_ * beste_f
            for d in stap * np.linspace(-1.5, 1.5, 13):
                c = _chamfer(it, dt, roi, s_, th + d, t_mm, sp)
                if c < kost:
                    kost, th = c, th + d
            for dx, dy in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]:
                t2 = t_mm + stap * np.array([dx, dy]) / s_
                c = _chamfer(it, dt, roi, s_, th, t2, sp)
                if c < kost:
                    kost, t_mm = c, t2
    return kost, {"schaal": s_, "theta": th, "t_mm": t_mm, "spiegel": sp}


def pas_volledig(it: Item, seg: np.ndarray, schaal: float | None = None) -> tuple[float, dict]:
    """Leg het profiel op een volledig segment. Schaal: uit de oppervlakte binnen de buitencontour
    (robuuster dan de materiaaloppervlakte bij wanden van een paar pixels), daarna verfijnd tot +-6 %,
    tenzij de schaal gegeven is. 8 oriënteringen. Geeft (score = min van beide dekkingen, houding)."""
    seg_roi, roi = _uitsnede(seg)
    vrij = schaal is None
    if vrij:
        schaal = float(np.sqrt(_gevuld(seg).sum() / it.gevuld_mm2))
    ys, xs = np.nonzero(seg)
    c_px = np.array([xs.mean(), ys.mean()])
    a_seg, a_lib = _hoofdhoek(seg), _hoofdhoek(it.mat)

    def houding(th, spiegel, s_):
        t = np.deg2rad(th)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        zp = it.zwaartepunt * ([-1, 1] if spiegel else [1, 1])
        return c_px / s_ - R @ zp

    beste = (0.0, None)
    for spiegel in (False, True):
        basis = (a_seg + a_lib) if spiegel else (a_seg - a_lib)
        for k in range(4):
            for d in (-1.5, 0, 1.5):
                th = basis + 90 * k + d
                sc_ = _score(it, seg_roi, roi, schaal, th, houding(th, spiegel, schaal), spiegel)
                if sc_ > beste[0]:
                    beste = (sc_, {"schaal": schaal, "theta": th, "spiegel": spiegel})
    if beste[1] is None:
        return 0.0, None
    h = beste[1]
    if vrij:  # schaal en hoek fijn afstellen rond de beste oriëntatie
        for f in np.linspace(0.94, 1.06, 13):
            for d in (-0.75, 0, 0.75):
                s_, th = schaal * f, h["theta"] + d
                sc_ = _score(it, seg_roi, roi, s_, th, houding(th, h["spiegel"], s_), h["spiegel"])
                if sc_ > beste[0]:
                    beste = (sc_, {"schaal": s_, "theta": th, "spiegel": h["spiegel"]})
    h = beste[1]
    h["t_mm"] = houding(h["theta"], h["spiegel"], h["schaal"])
    kost, h = verfijn(it, seg_roi, roi, h, schaal_vrij=vrij)
    h["chamfer"] = kost
    sc_ = _score(it, seg_roi, roi, h["schaal"], h["theta"], h["t_mm"], h["spiegel"])
    return sc_, h


# ---------------------------------------------------------------------------
# Segmenten uit de foto
# ---------------------------------------------------------------------------

def segmenten_uit_scene(seed: int = 0):
    sc = pf.bouw_scene(seed=seed)
    z = 100 * seed
    frontaal = pf.render(sc, "frontaal", seed=z + 1)
    leeg = pf.render(sc, "frontaal", leeg=True, seed=z + 2)
    omgeving = pf.render(sc, None, seed=z + 3)
    lampen = {k: pf.render(sc, k, 45, seed=z + 20 + i) for i, k in enumerate(pf.RICHTINGEN)}
    masker = mf.achtergrond_masker(leeg, frontaal, 200, 0)
    vast = pt.massief_uit_flitsen(lampen, omgeving, masker)
    segm = pt.segmenteer_massief(vast, pt.naden(frontaal, vast), frontaal)
    return sc, frontaal, vast, segm


def materiaal_van_segment(seg: np.ndarray, frontaal: np.ndarray, drempel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits een segment in aluminium (helder) en donker materiaal. Donker materiaal dat twee
    aluminium delen verbindt, is polyamide; donker materiaal aan één aluminium deel is een dichting
    (die staat niet in de DXF en wordt weggelaten). Geeft (materiaal, polyamide, dichting)."""
    g = cv.cvtColor(frontaal, cv.COLOR_BGR2GRAY)
    alu = (seg > 0) & (g > drempel)
    donker = (seg > 0) & ~alu
    n_a, alab = cv.connectedComponents(alu.astype(np.uint8), connectivity=8)
    n_d, dlab, dstat, _ = cv.connectedComponentsWithStats(donker.astype(np.uint8), connectivity=8)
    pa = np.zeros_like(seg, np.uint8)
    rub = np.zeros_like(seg, np.uint8)
    for i in range(1, n_d):
        d = (dlab == i).astype(np.uint8)
        rand = cv.dilate(d, np.ones((5, 5), np.uint8)) > 0
        buren = set(np.unique(alab[rand])) - {0}
        (pa if len(buren) >= 2 else rub)[dlab == i] = 1
    mat = ((seg > 0) & (rub == 0)).astype(np.uint8)  # het segment is al massief materiaal
    return mat, pa, rub


# ---------------------------------------------------------------------------
# Herkenning
# ---------------------------------------------------------------------------

@dataclass
class Plaatsing:
    naam: str
    schaal: float
    houding: dict
    masker: np.ndarray
    methode: str
    segment: int
    score: float
    afstand: float = float("nan")


@dataclass
class Resultaat:
    plaatsingen: list = field(default_factory=list)
    schaal: float = float("nan")
    ankers: list = field(default_factory=list)
    log: list = field(default_factory=list)
    alleen_vector: dict = field(default_factory=dict)


def _consensus(hypothesen, info, n_max: int = 3):
    """Rangschik schaalhypothesen. Elk ankerpunt telt mee volgens zijn grootte (een groot profiel bepaalt
    de schaal nauwkeuriger) met een zachte weging exp(-0.5 (afwijking / tol)^2), tol = max(1 %, 3 px /
    grootte). Per segment telt alleen zijn best passende hypothese. Geeft tot n_max verschillende
    hypothesen (onderling > 1,5 % uit elkaar) als (schaal, dragers)."""
    if not hypothesen:
        return []
    def ext(h):
        return float(np.sqrt(_gevuld(info[h[0]]["mat"]).sum()))
    def tol(h):
        return max(0.01, 3.0 / ext(h))
    kandidaten = []
    for h0 in hypothesen:
        s0 = h0[2]
        per_seg = {}
        for h in hypothesen:
            g = ext(h) * np.exp(-0.5 * ((h[2] / s0 - 1) / tol(h)) ** 2)
            if h[0] not in per_seg or g > per_seg[h[0]][0]:
                per_seg[h[0]] = (g, h)
        gewicht = sum(g for g, _ in per_seg.values())
        dragers = [h for g, h in per_seg.values() if abs(h[2] / s0 - 1) < tol(h)]
        w = np.array([ext(h) for h in dragers])
        schaal = float(np.sum(w * [h[2] for h in dragers]) / w.sum())
        kandidaten.append((gewicht, schaal, dragers))
    kandidaten.sort(key=lambda k: -k[0])
    uit = []
    for g, sch, dr in kandidaten:
        if all(abs(sch / u[0] - 1) > 0.015 for u in uit):
            uit.append((sch, dr))
        if len(uit) >= n_max:
            break
    return uit


class LokaleZoeker:
    """Kandidaten zoeken in een bibliotheek in het geheugen (cosinusafstand + beeldverhouding).

    Een andere zoeker (bv. via de HNSW-index in Supabase) heeft dezelfde twee methodes:
      op_vorm(v, aspect)                -> (volgorde van bibliotheekindices, afstanden voor alle items)
      op_maat(v, breedte_mm, hoogte_mm) -> lijst (index, afstand) of None (= de kandidaten van op_vorm)
    Afstanden die de zoeker niet kent, zijn inf."""

    def __init__(self, bib: list[Item], top_k: int = 5, aspect_tol: float = 0.15):
        self.bib, self.top_k, self.aspect_tol = bib, top_k, aspect_tol

    def op_vorm(self, v: np.ndarray, aspect: float):
        afst = np.array([ds.afstand(v, it.vector) for it in self.bib])
        asp_lib = np.array([it.kenm["breedte_mm"] / it.kenm["hoogte_mm"] for it in self.bib])
        ok = np.abs(asp_lib / aspect - 1) < self.aspect_tol
        volgorde = [int(i) for i in np.argsort(afst) if ok[i]][:self.top_k] or \
            [int(i) for i in np.argsort(afst)[:self.top_k]]
        return volgorde, afst

    def op_maat(self, v: np.ndarray, breedte_mm: float, hoogte_mm: float):
        return None


def _geen_melding(stap: str, tekst: str, status: str = "bezig") -> None:
    pass


def _plaats_alles(info, bib, schaal, segm, anker_score, max_chamfer, log, zoeker=None, melding=_geen_melding):
    """Stappen 5 en 6 bij een gegeven schaal."""
    plaatsingen = []
    rest = {}
    k5 = np.ones((5, 5), np.uint8)
    for s, d in info.items():
        beste = None
        kand = list(d["kand"])
        if zoeker is not None:
            extra = zoeker.op_maat(d["v"], max(d["wh_px"]) / schaal, min(d["wh_px"]) / schaal)
            if extra is not None:
                for i, a in extra:
                    d["afst"][i] = min(d["afst"][i], a)
                kand = [i for i, _ in extra] + [i for i in kand if i not in {j for j, _ in extra}]
                melding("maat", f"segment {s}: {max(d['wh_px']) / schaal:.1f} x {min(d['wh_px']) / schaal:.1f} mm, "
                                f"{len(extra)} kandidaat/kandidaten op maat"
                                + (f" ({', '.join(bib[i].naam for i, _ in extra[:3])})" if extra else ""))
        for i in kand:
            it = bib[i]
            s_seg = np.sqrt(_gevuld(d["mat"]).sum() / it.gevuld_mm2)
            if abs(s_seg / schaal - 1) > 0.08:
                continue
            sc_, h = pas_volledig(it, d["mat"], schaal)
            if h and sc_ >= anker_score and h["chamfer"] <= max_chamfer and (beste is None or h["chamfer"] < beste[2]["chamfer"]):
                beste = (sc_, i, h)
        mat = d["mat"].copy()
        if beste:
            sc_, i, h = beste
            m = plaats(bib[i], schaal, h["theta"], h["t_mm"], h["spiegel"], segm.shape)
            plaatsingen.append(Plaatsing(bib[i].naam, schaal, h, m, "vector + schaal", s, sc_, d["afst"][i]))
            melding("maat", f"segment {s}: {bib[i].naam} geplaatst (overlay {sc_:.2f}, "
                            f"randafstand {h['chamfer']:.2f} px)")
            mat = (mat & (cv.dilate(m, k5) == 0)).astype(np.uint8)
            mat = cv.morphologyEx(mat, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if mat.sum() > 0.5 * min(it.opp_mm2 for it in bib) * schaal ** 2:
            rest[s] = mat

    for s, mat in rest.items():
        melding("hoeken", f"segment {s}: {mat.sum() / schaal ** 2:.0f} mm² nog niet verklaard, zoeken op hoeken in mm")
        for _ in range(4):
            if mat.sum() < 0.5 * min(it.opp_mm2 for it in bib) * schaal ** 2:
                break
            h_foto = _hoeken(mat, 1 / schaal)
            mat_roi, roi = _uitsnede(mat, 0.6)
            dil = cv.dilate(mat_roi, k5)
            kand = []
            for i, it in enumerate(bib):
                for spiegel in (False, True):
                    lib_h = _spiegel(it.hoeken) if spiegel else it.hoeken
                    for stemmen, th, tx, ty in stem_houding(lib_h, h_foto)[:4]:
                        m = plaats(it, schaal, th, np.array([tx, ty]), spiegel, mat_roi.shape, roi)
                        dek = (m & dil).sum() / max(verwacht(it, schaal), 1)
                        kand.append((dek, stemmen, i, th, (tx, ty), spiegel))
            if not kand:
                break
            kand.sort(key=lambda k: (k[0], k[1]), reverse=True)
            # beste kandidaten verfijnen (vaste schaal); kiezen op de chamfer onder wie >= 90 % dekt,
            # zodat een dunnere variant (die altijd 'binnen' het segment past) niet wint
            verfijnd = []
            gezien = set()
            for dek0, stemmen, i, th, t_mm, spiegel in kand:
                if (i, spiegel) in gezien or dek0 < 0.6:
                    continue
                gezien.add((i, spiegel))
                kost, h = verfijn(bib[i], mat_roi, roi, {"schaal": schaal, "theta": th, "t_mm": np.array(t_mm),
                                                         "spiegel": spiegel}, schaal_vrij=False, rondes=2)
                m = plaats(bib[i], schaal, h["theta"], h["t_mm"], spiegel, mat_roi.shape, roi)
                dek = (m & dil).sum() / max(verwacht(bib[i], schaal), 1)
                verfijnd.append((dek, kost, i, h))
                if len(verfijnd) >= 8:
                    break
            goed = [v for v in verfijnd if v[0] >= 0.9]
            if not goed:
                if verfijnd:
                    b = max(verfijnd, key=lambda v: v[0])
                    log.append(f"segment {s}: beste kandidaat {bib[b[2]].naam} dekt maar {b[0]:.2f}")
                    melding("hoeken", f"segment {s}: beste kandidaat {bib[b[2]].naam} dekt maar {b[0]:.0%}, gestopt")
                break
            dek, kost, i, h = min(goed, key=lambda v: v[1])
            m = plaats(bib[i], schaal, h["theta"], h["t_mm"], h["spiegel"], segm.shape)
            h["chamfer"] = kost
            plaatsingen.append(Plaatsing(bib[i].naam, schaal, h, m, "hoeken in mm", s, dek))
            melding("hoeken", f"segment {s}: {bib[i].naam} gevonden via hoeken (dekking {dek:.0%}, "
                              f"randafstand {kost:.2f} px), afgetrokken")
            mat = (mat & (cv.dilate(m, k5) == 0)).astype(np.uint8)
            mat = cv.morphologyEx(mat, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return plaatsingen


def _herschat(plaatsingen, info, bib, segm):
    """Schaal opnieuw schatten uit alle zekere plaatsingen (vrije schaal, chamfer), gewogen naar grootte."""
    naam2it = {it.naam: it for it in bib}
    sch, w = [], []
    for p in plaatsingen:
        it = naam2it[p.naam]
        regio = (info[p.segment]["mat"] & cv.dilate(p.masker, np.ones((7, 7), np.uint8))).astype(np.uint8)
        if regio.sum() < 100:
            continue
        roi_m, roi = _uitsnede(regio)
        kost, h = verfijn(it, roi_m, roi, dict(p.houding), schaal_vrij=True, rondes=2)
        if kost <= 1.0:
            sch.append(h["schaal"])
            w.append(np.sqrt(p.masker.sum()))
    if not sch:
        return None
    return float(np.average(sch, weights=w))


def herken(frontaal, vast, segm, bib: list[Item], top_k: int = 5, anker_score: float = 0.9,
           anker_afstand: float = 0.35, max_chamfer: float = 1.2, rondes: int = 2, zoeker=None,
           melding=None, polyamide: bool = True) -> Resultaat:
    """Herken de profielen in een segmentatie.

    zoeker: levert de kandidaten (standaard LokaleZoeker: alles in het geheugen; zie webapp/bibliotheek.py
    voor de zoeker via Supabase). melding(stap, tekst, status): voortgang voor een interface, met stap
    'vectoren', 'kandidaten', 'ankers', 'schaal', 'maat', 'hoeken' of 'herschatten' en status 'bezig',
    'klaar' of 'fout'. polyamide=False: de polyamide niet apart doorgeven aan de vector (als de bibliotheek
    zelf geen polyamide kent)."""
    res = Resultaat()
    zoeker = zoeker or LokaleZoeker(bib, top_k)
    meld = melding or _geen_melding
    g = cv.cvtColor(frontaal, cv.COLOR_BGR2GRAY)
    if not (vast > 0).any():
        meld("vectoren", "geen materiaal gevonden op de foto", "fout")
        res.log.append("geen materiaal gevonden")
        return res
    drempel, _ = cv.threshold(g[vast > 0].reshape(-1, 1), 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    seg_ids = [s for s in np.unique(segm) if s > 0 and (segm == s).sum() > 150]
    info = {}
    meld("vectoren", f"{len(seg_ids)} segmenten; drempel aluminium/donker {drempel:.0f}")
    for s in seg_ids:
        mat, pa, rub = materiaal_van_segment((segm == s).astype(np.uint8), frontaal, drempel)
        if mat.sum() < 150:
            continue
        v, _ = ds.vorm_v1(mat, pa if polyamide else None)
        ys, xs = np.nonzero(mat)
        (_, _), (w, h), _ = cv.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        asp = max(w, h) / max(min(w, h), 1)
        info[s] = {"mat": mat, "pa": pa, "v": v, "wh_px": (float(w), float(h)), "aspect": asp}
        meld("vectoren", f"segment {s}: {int(mat.sum())} px materiaal, waarvan {int(pa.sum())} px polyamide; "
                         f"{int(rub.sum())} px dichting weggelaten; beeldverhouding {asp:.2f}")
    meld("vectoren", f"{len(info)} segmenten met een vector", "klaar")

    for s, d in info.items():
        volgorde, afst = zoeker.op_vorm(d["v"], d["aspect"])
        d["afst"], d["kand"] = np.asarray(afst, float).copy(), list(volgorde)
        if np.isfinite(d["afst"]).any():
            res.alleen_vector[s] = bib[int(np.argmin(d["afst"]))].naam
        meld("kandidaten", f"segment {s}: " + (", ".join(f"{bib[i].naam} ({d['afst'][i]:.3f})" for i in volgorde)
                                               or "geen kandidaten"))
    meld("kandidaten", f"kandidaten voor {len(info)} segmenten", "klaar")

    # 3. ankerpunten: overlay met vrije schaal
    hypothesen = []  # (segment, item, schaal, score, afstand, houding)
    for s, d in info.items():
        for i in d["kand"]:
            sc_, h = pas_volledig(bib[i], d["mat"])
            if h and sc_ >= anker_score and d["afst"][i] <= anker_afstand and h["chamfer"] <= max_chamfer:
                hypothesen.append((s, i, h["schaal"], sc_, d["afst"][i], h))
                res.log.append(f"  kandidaat-anker segment {s}: {bib[i].naam}, schaal {h['schaal']:.3f}, "
                               f"overlay {sc_:.2f}, chamfer {h['chamfer']:.2f} px")
                meld("ankers", f"segment {s}: {bib[i].naam} past (overlay {sc_:.2f}, randafstand "
                               f"{h['chamfer']:.2f} px) bij {h['schaal']:.3f} px/mm")
    meld("ankers", f"{len(hypothesen)} ankerpunt(en)", "klaar" if hypothesen else "fout")
    # 4. schaalconsensus; bij twijfel (meerdere hypothesen) wint de schaal die de meeste profielen verklaart
    hyp = _consensus(hypothesen, info)
    if not hyp:
        res.log.append("geen ankerpunt gevonden")
        meld("schaal", "geen ankerpunt: geen enkel segment past zeker genoeg op een profiel uit de bibliotheek",
             "fout")
        return res
    meld("schaal", "hypothesen: " + ", ".join(f"{sch:.3f} px/mm ({len(dr)} anker(s))" for sch, dr in hyp))
    beste = None
    for schaal, drager in hyp:
        log = []
        pl = _plaats_alles(info, bib, schaal, segm, anker_score, max_chamfer, log, zoeker, meld)
        kost = np.mean([p.houding.get("chamfer", 1.0) for p in pl]) if pl else 9
        res.log.append(f"hypothese {schaal:.3f} px/mm ({', '.join(bib[h[1]].naam for h in drager)}): "
                       f"{len(pl)} profielen geplaatst")
        meld("schaal", f"hypothese {schaal:.3f} px/mm verklaart {len(pl)} profiel(en)")
        if beste is None or (len(pl), -kost) > (len(beste[2]), -beste[3]):
            beste = (schaal, drager, pl, kost, log)
    schaal, drager, plaatsingen, _, log = beste
    res.log.extend(log)
    res.ankers = sorted({(bib[h[1]].naam, h[0]) for h in drager})
    res.log.append(f"gekozen schaal {schaal:.3f} px/mm uit {len(drager)} ankerpunt(en)")
    meld("schaal", f"gekozen: {schaal:.3f} px/mm ({1 / schaal:.4f} mm per pixel)", "klaar")
    meld("maat", f"{sum(p.methode == 'vector + schaal' for p in plaatsingen)} profiel(en) op maat geplaatst", "klaar")
    meld("hoeken", f"{sum(p.methode == 'hoeken in mm' for p in plaatsingen)} profiel(en) via hoeken gevonden",
         "klaar")

    # 5-6, daarna de schaal herschatten uit alle herkende profielen en eventueel opnieuw
    for r in range(rondes):
        if r > 0:
            plaatsingen = _plaats_alles(info, bib, schaal, segm, anker_score, max_chamfer, res.log, zoeker, meld)
        nieuw = _herschat(plaatsingen, info, bib, segm)
        if nieuw is None or abs(nieuw / schaal - 1) < 0.003 or r == rondes - 1:
            if nieuw is not None:
                res.log.append(f"herschatte schaal {nieuw:.3f} px/mm uit {len(plaatsingen)} profielen")
                meld("herschatten", f"{nieuw:.3f} px/mm uit {len(plaatsingen)} profielen")
                schaal = nieuw  # eindschatting; de plaatsingen veranderen hierdoor niet merkbaar
            break
        res.log.append(f"herschatte schaal {nieuw:.3f} px/mm uit {len(plaatsingen)} profielen: opnieuw plaatsen")
        meld("herschatten", f"{nieuw:.3f} px/mm wijkt af: alles opnieuw plaatsen")
        schaal = nieuw
    meld("herschatten", f"eindschaal {schaal:.3f} px/mm, {len(plaatsingen)} profiel(en)", "klaar")
    res.schaal = schaal
    res.plaatsingen = plaatsingen
    return res


def evalueer(res: Resultaat, sc: pf.ProfielScene, bib) -> list[dict]:
    """Per echt profiel: welke plaatsing het best overlapt en of de naam klopt."""
    label = sc.label
    rijen = []
    for i, naam in enumerate(sc.namen, start=1):
        g = (label == i).astype(np.uint8)
        beste, ov = None, 0.0
        for p in res.plaatsingen:
            d = min(dekking(p.masker, g))
            if d > ov:
                beste, ov = p, d
        rijen.append({"profiel": naam, "herkend_als": beste.naam if beste and ov > 0.5 else "-",
                      "methode": beste.methode if beste and ov > 0.5 else "-",
                      "overlay": ov, "juist": bool(beste and ov > 0.8 and beste.naam == naam)})
    return rijen


def tekening(frontaal: np.ndarray, res: Resultaat) -> np.ndarray:
    """Foto met de contour van elk herkend profiel in kleur, plus de naam (doel van het project)."""
    uit = frontaal.copy()
    for j, p in enumerate(res.plaatsingen):
        kleur = pf.KLEUREN[1 + j % (len(pf.KLEUREN) - 1)]
        cont, _ = cv.findContours(p.masker, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
        cv.drawContours(uit, cont, -1, kleur, 2, cv.LINE_AA)
        ys, xs = np.nonzero(p.masker)
        tekst = f"{p.naam}"
        (tw, th), _ = cv.getTextSize(tekst, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x, y = int(xs.mean() - tw / 2), int(ys.min() - 8)
        cv.rectangle(uit, (x - 3, y - th - 5), (x + tw + 3, y + 5), (0, 0, 0), -1)
        cv.putText(uit, tekst, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.6, kleur, 2, cv.LINE_AA)
    return uit


def dxf_op_fotoschaal(it: Item, schaal: float, h: dict, vorm, ss: int = 4):
    """Teken de DXF van een herkend profiel rechtstreeks op fotoschaal, in de gevonden houding.

    Uit de vectorgeometrie (exact), met 16x subpixelprecisie en ss x supersampling: de foto blijft
    onaangeroerd. Geeft (dekking float32 0..1 per fotopixel, polyamide-dekking, contouren in
    1/16 fotopixel voor cv.polylines met shift=4)."""
    t = np.deg2rad(h["theta"])
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = R @ (np.diag([-1.0, 1.0]) if h["spiegel"] else np.eye(2))
    tm = np.asarray(h["t_mm"], float)
    if it.dxf is None:  # alleen raster beschikbaar: schalen met oppervlaktemiddeling
        m = plaats(it, schaal * ss, h["theta"], tm, h["spiegel"], (vorm[0] * ss, vorm[1] * ss))
        dek = cv.resize(m.astype(np.float32), (vorm[1], vorm[0]), interpolation=cv.INTER_AREA)
        cont, _ = cv.findContours(m, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
        return dek, np.zeros_like(dek), [(c.reshape(-1, 2) * 16 // ss).astype(np.int32) for c in cont]
    lagen = [(mat, ((v + it.dxf_verschuiving) @ A.T + tm) * schaal) for mat, v in it.dxf.lagen if mat != pf.RUBBER]
    alle = np.vstack([v for _, v in lagen])
    x0, y0 = np.floor(alle.min(0)).astype(int) - 2
    x1, y1 = np.ceil(alle.max(0)).astype(int) + 2
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, vorm[1]), min(y1, vorm[0])
    w, hh = x1 - x0, y1 - y0
    canvas = np.full((hh * ss, w * ss), 255, np.uint8)
    for mat, v in lagen:
        pts = np.round((v - [x0, y0]) * ss * 16).astype(np.int32)
        cv.fillPoly(canvas, [pts], 254 if mat == pf.LEEG else int(mat), lineType=cv.LINE_8, shift=4)
    vast_ = ((canvas == pf.ALU) | (canvas == pf.PA)).astype(np.float32)
    pa_ = (canvas == pf.PA).astype(np.float32)
    dek = np.zeros(vorm, np.float32)
    pa = np.zeros(vorm, np.float32)
    dek[y0:y1, x0:x1] = cv.resize(vast_, (w, hh), interpolation=cv.INTER_AREA)
    pa[y0:y1, x0:x1] = cv.resize(pa_, (w, hh), interpolation=cv.INTER_AREA)
    cont, _ = cv.findContours(vast_.astype(np.uint8), cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    cont16 = [np.round((c.reshape(-1, 2) / ss + [x0, y0]) * 16).astype(np.int32) for c in cont]
    return dek, pa, cont16


def vergelijk_op_foto(frontaal: np.ndarray, vast: np.ndarray, res: Resultaat, bib: list[Item],
                      marge_mm: float = 10.0):
    """Drie tekeningen op fotoschaal (de foto blijft zoals hij is, de DXF wordt geschaald):
      1. dxf: de DXF-tekeningen van de herkende profielen, in de houding en op de schaal van de foto
      2. foto_dxf: de foto met de DXF-rasters erop (halfdoorzichtig in kleur + contour)
      3. rest: foto-materiaal min DXF. Lichtgrijs = verklaard door de DXF, rood = blijft over (alleen op
         de foto), blauw = DXF-materiaal dat op de foto ontbreekt
    Geeft (dxf, foto_dxf, rest, statistiek)."""
    vorm = frontaal.shape[:2]
    naam2it = {it.naam: it for it in bib}
    tek = [(p, *dxf_op_fotoschaal(naam2it[p.naam], res.schaal, p.houding, vorm)) for p in res.plaatsingen]
    dxf = np.zeros(vorm, bool)
    for _, d, _, _ in tek:
        dxf |= d >= 0.5
    mat = vast > 0

    # 1. DXF-tekening
    t1 = np.full(frontaal.shape, 255, np.uint8)
    for j, (p, d, pa, cont) in enumerate(tek):
        kleur = pf.KLEUREN[1 + j % (len(pf.KLEUREN) - 1)]
        licht = np.array([255, 255, 255]) - 0.25 * (255 - np.array(kleur))
        t1 = np.where(d[..., None] > 0, (t1 * (1 - d[..., None]) + licht * d[..., None]).astype(np.uint8), t1)
        arcering = ((np.indices(vorm).sum(0) % 6) < 2) & (pa > 0.5)  # polyamide gearceerd
        t1[arcering] = (90, 90, 90)
        cv.polylines(t1, cont, True, (0, 0, 0), 1, cv.LINE_AA, shift=4)

    # 2. foto met DXF-rasters
    t2 = frontaal.astype(np.float32)
    for j, (p, d, pa, cont) in enumerate(tek):
        kleur = np.array(pf.KLEUREN[1 + j % (len(pf.KLEUREN) - 1)], np.float32)
        a = 0.5 * d[..., None]
        t2 = t2 * (1 - a) + kleur * a
    t2 = t2.astype(np.uint8)
    for j, (p, d, pa, cont) in enumerate(tek):
        cv.polylines(t2, cont, True, pf.KLEUREN[1 + j % (len(pf.KLEUREN) - 1)], 1, cv.LINE_AA, shift=4)

    # 3. rest
    t3 = np.full(frontaal.shape, 255, np.uint8)
    t3[mat & dxf] = (215, 215, 215)
    t3[mat & ~dxf] = (40, 40, 230)
    t3[~mat & dxf] = (230, 120, 30)

    # statistiek per profiel en globaal
    s2 = res.schaal ** 2
    k = np.ones((3, 3), np.uint8)
    dicht = cv.dilate(dxf.astype(np.uint8), k, iterations=max(1, int(round(0.5 * res.schaal)))) > 0  # 0,5 mm
    rand = cv.morphologyEx(dxf.astype(np.uint8), cv.MORPH_GRADIENT, k) > 0
    stats = {"dxf_mm2": dxf.sum() / s2, "ontbreekt_mm2": (dxf & ~mat).sum() / s2,
             "rest_ver_mm2": (mat & ~dicht).sum() / s2, "rest_rand_mm2": (mat & ~dxf & dicht).sum() / s2,
             "omtrek_mm": rand.sum() / 2 / res.schaal, "per_profiel": []}
    stats["randbreedte_mm"] = stats["rest_rand_mm2"] / max(stats["omtrek_mm"], 1)
    for p, d, pa, cont in tek:
        m = d >= 0.5
        stats["per_profiel"].append({"profiel": p.naam, "dxf_mm2": m.sum() / s2,
                                     "op_foto_pct": 100 * (m & mat).sum() / max(m.sum(), 1)})

    # namen, legende, schaalbalk, uitsnede
    for img in (t1, t2, t3):
        for j, (p, d, pa, cont) in enumerate(tek):
            ys, xs = np.nonzero(d > 0.5)
            (tw, th), _ = cv.getTextSize(p.naam, cv.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            x, y = int(xs.mean() - tw / 2), int(ys.min() - 7)
            cv.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + 4), (0, 0, 0), -1)
            cv.putText(img, p.naam, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA)
    ys, xs = np.nonzero(dxf | mat)
    d = int(marge_mm * res.schaal)
    y0, y1 = max(ys.min() - d - 30, 0), min(ys.max() + d + 30, vorm[0])
    x0, x1 = max(xs.min() - d, 0), min(xs.max() + d, vorm[1])
    uit = []
    for img, titel, donker in ((t1, "1. DXF op fotoschaal", False), (t2, "2. foto met DXF-rasters", True),
                               (t3, "3. rest na aftrekken", False)):
        img = img[y0:y1, x0:x1].copy()
        _liniaal_klein(img, res.schaal, 15, img.shape[0] - 15)
        if donker:
            cv.putText(img, titel, (12, 26), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(img, titel, (12, 26), cv.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255) if donker else (0, 0, 0),
                   2, cv.LINE_AA)
        uit.append(img)
    leg = [("verklaard door de DXF", (215, 215, 215)), ("blijft over: alleen op de foto", (40, 40, 230)),
           ("ontbreekt: alleen in de DXF", (230, 120, 30))]
    hh, ww = uit[2].shape[:2]
    for i, (tekst, kl) in enumerate(leg):  # legende rechtsonder
        y = hh - 70 + 24 * i
        x = ww - 290
        cv.rectangle(uit[2], (x, y - 14), (x + 20, y + 4), kl, -1)
        cv.rectangle(uit[2], (x, y - 14), (x + 20, y + 4), (0, 0, 0), 1)
        cv.putText(uit[2], tekst, (x + 28, y), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv.LINE_AA)
    return uit[0], uit[1], uit[2], stats


def _liniaal_klein(img, px_per_mm, x0, y0, mm=50):
    L = int(round(mm * px_per_mm))
    cv.rectangle(img, (x0 - 5, y0 - 24), (x0 + L + 5, y0 + 8), (255, 255, 255), -1)
    cv.line(img, (x0, y0), (x0 + L, y0), (0, 0, 0), 2)
    for k in range(0, mm + 1, 10):
        x = x0 + int(round(k * px_per_mm))
        cv.line(img, (x, y0 - 6), (x, y0 + 4), (0, 0, 0), 1)
    cv.putText(img, f"{mm} mm", (x0 + L // 2 - 22, y0 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)


def draai(uit: str, seed: int = 0, stil: bool = False) -> dict:
    os.makedirs(uit, exist_ok=True)
    t0 = time.perf_counter()
    bib = bibliotheek()
    t_bib = time.perf_counter() - t0
    sc, frontaal, vast, segm = segmenten_uit_scene(seed)
    t0 = time.perf_counter()
    res = herken(frontaal, vast, segm, bib)
    t_herk = time.perf_counter() - t0
    rijen = evalueer(res, sc, bib)

    # alleen de vector (zonder schaal en zonder hoeken): per profiel het segment dat het meest overlapt
    label = sc.label
    alleen = 0
    for i, naam in enumerate(sc.namen, start=1):
        s = np.bincount(segm[label == i].ravel()).argmax() if (label == i).any() else 0
        if res.alleen_vector.get(s) == naam:
            alleen += 1
    juist = sum(r["juist"] for r in rijen)
    schaalfout = res.schaal / sc.schaal - 1
    write_image(os.path.join(uit, "herkenning.png"), tekening(frontaal, res))
    if res.plaatsingen:
        t1, t2, t3, _ = vergelijk_op_foto(frontaal, vast, res, bib)
        write_image(os.path.join(uit, "dxf_tekening.png"), t1)
        write_image(os.path.join(uit, "dxf_op_foto.png"), t2)
        write_image(os.path.join(uit, "dxf_rest.png"), t3)
    if not stil:
        print(f"Bibliotheek: {len(bib)} profielen ({t_bib:.1f} s); herkenning {t_herk:.1f} s")
        for regel in res.log:
            print("  " + regel)
        print(f"Schaal: {res.schaal:.3f} px/mm (echt {sc.schaal:.3f}, fout {100 * schaalfout:+.2f} %)")
        print(f"Ankerpunten: {', '.join(n for n, _ in res.ankers)}")
        print(f"{'profiel':<14}{'herkend als':<22}{'methode':<18}{'overlay':>8}  juist")
        for r in rijen:
            print(f"{r['profiel']:<14}{r['herkend_als']:<22}{r['methode']:<18}{r['overlay']:>8.2f}  {'ja' if r['juist'] else 'nee'}")
        print(f"Juist herkend: {juist}/8 (alleen de vector, zonder schaal: {alleen}/8)")
    return {"juist": juist, "alleen_vector": alleen, "schaal": res.schaal, "schaalfout": schaalfout,
            "rijen": rijen, "ankers": res.ankers, "log": res.log}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uit", default=os.path.abspath("demo_herkenning"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    draai(a.uit, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
