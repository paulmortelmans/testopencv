"""Segmentatie van opgeladen opnames: één foto, of een foto met extra opnames.

Opnames (sleutels): frontaal (verplicht), leeg (lege werkbank), omgeving (alleen omgevingslicht),
links, rechts, boven, onder (lamp naast de lens, schuin licht). Alle opnames vanaf hetzelfde statief.

  - met de vier lampfoto's: massief materiaal = nergens beschaduwd (onderzoek/profielen_testen.py);
  - met alleen de frontale foto: aluminium = helder (Otsu), polyamide = donker materiaal dat twee
    aluminium delen verbindt en zo smal is als een strip (een kamer is breder, de achtergrond raakt de rand).
Daarna: naden (black-hat) en één segment per profiel (kernen + watershed).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from . import ROOT  # noqa: F401
import meerdere_fotos as mf  # noqa: E402
import profielen_testen as pt  # noqa: E402

LAMPEN = ("links", "rechts", "boven", "onder")
OPNAMES = ("frontaal", "leeg", "omgeving") + LAMPEN


class OpnameFout(ValueError):
    pass


@dataclass
class Segmentatie:
    frontaal: np.ndarray
    vast: np.ndarray            # massief materiaal (255), zoals in een DXF: aluminium + polyamide
    segm: np.ndarray            # labels: 0 = achtergrond, 1..n = segment
    naden: np.ndarray
    methode: str
    factor: float               # verwerkingsresolutie / originele resolutie
    meldingen: list[str] = field(default_factory=list)


def lees(data: bytes) -> np.ndarray:
    img = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise OpnameFout("het bestand is geen leesbare foto (jpg, png, tif, bmp, webp)")
    return img


def _verklein(opnames: dict[str, np.ndarray], max_zijde: int) -> tuple[dict, float]:
    h, w = opnames["frontaal"].shape[:2]
    for k, img in opnames.items():
        if img.shape[:2] != (h, w):
            raise OpnameFout(f"opname '{k}' is {img.shape[1]}x{img.shape[0]}, de frontale foto {w}x{h}: "
                             "alle opnames moeten even groot zijn (zelfde camera, zelfde statief)")
    f = min(1.0, max_zijde / max(h, w))
    if f < 1:
        opnames = {k: cv.resize(v, None, fx=f, fy=f, interpolation=cv.INTER_AREA) for k, v in opnames.items()}
    return opnames, f


def _wanddikte(alu: np.ndarray) -> float:
    if not alu.any():
        return 2.0
    dt = cv.distanceTransform(alu.astype(np.uint8), cv.DIST_L2, 5)
    sk = cv.ximgproc.thinning(alu.astype(np.uint8) * 255) > 0
    d = 2 * dt[sk]
    return float(np.median(d)) if len(d) else 2.0


def massief_een_foto(frontaal: np.ndarray, masker: np.ndarray | None = None, strip_factor: float = 3.0):
    """(massief, polyamide, drempel) uit één frontale foto."""
    g = cv.cvtColor(frontaal, cv.COLOR_BGR2GRAY)
    g = cv.GaussianBlur(g, (0, 0), 0.7)
    binnen = np.ones(g.shape, bool) if masker is None else masker > 0
    drempel, _ = cv.threshold(g[binnen].reshape(-1, 1), 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    alu = ((g > drempel) & binnen).astype(np.uint8)
    n, lab, st, _ = cv.connectedComponentsWithStats(alu, connectivity=8)
    klein = np.zeros(n, bool)
    klein[1:] = st[1:, cv.CC_STAT_AREA] < 30
    alu[klein[lab]] = 0
    n_a, alab = cv.connectedComponents(alu, connectivity=8)
    wand = _wanddikte(alu > 0)
    # polyamide is zwart en meestal donkerder dan de werkbank: tweede drempel binnen het niet-aluminium
    rest = (alu == 0) & binnen
    # werkbank = het grootste deel van het niet-aluminium: niveau en ruis robuust (mediaan, MAD)
    w_ = g[rest].astype(np.float32) if rest.any() else np.zeros(1, np.float32)
    med = float(np.median(w_))
    sig = 1.4826 * float(np.median(np.abs(w_ - med)))
    d2 = med - max(6 * sig, 0.2 * med, 8.0)
    donker = (rest & (g <= d2)).astype(np.uint8)
    donker = cv.morphologyEx(donker, cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n_d, dlab, dst, _ = cv.connectedComponentsWithStats(donker, connectivity=4)
    dt = cv.distanceTransform(donker, cv.DIST_L2, 5)
    pa = np.zeros(g.shape, np.uint8)
    hh, ww = g.shape
    k5 = np.ones((5, 5), np.uint8)
    for i in range(1, n_d):
        x, y, w, h, opp = dst[i]
        if opp < 20 or x == 0 or y == 0 or x + w == ww or y + h == hh:
            continue  # achtergrond rond de profielen
        y0, x0, y1, x1 = max(y - 3, 0), max(x - 3, 0), min(y + h + 3, hh), min(x + w + 3, ww)
        sel = dlab[y0:y1, x0:x1] == i
        dikte = 2 * float(dt[y0:y1, x0:x1][sel].max())
        if dikte > strip_factor * wand + 1:
            continue  # te breed voor een strip: een kamer
        rand = cv.dilate(sel.astype(np.uint8), k5) > 0
        buren = set(np.unique(alab[y0:y1, x0:x1][rand])) - {0}
        if len(buren) >= 2:
            pa[y0:y1, x0:x1][sel] = 1
    massief = ((alu > 0) | (pa > 0)).astype(np.uint8)
    if pa.any():
        # de overgang strip-aluminium is half grijs en valt onder beide drempels: kleine openingen dichten,
        # alleen vlak bij een strip (zodat aparte profielen niet aan elkaar groeien)
        r = max(2, int(round(wand / 2)))
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        dicht = cv.morphologyEx(massief, cv.MORPH_CLOSE, k)
        bij_pa = cv.dilate(pa, k) > 0
        massief[(dicht > 0) & bij_pa] = 1
    return massief * 255, pa, (drempel, d2)


def voeg_samen_via(segm: np.ndarray, verbinders: np.ndarray) -> tuple[np.ndarray, int]:
    """Segmenten die dezelfde verbinder (bv. een polyamide strip) raken, worden één segment.
    Geeft (nieuwe labels, aantal samenvoegingen)."""
    n = int(segm.max()) + 1
    ouder = list(range(n))

    def wortel(a):
        while ouder[a] != a:
            ouder[a] = ouder[ouder[a]]
            a = ouder[a]
        return a

    k, lab = cv.connectedComponents(cv.dilate(verbinders.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
    samen = 0
    for i in range(1, k):
        labels = [int(x) for x in np.unique(segm[lab == i]) if x > 0]
        for b in labels[1:]:
            ra, rb = wortel(labels[0]), wortel(b)
            if ra != rb:
                ouder[rb] = ra
                samen += 1
    kaart = np.array([wortel(a) for a in range(n)], np.int32)
    return kaart[segm], samen


def segmenteer(opnames: dict[str, np.ndarray], max_zijde: int = 2000, erosie: int = 1) -> Segmentatie:
    if "frontaal" not in opnames:
        raise OpnameFout("de frontale foto ontbreekt")
    opnames, f = _verklein(opnames, max_zijde)
    fr = opnames["frontaal"]
    meld = []
    if f < 1:
        meld.append(f"verkleind naar {fr.shape[1]} x {fr.shape[0]} px voor de verwerking (factor {f:.3f})")
    masker = None
    if "leeg" in opnames:
        masker = mf.achtergrond_masker(opnames["leeg"], fr, 200, 0)
        meld.append(f"voorgrondmasker uit de lege werkbank: {100 * (masker > 0).mean():.1f} % van het beeld")
    lampen = {k: opnames[k] for k in LAMPEN if k in opnames}
    pa = None
    if len(lampen) == 4:
        omg = opnames.get("omgeving", np.zeros_like(fr))
        if "omgeving" not in opnames:
            meld.append("geen opname met alleen omgevingslicht: die wordt als zwart aangenomen")
        vast = pt.massief_uit_flitsen(lampen, omg, masker if masker is not None else np.full(fr.shape[:2], 255, np.uint8))
        methode = "vier lampen (massief = nergens beschaduwd)" + (" + lege werkbank" if masker is not None else "")
    else:
        if lampen:
            meld.append(f"{len(lampen)} van de 4 lampfoto's: niet gebruikt (alle vier nodig)")
        vast, pa, drempel = massief_een_foto(fr, masker)
        pa = pa if pa.any() else np.zeros_like(pa)
        methode = "één foto (aluminium helder, polyamide = smalle donkere verbinding)" + \
            (" + lege werkbank" if masker is not None else "")
        meld.append(f"drempel aluminium {drempel[0]:.0f}, polyamide {drempel[1]:.0f}; "
                    f"{int((pa > 0).sum())} px polyamide herkend")
    meld.append(f"massief materiaal: {100 * (vast > 0).mean():.1f} % van het beeld")
    nd = pt.naden(fr, vast)
    meld.append(f"naden tussen profielen: {int((nd > 0).sum())} px")
    # dunne wanden (echte profielen ~1,8 mm): één keer eroderen, anders vallen profielen in stukken
    segm = pt.segmenteer_massief(vast, nd, fr, erosie=erosie)
    if pa is not None and pa.any():
        segm, samen = voeg_samen_via(segm, pa)
        if samen:
            meld.append(f"{samen} keer twee stukken samengevoegd die via dezelfde polyamide strip verbonden zijn")
    n = len([s for s in np.unique(segm) if s > 0 and (segm == s).sum() > 150])
    meld.append(f"{n} segment(en) groter dan 150 px")
    return Segmentatie(fr, vast, segm, nd, methode, f, meld)
