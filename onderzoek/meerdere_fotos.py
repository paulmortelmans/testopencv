"""Betere randen en segmentatie door meerdere foto's van dezelfde scène te combineren.

Methodes (elk ook los te gebruiken op echte foto's):
  burst        N foto's na elkaar, uitlijnen en robuust middelen -> minder ruis (ideaal sqrt(N))
  achtergrond  foto van de lege ondergrond + foto met objecten -> voorgrondmasker
  multiflash   4 foto's met de flits links/rechts/boven/onder van de lens -> dieptegrenzen
               (Raskar e.a., SIGGRAPH 2004): de schaduw van flits k ligt aan de kant weg van k
  fotostereo   dezelfde (>= 3) foto's -> normaalkaart (photometric stereo) -> vormranden
  beweging     foto voor en na een tikje tegen de tafel -> optische flow -> bewegingsgrenzen
  segmenteer   voorgrondmasker + randen -> één label per object (watershed)

Opnamevoorwaarden: statief, alles manueel (belichting, focus, witbalans), niets aanraken tussen de
opnames. Bij een uit de hand genomen reeks lijnt `lijn_uit` de foto's eerst uit (ECC).

Gebruik op echte foto's:
    python onderzoek/meerdere_fotos.py burst f1.jpg f2.jpg f3.jpg
    python onderzoek/meerdere_fotos.py achtergrond leeg.jpg scene.jpg
    python onderzoek/meerdere_fotos.py multiflash --links L.jpg --rechts R.jpg --boven B.jpg --onder O.jpg [--omgeving zonderflits.jpg] [--leeg leeg.jpg]
    python onderzoek/meerdere_fotos.py beweging voor.jpg na.jpg [--leeg leeg.jpg]
    python onderzoek/meerdere_fotos.py --demo          # gesimuleerde scène, met metingen
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2 as cv
import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
sys.path.insert(0, os.path.dirname(HIER))

import contouren_vergelijken as cvg  # noqa: E402
import simulatie as sim  # noqa: E402
from fotolab.operations import read_image, write_image  # noqa: E402

Beeld = np.ndarray


def _grijs(img: Beeld) -> np.ndarray:
    g = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return g.astype(np.float32)


# ---------------------------------------------------------------------------
# Uitlijnen en burst
# ---------------------------------------------------------------------------

def lijn_uit(fotos: list[Beeld], referentie: int = 0, beweging: int = cv.MOTION_EUCLIDEAN) -> list[Beeld]:
    """Lijn alle foto's uit op de referentiefoto met ECC (Evangelidis & Psarakis 2008).

    Euclidisch (verschuiving + rotatie) volstaat voor een statief met lichte trilling; gebruik
    cv.MOTION_HOMOGRAPHY voor een reeks uit de hand van een vlakke scène.
    """
    ref = _grijs(fotos[referentie])
    h, w = ref.shape
    crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 200, 1e-6)
    uit = []
    for i, f in enumerate(fotos):
        if i == referentie:
            uit.append(f.copy())
            continue
        m = np.eye(3, 3, dtype=np.float32) if beweging == cv.MOTION_HOMOGRAPHY else np.eye(2, 3, dtype=np.float32)
        try:
            _, m = cv.findTransformECC(ref, _grijs(f), m, beweging, crit, None, 5)
        except cv.error:
            pass  # geen convergentie: neem de foto onveranderd
        vlag = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        if beweging == cv.MOTION_HOMOGRAPHY:
            uit.append(cv.warpPerspective(f, m, (w, h), flags=vlag, borderMode=cv.BORDER_REPLICATE))
        else:
            uit.append(cv.warpAffine(f, m, (w, h), flags=vlag, borderMode=cv.BORDER_REPLICATE))
    return uit


def ruis_sigma(img: Beeld) -> float:
    """Schat de ruis (sigma) uit de mediaan van de absolute Laplaciaan (Immerkaer-achtig)."""
    g = _grijs(img)
    lap = cv.filter2D(g, cv.CV_32F, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]))
    return float(np.sqrt(np.pi / 2) / 6 * np.median(np.abs(lap)) * 1.15)


def burst_samenvoegen(fotos: list[Beeld], uitlijnen: bool = True) -> Beeld:
    """Robuust gemiddelde: per pixel het gemiddelde van de waarden binnen 3 sigma van de mediaan.

    Bij een stilstaande scène is dat gewoon het gemiddelde (ruis daalt met sqrt(N)); waar iets bewoog
    of de uitlijning faalde, vallen de afwijkende foto's weg en blijft het beeld scherp.
    """
    if uitlijnen and len(fotos) > 1:
        fotos = lijn_uit(fotos)
    stapel = np.stack([f.astype(np.float32) for f in fotos])
    if len(fotos) < 3:
        return np.clip(stapel.mean(0), 0, 255).astype(np.uint8)
    med = np.median(stapel, axis=0)
    sigma = max(ruis_sigma(fotos[0]), 1.0)
    w = (np.abs(stapel - med) <= 3 * sigma).astype(np.float32)
    gem = (stapel * w).sum(0) / np.maximum(w.sum(0), 1)
    return np.clip(gem, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Achtergrond
# ---------------------------------------------------------------------------

def _vul_kleine_gaten(masker: np.ndarray, max_opp: int) -> np.ndarray:
    """Vul gaten kleiner dan max_opp pixels. Grote gaten (het midden van een ring) blijven open."""
    inv = cv.bitwise_not(masker)
    n, lab, stats, _ = cv.connectedComponentsWithStats(inv, connectivity=4)
    uit = masker.copy()
    for i in range(1, n):
        x, y, w, h, opp = stats[i]
        raakt_rand = x == 0 or y == 0 or x + w == masker.shape[1] or y + h == masker.shape[0]
        if opp < max_opp and not raakt_rand:
            uit[lab == i] = 255
    return uit


def achtergrond_masker(leeg: Beeld, scene: Beeld, min_opp: int = 200, max_gat: int = 300) -> np.ndarray:
    """Voorgrondmasker uit het kleurverschil (Lab, Delta E) tussen de lege ondergrond en de scène.

    Werkt het best met dezelfde belichting voor beide foto's. Schaduwen van de objecten op de
    ondergrond tellen anders mee als voorgrond: neem daarom beide foto's met frontale of diffuse flits.
    """
    a = cv.cvtColor(leeg, cv.COLOR_BGR2LAB).astype(np.float32)
    b = cv.cvtColor(scene, cv.COLOR_BGR2LAB).astype(np.float32)
    d = cv.GaussianBlur(np.linalg.norm(a - b, axis=2), (0, 0), 1.0)
    # Drempel uit de ruis: de meeste pixels zijn ondergrond, dus mediaan + 6 x robuuste sigma (MAD)
    med = float(np.median(d))
    mad = 1.4826 * float(np.median(np.abs(d - med)))
    m = ((d > max(med + 6 * mad, 5.0)) * 255).astype(np.uint8)
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    m = cv.morphologyEx(cv.morphologyEx(m, cv.MORPH_OPEN, k), cv.MORPH_CLOSE, k)
    m = _vul_kleine_gaten(m, max_gat)
    n, lab, stats, _ = cv.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        if stats[i, cv.CC_STAT_AREA] < min_opp:
            m[lab == i] = 0
    return m


# ---------------------------------------------------------------------------
# Multi-flash dieptegrenzen
# ---------------------------------------------------------------------------

# Afgeleide-as en teken: de schaduw van flits k ligt aan de kant weg van k. Loop je van de flits weg,
# dan gaat R_k bij een dieptegrens van licht (object) naar donker (schaduw): een negatieve sprong.
_MF_AS = {"links": ("x", -1), "rechts": ("x", 1), "boven": ("y", -1), "onder": ("y", 1)}


def multiflash(fotos: dict[str, Beeld], omgeving: Beeld | None = None, sigma: float = 0.7,
               drempel: float = 0.08, laag: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Dieptegrenzen volgens Raskar e.a. (2004).

        I_max = max_k I_k            (bijna schaduwloos)
        R_k   = I_k / I_max          (alleen de schaduw van flits k blijft over)
        rand  = sterke negatieve sprong in R_k, gelopen in de richting weg van flits k

    fotos: {'links': ..., 'rechts': ..., 'boven': ..., 'onder': ...} (minstens 2 tegenover elkaar).
    'links' betekent: de flits stond links van de lens, zoals je het beeld bekijkt.
    Hysterese zoals bij Canny: kandidaten boven `laag` worden behouden als hun randstuk ergens boven
    `drempel` uitkomt. Geeft (randen uint8 0/255, sterkte float32) terug.
    """
    beelden = {k: _grijs(v) for k, v in fotos.items()}
    if omgeving is not None:
        o = _grijs(omgeving)
        beelden = {k: np.clip(v - o, 0, None) for k, v in beelden.items()}
    imax = np.maximum.reduce(list(beelden.values()))
    geldig = imax > 0.05 * float(np.percentile(imax, 99))
    sterkte = np.zeros_like(imax)
    randen = np.zeros(imax.shape, bool)
    for richting, b in beelden.items():
        as_, teken = _MF_AS[richting]
        r = cv.GaussianBlur(b / (imax + 1e-3), (0, 0), sigma)
        d = cv.Sobel(r, cv.CV_32F, 1 if as_ == "x" else 0, 0 if as_ == "x" else 1, ksize=3) / 8
        e = np.clip(teken * d, 0, None) * geldig
        # niet-maximum-onderdrukking langs de as van deze flits
        p = np.pad(e, 1, mode="edge")
        if as_ == "x":
            buren = np.maximum(p[1:-1, :-2], p[1:-1, 2:])
        else:
            buren = np.maximum(p[:-2, 1:-1], p[2:, 1:-1])
        randen |= (e >= buren) & (e > laag)
        sterkte = np.maximum(sterkte, e)
    kand = (randen * 255).astype(np.uint8)
    n, lab = cv.connectedComponents(kand, connectivity=8)
    piek = np.zeros(n, np.float32)
    np.maximum.at(piek, lab.ravel(), sterkte.ravel())
    houden = (piek > drempel) & (np.bincount(lab.ravel(), minlength=n) >= 5)
    houden[0] = False
    uit = (houden[lab] * 255).astype(np.uint8)
    return uit, sterkte


# ---------------------------------------------------------------------------
# Photometric stereo
# ---------------------------------------------------------------------------

def fotostereo(fotos: dict[str, Beeld], elevatie_graden: float = 70.0, omgeving: Beeld | None = None,
               lichten: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Normaalkaart en albedo met photometric stereo (Woodham 1980).

    Lambert: I_k = rho * (n . l_k). Per pixel kleinste kwadraten op G = rho * n.
    Bij 4 of meer lichten wordt per pixel de donkerste meting weggelaten (vaak schaduw).
    lichten: eigen lichtvectoren per foto; anders afgeleid uit de naam + elevatie.
    """
    namen = list(fotos)
    if len(namen) < 3:
        raise ValueError("photometric stereo heeft minstens 3 lichtrichtingen nodig")
    L = np.stack([lichten[k] if lichten else sim.lichtvector(k, elevatie_graden) for k in namen]).astype(np.float32)
    o = _grijs(omgeving) if omgeving is not None else 0.0
    stapel = np.stack([np.clip(_grijs(fotos[k]) - o, 0, None) for k in namen])  # N x H x W
    n_l, h, w = stapel.shape
    I = stapel.reshape(n_l, -1)
    if n_l >= 4:
        donkerst = I.argmin(0)
        G = np.zeros((3, h * w), np.float32)
        for weg in range(n_l):
            sel = [i for i in range(n_l) if i != weg]
            Gs = np.linalg.pinv(L[sel]) @ I[sel]
            G[:, donkerst == weg] = Gs[:, donkerst == weg]
    else:
        G = np.linalg.pinv(L) @ I
    rho = np.linalg.norm(G, axis=0)
    n = (G / np.maximum(rho, 1e-6)).T.reshape(h, w, 3)
    return n.astype(np.float32), rho.reshape(h, w).astype(np.float32)


def normaalranden(normalen: np.ndarray, albedo: np.ndarray | None = None) -> np.ndarray:
    """Randen waar de oppervlakteoriëntatie verspringt: Canny op de normaalkaart als kleurbeeld.
    Opdruk en kleurverschillen zitten in de albedo, niet in de normalen, en geven dus geen rand."""
    beeld = np.clip((normalen + 1) * 127.5, 0, 255).astype(np.uint8)
    beeld = cv.bilateralFilter(beeld, 5, 30, 3)
    r = cvg.canny_auto(beeld)
    if albedo is not None:
        r[albedo < 0.05 * float(np.percentile(albedo, 99))] = 0
    return r


# ---------------------------------------------------------------------------
# Beweging
# ---------------------------------------------------------------------------

def beweging(voor: Beeld, na: Beeld, masker: np.ndarray | None = None,
             drempel: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Grenzen tussen objecten die verschillend bewogen, uit dichte optische flow (DIS, Kroeger e.a. 2016).

    Per pixel wordt het grootste verschil in flow met de vier buren genomen; is dat meer dan
    `drempel` pixels, dan ligt de pixel op een grens tussen twee verschillend bewegende stukken.
    Objecten die samen (of niet) bewegen, worden hiermee NIET gescheiden: daarvoor is een tweede tik nodig.
    Geeft (grensband uint8 in de geometrie van `voor`, flow HxWx2) terug. Gebruik
    cv.ximgproc.thinning(band) voor een lijn van één pixel breed.
    """
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(_grijs(voor).astype(np.uint8), _grijs(na).astype(np.uint8), None)
    flow = cv.medianBlur(flow, 5)
    p = np.pad(flow, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w = flow.shape[:2]
    sprong = np.zeros((h, w), np.float32)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        buur = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        sprong = np.maximum(sprong, np.linalg.norm(flow - buur, axis=2))
    band = ((sprong > drempel) * 255).astype(np.uint8)
    if masker is not None:
        band[masker == 0] = 0
    return band, flow


# ---------------------------------------------------------------------------
# Segmentatie uit masker + randen
# ---------------------------------------------------------------------------

def segmenteer(masker: np.ndarray | None, randen: np.ndarray, beeld: Beeld, min_opp: int = 150,
               sluit: int = 3) -> np.ndarray:
    """Eén label per object: zaadpunten = samenhangende stukken voorgrond zonder randen, daarna
    watershed om de randpixels toe te wijzen. Zonder masker wordt het stuk dat de beeldrand het
    meest raakt als achtergrond beschouwd."""
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (sluit, sluit))
    r = cv.dilate(randen, k)
    vrij = (r == 0).astype(np.uint8)
    if masker is not None:
        vrij &= (masker > 0).astype(np.uint8)
    n, lab, stats, _ = cv.connectedComponentsWithStats(vrij, connectivity=4)
    markers = np.zeros(lab.shape, np.int32)
    volgnr = 1
    for i in range(1, n):
        if stats[i, cv.CC_STAT_AREA] >= min_opp:
            volgnr += 1
            markers[lab == i] = volgnr
    if masker is not None:
        markers[masker == 0] = 1  # achtergrond
    ws = cv.watershed(beeld.copy(), markers)
    ws[ws < 0] = 0
    if masker is None:
        # cv.watershed zet de buitenste pixelrij altijd op -1: kijk één pixel naar binnen
        randlabels = np.concatenate([ws[1], ws[-2], ws[:, 1], ws[:, -2]])
        randlabels = randlabels[randlabels > 0]
        if randlabels.size:
            ws[ws == np.bincount(randlabels).argmax()] = 1
    uit = ws - 1
    uit[uit < 0] = 0
    return uit.astype(np.int32)  # 0 = achtergrond, 1..n = objecten


def segment_score(segm: np.ndarray, gt_label: np.ndarray, goed: float = 0.8) -> dict[str, float]:
    """Per echt object de beste IoU met een segment. 'gescheiden' = aantal objecten met IoU >= goed."""
    ious = []
    for obj in range(1, int(gt_label.max()) + 1):
        g = gt_label == obj
        kand = np.unique(segm[g])
        kand = kand[kand > 0]
        best = 0.0
        for s in kand:
            p = segm == s
            best = max(best, float((g & p).sum() / (g | p).sum()))
        ious.append(best)
    return {"gem_iou": float(np.mean(ious)), "gescheiden": float(sum(i >= goed for i in ious)),
            "objecten": float(len(ious)), "segmenten": float(len(np.unique(segm)) - (1 if (segm == 0).any() else 0))}


def kleur_segmenten(segm: np.ndarray, beeld: Beeld) -> Beeld:
    rng = np.random.default_rng(3)
    kleuren = rng.integers(60, 255, (int(segm.max()) + 1, 3)).astype(np.uint8)
    kleuren[0] = 0
    over = kleuren[segm]
    uit = cv.addWeighted(beeld, 0.45, over, 0.55, 0)
    grens = cv.morphologyEx(segm.astype(np.float32), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    uit[grens] = (0, 0, 255)
    return uit


# ---------------------------------------------------------------------------
# Demo: gesimuleerde scène met alle methodes en metingen
# ---------------------------------------------------------------------------

def demo(uit: str, n_burst: int = 3, elev_flits: float = 85.0, elev_stereo: float = 45.0, seed: int = 0,
         ruis_donker: float = 12.0, stil: bool = False) -> list[dict]:
    """Alle methodes op een gesimuleerde scène, met metingen tegen de echte randen en objecten.

    Multi-flash krijgt flitsen dicht bij de lens (85 graden: smalle schaduwen, weinig eigen schaduw),
    photometric stereo lampen verder opzij (45 graden: goed geconditioneerd stelsel). Zie de
    elevatiereeks in de README: één hoek voor beide is een compromis.
    """
    os.makedirs(uit, exist_ok=True)
    scene = sim.maak_scene()
    gt_rand, gt_contact = sim.referentie(scene.label)
    rng = np.random.default_rng(42 + seed)
    z = 100 * seed

    # opnames
    frontaal = sim.render(scene, "frontaal", seed=z + 10)
    leeg = sim.render(_lege_tafel(scene), "frontaal", seed=z + 11)
    flits = {k: sim.render(scene, k, elev_flits, seed=z + 20 + i) for i, k in enumerate(sim.RICHTINGEN)}
    lampen = {k: sim.render(scene, k, elev_stereo, seed=z + 50 + i) for i, k in enumerate(sim.RICHTINGEN)}
    omgeving = sim.render(scene, None, seed=z + 30)
    na = sim.render(sim.maak_scene(verschuiving={2: (6.0, 3.0), 4: (5.0, -3.0)}), "frontaal", seed=z + 12)
    # burst bij weinig licht: veel ruis, camera trilt tussen de opnames (eerst verschuiven, dan ruis)
    schoon = sim.render(scene, "frontaal", ruis=0.0)
    donker = np.clip(schoon.astype(np.float32) + rng.normal(0, ruis_donker, schoon.shape), 0, 255).astype(np.uint8)
    burst, schuif0 = [], None
    for i in range(n_burst):
        dx, dy = rng.uniform(-2, 2, 2)
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        schuif0 = m if schuif0 is None else schuif0
        b = cv.warpAffine(schoon, m, (schoon.shape[1], schoon.shape[0]), borderMode=cv.BORDER_REPLICATE)
        burst.append(np.clip(b.astype(np.float32) + rng.normal(0, ruis_donker, b.shape), 0, 255).astype(np.uint8))

    # methodes
    t: dict[str, float] = {}

    def tijd(naam, f, *args, **kw):
        t0 = time.perf_counter()
        r = f(*args, **kw)
        t[naam] = time.perf_counter() - t0
        return r

    r_enkel = tijd("1 foto", lambda: cvg.canny_auto(cvg.PIJPLIJNEN["combi_snel"](frontaal)))
    r_donker = cvg.canny_auto(cvg.PIJPLIJNEN["combi_snel"](donker))
    samen = tijd("burst", burst_samenvoegen, burst)
    r_burst = cvg.canny_auto(cvg.PIJPLIJNEN["combi_snel"](samen))
    masker = tijd("achtergrond", achtergrond_masker, leeg, frontaal)
    r_mf, _ = tijd("multiflash", multiflash, flits, omgeving)
    nrm, rho = tijd("fotostereo", fotostereo, lampen, elev_stereo, omgeving)
    r_ps = normaalranden(nrm, rho)
    band_bw, _ = tijd("beweging", beweging, frontaal, na, masker)
    r_bw = cv.ximgproc.thinning(band_bw)
    r_masker = cv.ximgproc.thinning(cv.morphologyEx(masker, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))

    varianten = [
        # naam, aantal foto's, randen (meting), barrière voor segmentatie, masker, sluit
        ("1 foto (combi_snel)", 1, r_enkel, r_enkel, None, 3),
        ("1 foto, weinig licht", 1, r_donker, r_donker, None, 3),
        (f"burst van {n_burst}, weinig licht", n_burst, r_burst, r_burst, None, 3),
        ("1 foto + lege ondergrond", 2, r_enkel, r_enkel, masker, 3),
        ("multi-flash + leeg", 6, r_mf, r_mf, masker, 7),
        ("fotostereo + leeg", 6, r_ps, r_ps, masker, 3),
        ("beweging + leeg", 3, r_bw, band_bw, masker, 1),
        ("multi-flash + beweging + leeg", 8, cv.ximgproc.thinning(r_mf | r_bw), cv.dilate(r_mf, np.ones((5, 5), np.uint8)) | band_bw, masker, 3),
    ]
    resultaten, tegels = [], []
    for naam, n_op, randen, barriere, msk, sluit in varianten:
        gt_r, gt_c, gt_l = gt_rand, gt_contact, scene.label
        beeld = donker if "weinig licht" in naam else frontaal
        if naam.startswith("burst"):
            # de burst is uitgelijnd op zijn eerste foto, die verschoven is t.o.v. de scène
            gt_r, gt_c, gt_l = (_schuif(x, schuif0) for x in (gt_rand, gt_contact, scene.label))
            beeld = samen
        alle = randen | (r_masker if msk is not None else 0)
        p, rc, f1 = cvg.f_score(alle, gt_r, 1.5)
        _, rc_contact, _ = cvg.f_score(alle, gt_c, 1.5)
        segm = segmenteer(msk, barriere, beeld, sluit=sluit)
        rij = {"variant": naam, "fotos": n_op, "precision": p, "recall": rc, "f1": f1,
               "recall_contact": rc_contact, **segment_score(segm, gt_l)}
        resultaten.append(rij)
        tegels.append((f"{naam}: F1 {f1:.2f}, contact {rc_contact:.2f}", cv.cvtColor(255 - alle, cv.COLOR_GRAY2BGR)))
        tegels.append((f"{int(rij['gescheiden'])}/{int(rij['objecten'])} objecten, IoU {rij['gem_iou']:.2f}",
                       kleur_segmenten(segm, beeld)))

    psnr_1 = cv.PSNR(donker, schoon)
    schoon0 = cv.warpAffine(schoon, schuif0, (schoon.shape[1], schoon.shape[0]), borderMode=cv.BORDER_REPLICATE)
    psnr_b = cv.PSNR(samen[8:-8, 8:-8], schoon0[8:-8, 8:-8])
    fg = scene.label > 0
    masker_iou = float((fg & (masker > 0)).sum() / (fg | (masker > 0)).sum())

    write_image(os.path.join(uit, "opnames.png"), _raster([
        ("frontaal", frontaal), ("lege ondergrond", leeg), ("na tikje", na), ("weinig licht", donker),
        (f"flits links {elev_flits:.0f} gr", flits["links"]), (f"flits rechts {elev_flits:.0f} gr", flits["rechts"]),
        (f"lamp boven {elev_stereo:.0f} gr", lampen["boven"]), (f"lamp onder {elev_stereo:.0f} gr", lampen["onder"])], 4))
    write_image(os.path.join(uit, "referentie.png"), _ref_beeld(gt_rand, gt_contact))
    write_image(os.path.join(uit, "normaalkaart.png"), np.clip((nrm[..., ::-1] + 1) * 127.5, 0, 255).astype(np.uint8))
    write_image(os.path.join(uit, "overzicht.png"), _raster(tegels, 4))
    with open(os.path.join(uit, "metingen.csv"), "w", newline="", encoding="utf-8") as fh:
        kop = list(resultaten[0])
        w = csv.writer(fh, delimiter=";")
        w.writerow(kop)
        for rij in resultaten:
            w.writerow([f"{rij[k]:.3f}".replace(".", ",") if isinstance(rij[k], float) else rij[k] for k in kop])

    winst = 20 * np.log10(np.sqrt(n_burst))
    if stil:
        for r in resultaten:
            r.update(psnr_1=psnr_1, psnr_burst=psnr_b, masker_iou=masker_iou)
        return resultaten
    print(f"Weinig licht: 1 foto PSNR {psnr_1:.1f} dB, burst van {n_burst} PSNR {psnr_b:.1f} dB "
          f"(theoretisch +{winst:.1f} dB)")
    print(f"Voorgrondmasker uit lege ondergrond: IoU {masker_iou:.3f}")
    print("Rekentijd (s, 640x480): " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()))
    print(f"{'variant':<32}{'fotos':>6}{'F1':>7}{'contact':>9}{'IoU':>7}{'gescheiden':>12}{'segm':>6}")
    for r in resultaten:
        print(f"{r['variant']:<32}{r['fotos']:>6}{r['f1']:>7.2f}{r['recall_contact']:>9.2f}{r['gem_iou']:>7.2f}"
              f"{int(r['gescheiden']):>9}/{int(r['objecten'])}{int(r['segmenten']):>6}")
    for r in resultaten:
        r.update(psnr_1=psnr_1, psnr_burst=psnr_b, masker_iou=masker_iou)
    return resultaten


def _lege_tafel(scene: sim.Scene) -> sim.Scene:
    leeg = sim.maak_scene(verschuiving={i: (5000.0, 5000.0) for i in range(1, 6)})
    return sim.Scene(np.zeros_like(scene.hoogte), np.zeros_like(scene.label), leeg.albedo)


def _schuif(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    return cv.warpAffine(x, m, (x.shape[1], x.shape[0]), flags=cv.INTER_NEAREST)


def _ref_beeld(rand: np.ndarray, contact: np.ndarray) -> Beeld:
    b = cv.cvtColor(255 - rand, cv.COLOR_GRAY2BGR)
    b[cv.dilate(contact, np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
    return b


def _raster(tegels: list[tuple[str, Beeld]], kolommen: int, breedte: int = 400) -> Beeld:
    uit = []
    for tekst, b in tegels:
        h = int(round(b.shape[0] * breedte / b.shape[1]))
        t = cvg._label(cv.resize(b, (breedte, h), interpolation=cv.INTER_AREA), tekst)
        uit.append(cv.copyMakeBorder(t, 3, 3, 3, 3, cv.BORDER_CONSTANT, value=(255, 255, 255)))
    leeg = np.full_like(uit[0], 255)
    while len(uit) % kolommen:
        uit.append(leeg)
    return np.vstack([np.hstack(uit[i:i + kolommen]) for i in range(0, len(uit), kolommen)])


# ---------------------------------------------------------------------------
# Opdrachtregel voor echte foto's
# ---------------------------------------------------------------------------

def _schrijf(uit: str, **beelden: Beeld) -> None:
    os.makedirs(uit, exist_ok=True)
    for naam, b in beelden.items():
        if b is not None:
            write_image(os.path.join(uit, f"{naam}.png"), b)
    print(f"Resultaat in {uit}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="gesimuleerde scène met alle methodes en metingen")
    ap.add_argument("--uit", help="uitvoermap")
    ap.add_argument("--seed", type=int, default=0, help="demo: andere ruis en camerabeweging")
    sub = ap.add_subparsers(dest="methode")

    p = sub.add_parser("burst", help="foto's uitlijnen en samenvoegen")
    p.add_argument("fotos", nargs="+")
    p = sub.add_parser("achtergrond", help="voorgrondmasker uit lege ondergrond + scène")
    p.add_argument("leeg")
    p.add_argument("scene")
    p = sub.add_parser("multiflash", help="dieptegrenzen (+ fotostereo) uit flits links/rechts/boven/onder")
    for k in sim.RICHTINGEN:
        p.add_argument(f"--{k}")
    p.add_argument("--omgeving", help="foto zonder flits (wordt afgetrokken)")
    p.add_argument("--leeg", help="foto van de lege ondergrond, voor masker en segmentatie")
    p.add_argument("--elevatie", type=float, default=70.0,
                   help="hoek van het flitslicht boven het tafelvlak in graden, ongeveer atan(afstand/flits-lens-afstand)")
    p.add_argument("--drempel", type=float, default=0.08)
    p = sub.add_parser("beweging", help="bewegingsgrenzen uit een foto voor en na een tikje")
    p.add_argument("voor")
    p.add_argument("na")
    p.add_argument("--leeg")
    p.add_argument("--drempel", type=float, default=0.2, help="sprong in de flow, in pixels")

    a = ap.parse_args(argv)
    if a.demo:
        demo(a.uit or os.path.abspath("demo_meerdere_fotos"), seed=a.seed)
        return 0
    if not a.methode:
        ap.error("kies een methode of --demo")

    if a.methode == "burst":
        fotos = [read_image(f) for f in a.fotos]
        samen = burst_samenvoegen(fotos)
        print(f"Ruis sigma: eerste foto {ruis_sigma(fotos[0]):.2f}, samengevoegd {ruis_sigma(samen):.2f}")
        _schrijf(a.uit or os.path.splitext(a.fotos[0])[0] + "_burst", samengevoegd=samen,
                 randen=255 - cvg.canny_auto(cvg.PIJPLIJNEN["combi_snel"](samen)))
    elif a.methode == "achtergrond":
        leeg, scene = lijn_uit([read_image(a.leeg), read_image(a.scene)])
        m = achtergrond_masker(leeg, scene)
        uitgeknipt = cv.bitwise_and(scene, scene, mask=m)
        _schrijf(a.uit or os.path.splitext(a.scene)[0] + "_masker", masker=m, uitgeknipt=uitgeknipt)
    elif a.methode == "multiflash":
        namen = [k for k in sim.RICHTINGEN if getattr(a, k)]
        if len(namen) < 2:
            ap.error("geef minstens twee flitsrichtingen")
        paden = [getattr(a, k) for k in namen]
        extra = [a.omgeving, a.leeg]
        alle = lijn_uit([read_image(x) for x in paden + [e for e in extra if e]])
        fotos = dict(zip(namen, alle[:len(namen)]))
        rest = alle[len(namen):]
        omg = rest.pop(0) if a.omgeving else None
        leeg = rest.pop(0) if a.leeg else None
        randen, sterkte = multiflash(fotos, omg, drempel=a.drempel)
        res = {"dieptegrenzen": 255 - randen,
               "sterkte": cv.normalize(sterkte, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)}
        if len(namen) >= 3:
            nrm, rho = fotostereo(fotos, a.elevatie, omg)
            res["normaalkaart"] = np.clip((nrm[..., ::-1] + 1) * 127.5, 0, 255).astype(np.uint8)
            res["normaalranden"] = 255 - normaalranden(nrm, rho)
        basis = np.maximum.reduce(list(fotos.values()))
        if leeg is not None:
            m = achtergrond_masker(leeg, basis)
            segm = segmenteer(m, randen, basis, sluit=7)
            res["masker"] = m
            res["segmenten"] = kleur_segmenten(segm, basis)
            print(f"{int(segm.max())} objecten gevonden")
        _schrijf(a.uit or os.path.splitext(paden[0])[0] + "_multiflash", **res)
    elif a.methode == "beweging":
        beelden = [read_image(a.voor), read_image(a.na)] + ([read_image(a.leeg)] if a.leeg else [])
        voor = beelden[0]
        m = achtergrond_masker(lijn_uit([voor, beelden[2]])[1], voor) if a.leeg else None
        band, flow = beweging(voor, beelden[1], m, a.drempel)
        randen = cv.ximgproc.thinning(band)
        mag, ang = cv.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.dstack([(ang * 90 / np.pi).astype(np.uint8), np.full(mag.shape, 255, np.uint8),
                         cv.normalize(mag, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)])
        res = {"bewegingsgrenzen": 255 - randen, "flow": cv.cvtColor(hsv, cv.COLOR_HSV2BGR)}
        if m is not None:
            segm = segmenteer(m, band, voor, sluit=1)
            res["segmenten"] = kleur_segmenten(segm, voor)
            print(f"{int(segm.max())} objecten gevonden")
        _schrijf(a.uit or os.path.splitext(a.voor)[0] + "_beweging", **res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
