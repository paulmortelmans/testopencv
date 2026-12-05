"""Descriptor vorm_v1 (232 waarden) volgens 'Herkenning v3 – Descriptors voor de profieldefinitie'.

Berekend op een rasterbeeld van het samengestelde profiel (aluminium + polyamide), zodat dezelfde code
werkt voor een DXF (eerst gerasterd) en voor een segment uit een foto. Alle lengtes zijn gedeeld door
R = wortel(oppervlakte binnen de buitencontour); het resultaat hangt dus niet af van de schaal.

Blokken (dimensie, gewicht uit descriptor_versie in Supabase):
  B1 Fourier buitencontour 32 (1.0)   B2 wanddikte relatief 24 (1.5)   B3 evenwijdige lijnen 32 (1.5)
  B4 lengteverhoudingen edges 32 (0.5) B5 hoeken en kromming 16 (0.5) B6 kamers 32 (1.0)
  B7 kamergraaf 16 (1.0)              B8 skelet en wandgraaf 24 (0.7) B9 thermische onderbreking 8 (0.8)
  B10 globale verhoudingen 16 (1.0)

Dit is een eigen implementatie van de specificatie, niet de code van het prototype (dxf_py_proto_1),
die niet in de repository staat. Waarden zijn dus niet rechtstreeks vergelijkbaar met de twee vectoren
die nu in Supabase staan.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

BLOKKEN = [("B1", 32, 1.0), ("B2", 24, 1.5), ("B3", 32, 1.5), ("B4", 32, 0.5), ("B5", 16, 0.5),
           ("B6", 32, 1.0), ("B7", 16, 1.0), ("B8", 24, 0.7), ("B9", 8, 0.8), ("B10", 16, 1.0)]
DIM = sum(d for _, d, _ in BLOKKEN)


def _hist(waarden, randen, gewichten=None) -> np.ndarray:
    h, _ = np.histogram(np.asarray(waarden, float), bins=randen, weights=gewichten)
    s = h.sum()
    return (h / s) if s > 0 else h.astype(float)


def _logranden(lo, hi, n):
    r = np.geomspace(lo, hi, n + 1)
    r[0], r[-1] = 0, np.inf
    return r


def _edges(contouren, eps):
    """Rechte stukken (p0, p1) van alle contouren na approxPolyDP."""
    uit = []
    for c in contouren:
        a = cv.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
        if len(a) < 2:
            continue
        for i in range(len(a)):
            p0, p1 = a[i], a[(i + 1) % len(a)]
            if np.hypot(*(p1 - p0)) > 0:
                uit.append((p0, p1))
    return uit


def _hoek(e):
    d = e[1] - e[0]
    return np.degrees(np.arctan2(d[1], d[0])) % 180


def basis(materiaal: np.ndarray):
    """Gemeenschappelijke tussenresultaten: buitencontour, gevuld silhouet, R, kamers, edges."""
    m = (materiaal > 0).astype(np.uint8)
    cont, hier = cv.findContours(m, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    buiten = max((c for i, c in enumerate(cont) if hier[0][i][3] < 0), key=cv.contourArea)
    gevuld = np.zeros_like(m)
    cv.drawContours(gevuld, [c for i, c in enumerate(cont) if hier[0][i][3] < 0], -1, 1, -1)
    R = float(np.sqrt(gevuld.sum()))
    kamers_m = (gevuld > 0) & (m == 0)
    n, lab, stats, cen = cv.connectedComponentsWithStats(kamers_m.astype(np.uint8), connectivity=4)
    kamers = [i for i in range(1, n) if stats[i, cv.CC_STAT_AREA] >= 5e-4 * R * R]
    edges = _edges(cont, max(0.004 * R, 0.7))
    return m, buiten, gevuld, R, lab, kamers, stats, edges


def b1_fourier(buiten, n=256, k=32):
    p = buiten.reshape(-1, 2).astype(float)
    p = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    t = np.linspace(0, s[-1], n, endpoint=False)
    z = np.interp(t, s, p[:, 0]) + 1j * np.interp(t, s, p[:, 1])
    Z = np.fft.fft(z - z.mean())
    a = np.array([(abs(Z[i]) + abs(Z[-i])) / 2 for i in range(1, k + 1)])
    return a / (a[0] + 1e-12)


def _skelet_dikte(m):
    dt = cv.distanceTransform(m, cv.DIST_L2, 5)
    sk = cv.ximgproc.thinning(m * 255) > 0
    return sk, 2 * dt[sk]


def b2_wanddikte(m, R):
    _, d = _skelet_dikte(m)
    return _hist(d / R, _logranden(0.004, 0.3, 24))


def b3_evenwijdig(edges, R):
    if not edges:
        return np.zeros(32)
    P0 = np.array([e[0] for e in edges])
    P1 = np.array([e[1] for e in edges])
    L = np.hypot(*(P1 - P0).T)
    D = (P1 - P0) / L[:, None]
    H = np.array([_hoek(e) for e in edges])
    afst, gew = [], []
    for i in range(len(edges)):
        if L[i] < 0.02 * R:
            continue
        dh = np.abs((H - H[i] + 90) % 180 - 90)
        kand = np.where((dh < 5) & (np.arange(len(edges)) != i))[0]
        if not len(kand):
            continue
        nrm = np.array([-D[i, 1], D[i, 0]])
        mid = (P0[kand] + P1[kand]) / 2
        off = (mid - P0[i]) @ nrm
        a0 = (P0[kand] - P0[i]) @ D[i]
        a1 = (P1[kand] - P0[i]) @ D[i]
        overlap = np.clip(np.minimum(np.maximum(a0, a1), L[i]) - np.maximum(np.minimum(a0, a1), 0), 0, None)
        for kant in (1, -1):
            sel = (np.sign(off) == kant) & (overlap > 0.1 * L[i]) & (np.abs(off) > 0.5)
            if sel.any():
                j = np.argmin(np.where(sel, np.abs(off), np.inf))
                afst.append(abs(off[j]) / R)
                gew.append(overlap[j])
    return _hist(afst, _logranden(0.004, 1.0, 32), gew) if afst else np.zeros(32)


def _dominant(edges):
    H = np.array([_hoek(e) for e in edges])
    L = np.array([np.hypot(*(e[1] - e[0])) for e in edges])
    h, _ = np.histogram(H % 90, bins=90, range=(0, 90), weights=L)
    h = np.convolve(np.concatenate([h[-2:], h, h[:2]]), np.ones(5), "valid")
    th = float(np.argmax(h)) + 0.5
    # hoofdrichting = de richting (th of th+90) met de grootste totale lengte
    in_th = np.abs((H - th + 90) % 180 - 90) < 10
    in_dw = np.abs((H - th - 90 + 90) % 180 - 90) < 10
    if L[in_dw].sum() > L[in_th].sum():
        th = (th + 90) % 180
        in_th, in_dw = in_dw, in_th
    return th, H, L, in_th, in_dw


def b4_lengtes(edges, R):
    th, H, L, hoofd, dwars = _dominant(edges)
    r = _logranden(0.01, 2.0, 16)
    h1, _ = np.histogram(L[hoofd] / R, bins=r, weights=L[hoofd])
    h2, _ = np.histogram(L[dwars] / R, bins=r, weights=L[dwars])
    v = np.concatenate([h1, h2]).astype(float)
    return v / v.sum() if v.sum() else v


def b5_hoeken(edges, R, contouren_pts):
    th, H, L, hoofd, dwars = _dominant(edges)
    kort = L < 0.015 * R
    schuin = ~(hoofd | dwars) & ~kort
    tot = L.sum()
    fr = [L[hoofd & ~kort].sum() / tot, L[dwars & ~kort].sum() / tot, L[schuin].sum() / tot, L[kort].sum() / tot]
    gevouwen = np.abs((H - th) % 90)
    gevouwen = np.minimum(gevouwen, 90 - gevouwen)
    h8 = _hist(gevouwen, np.linspace(0, 45.0001, 9), L)
    draai = []
    for c in contouren_pts:
        a = cv.approxPolyDP(c, max(0.004 * R, 0.7), True).reshape(-1, 2).astype(float)
        if len(a) < 3:
            continue
        v1 = a - np.roll(a, 1, 0)
        v2 = np.roll(a, -1, 0) - a
        ang = np.degrees(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1)))
        draai.extend(np.abs(ang))
    h4 = _hist(draai, [0, 15, 45, 100, 181])
    return np.concatenate([fr, h8, h4])


def b6_kamers(gevuld, lab, kamers, stats, R):
    A = gevuld.sum()
    opp = sorted([stats[i, cv.CC_STAT_AREA] / A for i in kamers], reverse=True)[:8]
    opp = np.array(opp + [0] * (8 - len(opp)))
    comp, asp, kl = [], [], []
    for i in kamers:
        km = (lab == i).astype(np.uint8)
        c, _ = cv.findContours(km, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        c = max(c, key=cv.contourArea)
        a, p = stats[i, cv.CC_STAT_AREA], cv.arcLength(c, True)
        comp.append(4 * np.pi * a / (p * p + 1e-9))
        (_, _), (w, h), _ = cv.minAreaRect(c)
        asp.append(max(w, h) / max(min(w, h), 1))
        kl.append(a / (R * R))
    return np.concatenate([opp, _hist(comp, np.linspace(0, 1.0001, 9)), _hist(asp, _logranden(1, 6, 8)),
                           _hist(kl, _logranden(5e-4, 0.5, 8))])


def b7_kamergraaf(m, lab, kamers, R):
    if not kamers:
        return np.zeros(16)
    _, d = _skelet_dikte(m)
    wand = float(np.median(d)) if len(d) else 2.0
    straal = int(np.ceil(1.5 * wand)) + 1
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * straal + 1, 2 * straal + 1))
    idx = {kid: j for j, kid in enumerate(kamers)}
    graad = np.zeros(len(kamers))
    scheiding, n_e = [], 0
    for kid in kamers:
        km = (lab == kid).astype(np.uint8)
        buren = set(np.unique(lab[cv.dilate(km, k) > 0])) & set(kamers)
        buren.discard(kid)
        dt = cv.distanceTransform(1 - km, cv.DIST_L2, 3)
        for b in buren:
            if idx[b] > idx[kid]:
                n_e += 1
                graad[idx[kid]] += 1
                graad[idx[b]] += 1
                scheiding.append(float(dt[lab == b].min()) / R)
    n = len(kamers)
    dichtheid = 2 * n_e / (n * (n - 1)) if n > 1 else 0
    return np.concatenate([[n / 10, n_e / 10], _hist(np.minimum(graad, 5), np.arange(-0.5, 6)), [dichtheid],
                           _hist(scheiding, _logranden(0.004, 0.1, 6)), [0]])


def b8_skelet(m, R, n_kamers):
    sk = cv.ximgproc.thinning(m * 255) > 0
    buren = cv.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32)) - 1
    eind = (sk & (buren == 1)).sum()
    knoop = sk & (buren >= 3)
    seg = sk & ~(cv.dilate(knoop.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    n, lab, stats, _ = cv.connectedComponentsWithStats(seg.astype(np.uint8), connectivity=8)
    lengtes = stats[1:, cv.CC_STAT_AREA] / R
    nk, _ = cv.connectedComponents(knoop.astype(np.uint8), connectivity=8)
    return np.concatenate([[(nk - 1) / 20, eind / 20, n_kamers / 10], _hist(lengtes, _logranden(0.005, 2, 21))])


def b9_thermisch(m, pa, R, lab, kamers):
    pa = (pa > 0).astype(np.uint8) & m
    n, plab, stats, cen = cv.connectedComponentsWithStats(pa, connectivity=8)
    delen = [i for i in range(1, n) if stats[i, cv.CC_STAT_AREA] >= 1e-4 * R * R]
    if not delen:
        return np.zeros(8)
    dt = cv.distanceTransform(pa, cv.DIST_L2, 3)
    breedte = [2 * dt[plab == i].max() / R for i in delen]
    ys, xs = np.nonzero(m)
    c = np.array([xs.mean(), ys.mean()])
    pc = np.mean([cen[i] for i in delen], 0)
    rond = cv.dilate(pa, np.ones((3, 3), np.uint8)) > 0
    hol = sum(1 for kid in kamers if (rond & (lab == kid)).any())
    return np.array([len(delen) / 4, pa.sum() / m.sum(), np.mean(breedte), np.max(breedte), hol / 5,
                     np.hypot(*(pc - c)) / R, 0, 0])


def b10_globaal(m, buiten, gevuld, n_kamers):
    (_, _), (w, h), _ = cv.minAreaRect(buiten)
    asp = max(w, h) / max(min(w, h), 1)
    romp = cv.convexHull(buiten)
    a_romp = cv.contourArea(romp)
    a_gev = float(gevuld.sum())
    p = cv.arcLength(buiten, True)
    n_delen, _ = cv.connectedComponents(m, connectivity=8)
    euler = (n_delen - 1) - n_kamers
    defect = cv.convexityDefects(buiten, cv.convexHull(buiten, returnPoints=False))
    diep = 0 if defect is None else int((np.asarray(defect).reshape(-1, 4)[:, 3] / 256.0 > 0.03 * np.sqrt(a_gev)).sum())
    return np.array([np.log(asp), a_gev / max(a_romp, 1), m.sum() / max(a_romp, 1), p * p / (4 * np.pi * a_gev),
                     euler / 10, n_kamers / 10, cv.arcLength(romp, True) / p, diep / 10,
                     a_gev / max(w * h, 1), m.sum() / a_gev, 0, 0, 0, 0, 0, 0])


def vorm_v1(materiaal: np.ndarray, polyamide: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """(vector van 232, ruwe blokken). materiaal = aluminium + polyamide, polyamide = alleen polyamide."""
    m, buiten, gevuld, R, lab, kamers, stats, edges = basis(materiaal)
    cont, _ = cv.findContours(m, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    pa = polyamide if polyamide is not None else np.zeros_like(m)
    blokken = {
        "B1": b1_fourier(buiten), "B2": b2_wanddikte(m, R), "B3": b3_evenwijdig(edges, R),
        "B4": b4_lengtes(edges, R), "B5": b5_hoeken(edges, R, cont), "B6": b6_kamers(gevuld, lab, kamers, stats, R),
        "B7": b7_kamergraaf(m, lab, kamers, R), "B8": b8_skelet(m, R, len(kamers)),
        "B9": b9_thermisch(m, pa, R, lab, kamers), "B10": b10_globaal(m, buiten, gevuld, len(kamers)),
    }
    delen = []
    for naam, dim, gew in BLOKKEN:
        b = np.asarray(blokken[naam], float)
        assert b.shape == (dim,), (naam, b.shape)
        nrm = np.linalg.norm(b)
        delen.append(gew * (b / nrm if nrm > 0 else b))
    v = np.concatenate(delen)
    return v / (np.linalg.norm(v) + 1e-12), blokken


def kenmerken(materiaal: np.ndarray, polyamide: np.ndarray | None, mm_per_px: float) -> dict:
    """Absolute kenmerken (laag 2) in mm."""
    m, buiten, gevuld, R, lab, kamers, stats, edges = basis(materiaal)
    (_, _), (w, h), _ = cv.minAreaRect(buiten)
    _, d = _skelet_dikte(m)
    pa = 0 if polyamide is None else int(((polyamide > 0) & (m > 0)).sum())
    return {"breedte_mm": max(w, h) * mm_per_px, "hoogte_mm": min(w, h) * mm_per_px,
            "opp_mm2": (m.sum() - pa) * mm_per_px ** 2, "opp_pa_mm2": pa * mm_per_px ** 2,
            "n_kamers": len(kamers), "wand_med_mm": float(np.median(d)) * mm_per_px if len(d) else 0.0}


def afstand(a: np.ndarray, b: np.ndarray) -> float:
    """Cosinusafstand tussen twee genormaliseerde vectoren."""
    return float(1 - a @ b)
