"""Alle methodes uit contouren_vergelijken.py en meerdere_fotos.py op de gesimuleerde profielscène.

    python onderzoek/profielen_testen.py [--uit map] [--seed 0]

Per variant: randen (F1, recall op de contactgrenzen) en segmentatie per profiel (IoU, aantal
correct gescheiden profielen, welke profielen samengevoegd zijn). Uitvoer: opnames.png,
overzicht.png, uitleg.png en metingen.csv.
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
import meerdere_fotos as mf  # noqa: E402
import profielen as pf  # noqa: E402
from fotolab.operations import write_image  # noqa: E402


def naden(beeld: np.ndarray, masker: np.ndarray, k: int = 5, drempel: float = 10.0) -> np.ndarray:
    """Dunne donkere lijnen (contactnaden) binnen het masker: black-hat = sluiting - beeld.

    Een sluiting met een k x k element vult donkere lijnen smaller dan k pixels; de naad tussen twee
    profielen die tegen elkaar staan is 1-2 pixels breed, kamers en strips zijn veel breder.
    """
    g = cv.cvtColor(beeld, cv.COLOR_BGR2GRAY) if beeld.ndim == 3 else beeld
    bh = cv.morphologyEx(g, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_RECT, (k, k)))
    r = ((bh > drempel) & (cv.erode(masker, np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8) * 255
    r = cv.ximgproc.thinning(r)
    n, lab, stats, _ = cv.connectedComponentsWithStats(r, connectivity=8)
    houden = np.zeros(n, bool)
    houden[1:] = stats[1:, cv.CC_STAT_AREA] >= 8  # losse puntjes (ruis, stof) weg
    return (houden[lab] * 255).astype(np.uint8)


def massief_uit_flitsen(flitsen: dict[str, np.ndarray], omgeving: np.ndarray, masker: np.ndarray,
                        drempel: float = 0.5) -> np.ndarray:
    """Massief materiaal = binnen het masker én in geen enkele flitsopname beschaduwd.

    De bodem van een kamer ligt 300 mm dieper en valt bij een flits naast de lens altijd voor een
    deel in de schaduw van de wanden; de kopse kant zelf nooit. Zo zijn een zwarte polyamide strip en
    een donkere kamer, die in één foto even donker zijn, toch van elkaar te onderscheiden.
    """
    o = mf._grijs(omgeving)
    b = [np.clip(mf._grijs(v) - o, 0, None) for v in flitsen.values()]
    imax = np.maximum.reduce(b)
    rmin = np.minimum.reduce([x / (imax + 1e-3) for x in b])
    rmin = cv.GaussianBlur(rmin, (0, 0), 0.7)
    # waar ALLE flitsen beschaduwd zijn, is de verhouding ruis/ruis: zulke pixels zijn nooit massief
    belicht = imax > 0.05 * float(np.percentile(imax, 99.5))
    m = ((rmin > drempel) & belicht & (masker > 0)).astype(np.uint8) * 255
    return cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((2, 2), np.uint8))


def segmenteer_massief(massief: np.ndarray, barriere: np.ndarray, beeld: np.ndarray, erosie: int = 2,
                       min_opp: int = 30) -> np.ndarray:
    """Eén label per profiel als het massieve materiaal bekend is (dunne wanden, veel kamers).

    1. kernen = massief zonder de barrières (naden, bewegingsgrenzen), dan `erosie` keer 3x3 eroderen:
       zo breken contacten op één punt of over een smalle hals; wanden van 8 px blijven bestaan.
    2. elke samenhangende kern is een profiel; watershed binnen het massief wijst de rest toe.
    """
    k = np.ones((3, 3), np.uint8)
    kern = ((massief > 0) & (cv.dilate(barriere, k) == 0)).astype(np.uint8)
    kern = cv.erode(kern, k, iterations=erosie)
    n, lab, stats, _ = cv.connectedComponentsWithStats(kern, connectivity=4)
    markers = np.zeros(lab.shape, np.int32)
    nr = 1
    for i in range(1, n):
        if stats[i, cv.CC_STAT_AREA] >= min_opp:
            nr += 1
            markers[lab == i] = nr
    markers[massief == 0] = 1
    ws = cv.watershed(beeld.copy(), markers)
    ws[(ws < 0) | (massief == 0)] = 1
    return (ws - 1).astype(np.int32)


def profiel_score(segm: np.ndarray, label: np.ndarray, tol: int = 2) -> dict[str, float]:
    """Score per profiel, tolerant voor de dunne wanden (8 px): 1 px verschil op een wand van 8 px
    kost al 25 % IoU. Een profiel telt als correct gescheiden als >= 90 % van het profiel binnen `tol`
    pixels van zijn beste segment ligt en >= 90 % van dat segment binnen `tol` pixels van het profiel."""
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    ious, goed, wie = [], 0, []
    for i in range(1, int(label.max()) + 1):
        g = label == i
        kand = np.unique(segm[g])
        kand = kand[kand > 0]
        if not kand.size:
            ious.append(0.0)
            continue
        best = max(kand, key=lambda q: (g & (segm == q)).sum())
        sg = segm == best
        ious.append(float((g & sg).sum() / (g | sg).sum()))
        rec = (g & (cv.dilate(sg.astype(np.uint8), k) > 0)).sum() / g.sum()
        prec = (sg & (cv.dilate(g.astype(np.uint8), k) > 0)).sum() / sg.sum()
        if rec >= 0.9 and prec >= 0.9:
            goed += 1
            wie.append(i)
    return {"gem_iou": float(np.mean(ious)), "gescheiden": float(goed), "objecten": float(len(ious)), "correct": wie}


def kleur_vol(segm: np.ndarray) -> np.ndarray:
    """Elk segment in een eigen, volle kleur op zwart (leesbaar bij dunne wanden)."""
    palet = np.array(pf.KLEUREN[1:] * 8, np.uint8)
    uit = np.zeros(segm.shape + (3,), np.uint8)
    for j, s in enumerate(v for v in np.unique(segm) if v > 0):
        uit[segm == s] = palet[j % len(palet)]
    return uit


def samengevoegd(segm: np.ndarray, label: np.ndarray, namen: list[str]) -> list[str]:
    """Welke profielen in hetzelfde segment terechtkomen (beste overlap per profiel)."""
    beste = {}
    for i in range(1, len(namen) + 1):
        s = segm[label == i]
        s = s[s > 0]
        beste[i] = int(np.bincount(s).argmax()) if s.size else 0
    groepen = {}
    for i, s in beste.items():
        if s:
            groepen.setdefault(s, []).append(namen[i - 1])
    return [" + ".join(g) for g in groepen.values() if len(g) > 1]


def testen(uit: str, seed: int = 0, stil: bool = False) -> list[dict]:
    os.makedirs(uit, exist_ok=True)
    sc = pf.bouw_scene(seed=seed)
    label = sc.label
    gt_rand, gt_contact = pf.referentie(label)
    z = 100 * seed

    # opnames
    frontaal = pf.render(sc, "frontaal", seed=z + 1)
    leeg = pf.render(sc, "frontaal", leeg=True, seed=z + 2)
    omgeving = pf.render(sc, None, seed=z + 3)
    flits = {k: pf.render(sc, k, 85, seed=z + 10 + i) for i, k in enumerate(pf.RICHTINGEN)}
    lampen = {k: pf.render(sc, k, 45, seed=z + 20 + i) for i, k in enumerate(pf.RICHTINGEN)}
    idx = {n: i + 1 for i, n in enumerate(sc.namen)}
    tik = {idx["vleugel"]: (1.5, -1.0), idx["glaslat"]: (1.5, -1.0),  # glaslat zit vast in de vleugel
           idx["koker"]: (2.5, 1.5), idx["hoekprofiel"]: (2.0, 0.0), idx["dorpel"]: (-1.0, 2.0)}
    na = pf.render(pf.verschuif_profielen(sc, tik), "frontaal", seed=z + 4)

    t: dict[str, float] = {}

    def tijd(naam, f, *a, **kw):
        t0 = time.perf_counter()
        r = f(*a, **kw)
        t[naam] = time.perf_counter() - t0
        return r

    r_foto = tijd("1 foto", lambda: cvg.canny_auto(cvg.PIJPLIJNEN["combi_snel"](frontaal)))
    masker = tijd("lege werkbank", mf.achtergrond_masker, leeg, frontaal, 200, 0)
    r_mf, _ = tijd("multi-flash 85", mf.multiflash, flits, omgeving)
    vast = tijd("massief (lampen 45)", massief_uit_flitsen, lampen, omgeving, masker)
    r_naad = tijd("naden", naden, frontaal, vast)
    nrm, rho = tijd("fotostereo", mf.fotostereo, lampen, 45, omgeving)
    r_ps = mf.normaalranden(nrm, rho)
    band, _ = tijd("beweging", mf.beweging, frontaal, na, masker)
    r_bw = cv.ximgproc.thinning(band)

    def rand_van(m):
        return cv.ximgproc.thinning(cv.morphologyEx(m, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))

    # opnames per variant: frontaal, leeg, omgeving, 4 flitsen (85), 4 lampen (45), na tikje
    varianten = [
        # naam, foto's, randen voor meting, barrière voor segmentatie, masker, sluit (0 = massief-methode)
        ("1 foto (combi_snel)", 1, r_foto, r_foto, None, 3),
        ("1 foto + lege werkbank", 2, r_foto | rand_van(masker), r_foto, masker, 3),
        ("multi-flash 85° + leeg", 7, r_mf | rand_van(masker), r_mf, masker, 3),
        ("fotostereo 45° + leeg", 7, r_ps | rand_van(masker), r_ps, masker, 3),
        ("lampen 45° (massief) + leeg", 7, rand_van(vast), np.zeros_like(vast), vast, 0),
        ("lampen 45° + leeg + naden", 7, rand_van(vast) | r_naad, r_naad, vast, 0),
        ("beweging + leeg", 3, r_bw | rand_van(masker), band, masker, 1),
        ("lampen 45° + naden + beweging", 8, rand_van(vast) | r_naad | r_bw, r_naad | band, vast, 0),
    ]
    fg = label > 0
    iou = lambda m: float((fg & (m > 0)).sum() / (fg | (m > 0)).sum())  # noqa: E731
    resultaten, tegels, segmentaties = [], [], {}
    for naam, n_op, randen, barriere, msk, sluit in varianten:
        p, rc, f1 = cvg.f_score(randen, gt_rand, 1.5)
        _, rc_c, _ = cvg.f_score(randen, gt_contact, 1.5)
        if sluit == 0:  # massief materiaal bekend: kernen + erosie
            segm = segmenteer_massief(msk, barriere, frontaal)
        else:
            segm = mf.segmenteer(msk, barriere, frontaal, min_opp=60, sluit=sluit)
        s = profiel_score(segm, label)
        samen = samengevoegd(segm, label, sc.namen)
        correct = ", ".join(sc.namen[i - 1] for i in s.pop("correct")) or "-"
        rij = {"variant": naam, "fotos": n_op, "f1": f1, "recall_contact": rc_c, **s,
               "correct": correct, "samengevoegd": "; ".join(samen) or "-"}
        resultaten.append(rij)
        segmentaties[naam] = segm
        tegels.append((f"{naam}: F1 {f1:.2f}, contact {rc_c:.2f}", cv.cvtColor(255 - randen, cv.COLOR_GRAY2BGR)))
        tegels.append((f"{int(s['gescheiden'])}/{int(s['objecten'])} profielen, IoU {s['gem_iou']:.2f}",
                       mf.kleur_segmenten(segm, frontaal)))

    write_image(os.path.join(uit, "uitleg.png"), pf.uitleg_beeld(frontaal, label, sc.namen))
    write_image(os.path.join(uit, "opnames.png"), mf._raster([
        ("ringflits (frontaal)", frontaal), ("lege werkbank", leeg), ("alleen omgevingslicht", omgeving),
        ("na tikje", na), ("flits links 85°", flits["links"]), ("flits boven 85°", flits["boven"]),
        ("lamp links 45°", lampen["links"]), ("lamp boven 45°", lampen["boven"])], 4, 480))
    write_image(os.path.join(uit, "overzicht.png"), mf._raster(tegels, 4, 480))
    write_image(os.path.join(uit, "massief_en_naden.png"), mf._raster([
        ("masker lege werkbank", cv.cvtColor(masker, cv.COLOR_GRAY2BGR)),
        ("massief (nooit in de schaduw, 45°)", cv.cvtColor(vast, cv.COLOR_GRAY2BGR)),
        ("gevonden naden", cv.cvtColor(255 - r_naad, cv.COLOR_GRAY2BGR)),
        ("echte contactgrenzen", cv.cvtColor(255 - gt_contact, cv.COLOR_GRAY2BGR))], 4, 480))
    beste = max(resultaten, key=lambda r: (r["gescheiden"], r["gem_iou"]))
    write_image(os.path.join(uit, "segmentatie_beste.png"), mf._raster([
        ("echte profielen", kleur_vol(label)),
        (f"{beste['variant']}: {int(beste['gescheiden'])}/8", kleur_vol(segmentaties[beste["variant"]])),
        ("1 foto (combi_snel)", kleur_vol(segmentaties["1 foto (combi_snel)"]))], 3, 640))
    with open(os.path.join(uit, "metingen.csv"), "w", newline="", encoding="utf-8") as fh:
        kop = list(resultaten[0])
        w = csv.writer(fh, delimiter=";")
        w.writerow(kop)
        for r in resultaten:
            w.writerow([f"{r[k]:.3f}".replace(".", ",") if isinstance(r[k], float) else r[k] for k in kop])

    extra = {"masker_iou": iou(masker), "massief_iou": iou(vast)}
    for r in resultaten:
        r.update(extra)
    if not stil:
        print(f"Masker lege werkbank: IoU {extra['masker_iou']:.3f} met het echte materiaal (kamers mee); "
              f"massief uit lampen 45°: IoU {extra['massief_iou']:.3f}")
        print("Rekentijd (s, 1600x1200): " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()))
        print(f"{'variant':<32}{'foto''s':>6}{'F1':>6}{'contact':>9}{'IoU':>6}{'gescheiden':>12}")
        for r in resultaten:
            print(f"{r['variant']:<32}{r['fotos']:>6}{r['f1']:>6.2f}{r['recall_contact']:>9.2f}{r['gem_iou']:>6.2f}"
                  f"{int(r['gescheiden']):>9}/{int(r['objecten'])}")
            print(f"    correct: {r['correct']}   samengevoegd: {r['samengevoegd']}")
    return resultaten


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uit", default=os.path.abspath("demo_profielen"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    testen(a.uit, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
