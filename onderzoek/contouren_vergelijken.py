"""Vergelijk voorbewerkingen die objectcontouren zo scherp mogelijk moeten maken.

Elke pijplijn wordt op dezelfde foto toegepast. Daarna wordt uit het resultaat een randkaart
berekend en gemeten hoe "goed" die randen zijn voor contourdetectie. Er is geen ground truth,
dus de metingen zijn indicatoren, geen absolute score: kijk altijd ook naar het overzichtsbeeld.

Gebruik:
    python onderzoek/contouren_vergelijken.py foto.jpg
    python onderzoek/contouren_vergelijken.py foto.jpg --uit resultaten --max-zijde 1600
    python onderzoek/contouren_vergelijken.py --demo          # synthetische testfoto

Uitvoer (in de map --uit, standaard <foto>_contouren/):
    overzicht.png        raster: per pijplijn het gefilterde beeld en de randkaart eronder
    <pijplijn>.png       gefilterd beeld op volle (verkleinde) resolutie
    <pijplijn>_randen.png  Canny-randen van dat beeld
    metingen.csv         tijd en randmetingen per pijplijn

Metingen (per pijplijn):
    tijd_ms        rekentijd van de voorbewerking (beste van 3 runs)
    rand_pct       % pixels dat Canny als rand ziet. Te hoog = ruis/textuur geeft valse randen
    segmenten      aantal losse randstukken (8-connectiviteit)
    gem_lengte     gemiddelde lengte van een randstuk in pixels. Hoger = meer doorlopende contouren
    randcontrast   gemiddelde kleurgradiënt op de randen / mediane gradiënt elders.
                   Hoger = randen steken duidelijker af tegen het binnenste van objecten
    precision, recall, f1   alleen met --demo of --gt: vergelijking met de echte randen,
                   met een tolerantie van --tolerantie pixels (standaard 1)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Callable

import cv2 as cv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fotolab.operations import read_image, write_image  # noqa: E402

Beeld = np.ndarray


# ---------------------------------------------------------------------------
# Losse bouwstenen
# ---------------------------------------------------------------------------

def clahe_l(img: Beeld, clip: float = 2.0, tegels: int = 8) -> Beeld:
    """CLAHE op het L-kanaal van Lab, zodat de kleuren niet verschuiven."""
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    l = cv.createCLAHE(clipLimit=clip, tileGridSize=(tegels, tegels)).apply(l)
    return cv.cvtColor(cv.merge([l, a, b]), cv.COLOR_LAB2BGR)


def bilateraal(img: Beeld) -> Beeld:
    return cv.bilateralFilter(img, 9, 50, 7)


def guided(img: Beeld, straal: int = 8, eps: float = 0.01) -> Beeld:
    """Guided filter met het beeld zelf als gids. eps is relatief t.o.v. 255²."""
    return cv.ximgproc.guidedFilter(img, img, straal, eps * 255 * 255)


def nl_means(img: Beeld) -> Beeld:
    return cv.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)


def anisotroop(img: Beeld) -> Beeld:
    """Perona-Malik: dI/dt = div(g(|grad I|) grad I)."""
    return cv.ximgproc.anisotropicDiffusion(img, 0.1, 20, 10)


def rolling_guidance(img: Beeld) -> Beeld:
    """Verwijdert textuur kleiner dan sigmaSpace, houdt grote objectranden."""
    return cv.ximgproc.rollingGuidanceFilter(img, d=-1, sigmaColor=25, sigmaSpace=3, numOfIter=4)


def mean_shift(img: Beeld) -> Beeld:
    return cv.pyrMeanShiftFiltering(img, 10, 20)


def unsharp(img: Beeld, sigma: float = 1.5, hoeveelheid: float = 0.5) -> Beeld:
    blur = cv.GaussianBlur(img, (0, 0), sigma)
    return cv.addWeighted(img, 1 + hoeveelheid, blur, -hoeveelheid, 0)


def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))


def shock_filter(img: Beeld, iteraties: int = 6, dt: float = 0.25, sigma: float = 1.0) -> Beeld:
    """Shock filter (Osher-Rudin, met Alvarez-Mazorra-regularisatie) op het L-kanaal.

        dL/dt = -sign(L_nn(G_sigma * L)) * |grad L|

    L_nn is de tweede afgeleide in de gradiëntrichting van de gladgemaakte L. Waar die positief is
    (donkere kant van een rand) daalt L, waar negatief (lichte kant) stijgt L. Een vage rand wordt zo
    een trap, zonder de overshoot (halo) van unsharp masking. |grad L| met een minmod-upwindschema,
    stabiel voor dt <= 0.5.
    """
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l = lab[..., 0].astype(np.float32)
    for _ in range(iteraties):
        ls = cv.GaussianBlur(l, (0, 0), sigma)
        lx = cv.Sobel(ls, cv.CV_32F, 1, 0, ksize=3) / 8
        ly = cv.Sobel(ls, cv.CV_32F, 0, 1, ksize=3) / 8
        lxx = cv.Sobel(ls, cv.CV_32F, 2, 0, ksize=3) / 4
        lyy = cv.Sobel(ls, cv.CV_32F, 0, 2, ksize=3) / 4
        lxy = cv.Sobel(ls, cv.CV_32F, 1, 1, ksize=3) / 4
        lnn = (lx * lx * lxx + 2 * lx * ly * lxy + ly * ly * lyy) / (lx * lx + ly * ly + 1e-6)

        p = np.pad(l, 1, mode="edge")
        dxp = p[1:-1, 2:] - l
        dxm = l - p[1:-1, :-2]
        dyp = p[2:, 1:-1] - l
        dym = l - p[:-2, 1:-1]
        grad = np.sqrt(_minmod(dxp, dxm) ** 2 + _minmod(dyp, dym) ** 2)

        l = l - dt * np.sign(lnn) * grad
    lab[..., 0] = np.clip(l, 0, 255).astype(np.uint8)
    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)


def kleurgradient(img: Beeld) -> np.ndarray:
    """Randsterkte via de kleur-structuurtensor (Di Zenzo).

    J = sum_c grad I_c grad I_c^T; de grootste eigenwaarde lambda1 is de sterkte van de
    kleurovergang. Vindt ook randen tussen objecten met gelijke helderheid maar andere kleur.
    Geeft sqrt(lambda1) terug als float32, in grijswaarde-eenheden per pixel.
    """
    f = img.astype(np.float32)
    gx = cv.Sobel(f, cv.CV_32F, 1, 0, ksize=3) / 8
    gy = cv.Sobel(f, cv.CV_32F, 0, 1, ksize=3) / 8
    if gx.ndim == 2:
        gx, gy = gx[..., None], gy[..., None]
    jxx = (gx * gx).sum(2)
    jyy = (gy * gy).sum(2)
    jxy = (gx * gy).sum(2)
    lam1 = 0.5 * (jxx + jyy + np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy))
    return np.sqrt(lam1)


# ---------------------------------------------------------------------------
# Pijplijnen
# ---------------------------------------------------------------------------

def _keten(*stappen: Callable[[Beeld], Beeld]) -> Callable[[Beeld], Beeld]:
    def f(img: Beeld) -> Beeld:
        for s in stappen:
            img = s(img)
        return img
    return f


PIJPLIJNEN: dict[str, Callable[[Beeld], Beeld]] = {
    "origineel": lambda img: img.copy(),
    "clahe": clahe_l,
    "bilateraal": bilateraal,
    "guided": guided,
    "nl_means": nl_means,
    "anisotroop": anisotroop,
    "rolling_guidance": rolling_guidance,
    "mean_shift": mean_shift,
    "unsharp": unsharp,
    "shock": shock_filter,
    # Combinaties: eerst ontruisen, dan pas contrast of verscherping. CLAHE of unsharp op een
    # ruizige foto versterkt de ruis en levert duizenden valse randstukjes op (zie --demo).
    "combi_kwaliteit": _keten(nl_means, rolling_guidance, shock_filter),
    "combi_snel": _keten(bilateraal, shock_filter),
    "combi_belichting": _keten(nl_means, lambda img: clahe_l(img, clip=1.5), shock_filter),
}


# ---------------------------------------------------------------------------
# Metingen
# ---------------------------------------------------------------------------

def canny_auto(img: Beeld) -> np.ndarray:
    """Canny op het kleurbeeld, met drempels die zich aan het beeld aanpassen.

    cv.Canny neemt bij een kleurbeeld per pixel het kanaal met de sterkste gradiënt, dus ook
    rood-groen-overgangen met gelijke helderheid tellen mee. De hoge drempel is de Otsu-drempel op
    de gradiëntgrootte (scheidt 'vlak' van 'rand'), de lage drempel 40 % daarvan.
    """
    f = img.astype(np.float32)
    dx = cv.Sobel(f, cv.CV_32F, 1, 0, ksize=3)
    dy = cv.Sobel(f, cv.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(dx * dx + dy * dy)
    if mag.ndim == 3:
        mag = mag.max(2)
    schaal = 255.0 / (float(mag.max()) + 1e-6)
    t, _ = cv.threshold((mag * schaal).astype(np.uint8), 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    hoog = max(t / schaal, 20.0)
    return cv.Canny(img, 0.4 * hoog, hoog, L2gradient=True)


def f_score(randen: np.ndarray, gt: np.ndarray, tolerantie: float = 1.0) -> tuple[float, float, float]:
    """Precision, recall en F1 van een randkaart t.o.v. referentieranden, met een tolerantie in pixels.

    precision = deel van de gevonden randpixels binnen `tolerantie` van een echte rand
    recall    = deel van de echte randpixels binnen `tolerantie` van een gevonden rand
    (vereenvoudigde versie van de BSDS-maat, zonder één-op-één-koppeling)
    """
    r, g = randen > 0, gt > 0
    if not r.any() or not g.any():
        return 0.0, 0.0, 0.0
    afst_tot_gt = cv.distanceTransform((~g).astype(np.uint8), cv.DIST_L2, 3)
    afst_tot_r = cv.distanceTransform((~r).astype(np.uint8), cv.DIST_L2, 3)
    p = float((afst_tot_gt[r] <= tolerantie).mean())
    rc = float((afst_tot_r[g] <= tolerantie).mean())
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


def meet_randen(img: Beeld, gt: np.ndarray | None = None,
                tolerantie: float = 1.0) -> tuple[dict[str, float], np.ndarray]:
    randen = canny_auto(img)
    op_rand = randen > 0
    n_rand = int(op_rand.sum())
    n_comp, _, stats, _ = cv.connectedComponentsWithStats(randen, connectivity=8)
    segmenten = n_comp - 1
    gem_lengte = float(stats[1:, cv.CC_STAT_AREA].mean()) if segmenten else 0.0

    g = kleurgradient(img)
    elders = np.median(g[~op_rand]) if (~op_rand).any() else 0.0
    randcontrast = float(g[op_rand].mean() / (elders + 1e-3)) if n_rand else 0.0

    m = {
        "rand_pct": 100.0 * n_rand / randen.size,
        "segmenten": float(segmenten),
        "gem_lengte": gem_lengte,
        "randcontrast": randcontrast,
    }
    if gt is not None:
        m["precision"], m["recall"], m["f1"] = f_score(randen, gt, tolerantie)
    return m, randen


def tijd_ms(f: Callable[[Beeld], Beeld], img: Beeld, runs: int = 3) -> tuple[float, Beeld]:
    beste, uit = float("inf"), img
    for _ in range(runs):
        t0 = time.perf_counter()
        uit = f(img)
        beste = min(beste, (time.perf_counter() - t0) * 1000)
    return beste, uit


# ---------------------------------------------------------------------------
# Overzichtsbeeld
# ---------------------------------------------------------------------------

def _label(img: Beeld, tekst: str) -> Beeld:
    img = img.copy()
    schaal = max(0.4, img.shape[1] / 600)
    dikte = max(1, int(round(schaal * 2)))
    (tw, th), _ = cv.getTextSize(tekst, cv.FONT_HERSHEY_SIMPLEX, schaal, dikte)
    cv.rectangle(img, (0, 0), (tw + 10, th + 12), (0, 0, 0), -1)
    cv.putText(img, tekst, (5, th + 6), cv.FONT_HERSHEY_SIMPLEX, schaal, (255, 255, 255), dikte, cv.LINE_AA)
    return img


def overzicht(resultaten: list[tuple[str, Beeld, np.ndarray, dict]], tegel_breedte: int = 360,
              kolommen: int = 4) -> Beeld:
    tegels = []
    for naam, beeld, randen, m in resultaten:
        h, w = beeld.shape[:2]
        th = int(round(h * tegel_breedte / w))
        boven = _label(cv.resize(beeld, (tegel_breedte, th), interpolation=cv.INTER_AREA), naam)
        r = cv.resize(255 - randen, (tegel_breedte, th), interpolation=cv.INTER_AREA)
        score = f"F1 {m['f1']:.2f}" if "f1" in m else f"contrast {m['randcontrast']:.1f}"
        onder = _label(cv.cvtColor(r, cv.COLOR_GRAY2BGR),
                       f"{m['tijd_ms']:.0f} ms | {m['segmenten']:.0f} seg | {score}")
        tegels.append(cv.copyMakeBorder(np.vstack([boven, onder]), 4, 4, 4, 4,
                                        cv.BORDER_CONSTANT, value=(255, 255, 255)))
    leeg = np.full_like(tegels[0], 255)
    while len(tegels) % kolommen:
        tegels.append(leeg)
    rijen = [np.hstack(tegels[i:i + kolommen]) for i in range(0, len(tegels), kolommen)]
    return np.vstack(rijen)


# ---------------------------------------------------------------------------
# Demo en hoofdprogramma
# ---------------------------------------------------------------------------

def demo_beeld(w: int = 800, h: int = 600) -> tuple[Beeld, np.ndarray]:
    """Synthetische foto: objecten die elkaar raken, een schakel die in een andere haakt,
    twee objecten met gelijke helderheid maar andere kleur, plus textuur, blur en ruis.

    Geeft (foto, referentieranden) terug. De referentieranden zijn de grenzen tussen de objecten
    in een labelkaart die met dezelfde tekenopdrachten gemaakt is.
    """
    rng = np.random.default_rng(0)
    img = np.full((h, w, 3), (70, 75, 80), np.uint8)
    lab = np.zeros((h, w), np.uint8)

    def teken(f, kleur, label, *args):
        f(img, *args[:-1], kleur, args[-1])
        f(lab, *args[:-1], label, args[-1])

    teken(cv.circle, (60, 120, 200), 1, (200, 200), 110, -1)           # twee rakende schijven
    teken(cv.circle, (50, 110, 190), 2, (390, 200), 90, -1)
    teken(cv.ellipse, (40, 170, 90), 3, (560, 430), (110, 60), 0, 0, 360, 26)      # in elkaar
    teken(cv.ellipse, (200, 200, 200), 4, (690, 430), (110, 60), 0, 0, 360, 26)    # gehaakte
    teken(cv.ellipse, (40, 170, 90), 3, (560, 430), (110, 60), 0, -40, 40, 26)     # schakels
    teken(cv.rectangle, (90, 140, 90), 5, (80, 380), (250, 540), -1)    # groen en rood,
    teken(cv.rectangle, (80, 90, 175), 6, (250, 380), (420, 540), -1)   # ongeveer even helder

    textuur = rng.normal(0, 1, (h // 4, w // 4)).astype(np.float32)
    textuur = cv.resize(textuur, (w, h), interpolation=cv.INTER_CUBIC)[..., None] * 10
    foto = cv.GaussianBlur(img.astype(np.float32) + textuur, (0, 0), 2.0)
    foto += rng.normal(0, 6, foto.shape)

    k = np.ones((3, 3), np.uint8)
    gt = ((cv.dilate(lab, k) != cv.erode(lab, k)) * 255).astype(np.uint8)
    gt = cv.ximgproc.thinning(gt)
    return np.clip(foto, 0, 255).astype(np.uint8), gt


def lees_gt(pad: str, vorm: tuple[int, int]) -> np.ndarray:
    """Referentieranden uit een zelf getekend beeld: donkere lijnen op een lichte achtergrond."""
    g = cv.cvtColor(read_image(pad), cv.COLOR_BGR2GRAY)
    g = cv.resize(g, (vorm[1], vorm[0]), interpolation=cv.INTER_AREA)
    return cv.ximgproc.thinning(((g < 128) * 255).astype(np.uint8))


def verklein(img: Beeld, max_zijde: int) -> Beeld:
    h, w = img.shape[:2]
    s = max_zijde / max(h, w)
    return cv.resize(img, (int(w * s), int(h * s)), interpolation=cv.INTER_AREA) if s < 1 else img


def vergelijk(img: Beeld, namen: list[str] | None = None, runs: int = 3, gt: np.ndarray | None = None,
              tolerantie: float = 1.0):
    resultaten = []
    for naam in namen or list(PIJPLIJNEN):
        ms, beeld = tijd_ms(PIJPLIJNEN[naam], img, runs)
        m, randen = meet_randen(beeld, gt, tolerantie)
        m = {"tijd_ms": ms, **m}
        resultaten.append((naam, beeld, randen, m))
    return resultaten


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("foto", nargs="?", help="pad naar de foto")
    ap.add_argument("--demo", action="store_true", help="gebruik een synthetische testfoto")
    ap.add_argument("--uit", help="uitvoermap (standaard <foto>_contouren)")
    ap.add_argument("--max-zijde", type=int, default=1600, help="verklein eerst tot deze langste zijde (0 = niet)")
    ap.add_argument("--alleen", nargs="+", choices=list(PIJPLIJNEN), help="alleen deze pijplijnen")
    ap.add_argument("--runs", type=int, default=3, help="aantal tijdmetingen per pijplijn (beste telt)")
    ap.add_argument("--gt", help="zelf getekende referentieranden (donkere lijnen op wit), even groot als de foto; "
                                 "geeft precision/recall/F1")
    ap.add_argument("--tolerantie", type=float, default=1.0, help="afstand in pixels waarbinnen een rand als juist telt")
    args = ap.parse_args(argv)

    gt = None
    if args.demo:
        (img, gt), basis = demo_beeld(), os.path.abspath("demo")
    elif args.foto:
        img, basis = read_image(args.foto), os.path.splitext(os.path.abspath(args.foto))[0]
    else:
        ap.error("geef een foto of --demo")
    if args.max_zijde and not args.demo:
        img = verklein(img, args.max_zijde)
    if args.gt:
        gt = lees_gt(args.gt, img.shape[:2])

    uit = args.uit or basis + "_contouren"
    os.makedirs(uit, exist_ok=True)

    print(f"Beeld {img.shape[1]}x{img.shape[0]}, uitvoer naar {uit}")
    resultaten = vergelijk(img, args.alleen, args.runs, gt, args.tolerantie)

    kop = ["pijplijn", "tijd_ms", "rand_pct", "segmenten", "gem_lengte", "randcontrast"]
    if gt is not None:
        kop += ["precision", "recall", "f1"]
    print(f"{kop[0]:<18}" + "".join(f"{k:>13}" for k in kop[1:]))
    with open(os.path.join(uit, "metingen.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")  # ; en decimale komma: opent zo direct in Excel (nl/be)
        w.writerow(kop)
        for naam, beeld, randen, m in resultaten:
            write_image(os.path.join(uit, f"{naam}.png"), beeld)
            write_image(os.path.join(uit, f"{naam}_randen.png"), 255 - randen)
            w.writerow([naam] + [f"{m[k]:.3f}".replace(".", ",") for k in kop[1:]])
            print(f"{naam:<18}" + "".join(f"{m[k]:>13.2f}" for k in kop[1:]))
    if gt is not None:
        write_image(os.path.join(uit, "referentieranden.png"), 255 - gt)

    write_image(os.path.join(uit, "overzicht.png"), overzicht(resultaten))
    print(f"Overzicht: {os.path.join(uit, 'overzicht.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
