"""Alle beeldbewerkingen van de app, met hun instelbare parameters.

Elke bewerking krijgt een BGR-beeld (uint8, 3 kanalen) en geeft een BGR-beeld terug,
eventueel samen met een infotekst. De interface bouwt de knoppen en schuifregelaars
automatisch op uit de lijst OPERATIONS onderaan dit bestand.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2 as cv
import numpy as np


class UserError(Exception):
    """Fout die als begrijpelijke melding aan de gebruiker getoond wordt."""


# --------------------------------------------------------------------------- #
# Beschrijving van parameters en bewerkingen
# --------------------------------------------------------------------------- #
@dataclass
class Param:
    key: str
    label: str
    kind: str  # "int", "float", "choice", "bool", "file"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    odd: bool = False  # alleen oneven gehele waarden (kernelgroottes)
    help: str = ""

    def coerce(self, value: Any) -> Any:
        """Zet een waarde uit de interface om naar een geldige waarde."""
        if self.kind == "int":
            v = int(round(float(value)))
            if self.min is not None:
                v = max(v, int(self.min))
            if self.max is not None:
                v = min(v, int(self.max))
            if self.odd and v % 2 == 0:
                v = v + 1 if (self.max is None or v + 1 <= self.max) else v - 1
            return v
        if self.kind == "float":
            v = float(value)
            if self.min is not None:
                v = max(v, float(self.min))
            if self.max is not None:
                v = min(v, float(self.max))
            return v
        if self.kind == "bool":
            return bool(value)
        if self.kind == "choice":
            v = str(value)
            if self.choices and v not in self.choices:
                return self.default
            return v
        return "" if value is None else str(value)  # file


@dataclass
class Result:
    image: np.ndarray
    info: str = ""


@dataclass
class Operation:
    key: str
    name: str
    category: str
    func: Callable[..., Any]
    params: list[Param] = field(default_factory=list)
    description: str = ""
    opencv: str = ""  # gebruikte OpenCV-functie(s), voor weergave
    check: Callable[[], str | None] | None = None  # geeft reden terug als niet beschikbaar

    def defaults(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params}

    def coerce(self, values: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for p in self.params:
            out[p.key] = p.coerce(values.get(p.key, p.default))
        return out

    def unavailable_reason(self) -> str | None:
        return self.check() if self.check else None

    def run(self, image: np.ndarray, values: dict[str, Any] | None = None) -> Result:
        reason = self.unavailable_reason()
        if reason:
            raise UserError(reason)
        params = self.coerce(values or {})
        out = self.func(to_bgr(image), **params)
        info = ""
        if isinstance(out, tuple):
            out, info = out
        return Result(to_bgr(out), info)


# --------------------------------------------------------------------------- #
# Hulpfuncties
# --------------------------------------------------------------------------- #
def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv.cvtColor(img, cv.COLOR_BGRA2BGR)
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img


def u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x), 0, 255).astype(np.uint8)


def normalize_u8(x: np.ndarray) -> np.ndarray:
    return cv.normalize(np.abs(x), None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)


def kleur(i: int) -> tuple[int, int, int]:
    """Goed onderscheidbare kleur nummer i (BGR)."""
    hue = int((30 + i * 47) % 180)  # start bij geel/groen, goed zichtbaar op de meeste foto's
    c = cv.cvtColor(np.uint8([[[hue, 220, 255]]]), cv.COLOR_HSV2BGR)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


def lijndikte(img: np.ndarray, basis: int) -> int:
    """Lijndikte die meeschaalt met de beeldgrootte."""
    return max(1, int(round(basis * max(img.shape[:2]) / 1200)))


def _xphoto_bm3d_check() -> str | None:
    try:
        cv.xphoto.bm3dDenoising(np.zeros((16, 16), np.uint8), h=10)
        return None
    except AttributeError:
        return "BM3D vereist opencv-contrib-python."
    except cv.error:
        return ("BM3D is niet beschikbaar in de standaard pip-versie van OpenCV "
                "(het is een 'nonfree'-algoritme; vereist een eigen build met OPENCV_ENABLE_NONFREE).")


def _contrib_check(attr: str) -> Callable[[], str | None]:
    def check() -> str | None:
        return None if hasattr(cv, attr) else f"Module cv.{attr} ontbreekt: installeer opencv-contrib-python."
    return check


# --------------------------------------------------------------------------- #
# 1. Belichting en contrast
# --------------------------------------------------------------------------- #
def helderheid_contrast(img, alpha, beta):
    return cv.convertScaleAbs(img, alpha=alpha, beta=beta)


def gamma(img, gamma):
    tabel = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    return cv.LUT(img, tabel)


def histogram_egalisatie(img, kanaal):
    if kanaal == "Elk kleurkanaal apart":
        return cv.merge([cv.equalizeHist(c) for c in cv.split(img)])
    ycc = cv.cvtColor(img, cv.COLOR_BGR2YCrCb)
    y, cr, cb = cv.split(ycc)
    return cv.cvtColor(cv.merge((cv.equalizeHist(y), cr, cb)), cv.COLOR_YCrCb2BGR)


def clahe(img, clip, tegels):
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    c = cv.createCLAHE(clipLimit=clip, tileGridSize=(tegels, tegels))
    return cv.cvtColor(cv.merge((c.apply(l), a, b)), cv.COLOR_LAB2BGR)


def normaliseren(img, minimum, maximum, per_kanaal):
    lo, hi = min(minimum, maximum), max(minimum, maximum)
    if per_kanaal:
        return cv.merge([cv.normalize(c, None, lo, hi, cv.NORM_MINMAX) for c in cv.split(img)])
    return cv.normalize(img, None, lo, hi, cv.NORM_MINMAX)


# --------------------------------------------------------------------------- #
# 2. Kleur
# --------------------------------------------------------------------------- #
def witbalans(img, methode, verzadigingsdrempel, p):
    if methode == "Simple":
        wb = cv.xphoto.createSimpleWB()
        wb.setP(p)
    elif methode == "Grayworld":
        wb = cv.xphoto.createGrayworldWB()
        wb.setSaturationThreshold(verzadigingsdrempel)
    else:
        wb = cv.xphoto.createLearningBasedWB()
        wb.setSaturationThreshold(verzadigingsdrempel)
    return wb.balanceWhite(img)


def verzadiging(img, factor):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2BGR)


def kleurruimte(img, weergave):
    if weergave == "Grijswaarden":
        return to_gray(img)
    if weergave.startswith("LAB"):
        lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
        idx = {"LAB: L (helderheid)": 0, "LAB: A (groen-rood)": 1, "LAB: B (blauw-geel)": 2}[weergave]
        return lab[..., idx]
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    idx = {"HSV: H (tint)": 0, "HSV: S (verzadiging)": 1, "HSV: V (waarde)": 2}[weergave]
    kan = hsv[..., idx]
    return normalize_u8(kan.astype(np.float32)) if idx == 0 else kan


# --------------------------------------------------------------------------- #
# 3. Ruis verwijderen
# --------------------------------------------------------------------------- #
def gemiddelde_blur(img, grootte):
    return cv.blur(img, (grootte, grootte))


def gaussian_blur(img, grootte, sigma):
    return cv.GaussianBlur(img, (grootte, grootte), sigma)


def median_blur(img, grootte):
    return cv.medianBlur(img, grootte)


def bilateraal(img, d, sigma_kleur, sigma_ruimte):
    return cv.bilateralFilter(img, d, sigma_kleur, sigma_ruimte)


def nl_means(img, h, h_kleur, template, zoekvenster):
    return cv.fastNlMeansDenoisingColored(img, None, h, h_kleur, template, zoekvenster)


def bm3d(img, h):
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    l = cv.xphoto.bm3dDenoising(l, h=h)
    return cv.cvtColor(cv.merge((l, a, b)), cv.COLOR_LAB2BGR)


def guided(img, straal, eps):
    return cv.ximgproc.guidedFilter(img, img, straal, eps)


def anisotroop(img, alpha, k, iteraties):
    return cv.ximgproc.anisotropicDiffusion(img, alpha, k, iteraties)


# --------------------------------------------------------------------------- #
# 4. Scherpte en detail
# --------------------------------------------------------------------------- #
def unsharp(img, sigma, hoeveelheid):
    vaag = cv.GaussianBlur(img, (0, 0), sigma)
    return cv.addWeighted(img, 1 + hoeveelheid, vaag, -hoeveelheid, 0)


def kernel_verscherpen(img, sterkte):
    s = sterkte
    kernel = np.array([[0, -s, 0], [-s, 1 + 4 * s, -s], [0, -s, 0]], dtype=np.float32)
    return cv.filter2D(img, -1, kernel)


def detail_versterken(img, sigma_s, sigma_r):
    return cv.detailEnhance(img, sigma_s=sigma_s, sigma_r=sigma_r)


def randbehoudend(img, filter, sigma_s, sigma_r):
    flags = cv.RECURS_FILTER if filter.startswith("Recursief") else cv.NORMCONV_FILTER
    return cv.edgePreservingFilter(img, flags=flags, sigma_s=sigma_s, sigma_r=sigma_r)


# --------------------------------------------------------------------------- #
# 5. Grootte, herstel en HDR
# --------------------------------------------------------------------------- #
INTERPOLATIES = {
    "NEAREST": cv.INTER_NEAREST, "LINEAR": cv.INTER_LINEAR, "CUBIC": cv.INTER_CUBIC,
    "AREA": cv.INTER_AREA, "LANCZOS4": cv.INTER_LANCZOS4,
}


def schalen(img, schaal, interpolatie):
    h, w = img.shape[:2]
    nw, nh = max(1, int(round(w * schaal))), max(1, int(round(h * schaal)))
    out = cv.resize(img, (nw, nh), interpolation=INTERPOLATIES[interpolatie])
    return out, f"Nieuwe grootte: {nw} × {nh} px"


def piramide(img, richting, stappen):
    out = img
    for _ in range(stappen):
        if richting == "pyrDown (verkleinen)":
            if min(out.shape[:2]) < 4:
                break
            out = cv.pyrDown(out)
        else:
            if max(out.shape[:2]) > 8000:
                raise UserError("Beeld wordt te groot (> 8000 px).")
            out = cv.pyrUp(out)
    return out, f"Nieuwe grootte: {out.shape[1]} × {out.shape[0]} px"


_SR_CACHE: dict[tuple[str, str, int], Any] = {}


def super_resolutie(img, model, factor, modelbestand):
    if not modelbestand or not os.path.isfile(modelbestand):
        raise UserError("Kies eerst een modelbestand (.pb), bv. ESPCN_x4.pb. "
                        "Modellen staan in de opencv_contrib-repository (modules/dnn_superres).")
    f = int(factor)
    key = (modelbestand, model, f)
    sr = _SR_CACHE.get(key)
    if sr is None:
        sr = cv.dnn_superres.DnnSuperResImpl_create()
        try:
            sr.readModel(modelbestand)
            sr.setModel(model, f)
        except cv.error as e:
            raise UserError(f"Model kon niet geladen worden: controleer model en factor ({e}).") from e
        _SR_CACHE[key] = sr
    out = sr.upsample(img)
    return out, f"Nieuwe grootte: {out.shape[1]} × {out.shape[0]} px"


def inpainten(img, maskerbron, drempel, vergroting, straal, methode, toon_masker):
    grijs = to_gray(img)
    if maskerbron.startswith("Heldere"):
        masker = (grijs >= drempel).astype(np.uint8) * 255
    else:
        masker = (grijs <= drempel).astype(np.uint8) * 255
    if vergroting > 0:
        masker = cv.dilate(masker, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * vergroting + 1,) * 2))
    flag = cv.INPAINT_TELEA if methode == "TELEA" else cv.INPAINT_NS
    out = cv.inpaint(img, masker, straal, flag)
    if toon_masker:
        rood = out.copy()
        rood[masker > 0] = (0, 0, 255)
        out = cv.addWeighted(out, 0.5, rood, 0.5, 0)
    aandeel = 100.0 * np.count_nonzero(masker) / masker.size
    return out, f"Hersteld gebied (masker): {aandeel:.2f}% van het beeld"


def _lineair(img):
    return (img.astype(np.float32) / 255.0) ** 2.2


def _srgb(lin):
    return u8(np.clip(lin, 0, 1) ** (1 / 2.2) * 255)


def exposure_fusion(img, stops, contrast, verzadiging, belichting):
    lin = _lineair(img)
    reeks = [_srgb(lin * 2 ** -stops), img, _srgb(lin * 2 ** stops)]
    merge = cv.createMergeMertens(contrast, verzadiging, belichting)
    fusie = merge.process(reeks)
    return u8(fusie * 255), ("Pseudo-HDR: drie belichtingen (−, 0, +) afgeleid uit één foto en "
                            "samengevoegd met Mertens. Met echte belichtingsreeksen is het resultaat beter.")


def tonemapping(img, operator, gamma, verzadiging, intensiteit):
    hdr = _lineair(img)
    if operator == "Gamma (createTonemap)":
        tm = cv.createTonemap(gamma)
    elif operator == "Drago":
        tm = cv.createTonemapDrago(gamma, verzadiging)
    elif operator == "Reinhard":
        tm = cv.createTonemapReinhard(gamma, intensiteit, 0, 0)
    else:
        tm = cv.createTonemapMantiuk(gamma, 0.7, verzadiging)
    return u8(tm.process(hdr) * 255)


def jpeg_kwaliteit(img, kwaliteit):
    ok, buf = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, kwaliteit])
    if not ok:
        raise UserError("JPEG-codering mislukt.")
    out = cv.imdecode(buf, cv.IMREAD_COLOR)
    return out, f"JPEG-bestandsgrootte bij kwaliteit {kwaliteit}: {len(buf) / 1024:.0f} kB"


# --------------------------------------------------------------------------- #
# 6. Contouren – voorbewerking
# --------------------------------------------------------------------------- #
DREMPELTYPES = {
    "BINARY": cv.THRESH_BINARY, "BINARY_INV": cv.THRESH_BINARY_INV, "TRUNC": cv.THRESH_TRUNC,
    "TOZERO": cv.THRESH_TOZERO, "TOZERO_INV": cv.THRESH_TOZERO_INV,
}


def drempel(img, waarde, type, otsu):
    flag = DREMPELTYPES[type] | (cv.THRESH_OTSU if otsu else 0)
    t, out = cv.threshold(to_gray(img), waarde, 255, flag)
    return out, f"Gebruikte drempel: {t:.0f}"


def adaptieve_drempel(img, methode, blokgrootte, c, omkeren):
    m = cv.ADAPTIVE_THRESH_MEAN_C if methode == "MEAN_C" else cv.ADAPTIVE_THRESH_GAUSSIAN_C
    t = cv.THRESH_BINARY_INV if omkeren else cv.THRESH_BINARY
    return cv.adaptiveThreshold(to_gray(img), 255, m, t, blokgrootte, c)


def canny(img, drempel1, drempel2, apertuur, l2):
    return cv.Canny(to_gray(img), drempel1, drempel2, apertureSize=int(apertuur), L2gradient=l2)


def _richting_gradient(gx, gy, richting):
    if richting == "x":
        return normalize_u8(gx)
    if richting == "y":
        return normalize_u8(gy)
    return normalize_u8(cv.magnitude(gx, gy))


def sobel(img, richting, kernel):
    g = to_gray(img).astype(np.float32)
    k = int(kernel)
    return _richting_gradient(cv.Sobel(g, cv.CV_32F, 1, 0, ksize=k), cv.Sobel(g, cv.CV_32F, 0, 1, ksize=k), richting)


def scharr(img, richting):
    g = to_gray(img).astype(np.float32)
    return _richting_gradient(cv.Scharr(g, cv.CV_32F, 1, 0), cv.Scharr(g, cv.CV_32F, 0, 1), richting)


def laplaciaan(img, kernel):
    lap = cv.Laplacian(to_gray(img), cv.CV_32F, ksize=int(kernel))
    return normalize_u8(lap), f"Scherpte (variantie Laplaciaan, ksize={kernel}): {lap.var():.1f}"


MORF_BEWERKINGEN = {
    "Open": cv.MORPH_OPEN, "Close": cv.MORPH_CLOSE, "Gradient": cv.MORPH_GRADIENT,
    "TopHat": cv.MORPH_TOPHAT, "BlackHat": cv.MORPH_BLACKHAT,
}
MORF_VORMEN = {"Rechthoek": cv.MORPH_RECT, "Ellips": cv.MORPH_ELLIPSE, "Kruis": cv.MORPH_CROSS}


def morfologie(img, bewerking, vorm, grootte, iteraties, invoer):
    if invoer == "Binair (Otsu)":
        _, bron = cv.threshold(to_gray(img), 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    elif invoer == "Grijswaarden":
        bron = to_gray(img)
    else:
        bron = img
    kernel = cv.getStructuringElement(MORF_VORMEN[vorm], (grootte, grootte))
    if bewerking == "Dilate (cv.dilate)":
        return cv.dilate(bron, kernel, iterations=iteraties)
    if bewerking == "Erode (cv.erode)":
        return cv.erode(bron, kernel, iterations=iteraties)
    return cv.morphologyEx(bron, MORF_BEWERKINGEN[bewerking], kernel, iterations=iteraties)


# --------------------------------------------------------------------------- #
# 7. Contouren – vinden en analyseren
# --------------------------------------------------------------------------- #
BINARISATIES = ["Otsu", "Otsu (omgekeerd)", "Vaste drempel", "Vaste drempel (omgekeerd)",
                "Adaptief", "Adaptief (omgekeerd)", "Canny"]


def _bin_params() -> list[Param]:
    return [
        Param("binarisatie", "Binarisatie", "choice", "Otsu", choices=BINARISATIES,
              help="Hoe de foto naar zwart-wit gaat voordat contouren gezocht worden. "
                   "Kies 'omgekeerd' als de objecten donker zijn op een lichte achtergrond."),
        Param("vervagen", "Eerst vervagen (ruis weg)", "bool", True),
        Param("drempelwaarde", "Drempel (vaste drempel)", "int", 127, 0, 255, 1),
        Param("blok", "Blokgrootte (adaptief)", "int", 31, 3, 151, 2, odd=True),
        Param("canny1", "Canny drempel 1", "int", 50, 0, 500, 1),
        Param("canny2", "Canny drempel 2", "int", 150, 0, 500, 1),
        Param("min_opp", "Minimale oppervlakte (px²)", "int", 100, 0, 50000, 10),
    ]


def binariseren(img, binarisatie, vervagen, drempelwaarde, blok, canny1, canny2) -> np.ndarray:
    g = to_gray(img)
    if vervagen:
        g = cv.GaussianBlur(g, (5, 5), 0)
    inv = binarisatie.endswith("(omgekeerd)")
    t = cv.THRESH_BINARY_INV if inv else cv.THRESH_BINARY
    if binarisatie.startswith("Otsu"):
        _, b = cv.threshold(g, 0, 255, t + cv.THRESH_OTSU)
    elif binarisatie.startswith("Vaste"):
        _, b = cv.threshold(g, drempelwaarde, 255, t)
    elif binarisatie.startswith("Adaptief"):
        b = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, t, blok, 2)
    else:
        b = cv.Canny(g, canny1, canny2)
        b = cv.dilate(b, np.ones((3, 3), np.uint8))  # randen sluiten
    return b


RETR = {"EXTERNAL": cv.RETR_EXTERNAL, "LIST": cv.RETR_LIST, "TREE": cv.RETR_TREE, "CCOMP": cv.RETR_CCOMP}


def _contouren(img, p: dict, modus="EXTERNAL", benadering=cv.CHAIN_APPROX_SIMPLE):
    b = binariseren(img, p["binarisatie"], p["vervagen"], p["drempelwaarde"], p["blok"], p["canny1"], p["canny2"])
    cs, hier = cv.findContours(b, RETR[modus], benadering)
    cs = [c for c in cs if cv.contourArea(c) >= p["min_opp"]]
    cs.sort(key=cv.contourArea, reverse=True)
    return cs, b


def _achtergrond(img, b, keuze):
    if keuze == "Zwart":
        return np.zeros_like(img)
    if keuze == "Binair beeld":
        return cv.cvtColor(b, cv.COLOR_GRAY2BGR)
    if keuze == "Foto (gedimd)":
        return (img * 0.45).astype(np.uint8)
    return img.copy()


def contouren_tekenen(img, modus, benadering, dikte, achtergrond, **bin_kw):
    approx = cv.CHAIN_APPROX_SIMPLE if benadering == "SIMPLE" else cv.CHAIN_APPROX_NONE
    cs, b = _contouren(img, bin_kw, modus, approx)
    out = _achtergrond(img, b, achtergrond)
    t = lijndikte(img, dikte)
    for i, c in enumerate(cs):
        cv.drawContours(out, [c], -1, kleur(i), t)
    info = f"Aantal contouren: {len(cs)}"
    if cs:
        info += f"\nGrootste oppervlakte: {cv.contourArea(cs[0]):.0f} px²"
        info += f"\nPunten in grootste contour: {len(cs[0])}"
    return out, info


VORM_WEERGAVEN = [
    "approxPolyDP (veelhoek)", "boundingRect", "minAreaRect", "minEnclosingCircle", "fitEllipse",
    "convexHull", "convexityDefects", "Zwaartepunt + Hu-momenten (moments)",
]


def vormanalyse(img, weergave, epsilon, defect_diepte, achtergrond, **bin_kw):
    cs, b = _contouren(img, bin_kw)
    out = _achtergrond(img, b, achtergrond)
    t = lijndikte(img, 2)
    regels = [f"Aantal contouren: {len(cs)}", "", "nr | oppervlakte | omtrek | convex | hoekpunten"]
    for i, c in enumerate(cs):
        col = kleur(i)
        omtrek = cv.arcLength(c, True)
        veelhoek = cv.approxPolyDP(c, epsilon / 100.0 * omtrek, True)
        if i < 25:
            regels.append(f"{i + 1:>2} | {cv.contourArea(c):>10.0f} | {omtrek:>6.0f} | "
                          f"{'ja ' if cv.isContourConvex(veelhoek) else 'nee'}    | {len(veelhoek)}")
        if weergave.startswith("approxPolyDP"):
            cv.drawContours(out, [veelhoek], -1, col, t)
            for pt in veelhoek.reshape(-1, 2):
                cv.circle(out, (int(pt[0]), int(pt[1])), t + 2, col, -1)
        elif weergave == "boundingRect":
            x, y, w, h = cv.boundingRect(c)
            cv.rectangle(out, (x, y), (x + w, y + h), col, t)
        elif weergave == "minAreaRect":
            box = cv.boxPoints(cv.minAreaRect(c)).astype(np.int32)
            cv.drawContours(out, [box], -1, col, t)
        elif weergave == "minEnclosingCircle":
            (x, y), r = cv.minEnclosingCircle(c)
            cv.circle(out, (int(x), int(y)), int(r), col, t)
        elif weergave == "fitEllipse":
            if len(c) >= 5:
                cv.ellipse(out, cv.fitEllipse(c), col, t)
        elif weergave == "convexHull":
            cv.drawContours(out, [c], -1, (128, 128, 128), max(1, t // 2))
            cv.drawContours(out, [cv.convexHull(c)], -1, col, t)
        elif weergave == "convexityDefects":
            cv.drawContours(out, [c], -1, col, t)
            try:
                hull = cv.convexHull(c, returnPoints=False)
                defecten = cv.convexityDefects(c, hull) if hull is not None and len(hull) > 3 else None
            except cv.error:
                defecten = None
            if defecten is not None:
                for s, e, f, d in defecten.reshape(-1, 4):
                    if d / 256.0 >= defect_diepte:
                        cv.line(out, tuple(map(int, c[s][0])), tuple(map(int, c[e][0])), (0, 255, 255), t)
                        cv.circle(out, tuple(map(int, c[f][0])), t + 3, (0, 0, 255), -1)
        else:
            m = cv.moments(c)
            if m["m00"]:
                cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
                cv.drawContours(out, [c], -1, col, t)
                cv.drawMarker(out, (cx, cy), (0, 0, 255), cv.MARKER_CROSS, 6 * t, t)
    if cs and weergave.startswith("Zwaartepunt"):
        hu = cv.HuMoments(cv.moments(cs[0])).flatten()
        log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
        regels += ["", "Hu-momenten grootste contour (−sign·log10|h|):"]
        regels += [f"  h{i + 1}: {v:.3f}" for i, v in enumerate(log_hu)]
    if len(cs) > 25:
        regels.append(f"… en nog {len(cs) - 25} contouren")
    return out, "\n".join(regels)


def vormen_vergelijken(img, methode, gelijkenis, **bin_kw):
    cs, b = _contouren(img, bin_kw)
    out = img.copy()
    t = lijndikte(img, 2)
    if not cs:
        return out, "Geen contouren gevonden."
    m = {"I1": cv.CONTOURS_MATCH_I1, "I2": cv.CONTOURS_MATCH_I2, "I3": cv.CONTOURS_MATCH_I3}[methode]
    ref = cs[0]
    cv.drawContours(out, [ref], -1, (255, 128, 0), t + 1)
    regels = ["Referentie = grootste contour (blauw).", "Groen = lijkt op referentie, rood = wijkt af.", ""]
    schaal = max(0.4, max(img.shape[:2]) / 1500)
    for i, c in enumerate(cs[1:], start=2):
        score = cv.matchShapes(ref, c, m, 0)
        col = (0, 200, 0) if score <= gelijkenis else (0, 0, 255)
        cv.drawContours(out, [c], -1, col, t)
        x, y, w, h = cv.boundingRect(c)
        cv.putText(out, f"{score:.2f}", (x, max(12, y - 4)), cv.FONT_HERSHEY_SIMPLEX, 0.5 * schaal, col,
                   max(1, t // 2), cv.LINE_AA)
        if i <= 26:
            regels.append(f"contour {i}: score {score:.3f}")
    return out, "\n".join(regels)


def punt_in_veelhoek(img, rasterstap, afstand_meten, **bin_kw):
    cs, b = _contouren(img, bin_kw)
    if not cs:
        return img.copy(), "Geen contouren gevonden."
    c = cs[0]
    h, w = img.shape[:2]
    ys = np.arange(0, h, rasterstap)
    xs = np.arange(0, w, rasterstap)
    rooster = np.zeros((len(ys), len(xs)), np.float32)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            rooster[iy, ix] = cv.pointPolygonTest(c, (float(x), float(y)), afstand_meten)
    veld = cv.resize(rooster, (w, h), interpolation=cv.INTER_LINEAR)
    if afstand_meten:
        maxd = max(1.0, float(np.abs(veld).max()))
        kaart = cv.applyColorMap(u8((veld / maxd + 1) * 127.5), cv.COLORMAP_JET)
    else:
        kaart = np.zeros_like(img)
        kaart[veld > 0] = (0, 200, 0)
        kaart[veld < 0] = (0, 0, 160)
    out = cv.addWeighted(img, 0.5, kaart, 0.5, 0)
    cv.drawContours(out, [c], -1, (255, 255, 255), lijndikte(img, 2))
    info = ("pointPolygonTest op de grootste contour.\n"
            + ("Kleur = afstand tot de rand (rood binnen, blauw buiten)." if afstand_meten
               else "Groen = binnen, donkerrood = buiten."))
    return out, info


def samenhangende_componenten(img, connectiviteit, dekking, **bin_kw):
    b = binariseren(img, bin_kw["binarisatie"], bin_kw["vervagen"], bin_kw["drempelwaarde"],
                    bin_kw["blok"], bin_kw["canny1"], bin_kw["canny2"])
    n, labels, stats, centra = cv.connectedComponentsWithStats(b, connectivity=int(connectiviteit))
    kleuren = np.zeros((n, 3), np.uint8)
    t = lijndikte(img, 2)
    geldig = []
    for i in range(1, n):
        if stats[i, cv.CC_STAT_AREA] >= bin_kw["min_opp"]:
            kleuren[i] = kleur(len(geldig))
            geldig.append(i)
    laag = kleuren[labels]
    out = img.copy()
    masker = labels > 0
    masker &= np.isin(labels, geldig)
    out[masker] = cv.addWeighted(img, 1 - dekking, laag, dekking, 0)[masker]
    for i in geldig:
        x, y, w, h = stats[i, :4]
        cv.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), tuple(int(v) for v in kleuren[i]), t)
    opp = [int(stats[i, cv.CC_STAT_AREA]) for i in geldig]
    info = f"Componenten (≥ min. oppervlakte): {len(geldig)} van {n - 1}"
    if opp:
        info += f"\nGrootste: {max(opp)} px², kleinste: {min(opp)} px²"
    return out, info


def skelet(img, methode, achtergrond, **bin_kw):
    b = binariseren(img, bin_kw["binarisatie"], bin_kw["vervagen"], bin_kw["drempelwaarde"],
                    bin_kw["blok"], bin_kw["canny1"], bin_kw["canny2"])
    t = cv.ximgproc.THINNING_ZHANGSUEN if methode == "ZHANGSUEN" else cv.ximgproc.THINNING_GUOHALL
    sk = cv.ximgproc.thinning(b, thinningType=t)
    out = _achtergrond(img, b, achtergrond)
    sk_dik = cv.dilate(sk, np.ones((3, 3), np.uint8)) if max(img.shape[:2]) > 1500 else sk
    out[sk_dik > 0] = (0, 0, 255)
    return out, f"Skeletpixels: {int(np.count_nonzero(sk))}"


# --------------------------------------------------------------------------- #
# Register van alle bewerkingen
# --------------------------------------------------------------------------- #
CAT_BELICHTING = "Belichting en contrast"
CAT_KLEUR = "Kleur"
CAT_RUIS = "Ruis verwijderen"
CAT_SCHERPTE = "Scherpte en detail"
CAT_HERSTEL = "Grootte, herstel en HDR"
CAT_VOOR = "Contouren – voorbewerking"
CAT_CONTOUR = "Contouren – vinden en analyseren"

ACHTERGRONDEN = ["Foto", "Foto (gedimd)", "Zwart", "Binair beeld"]

OPERATIONS: list[Operation] = [
    # Belichting en contrast
    Operation("helderheid_contrast", "Helderheid / contrast", CAT_BELICHTING, helderheid_contrast, [
        Param("alpha", "Contrast (alpha)", "float", 1.0, 0.1, 3.0, 0.05),
        Param("beta", "Helderheid (beta)", "int", 0, -100, 100, 1),
    ], "Lineaire aanpassing: nieuw = alpha × pixel + beta.", "cv.convertScaleAbs"),
    Operation("gamma", "Gammacorrectie", CAT_BELICHTING, gamma, [
        Param("gamma", "Gamma", "float", 1.0, 0.1, 3.0, 0.05, help="> 1 = lichter, < 1 = donkerder"),
    ], "Niet-lineair: maakt donkere delen lichter zonder hooglichten uit te branden.", "cv.LUT"),
    Operation("histogram", "Histogram-egalisatie", CAT_BELICHTING, histogram_egalisatie, [
        Param("kanaal", "Toepassen op", "choice", "Helderheid (Y)",
              choices=["Helderheid (Y)", "Elk kleurkanaal apart"]),
    ], "Spreidt de helderheid over het volledige bereik.", "cv.equalizeHist"),
    Operation("clahe", "CLAHE (lokaal contrast)", CAT_BELICHTING, clahe, [
        Param("clip", "Clip-limiet", "float", 2.0, 0.5, 10.0, 0.1),
        Param("tegels", "Tegels per zijde", "int", 8, 1, 32, 1),
    ], "Adaptieve histogram-egalisatie op het L-kanaal (LAB), kleuren blijven gelijk.", "cv.createCLAHE"),
    Operation("normaliseren", "Normaliseren", CAT_BELICHTING, normaliseren, [
        Param("minimum", "Minimum", "int", 0, 0, 255, 1),
        Param("maximum", "Maximum", "int", 255, 0, 255, 1),
        Param("per_kanaal", "Per kleurkanaal", "bool", False),
    ], "Rekt de pixelwaarden op naar het gekozen bereik.", "cv.normalize"),

    # Kleur
    Operation("witbalans", "Witbalans", CAT_KLEUR, witbalans, [
        Param("methode", "Methode", "choice", "Grayworld", choices=["Simple", "Grayworld", "LearningBased"]),
        Param("verzadigingsdrempel", "Verzadigingsdrempel", "float", 0.95, 0.5, 1.0, 0.01,
              help="Grayworld/LearningBased: negeer bijna-verzadigde pixels"),
        Param("p", "Percentiel p (Simple)", "float", 2.0, 0.0, 20.0, 0.5),
    ], "Automatische witbalans tegen een kleurzweem.", "cv.xphoto.create…WB", _contrib_check("xphoto")),
    Operation("verzadiging", "Verzadiging", CAT_KLEUR, verzadiging, [
        Param("factor", "Factor", "float", 1.0, 0.0, 3.0, 0.05),
    ], "Past het S-kanaal in HSV aan.", "cv.cvtColor (HSV)"),
    Operation("kleurruimte", "Kleurruimte / kanaal", CAT_KLEUR, kleurruimte, [
        Param("weergave", "Weergave", "choice", "Grijswaarden", choices=[
            "Grijswaarden", "LAB: L (helderheid)", "LAB: A (groen-rood)", "LAB: B (blauw-geel)",
            "HSV: H (tint)", "HSV: S (verzadiging)", "HSV: V (waarde)"]),
    ], "Toont de foto in grijs of één kanaal van een andere kleurruimte.", "cv.cvtColor"),

    # Ruis
    Operation("blur", "Gemiddelde (blur)", CAT_RUIS, gemiddelde_blur, [
        Param("grootte", "Kernelgrootte", "int", 5, 1, 51, 1),
    ], "Eenvoudig gemiddelde over een vierkant venster.", "cv.blur"),
    Operation("gaussian", "Gaussian blur", CAT_RUIS, gaussian_blur, [
        Param("grootte", "Kernelgrootte (oneven)", "int", 5, 1, 51, 2, odd=True),
        Param("sigma", "Sigma (0 = automatisch)", "float", 0.0, 0.0, 20.0, 0.1),
    ], "Gewogen vervaging; vervaagt ook randen.", "cv.GaussianBlur"),
    Operation("median", "Mediaan", CAT_RUIS, median_blur, [
        Param("grootte", "Kernelgrootte (oneven)", "int", 5, 1, 31, 2, odd=True),
    ], "Goed tegen zout-en-peperruis.", "cv.medianBlur"),
    Operation("bilateraal", "Bilateraal filter", CAT_RUIS, bilateraal, [
        Param("d", "Diameter", "int", 9, 1, 25, 1),
        Param("sigma_kleur", "Sigma kleur", "float", 75.0, 1.0, 200.0, 1.0),
        Param("sigma_ruimte", "Sigma ruimte", "float", 75.0, 1.0, 200.0, 1.0),
    ], "Vervaagt ruis maar behoudt randen.", "cv.bilateralFilter"),
    Operation("nlmeans", "Non-local means", CAT_RUIS, nl_means, [
        Param("h", "Sterkte (helderheid)", "float", 5.0, 1.0, 30.0, 0.5),
        Param("h_kleur", "Sterkte (kleur)", "float", 5.0, 1.0, 30.0, 0.5),
        Param("template", "Templatevenster (oneven)", "int", 7, 3, 15, 2, odd=True),
        Param("zoekvenster", "Zoekvenster (oneven)", "int", 21, 5, 35, 2, odd=True),
    ], "Sterke ontruising van sensorruis. Traag bij grote foto's.", "cv.fastNlMeansDenoisingColored"),
    Operation("bm3d", "BM3D", CAT_RUIS, bm3d, [
        Param("h", "Sterkte", "float", 10.0, 1.0, 50.0, 0.5),
    ], "BM3D-ontruising op het helderheidskanaal.", "cv.xphoto.bm3dDenoising", _xphoto_bm3d_check),
    Operation("guided", "Guided filter", CAT_RUIS, guided, [
        Param("straal", "Straal", "int", 4, 1, 30, 1),
        Param("eps", "Eps (gladheid)", "float", 200.0, 1.0, 5000.0, 10.0),
    ], "Snel randbehoudend gladmaken.", "cv.ximgproc.guidedFilter", _contrib_check("ximgproc")),
    Operation("anisotroop", "Anisotrope diffusie", CAT_RUIS, anisotroop, [
        Param("alpha", "Alpha (stapgrootte)", "float", 0.1, 0.01, 0.25, 0.01),
        Param("k", "K (randgevoeligheid)", "float", 20.0, 1.0, 100.0, 1.0),
        Param("iteraties", "Iteraties", "int", 5, 1, 30, 1),
    ], "Perona-Malik: vlakken glad, randen scherp.", "cv.ximgproc.anisotropicDiffusion", _contrib_check("ximgproc")),

    # Scherpte
    Operation("unsharp", "Unsharp mask", CAT_SCHERPTE, unsharp, [
        Param("sigma", "Straal (sigma)", "float", 1.5, 0.1, 10.0, 0.1),
        Param("hoeveelheid", "Hoeveelheid", "float", 0.7, 0.0, 3.0, 0.05),
    ], "Origineel + hoeveelheid × (origineel − vervaagd).", "cv.GaussianBlur + cv.addWeighted"),
    Operation("kernel", "Verscherpingskernel", CAT_SCHERPTE, kernel_verscherpen, [
        Param("sterkte", "Sterkte", "float", 1.0, 0.0, 3.0, 0.05),
    ], "3×3-convolutiekernel; geeft snel halo's.", "cv.filter2D"),
    Operation("detail", "Detail versterken", CAT_SCHERPTE, detail_versterken, [
        Param("sigma_s", "Sigma ruimte", "float", 10.0, 1.0, 200.0, 1.0),
        Param("sigma_r", "Sigma bereik", "float", 0.15, 0.01, 1.0, 0.01),
    ], "Versterkt details met een randbehoudend filter.", "cv.detailEnhance"),
    Operation("randbehoudend", "Randbehoudend filter", CAT_SCHERPTE, randbehoudend, [
        Param("filter", "Filter", "choice", "Recursief (RECURS_FILTER)",
              choices=["Recursief (RECURS_FILTER)", "Genormaliseerde convolutie (NORMCONV_FILTER)"]),
        Param("sigma_s", "Sigma ruimte", "float", 60.0, 1.0, 200.0, 1.0),
        Param("sigma_r", "Sigma bereik", "float", 0.4, 0.01, 1.0, 0.01),
    ], "Maakt vlakken glad zonder randen te verliezen.", "cv.edgePreservingFilter"),

    # Grootte, herstel, HDR
    Operation("schalen", "Schalen", CAT_HERSTEL, schalen, [
        Param("schaal", "Schaalfactor", "float", 1.0, 0.1, 4.0, 0.05),
        Param("interpolatie", "Interpolatie", "choice", "CUBIC", choices=list(INTERPOLATIES)),
    ], "Vergroten/verkleinen. CUBIC of LANCZOS4 bij vergroten, AREA bij verkleinen.", "cv.resize"),
    Operation("piramide", "Beeldpiramide", CAT_HERSTEL, piramide, [
        Param("richting", "Richting", "choice", "pyrDown (verkleinen)",
              choices=["pyrDown (verkleinen)", "pyrUp (vergroten)"]),
        Param("stappen", "Aantal stappen", "int", 1, 1, 3, 1),
    ], "Halveren of verdubbelen per stap, met Gaussische filtering.", "cv.pyrDown / cv.pyrUp"),
    Operation("superres", "Super-resolutie (AI)", CAT_HERSTEL, super_resolutie, [
        Param("model", "Model", "choice", "espcn", choices=["espcn", "fsrcnn", "lapsrn", "edsr"]),
        Param("factor", "Factor", "choice", "4", choices=["2", "3", "4", "8"]),
        Param("modelbestand", "Modelbestand (.pb)", "file", ""),
    ], "Vergroten met een neuraal netwerk. Het modelbestand moet passen bij model en factor.",
       "cv.dnn_superres", _contrib_check("dnn_superres")),
    Operation("inpaint", "Inpainting", CAT_HERSTEL, inpainten, [
        Param("maskerbron", "Te herstellen", "choice", "Heldere vlekken (≥ drempel)",
              choices=["Heldere vlekken (≥ drempel)", "Donkere vlekken (≤ drempel)"]),
        Param("drempel", "Drempel", "int", 240, 0, 255, 1),
        Param("vergroting", "Masker vergroten (px)", "int", 2, 0, 15, 1),
        Param("straal", "Inpaint-straal", "int", 3, 1, 20, 1),
        Param("methode", "Methode", "choice", "TELEA", choices=["TELEA", "NS"]),
        Param("toon_masker", "Masker tonen (rood)", "bool", False),
    ], "Vult heldere (reflecties) of donkere (krassen, stof) vlekken op vanuit de omgeving.", "cv.inpaint"),
    Operation("fusie", "Exposure fusion (HDR)", CAT_HERSTEL, exposure_fusion, [
        Param("stops", "Belichtingsverschil (stops)", "float", 1.0, 0.1, 3.0, 0.1),
        Param("contrast", "Gewicht contrast", "float", 1.0, 0.0, 2.0, 0.05),
        Param("verzadiging", "Gewicht verzadiging", "float", 1.0, 0.0, 2.0, 0.05),
        Param("belichting", "Gewicht goede belichting", "float", 0.0, 0.0, 2.0, 0.05),
    ], "Mertens-fusie van een donkere, normale en lichte versie van de foto.", "cv.createMergeMertens"),
    Operation("tonemap", "Tonemapping", CAT_HERSTEL, tonemapping, [
        Param("operator", "Operator", "choice", "Reinhard",
              choices=["Gamma (createTonemap)", "Drago", "Reinhard", "Mantiuk"]),
        Param("gamma", "Gamma", "float", 2.2, 0.5, 3.0, 0.05),
        Param("verzadiging", "Verzadiging (Drago/Mantiuk)", "float", 1.0, 0.0, 2.0, 0.05),
        Param("intensiteit", "Intensiteit (Reinhard)", "float", 0.0, -8.0, 8.0, 0.25),
    ], "Tonemapping-operators toegepast op de gelineariseerde foto.", "cv.createTonemap…"),
    Operation("jpeg", "JPEG-kwaliteit", CAT_HERSTEL, jpeg_kwaliteit, [
        Param("kwaliteit", "Kwaliteit", "int", 90, 1, 100, 1),
    ], "Toont het effect van JPEG-compressie en de bestandsgrootte.", "cv.imencode / cv.imdecode"),

    # Contouren – voorbewerking
    Operation("drempel", "Drempel (threshold)", CAT_VOOR, drempel, [
        Param("waarde", "Drempelwaarde", "int", 127, 0, 255, 1),
        Param("type", "Type", "choice", "BINARY", choices=list(DREMPELTYPES)),
        Param("otsu", "Otsu (automatische drempel)", "bool", False),
    ], "Zet de foto om naar zwart-wit met één drempel.", "cv.threshold"),
    Operation("adaptief", "Adaptieve drempel", CAT_VOOR, adaptieve_drempel, [
        Param("methode", "Methode", "choice", "GAUSSIAN_C", choices=["MEAN_C", "GAUSSIAN_C"]),
        Param("blokgrootte", "Blokgrootte (oneven)", "int", 11, 3, 151, 2, odd=True),
        Param("c", "Constante C", "float", 2.0, -20.0, 20.0, 0.5),
        Param("omkeren", "Omkeren", "bool", False),
    ], "Drempel per gebied; goed bij ongelijk licht.", "cv.adaptiveThreshold"),
    Operation("canny", "Canny-randen", CAT_VOOR, canny, [
        Param("drempel1", "Drempel 1 (laag)", "int", 50, 0, 500, 1),
        Param("drempel2", "Drempel 2 (hoog)", "int", 150, 0, 500, 1),
        Param("apertuur", "Apertuur", "choice", "3", choices=["3", "5", "7"]),
        Param("l2", "L2-gradiënt", "bool", False),
    ], "Klassieke randdetectie.", "cv.Canny"),
    Operation("sobel", "Sobel", CAT_VOOR, sobel, [
        Param("richting", "Richting", "choice", "x+y (magnitude)", choices=["x", "y", "x+y (magnitude)"]),
        Param("kernel", "Kernelgrootte", "choice", "3", choices=["1", "3", "5", "7"]),
    ], "Gradiënt (randsterkte) in x, y of beide.", "cv.Sobel"),
    Operation("scharr", "Scharr", CAT_VOOR, scharr, [
        Param("richting", "Richting", "choice", "x+y (magnitude)", choices=["x", "y", "x+y (magnitude)"]),
    ], "Nauwkeurigere 3×3-gradiënt dan Sobel.", "cv.Scharr"),
    Operation("laplaciaan", "Laplaciaan", CAT_VOOR, laplaciaan, [
        Param("kernel", "Kernelgrootte", "choice", "3", choices=["1", "3", "5", "7"]),
    ], "Tweede afgeleide; toont randen en geeft een scherptescore.", "cv.Laplacian"),
    Operation("morfologie", "Morfologie", CAT_VOOR, morfologie, [
        Param("bewerking", "Bewerking", "choice", "Close", choices=[
            "Dilate (cv.dilate)", "Erode (cv.erode)", "Open", "Close", "Gradient", "TopHat", "BlackHat"]),
        Param("vorm", "Kernelvorm", "choice", "Rechthoek", choices=list(MORF_VORMEN)),
        Param("grootte", "Kernelgrootte", "int", 5, 1, 31, 1),
        Param("iteraties", "Iteraties", "int", 1, 1, 10, 1),
        Param("invoer", "Invoer", "choice", "Binair (Otsu)", choices=["Binair (Otsu)", "Grijswaarden", "Kleur"]),
    ], "Gaten dichten, ruis weghalen, randen verbinden.",
       "cv.morphologyEx, cv.dilate, cv.erode, cv.getStructuringElement"),
    Operation("skelet", "Skelet (thinning)", CAT_VOOR, skelet, [
        Param("methode", "Methode", "choice", "ZHANGSUEN", choices=["ZHANGSUEN", "GUOHALL"]),
        Param("achtergrond", "Achtergrond", "choice", "Foto (gedimd)", choices=ACHTERGRONDEN),
        *_bin_params()[:-1],
    ], "Middellijn van de vormen (rood).", "cv.ximgproc.thinning", _contrib_check("ximgproc")),

    # Contouren – vinden en analyseren
    Operation("contouren", "Contouren tekenen", CAT_CONTOUR, contouren_tekenen, [
        Param("modus", "Zoekmodus", "choice", "EXTERNAL", choices=list(RETR),
              help="EXTERNAL = alleen buitenranden, TREE = ook gaten/binnenvormen"),
        Param("benadering", "Puntbenadering", "choice", "SIMPLE", choices=["SIMPLE", "NONE"]),
        Param("dikte", "Lijndikte", "int", 2, 1, 10, 1),
        Param("achtergrond", "Achtergrond", "choice", "Foto", choices=ACHTERGRONDEN),
        *_bin_params(),
    ], "Zoekt contouren en tekent ze in verschillende kleuren.", "cv.findContours, cv.drawContours"),
    Operation("vormanalyse", "Vormanalyse", CAT_CONTOUR, vormanalyse, [
        Param("weergave", "Weergave", "choice", VORM_WEERGAVEN[0], choices=VORM_WEERGAVEN),
        Param("epsilon", "Epsilon approxPolyDP (% omtrek)", "float", 1.0, 0.1, 10.0, 0.1),
        Param("defect_diepte", "Min. diepte inham (px)", "float", 5.0, 0.0, 100.0, 1.0),
        Param("achtergrond", "Achtergrond", "choice", "Foto", choices=ACHTERGRONDEN),
        *_bin_params(),
    ], "Vereenvoudigen, omsluitende vormen, convexiteit en momenten per contour.",
       "approxPolyDP, boundingRect, minAreaRect, boxPoints, minEnclosingCircle, fitEllipse, convexHull, "
       "convexityDefects, isContourConvex, contourArea, arcLength, moments, HuMoments"),
    Operation("vergelijken", "Vormen vergelijken", CAT_CONTOUR, vormen_vergelijken, [
        Param("methode", "Methode", "choice", "I1", choices=["I1", "I2", "I3"]),
        Param("gelijkenis", "Drempel gelijkenis", "float", 0.1, 0.0, 2.0, 0.01,
              help="lager = strenger; 0 = identieke vorm"),
        *_bin_params(),
    ], "Vergelijkt elke contour met de grootste (score 0 = identiek).", "cv.matchShapes"),
    Operation("puntinveelhoek", "Punt in contour", CAT_CONTOUR, punt_in_veelhoek, [
        Param("rasterstap", "Rasterstap (px)", "int", 8, 2, 32, 1),
        Param("afstand_meten", "Afstand meten", "bool", True),
        *_bin_params(),
    ], "Kleurt elk punt volgens binnen/buiten (en afstand tot) de grootste contour.", "cv.pointPolygonTest"),
    Operation("componenten", "Samenhangende componenten", CAT_CONTOUR, samenhangende_componenten, [
        Param("connectiviteit", "Connectiviteit", "choice", "8", choices=["4", "8"]),
        Param("dekking", "Kleurdekking", "float", 0.5, 0.0, 1.0, 0.05),
        *_bin_params(),
    ], "Telt losse objecten en toont hun omsluitende rechthoek.", "cv.connectedComponentsWithStats"),
]

BY_KEY: dict[str, Operation] = {op.key: op for op in OPERATIONS}
CATEGORIES: list[str] = list(dict.fromkeys(op.category for op in OPERATIONS))


# --------------------------------------------------------------------------- #
# Bestanden lezen/schrijven (ook met speciale tekens in Windows-paden)
# --------------------------------------------------------------------------- #
def read_image(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv.imdecode(data, cv.IMREAD_COLOR)  # past EXIF-oriëntatie toe
    if img is None:
        raise UserError(f"Kan de foto niet lezen: {path}")
    return img


def write_image(path: str, img: np.ndarray, jpeg_kwaliteit: int = 95) -> None:
    ext = os.path.splitext(path)[1].lower() or ".png"
    params = [cv.IMWRITE_JPEG_QUALITY, jpeg_kwaliteit] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv.imencode(ext, img, params)
    if not ok:
        raise UserError(f"Kan niet opslaan als {ext}")
    buf.tofile(path)
