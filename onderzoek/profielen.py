"""Gesimuleerde kopzichtfoto's van aluminium profielen (doorsnedes), als testbeeld.

De profielen zijn zelf verzonnen, algemene raam-, deur- en standaardprofielen: dunne aluminium
wanden (~2 mm), meerdere kamers, polyamide isolatiestrips, EPDM-dichtingen, schroefkanalen, een
glaslat die in een groef geklikt zit en een hoekprofiel dat in een U-profiel staat. Het zijn GEEN
tekeningen van bestaande profielen van een fabrikant.

Opstelling: de profielen (lengte 300 mm) staan rechtop op een werkbank; de camera hangt 500 mm
boven de gezaagde kopse kanten en kijkt recht naar beneden (orthografisch benaderd). Door de kamers
zie je de werkbank 300 mm dieper. De scène is herbelichtbaar: frontale ringflits, flits links/
rechts/boven/onder van de lens onder een gekozen elevatie (met geworpen schaduwen in de kamers),
alleen omgevingslicht, en de lege werkbank.

Materialen: 0 werkbank (ook door een kamer heen), 1 aluminium, 2 polyamide, 3 EPDM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

LEEG, ALU, PA, RUBBER = 0, 1, 2, 3
RICHTINGEN = {"links": (-1, 0), "rechts": (1, 0), "boven": (0, -1), "onder": (0, 1)}


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def cirkel(cx, cy, r, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


@dataclass
class Profiel:
    """Doorsnede als lijst tekenopdrachten (materiaal, veelhoek in mm), in volgorde geschilderd."""
    naam: str
    lagen: list[tuple[int, np.ndarray]] = field(default_factory=list)

    def voeg(self, mat, *vormen):
        for v in vormen:
            self.lagen.append((mat, np.asarray(v, np.float64)))
        return self

    def verschoven(self, dx, dy):
        p = Profiel(self.naam)
        p.lagen = [(m, v + [dx, dy]) for m, v in self.lagen]
        return p

    def bbox(self):
        alle = np.vstack([v for _, v in self.lagen])
        return alle.min(0), alle.max(0)


# ---------------------------------------------------------------------------
# De profielen (maten in mm)
# ---------------------------------------------------------------------------

def kaderprofiel() -> Profiel:
    """Vast kader ~68 x 65 mm: twee schalen met kamers, 2 polyamide strips, holle isolatiezone."""
    p = Profiel("kader")
    p.voeg(ALU, rect(0, 8, 24, 62), rect(0, 0, 6, 8), rect(42, 8, 68, 62), rect(61, 0, 68, 8))
    p.voeg(LEEG, rect(2, 10, 22, 33.5), rect(2, 35.5, 22, 60), rect(44, 10, 66, 29), rect(44, 31, 66, 60))
    p.voeg(ALU, cirkel(55, 57, 4.0))  # schroefkanaal, vast aan de onderwand
    p.voeg(LEEG, cirkel(55, 57, 2.0))
    p.voeg(PA, rect(22.5, 12, 43.5, 15.5), rect(22.5, 54.5, 43.5, 58))
    p.voeg(LEEG, rect(24, 15.5, 42, 54.5))
    p.voeg(RUBBER, rect(0, -3, 6, 0), rect(61, -3, 68, 0))
    return p


def vleugelprofiel() -> Profiel:
    """Vleugel ~74 x 66 mm met overslag en een klikgroef voor de glaslat (zonder glassponning)."""
    p = Profiel("vleugel")
    p.voeg(ALU, rect(0, 0, 26, 50), rect(0, 50, 8, 62), rect(44, 0, 74, 50))
    p.voeg(LEEG, rect(2, 2, 24, 23), rect(2, 27, 24, 48), rect(46, 10, 72, 48),
           rect(56, 0, 60, 7), rect(54, 4, 62, 7))
    p.voeg(ALU, cirkel(65, 45, 4.0))  # schroefkanaal, vast aan de onderwand
    p.voeg(LEEG, cirkel(65, 45, 2.0))
    p.voeg(PA, rect(24.5, 4, 45.5, 7.5), rect(24.5, 42, 45.5, 45.5))
    p.voeg(LEEG, rect(26, 7.5, 44, 42))
    p.voeg(RUBBER, rect(0, 62, 8, 65.5))
    return p


def glaslat() -> Profiel:
    """Glaslat ~21 x 27 mm: holle kamer, klikpoot met haak, wigdichting."""
    p = Profiel("glaslat")
    p.voeg(ALU, rect(8, 0, 21, 20), rect(10.5, 20, 13.5, 27), rect(9, 24, 15, 27))
    p.voeg(LEEG, rect(10, 2, 19, 17))
    p.voeg(RUBBER, rect(4.5, 1, 8, 7))
    return p


def tussenstijl() -> Profiel:
    """Tussenstijl (T-vorm) ~80 x 96 mm."""
    p = Profiel("tussenstijl")
    p.voeg(ALU, rect(0, 0, 24, 96), rect(42, 20, 68, 76), rect(68, 40, 80, 56))
    p.voeg(LEEG, rect(2, 2, 22, 31), rect(2, 33, 22, 63), rect(2, 65, 22, 94),
           rect(44, 22, 66, 47), rect(44, 49, 66, 74), rect(68, 42, 78, 54))
    p.voeg(PA, rect(22.5, 24, 43.5, 27.5), rect(22.5, 68.5, 43.5, 72))
    p.voeg(LEEG, rect(24, 27.5, 42, 68.5))
    p.voeg(RUBBER, rect(-3, 10, 0, 20), rect(-3, 76, 0, 86))
    return p


def koker() -> Profiel:
    """Rechthoekige koker 60 x 40 mm met middenschot en twee schroefkanalen."""
    p = Profiel("koker")
    p.voeg(ALU, rect(0, 0, 60, 40))
    p.voeg(LEEG, rect(2.5, 2.5, 29, 37.5), rect(31, 2.5, 57.5, 37.5))
    for cx, cy in ((6.5, 6.5), (53.5, 33.5)):  # schroefkanalen in de hoeken, vast aan de wanden
        p.voeg(ALU, cirkel(cx, cy, 5.0))
        sleuf = rect(cx - 0.8, cy - 2, cx + 0.8, cy + 5.5) if cy < 20 else rect(cx - 0.8, cy - 5.5, cx + 0.8, cy + 2)
        p.voeg(LEEG, cirkel(cx, cy, 2.2), sleuf)
    return p


def dorpel() -> Profiel:
    """Lage deurdorpel ~100 x 42 mm met thermische onderbreking en een aanslag met dichting."""
    p = Profiel("dorpel")
    p.voeg(ALU, rect(0, 0, 40, 28), rect(60, 0, 100, 28), rect(92, -10, 100, 0))
    p.voeg(LEEG, rect(2, 2, 19, 26), rect(21, 2, 38, 26), rect(62, 2, 80, 26), rect(82, 2, 98, 26),
           rect(94, -8, 98, 0))
    p.voeg(PA, rect(39, 3, 61, 6.5), rect(39, 21.5, 61, 25))
    p.voeg(LEEG, rect(40, 6.5, 60, 21.5))
    p.voeg(RUBBER, rect(92, -14, 100, -10))
    return p


def u_profiel() -> Profiel:
    """U-profiel 30 x 26 mm, wand 2,5 mm, open aan de bovenkant."""
    p = Profiel("U-profiel")
    p.voeg(ALU, rect(0, 0, 30, 26))
    p.voeg(LEEG, rect(2.5, -1, 27.5, 23.5))
    return p


def hoekprofiel() -> Profiel:
    """Hoekprofiel 40 x 32 x 3 mm (L)."""
    p = Profiel("hoekprofiel")
    p.voeg(ALU, rect(0, 0, 40, 3), rect(0, 0, 3, 32))
    return p


# ---------------------------------------------------------------------------
# Rasteren en plaatsen
# ---------------------------------------------------------------------------

@dataclass
class Plaatsing:
    profiel: Profiel
    midden: tuple[float, float]   # mm in de scène
    hoek: float = 0.0             # graden
    zaagrichting: float = 0.0     # graden, richting van de zaagsporen
    centrum: np.ndarray | None = None  # draaipunt in profielcoördinaten (standaard: midden bbox)


def _transformeer(v, plaats: Plaatsing, schaal):
    lo, hi = plaats.profiel.bbox()
    c = plaats.centrum if plaats.centrum is not None else (lo + hi) / 2
    t = np.deg2rad(plaats.hoek)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return ((v - c) @ r.T + np.asarray(plaats.midden)) * schaal


def rasteriseer(plaats: Plaatsing, vorm, schaal) -> np.ndarray:
    """Materiaalkaart van één profiel: 255 = buiten, 254 = kamer/open, anders materiaalcode."""
    m = np.full(vorm, 255, np.uint8)
    for mat, v in plaats.profiel.lagen:
        pts = np.round(_transformeer(v, plaats, schaal) * 16).astype(np.int32)
        cv.fillPoly(m, [pts], 254 if mat == LEEG else mat, lineType=cv.LINE_8, shift=4)
    return m


def _massief(p, vorm, schaal):
    return rasteriseer(p, vorm, schaal) < 254


def schuif_groep(delen: list[Plaatsing], bezet, richting, vorm, schaal, max_mm=250, stap=None):
    """Schuif een groep profielen samen in `richting` tot de groep net iets anders raakt."""
    d = np.asarray(richting, float)
    d /= np.linalg.norm(d)

    def verplaatst(ds):
        return [Plaatsing(p.profiel, (p.midden[0] + d[0] * ds, p.midden[1] + d[1] * ds), p.hoek,
                          p.zaagrichting, p.centrum) for p in delen]

    def raakt(groep):
        return any((_massief(p, vorm, schaal) & bezet).any() for p in groep)

    if raakt(delen):
        raise ValueError("groep overlapt al bij de start: " + ", ".join(p.profiel.naam for p in delen))
    afgelegd = 0.0
    stap = stap or 0.7 / schaal  # laatste stap kleiner dan een pixel: de profielen raken echt
    for s in (4.0, 1.0, 0.25, stap):
        while afgelegd < max_mm:
            if raakt(verplaatst(afgelegd + s)):
                break
            afgelegd += s
    return verplaatst(afgelegd)


def groep(onderdelen: list[tuple[Profiel, tuple[float, float]]], midden, hoek, zaag):
    """Profielen die samen ontworpen zijn (bv. glaslat in vleugel): één gemeenschappelijk draaipunt."""
    alle = [p.verschoven(*off) for p, off in onderdelen]
    lo = np.min([p.bbox()[0] for p in alle], 0)
    hi = np.max([p.bbox()[1] for p in alle], 0)
    c = (lo + hi) / 2
    return [Plaatsing(p, midden, hoek, zaag + 25 * i, c) for i, p in enumerate(alle)]


def standaard_opstelling(schaal, vorm) -> list[Plaatsing]:
    """Acht profielen. Contact: kader-vleugel (wand tegen wand), glaslat in de vleugel geklikt,
    tussenstijl tegen het kader (via dichtingen), koker tegen de vleugel (hoek), dorpel tegen de
    tussenstijl, hoekprofiel in het U-profiel, U-profiel tegen de dorpel."""
    bezet = np.zeros(vorm, bool)
    uit = []

    def zet(delen, richting=None):
        nonlocal bezet
        if richting is not None:
            delen = schuif_groep(delen, bezet, richting, vorm, schaal)
        for p in delen:
            bezet |= _massief(p, vorm, schaal)
        uit.extend(delen)

    zet([Plaatsing(kaderprofiel(), (80, 80), 0.0, 12)])
    zet(groep([(vleugelprofiel(), (0, 0)), (glaslat(), (46, -20))], (220, 80), 0.0, -20), (-1, 0))
    zet([Plaatsing(tussenstijl(), (90, 230), 87.0, 70)], (0.15, -1))
    zet([Plaatsing(koker(), (330, 70), -14.0, 5)], (-1, 0.25))
    zet([Plaatsing(dorpel(), (270, 215), 4.0, 50)], (-1, -0.1))
    zet(groep([(u_profiel(), (0, 0)), (hoekprofiel(), (12, -8.5))], (330, 260), -6.0, 80), (-0.3, -1))
    return uit


# ---------------------------------------------------------------------------
# Scène: geometrie + albedo, herbelichtbaar
# ---------------------------------------------------------------------------

@dataclass
class ProfielScene:
    label2: np.ndarray      # 2x resolutie: 0 = werkbank, 1..n = profiel (massief materiaal)
    mat2: np.ndarray
    albedo2: np.ndarray     # HxWx3 float32, reflectie zonder belichting
    ao2: np.ndarray         # afscherming van omgevingslicht op de werkbank (1 = vrij, kleiner in kamers)
    namen: list[str]
    schaal: float           # pixels per mm op 1x
    ss: int = 2
    lengte_mm: float = 300.0
    afstand_mm: float = 500.0

    def _klein(self, x):
        h, w = x.shape
        return cv.resize(x, (w // self.ss, h // self.ss), interpolation=cv.INTER_NEAREST)

    @property
    def label(self):
        return self._klein(self.label2)

    @property
    def materiaal(self):
        return self._klein(self.mat2)


def _streep_textuur(vorm, hoek, rng, lengte=41):
    ruis = rng.normal(0, 1, vorm).astype(np.float32)
    k = np.zeros((lengte, lengte), np.float32)
    c = lengte // 2
    t = np.deg2rad(hoek)
    for s in np.linspace(-c, c, 4 * lengte):
        k[int(round(c + s * np.sin(t))), int(round(c + s * np.cos(t)))] = 1
    streep = cv.filter2D(ruis, -1, k / k.sum())
    return streep / (streep.std() + 1e-6)


def _bank_albedo(vorm, rng):
    h, w = vorm
    vlek = cv.resize(rng.normal(0, 1, (8, 10)).astype(np.float32), (w, h), interpolation=cv.INTER_CUBIC)
    korrel = cv.GaussianBlur(rng.normal(0, 1, vorm).astype(np.float32), (0, 0), 1.0)
    stof = cv.GaussianBlur((rng.random(vorm) > 0.99985).astype(np.float32), (0, 0), 1.5) * 2
    bank = 0.52 + 0.02 * vlek + 0.015 * korrel + stof
    return np.dstack([bank * 0.96, bank * 0.98, bank * 1.02]).astype(np.float32)


def bouw_scene(breedte_mm=400, hoogte_mm=300, schaal=4.0, seed=0, opstelling=None) -> ProfielScene:
    """opstelling(schaal, vorm) -> list[Plaatsing] (mm); standaard de acht testprofielen."""
    rng = np.random.default_rng(seed)
    ss = 2
    vorm2 = (int(hoogte_mm * schaal * ss), int(breedte_mm * schaal * ss))
    plaatsingen = (opstelling or standaard_opstelling)(schaal * ss, vorm2)

    label2 = np.zeros(vorm2, np.uint8)
    mat2 = np.zeros(vorm2, np.uint8)
    for i, p in enumerate(plaatsingen, start=1):
        m = rasteriseer(p, vorm2, schaal * ss)
        sel = m < 254
        label2[sel] = i
        mat2[sel] = m[sel]
    ys, xs = np.nonzero(label2)
    dy = int((vorm2[0] - 1 - ys.max() - ys.min()) / 2)
    dx = int((vorm2[1] - 1 - xs.max() - xs.min()) / 2)
    label2, mat2 = (np.roll(x, (dy, dx), (0, 1)) for x in (label2, mat2))

    albedo = _bank_albedo(vorm2, rng)
    h2, w2 = vorm2
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
    for i, p in enumerate(plaatsingen, start=1):
        sel = (label2 == i) & (mat2 == ALU)
        sp = _streep_textuur(vorm2, p.zaagrichting, rng)
        t = np.deg2rad(p.zaagrichting + 90)
        glans = 0.06 * np.sin((xx * np.cos(t) + yy * np.sin(t)) / (60 * ss) + i)
        basis = 0.74 + glans + 0.035 * sp + 0.01 * rng.normal(0, 1, vorm2)
        for c, f in enumerate((1.02, 1.0, 0.97)):
            albedo[..., c][sel] = (basis * f)[sel]
        # afgeschuinde zaagrand per profiel: kaatst het licht weg, dus een dun donker randje.
        # Waar twee profielen elkaar raken, liggen twee randjes naast elkaar: een zichtbare naad.
        obj = (label2 == i).astype(np.uint8)
        rand = (obj - cv.erode(obj, np.ones((3, 3), np.uint8))) > 0
        albedo[rand & sel] *= 0.55
    pa_t = cv.GaussianBlur(rng.normal(0, 1, vorm2).astype(np.float32), (0, 0), 2)
    for mat, basis in ((PA, 0.11), (RUBBER, 0.055)):
        sel = mat2 == mat
        albedo[sel] = np.dstack([basis + 0.012 * pa_t] * 3)[sel]

    # kamers: omgevingslicht wordt door de wanden afgeschermd
    omsloten = np.zeros(vorm2, bool)
    for i in range(1, len(plaatsingen) + 1):
        inv = ((label2 != i) * 255).astype(np.uint8)
        cv.floodFill(inv, np.zeros((h2 + 2, w2 + 2), np.uint8), (0, 0), 0)
        omsloten |= (inv > 0) & (label2 == 0)
    afst = cv.distanceTransform(omsloten.astype(np.uint8), cv.DIST_L2, 5)
    ao = np.where(omsloten, 0.15 + 0.35 * (1 - np.exp(-afst / (2.5 * schaal * ss))), 1.0).astype(np.float32)

    return ProfielScene(label2, mat2, albedo, ao, [p.profiel.naam for p in plaatsingen], schaal, ss)


def verschuif_profielen(sc: ProfielScene, verplaatsing: dict[int, tuple[float, float]]) -> ProfielScene:
    """Nieuwe scène waarin sommige profielen een paar mm verschoven zijn (een tikje tegen de bundel)."""
    label2, mat2, alb = sc.label2.copy(), sc.mat2.copy(), sc.albedo2.copy()
    bank = _bank_albedo(sc.label2.shape, np.random.default_rng(0))
    for i in verplaatsing:
        sel = sc.label2 == i
        label2[sel], mat2[sel] = 0, 0
        alb[sel] = bank[sel]
    for i, (dx, dy) in verplaatsing.items():
        px, py = int(round(dx * sc.schaal * sc.ss)), int(round(dy * sc.schaal * sc.ss))
        sel = np.roll(sc.label2 == i, (py, px), (0, 1))
        label2[sel] = i
        mat2[sel] = np.roll(sc.mat2, (py, px), (0, 1))[sel]
        alb[sel] = np.roll(sc.albedo2, (py, px), (0, 1))[sel]
    return ProfielScene(label2, mat2, alb, sc.ao2, sc.namen, sc.schaal, sc.ss, sc.lengte_mm, sc.afstand_mm)


def _schaduw(massief: np.ndarray, richting: tuple[int, int], s: int) -> np.ndarray:
    """Werkbankpixels in de schaduw: er staat massief materiaal binnen s pixels richting de lamp.
    (De hoogte is binair: profielen 300 mm hoog, werkbank 0, licht langs een as.)"""
    ax, ay = richting
    as_ = 1 if ax != 0 else 0
    positief = (ax if ax != 0 else ay) > 0
    a = massief.astype(np.int32)
    if positief:  # lamp aan de kant van stijgende index: kijk vooruit door de as om te keren
        a = np.flip(a, axis=as_)
    c = np.cumsum(a, axis=as_)
    c = np.concatenate([np.zeros_like(np.take(c, [0], axis=as_)), c], axis=as_)  # c[k] = som a[0..k-1]
    n = a.shape[as_]
    idx = np.arange(n)
    sch = (np.take(c, idx, axis=as_) - np.take(c, np.clip(idx - s, 0, n), axis=as_)) > 0
    if positief:
        sch = np.flip(sch, axis=as_)
    return sch & ~massief


def render(sc: ProfielScene, licht: str | None = "frontaal", elevatie: float = 85.0, leeg: bool = False,
           ruis: float = 2.0, seed: int = 1, flits: float = 1.0, omgeving: float = 0.12) -> np.ndarray:
    """Foto van de scène.

    licht: 'frontaal' (ringflits rond de lens), 'links'/'rechts'/'boven'/'onder' (flits naast de lens,
    `elevatie` graden boven het tafelvlak), of None (alleen omgevingslicht). leeg=True: werkbank zonder
    profielen. De werkbank ligt 300 mm dieper dan de kopse kanten en krijgt dus minder flitslicht.
    """
    rng = np.random.default_rng(seed)
    if leeg:
        massief = np.zeros(sc.label2.shape, bool)
        albedo = _bank_albedo(sc.label2.shape, np.random.default_rng(0))
        ao = np.ones(sc.label2.shape, np.float32)
    else:
        massief = sc.label2 > 0
        albedo, ao = sc.albedo2, sc.ao2
    afval = (sc.afstand_mm / (sc.afstand_mm + sc.lengte_mm)) ** 2
    licht_op = np.where(massief, omgeving, omgeving * ao).astype(np.float32)
    if licht is not None:
        if licht == "frontaal":
            nl, sch = 1.0, np.zeros_like(massief)
        else:
            nl = np.sin(np.deg2rad(elevatie))
            s = int(round(sc.lengte_mm * sc.schaal * sc.ss / np.tan(np.deg2rad(elevatie))))
            sch = _schaduw(massief, RICHTINGEN[licht], s)
        licht_op += np.where(massief, flits * nl, flits * nl * afval * (1 - sch)).astype(np.float32)
    beeld = albedo * licht_op[..., None]
    h2, w2 = massief.shape
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
    r2 = ((xx - w2 / 2) ** 2 + (yy - h2 / 2) ** 2) / ((w2 / 2) ** 2 + (h2 / 2) ** 2)
    beeld *= (1 - 0.15 * r2)[..., None]
    beeld = cv.GaussianBlur(beeld.astype(np.float32), (0, 0), 0.8 * sc.ss)
    foto = cv.resize(beeld, (w2 // sc.ss, h2 // sc.ss), interpolation=cv.INTER_AREA) * 255
    foto += rng.normal(0, ruis, foto.shape)
    return np.clip(foto, 0, 255).astype(np.uint8)


def referentie(label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(alle randen van de doorsnedes, contactranden tussen twee profielen), dun."""
    k = np.ones((3, 3), np.uint8)
    hi, lo = cv.dilate(label, k), cv.erode(label, k)
    rand = cv.ximgproc.thinning(((hi != lo) * 255).astype(np.uint8))
    contact = ((hi != lo) & (lo > 0)).astype(np.uint8) * 255
    return rand, contact & rand


KLEUREN = [(0, 0, 0), (60, 180, 255), (255, 140, 60), (80, 220, 80), (200, 90, 220), (60, 220, 230),
           (90, 90, 255), (230, 200, 60), (160, 255, 160), (255, 120, 200)]


def uitleg_beeld(foto: np.ndarray, label: np.ndarray, namen: list[str]) -> np.ndarray:
    """Foto met per profiel een kleur en naam (de 'waarheid' waartegen gemeten wordt)."""
    over = np.zeros_like(foto)
    for i in range(1, len(namen) + 1):
        over[label == i] = KLEUREN[i % len(KLEUREN)]
    uit = cv.addWeighted(foto, 0.55, over, 0.45, 0)
    grens = cv.morphologyEx(label, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    uit[grens] = (0, 0, 255)
    geplaatst = []
    for i, naam in enumerate(namen, start=1):
        ys, xs = np.nonzero(label == i)
        (tw, th), _ = cv.getTextSize(naam, cv.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x, y = int(xs.mean()) - tw // 2, int(ys.min()) - 10
        while any(abs(x - gx) < tw and abs(y - gy) < 30 for gx, gy in geplaatst):
            y -= 30
        x = min(max(x, 4), uit.shape[1] - tw - 4)
        y = max(y, th + 8)
        geplaatst.append((x, y))
        cv.rectangle(uit, (x - 4, y - th - 6), (x + tw + 4, y + 6), (0, 0, 0), -1)
        cv.putText(uit, naam, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv.LINE_AA)
    return uit


def maak_foto(seed: int = 0):
    """Testfoto met frontale ringflits. Geeft (foto, scène) terug."""
    sc = bouw_scene(seed=seed)
    return render(sc, "frontaal", seed=seed + 1), sc


if __name__ == "__main__":
    import sys
    foto, sc = maak_foto()
    cv.imwrite(sys.argv[1] if len(sys.argv) > 1 else "profielen_foto.png", foto)
    cv.imwrite(sys.argv[2] if len(sys.argv) > 2 else "profielen_uitleg.png", uitleg_beeld(foto, sc.label, sc.namen))
