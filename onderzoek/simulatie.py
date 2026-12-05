"""Gesimuleerde tafelscène om methodes met meerdere foto's te testen.

De scène is een hoogtekaart (orthografische camera recht van boven) met:
  - twee rakende 'kussens' in exact dezelfde kleur (verschillende hoogte),
  - twee in elkaar gehaakte ringen in dezelfde grijze kleur (zoals kettingschakels),
  - een plat doosje met opdruk (textuur die geen objectrand is),
  - een tafel met lichte houtnerf.

render() belicht de scène met een richtingslicht onder een gegeven hoek, met Lambert-shading en
geworpen schaduwen (ray marching over de hoogtekaart). Zo ontstaan dezelfde effecten als bij een
echte multi-flash-opstelling: smalle schaduwen langs dieptesprongen aan de kant weg van de flits.

Beperkingen: alles is mat (Lambert), geen spiegelingen, geen perspectief, geen onderlinge reflecties.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

# Richting van het licht zoals gezien in het beeld: vector van de scène naar de lamp (x rechts, y omlaag)
RICHTINGEN = {
    "links": (-1.0, 0.0),
    "rechts": (1.0, 0.0),
    "boven": (0.0, -1.0),
    "onder": (0.0, 1.0),
}


@dataclass
class Scene:
    hoogte: np.ndarray   # float32, in pixels
    label: np.ndarray    # uint8, 0 = tafel, 1..n = object
    albedo: np.ndarray   # float32 HxWx3 in [0, 1], BGR


def _kussen(xx, yy, c, r, h, p=4.0):
    d = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / r
    return np.where(d < 1, h * np.clip(1 - d ** p, 0, 1) ** (1 / p), 0).astype(np.float32)


def _ring(xx, yy, c, groot, buis, phi_hoog, til):
    """Torus die op tafel ligt maar aan één kant opgetild is (hoogste punt in richting phi_hoog)."""
    dx, dy = xx - c[0], yy - c[1]
    rho = np.sqrt(dx * dx + dy * dy)
    phi = np.arctan2(dy, dx)
    d = np.abs(rho - groot)
    zc = buis + til * np.maximum(0.0, np.cos(phi - phi_hoog)) ** 2
    top = zc + np.sqrt(np.clip(buis * buis - d * d, 0, None))
    return np.where(d < buis, top, 0).astype(np.float32)


def maak_scene(w: int = 640, h: int = 480, verschuiving: dict[int, tuple[float, float]] | None = None,
               seed: int = 0) -> Scene:
    """Bouw de scène. `verschuiving` verplaatst objecten (label -> (dx, dy)), om een 'tik tegen de
    tafel' tussen twee opnames na te bootsen."""
    v = verschuiving or {}
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def sx(lbl, c):
        d = v.get(lbl, (0.0, 0.0))
        return (c[0] + d[0], c[1] + d[1])

    # ringen: A rond (230, 360), B rond (300, 360); ze kruisen elkaar in twee punten
    groot, buis = 70.0, 12.0
    ca, cb = sx(3, (230.0, 360.0)), sx(4, (300.0, 360.0))
    kruis_onder = np.arctan2(np.sqrt(3) / 2, 0.5)  # onderste kruispunt, vanuit het centrum van A gezien
    objecten = [
        (1, _kussen(xx, yy, sx(1, (150.0, 140.0)), 85.0, 45.0)),
        (2, _kussen(xx, yy, sx(2, (300.0, 140.0)), 70.0, 32.0)),
        # A ligt bovenop bij het onderste kruispunt, B bij het bovenste
        (3, _ring(xx, yy, ca, groot, buis, kruis_onder, 2.2 * buis)),
        (4, _ring(xx, yy, cb, groot, buis, kruis_onder - np.pi, 2.2 * buis)),  # bovenste kruispunt vanuit B
    ]
    doos = np.zeros((h, w), np.float32)
    x0, y0 = sx(5, (440.0, 60.0))
    doos[int(y0):int(y0) + 140, int(x0):int(x0) + 160] = 10.0
    objecten.append((5, doos))

    stapel = np.stack([np.zeros((h, w), np.float32)] + [o for _, o in objecten])
    label = stapel.argmax(0).astype(np.uint8)
    hoogte = stapel.max(0)

    # albedo
    nerf = cv.resize(rng.normal(0, 1, (h // 16, w // 2)).astype(np.float32), (w, h), interpolation=cv.INTER_CUBIC)
    tafel = np.dstack([0.36 + 0.03 * nerf, 0.40 + 0.03 * nerf, 0.46 + 0.03 * nerf])
    albedo = tafel.astype(np.float32)
    kleur = {1: (0.62, 0.68, 0.74), 2: (0.62, 0.68, 0.74), 3: (0.60, 0.60, 0.62), 4: (0.60, 0.60, 0.62)}
    for lbl, k in kleur.items():
        albedo[label == lbl] = k
    # doos met opdruk: strepen en blokken (textuurranden die geen objectranden zijn)
    opdruk = ((((xx - x0) // 20) + ((yy - y0) // 35)) % 2).astype(np.float32)
    doos_kleur = np.dstack([0.25 + 0.5 * opdruk, 0.45 + 0.3 * opdruk, 0.75 - 0.4 * opdruk])
    albedo[label == 5] = doos_kleur[label == 5]
    return Scene(hoogte, label, albedo)


def _normalen(hoogte: np.ndarray) -> np.ndarray:
    hy, hx = np.gradient(cv.GaussianBlur(hoogte, (0, 0), 0.7))
    n = np.dstack([-hx, -hy, np.ones_like(hoogte)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def lichtvector(richting: str | tuple[float, float], elevatie_graden: float) -> np.ndarray:
    a = np.array(RICHTINGEN[richting] if isinstance(richting, str) else richting, np.float32)
    a = a / (np.linalg.norm(a) + 1e-9)
    e = np.deg2rad(elevatie_graden)
    return np.array([a[0] * np.cos(e), a[1] * np.cos(e), np.sin(e)], np.float32)


def schaduw(hoogte: np.ndarray, richting: tuple[float, float], elevatie_graden: float) -> np.ndarray:
    """1 waar het punt in de schaduw ligt van een richtingslicht."""
    e = np.deg2rad(elevatie_graden)
    if e >= np.pi / 2 - 1e-3:
        return np.zeros_like(hoogte)
    stijging = np.tan(e)
    ax, ay = richting
    n = np.hypot(ax, ay)
    ax, ay = ax / n, ay / n
    stappen = int(np.ceil(float(hoogte.max()) / stijging)) + 1
    s = np.zeros_like(hoogte)
    for t in range(1, stappen + 1):
        m = np.float32([[1, 0, t * ax], [0, 1, t * ay]])
        verder = cv.warpAffine(hoogte, m, (hoogte.shape[1], hoogte.shape[0]),
                               flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderValue=0)
        s = np.maximum(s, (verder > hoogte + t * stijging + 0.5).astype(np.float32))
    return s


def render(scene: Scene, richting: str | tuple[float, float] | None, elevatie_graden: float = 70.0,
           omgeving: float = 0.15, flits: float = 0.85, ruis: float = 3.0, seed: int = 1) -> np.ndarray:
    """Foto van de scène. richting=None geeft alleen omgevingslicht (foto zonder flits).
    richting='frontaal' geeft een flits op de as van de lens (geen zichtbare schaduwen)."""
    rng = np.random.default_rng(seed)
    licht = np.full(scene.hoogte.shape, omgeving, np.float32)
    if richting is not None:
        if richting == "frontaal":
            l, sch = np.array([0, 0, 1], np.float32), 0.0
        else:
            l = lichtvector(richting, elevatie_graden)
            r = RICHTINGEN[richting] if isinstance(richting, str) else richting
            sch = schaduw(scene.hoogte, r, elevatie_graden)
        n = _normalen(scene.hoogte)
        licht = licht + flits * np.clip(n @ l, 0, None) * (1 - sch)
    img = scene.albedo * licht[..., None] * 255 + rng.normal(0, ruis, scene.albedo.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def referentie(label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(alle objectranden, contactranden tussen twee objecten) als dunne binaire kaarten."""
    k = np.ones((3, 3), np.uint8)
    hi, lo = cv.dilate(label, k), cv.erode(label, k)
    rand = ((hi != lo) * 255).astype(np.uint8)
    contact = ((hi != lo) & (lo > 0)) * 255
    rand = cv.ximgproc.thinning(rand)
    return rand, (contact.astype(np.uint8) & rand)
