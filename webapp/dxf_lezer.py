"""DXF-doorsnede inlezen: blokken oplossen, contouren sluiten, onderdelen en hun rol bepalen.

Python-versie van de DXF-kern van de ProVision-profielviewer (viewer/dxf-core.js), zonder extra pakketten.
Leest ASCII-DXF (R12 tot en met 2018). Ondersteund: LINE, ARC, CIRCLE, ELLIPSE, LWPOLYLINE, POLYLINE,
SPLINE, HATCH (polylijn- en randlussen), SOLID, INSERT (genest, met rijen en kolommen) en DIMENSION-blokken.

Werkwijze
  1. Alle entiteiten naar wereldcoördinaten in mm ($INSUNITS; 0 = zonder eenheid -> mm).
  2. Lijnen op de profiellagen (RI-PROFILE, ...) per eigenaar (het blok dat ze rechtstreeks bevat) tot
     gesloten lussen koppelen (vangafstand 0,05 mm) en nesten: even diepte = buitenrand, oneven = gat.
  3. Rol per onderdeel volgens de regels van de klant (klant_dxf_regel): eerst de arceringslaag van een
     arcering in hetzelfde blok (of met dezelfde vorm), dan de bloknaam, anders 'aluminium'.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

D2R = math.pi / 180
EENHEDEN = {0: 1.0, 1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}
EENHEID_NAAM = {0: "zonder eenheid", 1: "inch", 2: "voet", 4: "mm", 5: "cm", 6: "m"}
KOORDEFOUT_MM = 0.0005   # bogen worden opgedeeld met hoogstens deze afwijking (bij r <= 50 mm)
VANG_MM = 0.05           # open lijnstukken waarvan de uiteinden zo dicht liggen, worden gekoppeld

# Regels als de klant er geen heeft (zelfde als de Reynaers-regels in klant_dxf_regel)
STANDAARD_REGELS = [
    {"bron": "arceringslaag", "patroon": "%HATCH-PI", "rol": "polyamide", "prioriteit": 10},
    {"bron": "bloknaam", "patroon": "0E5%", "rol": "aluminium_buiten", "prioriteit": 20},
    {"bron": "bloknaam", "patroon": "0I5%", "rol": "aluminium_binnen", "prioriteit": 20},
]


class DxfFout(Exception):
    pass


# ---------------------------------------------------------------------------
# Inlezen
# ---------------------------------------------------------------------------

@dataclass
class Entiteit:
    type: str
    laag: str
    d: list            # [(groepcode, waarde), ...]
    verts: list | None = None


@dataclass
class Document:
    header: dict
    blokken: dict
    entiteiten: list
    versie: str = ""


def _tekst(data: bytes | str) -> str:
    if isinstance(data, str):
        return data
    if data[:22] == b"AutoCAD Binary DXF\r\n\x1a\x00":
        raise DxfFout("binaire DXF wordt niet ondersteund: bewaar de tekening als ASCII-DXF")
    for cod in ("utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(cod)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", "replace")


def lees(data: bytes | str) -> Document:
    regels = _tekst(data).splitlines()
    paren = []
    for i in range(0, len(regels) - 1, 2):
        try:
            paren.append((int(regels[i].strip()), regels[i + 1].strip()))
        except ValueError as e:
            raise DxfFout(f"geen geldige DXF (regel {i + 1}: groepcode verwacht)") from e
    if not paren or paren[0] != (0, "SECTION"):
        raise DxfFout("geen geldige DXF: het bestand begint niet met een SECTION")
    header, blokken, ents = {}, {}, []
    i, n = 0, len(paren)

    def einde(k):
        return paren[k] == (0, "ENDSEC")

    while i < n:
        if paren[i] == (0, "SECTION") and i + 1 < n:
            naam = paren[i + 1][1]
            i += 2
            if naam == "HEADER":
                while i < n and not einde(i):
                    if paren[i][0] == 9 and i + 1 < n:
                        header[paren[i][1]] = paren[i + 1][1]
                    i += 1
            elif naam in ("BLOCKS", "ENTITIES"):
                blk = poly = None
                while i < n and not einde(i):
                    if paren[i][0] != 0:
                        i += 1
                        continue
                    t = paren[i][1]
                    i += 1
                    d = []
                    while i < n and paren[i][0] != 0:
                        d.append(paren[i])
                        i += 1
                    if t == "BLOCK":
                        bnaam = _get(d, 2) or _get(d, 3)
                        blk = {"naam": bnaam, "basis": (_num(d, 10), _num(d, 20)), "ents": []}
                        blokken[bnaam] = blk
                    elif t == "ENDBLK":
                        blk = None
                    elif t == "VERTEX":
                        if poly is not None:
                            poly.verts.append(d)
                    elif t == "SEQEND":
                        poly = None
                    else:
                        e = Entiteit(t, _get(d, 8) or "0", d)
                        if t == "POLYLINE":
                            e.verts = []
                            poly = e
                        (blk["ents"] if blk else ents).append(e)
            else:
                while i < n and not einde(i):
                    i += 1
        i += 1
    return Document(header, blokken, ents, header.get("$ACADVER", ""))


def _get(d, c, standaard=None):
    for k, v in d:
        if k == c:
            return v
    return standaard


def _num(d, c, standaard=0.0):
    v = _get(d, c)
    try:
        return float(v) if v is not None else standaard
    except ValueError:
        return standaard


def _alle(d, c):
    return [float(v) for k, v in d if k == c]


# ---------------------------------------------------------------------------
# Meetkunde
# ---------------------------------------------------------------------------
# affiene matrix (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f
I = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mul(m, n):
    return (m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1], m[0] * n[2] + m[2] * n[3],
            m[1] * n[2] + m[3] * n[3], m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5])


def _ap(m, p):
    return (m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5])


def _T(x, y):
    return (1.0, 0.0, 0.0, 1.0, x, y)


def _R(a):
    return (math.cos(a), math.sin(a), -math.sin(a), math.cos(a), 0.0, 0.0)


def _S(x, y):
    return (x, 0.0, 0.0, y, 0.0, 0.0)


def boogpunten(cx, cy, r, a0, zwaai):
    tol = KOORDEFOUT_MM * max(1.0, r / 50)
    stap = 2 * math.acos(max(-1.0, 1 - tol / r)) if r > tol else math.pi / 2
    stap = max(min(stap, math.pi / 18), math.pi / 180)
    n = max(2, math.ceil(abs(zwaai) / stap))
    return [(cx + r * math.cos(a0 + zwaai * k / n), cy + r * math.sin(a0 + zwaai * k / n)) for k in range(n + 1)]


def _bulge_naar(p, q, b, uit):
    if abs(b) < 1e-9:
        uit.append(q)
        return
    dx, dy = q[0] - p[0], q[1] - p[1]
    c = math.hypot(dx, dy)
    if c < 1e-12:
        return
    off = c * (1 - b * b) / (4 * b)
    cx, cy = (p[0] + q[0]) / 2 - dy / c * off, (p[1] + q[1]) / 2 + dx / c * off
    pts = boogpunten(cx, cy, math.hypot(p[0] - cx, p[1] - cy), math.atan2(p[1] - cy, p[0] - cx), 4 * math.atan(b))
    uit.extend(pts[1:-1])
    uit.append(q)


def _bulge_poly(vs, gesloten):
    if not vs:
        return []
    uit = [(vs[0][0], vs[0][1])]
    n = len(vs)
    for k in range(n if gesloten else n - 1):
        a, b = vs[k], vs[(k + 1) % n]
        _bulge_naar((a[0], a[1]), (b[0], b[1]), a[2], uit)
    if gesloten and len(uit) > 1:
        uit.pop()
    return uit


def _de_boor(graad, knopen, ctrl, w, n):
    uit = []
    lo, hi = knopen[graad], knopen[len(knopen) - graad - 1]
    for s in range(n + 1):
        t = lo + (hi - lo) * s / n
        k = graad
        while k < len(knopen) - graad - 2 and t >= knopen[k + 1]:
            k += 1
        d = []
        for j in range(graad + 1):
            idx = j + k - graad
            c = ctrl[idx] if idx < len(ctrl) else ctrl[-1]
            ww = (w[idx] if w and idx < len(w) else 1.0) or 1.0
            d.append([c[0] * ww, c[1] * ww, ww])
        for r in range(1, graad + 1):
            for j in range(graad, r - 1, -1):
                den = knopen[j + 1 + k - r] - knopen[j + k - graad]
                a = (t - knopen[j + k - graad]) / den if den else 0.0
                d[j] = [(1 - a) * d[j - 1][i] + a * d[j][i] for i in range(3)]
        uit.append((d[graad][0] / d[graad][2], d[graad][1] / d[graad][2]))
    return uit


def _lw_verts(d):
    vs = []
    for c, v in d:
        if c == 10:
            vs.append([float(v), 0.0, 0.0])
        elif c == 20 and vs:
            vs[-1][1] = float(v)
        elif c == 42 and vs:
            vs[-1][2] = float(v)
    return vs


def _ellips(g, t0, t1, n):
    cx, cy, mx, my, ra = _num(g, 10), _num(g, 20), _num(g, 11), _num(g, 21), _num(g, 40)
    return [(cx + mx * math.cos(a) - my * ra * math.sin(a), cy + my * math.cos(a) + mx * ra * math.sin(a))
            for a in (t0 + (t1 - t0) * s / n for s in range(n + 1))]


def _arceringslussen(d):
    lussen = []
    i = next((k for k, p in enumerate(d) if p[0] == 91), None)
    if i is None:
        return lussen
    aantal = int(float(d[i][1]))
    i += 1
    for _ in range(aantal):
        while i < len(d) and d[i][0] != 92:
            i += 1
        if i >= len(d):
            break
        vlag = int(float(d[i][1]))
        i += 1
        if vlag & 2:  # polylijnlus
            while i < len(d) and d[i][0] != 93:
                i += 1
            if i >= len(d):
                break
            n = int(float(d[i][1]))
            i += 1
            vs = []
            while i < len(d):
                c = d[i][0]
                if c == 10:
                    if len(vs) == n:
                        break
                    vs.append([float(d[i][1]), 0.0, 0.0])
                elif c == 20 and vs:
                    vs[-1][1] = float(d[i][1])
                elif c == 42 and vs:
                    vs[-1][2] = float(d[i][1])
                elif c != 72 and c != 73:
                    break
                i += 1
            lussen.append(_bulge_poly(vs, True))
        else:  # lus uit randstukken
            while i < len(d) and d[i][0] != 93:
                i += 1
            if i >= len(d):
                break
            ne = int(float(d[i][1]))
            i += 1
            pts = []

            def voeg(arr):
                for p in arr:
                    if not pts or math.hypot(pts[-1][0] - p[0], pts[-1][1] - p[1]) > 1e-7:
                        pts.append(p)

            for _e in range(ne):
                while i < len(d) and d[i][0] != 72:
                    i += 1
                if i >= len(d):
                    break
                t = int(float(d[i][1]))
                i += 1
                g = []
                while i < len(d) and d[i][0] not in (72, 97, 92, 75):
                    g.append(d[i])
                    i += 1
                if t == 1:
                    voeg([(_num(g, 10), _num(g, 20)), (_num(g, 11), _num(g, 21))])
                elif t in (2, 3):
                    tegen = _num(g, 73, 1) != 0
                    a0, a1 = _num(g, 50) * D2R, _num(g, 51) * D2R
                    if a1 <= a0:
                        a1 += 2 * math.pi
                    pts2 = (boogpunten(_num(g, 10), _num(g, 20), _num(g, 40), a0, a1 - a0) if t == 2
                            else _ellips(g, a0, a1, 64))
                    if not tegen:
                        pts2 = [(p[0], 2 * _num(g, 20) - p[1]) for p in pts2]
                    voeg(pts2)
                elif t == 4:
                    ys = _alle(g, 20)
                    voeg([(float(v), ys[j]) for j, v in enumerate(v for c, v in g if c == 10) if j < len(ys)])
            if len(pts) > 2:
                if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
                    pts.pop()
                lussen.append(pts)
    return lussen


# ---------------------------------------------------------------------------
# Plat maken: alles naar wereldcoördinaten in mm, met eigenaar
# ---------------------------------------------------------------------------

@dataclass
class Eigenaar:
    sleutel: str
    blok: str
    ouder: "Eigenaar | None" = None


@dataclass
class Prim:
    soort: str          # 'lijn' of 'vlak'
    laag: str
    eigenaar: Eigenaar
    bron: str
    pts: list = None    # lijn
    gesloten: bool = False
    lussen: list = None  # vlak


def plat(doc: Document, schaal: float):
    prims, maten = [], []
    teller = [0]

    def loop(ents, M, eigenaar, ouderlaag, diepte):
        if diepte > 24:
            return
        for e in ents:
            d = e.d
            laag = ouderlaag if (e.laag == "0" and ouderlaag) else e.laag
            Mx = _mul(M, (-1.0, 0.0, 0.0, 1.0, 0.0, 0.0)) if _num(d, 230, 1) < 0 else M

            def lijn(pts, gesloten):
                if len(pts) > 1:
                    prims.append(Prim("lijn", laag, eigenaar, e.type, [_ap(Mx, p) for p in pts], gesloten))

            t = e.type
            if t == "LINE":
                lijn([(_num(d, 10), _num(d, 20)), (_num(d, 11), _num(d, 21))], False)
            elif t == "ARC":
                a0, a1 = _num(d, 50) * D2R, _num(d, 51) * D2R
                if a1 <= a0:
                    a1 += 2 * math.pi
                lijn(boogpunten(_num(d, 10), _num(d, 20), _num(d, 40), a0, a1 - a0), False)
            elif t == "CIRCLE":
                p = boogpunten(_num(d, 10), _num(d, 20), _num(d, 40), 0, 2 * math.pi)
                p.pop()
                lijn(p, True)
            elif t == "ELLIPSE":
                t0, t1 = _num(d, 41), _num(d, 42, 2 * math.pi)
                if t1 <= t0:
                    t1 += 2 * math.pi
                vol = abs(t1 - t0 - 2 * math.pi) < 1e-6
                p = _ellips(d, t0, t1, 96)
                if vol:
                    p.pop()
                lijn(p, vol)
            elif t == "LWPOLYLINE":
                g = (int(_num(d, 70)) & 1) == 1
                lijn(_bulge_poly(_lw_verts(d), g), g)
            elif t == "POLYLINE":
                g = (int(_num(d, 70)) & 1) == 1
                vs = [[_num(v, 10), _num(v, 20), _num(v, 42)] for v in (e.verts or [])]
                lijn(_bulge_poly(vs, g), g)
            elif t == "SPLINE":
                graad, knopen, w = int(_num(d, 71, 3)), _alle(d, 40), _alle(d, 41)
                cx, cy, fx, fy = _alle(d, 10), _alle(d, 20), _alle(d, 11), _alle(d, 21)
                g = (int(_num(d, 70)) & 1) == 1
                if len(cx) > graad and len(knopen) == len(cx) + graad + 1:
                    pts = _de_boor(graad, knopen, list(zip(cx, cy)), w if len(w) == len(cx) else None,
                                   max(32, len(cx) * 12))
                else:
                    pts = list(zip(fx, fy)) if fx else list(zip(cx, cy))
                lijn(pts, g)
            elif t in ("SOLID", "TRACE"):
                q = [(_num(d, 10), _num(d, 20)), (_num(d, 11), _num(d, 21)), (_num(d, 13), _num(d, 23)),
                     (_num(d, 12), _num(d, 22))]
                prims.append(Prim("vlak", laag, eigenaar, t, lussen=[[_ap(Mx, p) for p in q]]))
            elif t == "HATCH":
                lussen = [[_ap(Mx, p) for p in lus] for lus in _arceringslussen(d)]
                lussen = [lus for lus in lussen if len(lus) > 2]
                if lussen:
                    prims.append(Prim("vlak", laag, eigenaar, "HATCH", lussen=lussen))
            elif t == "INSERT":
                b = doc.blokken.get(_get(d, 2))
                if not b:
                    continue
                sx, sy, rot = _num(d, 41, 1), _num(d, 42, 1), _num(d, 50) * D2R
                nc, nr = max(1, int(_num(d, 70, 1))), max(1, int(_num(d, 71, 1)))
                dc, dr = _num(d, 44), _num(d, 45)
                for c in range(nc):
                    for r in range(nr):
                        Mi = _mul(_T(_num(d, 10), _num(d, 20)),
                                  _mul(_R(rot), _mul(_T(c * dc, r * dr), _mul(_S(sx, sy), _T(-b["basis"][0], -b["basis"][1])))))
                        teller[0] += 1
                        eig = Eigenaar(f"{eigenaar.sleutel}/{b['naam']}#{teller[0]}", b["naam"], eigenaar)
                        loop(b["ents"], _mul(Mx, Mi), eig, laag, diepte + 1)
            elif t == "DIMENSION":
                m = _num(d, 42, float("nan"))
                if not math.isnan(m):
                    maten.append({"waarde_mm": m * schaal, "laag": laag})
                # de lijnen van een maatblok tellen niet mee als profiel (andere laag)
    loop(doc.entiteiten, _S(schaal, schaal), Eigenaar("root", "(modelruimte)"), None, 0)
    return prims, maten


# ---------------------------------------------------------------------------
# Lussen en vormen
# ---------------------------------------------------------------------------

def _afst(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def opp(pts) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        s += a[0] * b[1] - b[0] * a[1]
    return s / 2


def omtrek(pts) -> float:
    return sum(_afst(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts)))


def kader(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def in_veelhoek(p, pts) -> bool:
    c = False
    j = len(pts) - 1
    for i in range(len(pts)):
        a, b = pts[i], pts[j]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            c = not c
        j = i
    return c


def _lengte(pts):
    return sum(_afst(pts[i - 1], pts[i]) for i in range(1, len(pts)))


def lussen_uit(lijnen, vang, stats):
    lussen, open_ = [], []
    for p in lijnen:
        pts = []
        for q in p.pts:
            if not pts or _afst(pts[-1], q) > 1e-6:
                pts.append(q)
            else:
                stats["dubbel"] += 1
        if len(pts) < 2 or _lengte(pts) < 0.01:
            stats["klein"] += 1
            continue
        if p.gesloten:
            if _afst(pts[0], pts[-1]) < 1e-6:
                pts.pop()
            if len(pts) > 2:
                lussen.append(pts)
        elif len(pts) > 2 and _afst(pts[0], pts[-1]) < vang:
            pts.pop()
            lussen.append(pts)
        else:
            open_.append(pts)
    while open_:
        ketting, gegroeid = open_.pop(), True
        while gegroeid:
            gegroeid = False
            if len(ketting) > 2 and _afst(ketting[0], ketting[-1]) < vang:
                break
            eind, begin = ketting[-1], ketting[0]
            for j, s in enumerate(open_):
                if _afst(eind, s[0]) < vang:
                    ketting = ketting + s[1:]
                elif _afst(eind, s[-1]) < vang:
                    ketting = ketting + s[:-1][::-1]
                elif _afst(begin, s[-1]) < vang:
                    ketting = s[:-1] + ketting
                elif _afst(begin, s[0]) < vang:
                    ketting = s[1:][::-1] + ketting
                else:
                    continue
                open_.pop(j)
                gegroeid = True
                break
        if len(ketting) > 3 and _afst(ketting[0], ketting[-1]) < vang:
            ketting.pop()
            lussen.append(ketting)
            stats["gekoppeld"] += 1
        else:
            stats["open"] += 1
    return lussen


@dataclass
class Vorm:
    buiten: list
    gaten: list
    kader: tuple
    bruto: float
    netto: float = 0.0


def nest(lussen) -> list[Vorm]:
    L = sorted(({"pts": p, "a": opp(p), "bb": kader(p)} for p in lussen), key=lambda x: -abs(x["a"]))
    for i, me in enumerate(L):
        me["ouder"] = None
        pts = me["pts"]
        monsters = [pts[0], pts[len(pts) // 3], pts[2 * len(pts) // 3]]
        for j in range(i - 1, -1, -1):
            o = L[j]
            if abs(o["a"]) <= abs(me["a"]):
                continue
            bb, ob = me["bb"], o["bb"]
            if bb[0] < ob[0] - 1e-6 or bb[1] < ob[1] - 1e-6 or bb[2] > ob[2] + 1e-6 or bb[3] > ob[3] + 1e-6:
                continue
            if sum(in_veelhoek(s, o["pts"]) for s in monsters) >= 2:
                me["ouder"] = j
                break
        me["diepte"] = L[me["ouder"]]["diepte"] + 1 if me["ouder"] is not None else 0
    vormen = []
    for i, lus in enumerate(L):
        if lus["diepte"] % 2 == 0:
            gaten = [h["pts"] for h in L if h["ouder"] == i]
            v = Vorm(_ccw(lus["pts"], True), [_ccw(g, False) for g in gaten], lus["bb"], abs(lus["a"]))
            v.netto = v.bruto - sum(abs(opp(g)) for g in gaten)
            vormen.append(v)
    return vormen


def _ccw(pts, tegen):
    """Buitenrand tegen de klok in, gaten met de klok mee (zoals GeoJSON)."""
    return list(pts) if (opp(pts) > 0) == tegen else list(pts)[::-1]


# ---------------------------------------------------------------------------
# Rollen
# ---------------------------------------------------------------------------

def _like(patroon: str) -> re.Pattern:
    """SQL LIKE (zoals in klant_dxf_regel) naar een reguliere expressie."""
    rx = "".join(".*" if c == "%" else "." if c == "_" else re.escape(c) for c in patroon)
    return re.compile(rf"^{rx}$", re.IGNORECASE)


def rol_volgens_regels(regels, bloknaam: str | None, arceringslaag: str | None, laag: str | None = None) -> tuple[str, str]:
    """Zelfde volgorde als public.dxf_rol(): arceringslaag eerst, dan prioriteit. Geeft (rol, reden)."""
    volg = sorted(regels, key=lambda r: (r["bron"] != "arceringslaag", r.get("prioriteit", 100)))
    for r in volg:
        waarde = {"arceringslaag": arceringslaag, "bloknaam": bloknaam, "laag": laag}.get(r["bron"])
        if waarde and _like(r["patroon"]).match(waarde):
            return r["rol"], f"{r['bron']} {waarde} ~ {r['patroon']}"
    return "aluminium", "geen regel van toepassing"


PROFIELLAAG = re.compile(r"PROFIL|CONTOUR|KONTUR|OUTLINE", re.I)
GEEN_PROFIEL = re.compile(r"DIM|MAAT|TEXT|TEKST|DEFPOINT|HATCH|ARCER|PAINT|VERF|CENT|AS$|AXIS|CONSTR|HULP|BORDER|KADER", re.I)


def profiellagen(lagen: dict) -> set[str]:
    namen = [n for n, l in lagen.items() if l["lijnen"]]
    prof = [n for n in namen if PROFIELLAAG.search(n)]
    return set(prof) if prof else {n for n in namen if not GEEN_PROFIEL.search(n)}


# ---------------------------------------------------------------------------
# Analyse
# ---------------------------------------------------------------------------

@dataclass
class Onderdeel:
    blok: str
    rol: str
    reden: str
    vorm: Vorm
    arceringslaag: str | None = None


@dataclass
class Resultaat:
    eenheid_code: int
    eenheid: str
    schaal: float
    versie: str
    aantal_entiteiten: int
    lagen: dict
    profiellagen: set
    onderdelen: list[Onderdeel]
    stats: dict
    maten: list
    kader: tuple | None = None
    meldingen: list = field(default_factory=list)

    @property
    def breedte(self):
        return self.kader[2] - self.kader[0] if self.kader else 0.0

    @property
    def hoogte(self):
        return self.kader[3] - self.kader[1] if self.kader else 0.0

    def oppervlakte(self, polyamide: bool) -> float:
        return sum(o.vorm.netto for o in self.onderdelen if (o.rol == "polyamide") == polyamide)


def analyseer(data: bytes | str, regels: list[dict] | None = None, eenheid: int | None = None,
              melding=None) -> Resultaat:
    """Volledige analyse. regels: rijen uit klant_dxf_regel (bron, patroon, rol, prioriteit)."""
    zeg = melding or (lambda t: None)
    doc = lees(data)
    regels = regels or STANDAARD_REGELS
    insu = int(float(doc.header.get("$INSUNITS", "0") or 0))
    code = eenheid if eenheid is not None else (insu if insu in EENHEDEN else 0)
    schaal = EENHEDEN.get(code, 1.0)
    zeg(f"DXF-versie {doc.versie or '?'} · {len(doc.entiteiten)} entiteiten in de modelruimte · "
        f"{len([b for b in doc.blokken if not b.startswith('*')])} blokken")
    zeg(f"eenheid: $INSUNITS = {insu} ({EENHEID_NAAM.get(insu, '?')}) -> gerekend in mm (x {schaal:g})")

    prims, maten = plat(doc, schaal)
    lagen: dict[str, dict] = {}
    for p in prims:
        l = lagen.setdefault(p.laag, {"lijnen": 0, "vlakken": 0})
        l["lijnen" if p.soort == "lijn" else "vlakken"] += 1
    geom = profiellagen(lagen)
    zeg("lagen: " + ", ".join(f"{n} ({l['lijnen']} lijnen, {l['vlakken']} vlakken)" for n, l in sorted(lagen.items())))
    zeg("profiellagen: " + (", ".join(sorted(geom)) or "geen"))

    stats = {"dubbel": 0, "klein": 0, "open": 0, "gekoppeld": 0}
    per_eigenaar: dict[str, tuple[Eigenaar, list]] = {}
    for p in prims:
        if p.soort == "lijn" and p.laag in geom:
            per_eigenaar.setdefault(p.eigenaar.sleutel, (p.eigenaar, []))[1].append(p)
    vlakken = [p for p in prims if p.soort == "vlak"]

    onderdelen: list[Onderdeel] = []
    for eig, lijnen in per_eigenaar.values():
        vormen = nest(lussen_uit(lijnen, VANG_MM, stats))
        if not vormen:
            continue
        eigen = [v for v in vlakken if v.eigenaar.sleutel == eig.sleutel]
        arceringsregels = [_like(r["patroon"]) for r in regels if r["bron"] == "arceringslaag"]
        voorkeur = [v for v in eigen if any(rx.match(v.laag) for rx in arceringsregels)] or eigen
        for vorm in vormen:
            laag = voorkeur[0].laag if voorkeur else None
            if laag is None:  # arcering elders met dezelfde vorm (oppervlakte en kader)
                for f in vlakken:
                    for fl in f.lussen:
                        fb = kader(fl)
                        if (abs(abs(opp(fl)) - vorm.bruto) / vorm.bruto < 0.06 and abs(fb[0] - vorm.kader[0]) < 0.3
                                and abs(fb[3] - vorm.kader[3]) < 0.3):
                            laag = f.laag
            rol, reden = rol_volgens_regels(regels, eig.blok if eig.blok != "(modelruimte)" else None, laag)
            onderdelen.append(Onderdeel(eig.blok, rol, reden, vorm, laag))
    if stats["open"]:
        zeg(f"let op: {stats['open']} lijnketting(en) bleven open en tellen niet mee")
    if not onderdelen:
        raise DxfFout("geen gesloten contouren gevonden op de profiellagen " + (", ".join(sorted(geom)) or "(geen)"))

    x0 = min(o.vorm.kader[0] for o in onderdelen)
    y0 = min(o.vorm.kader[1] for o in onderdelen)
    x1 = max(o.vorm.kader[2] for o in onderdelen)
    y1 = max(o.vorm.kader[3] for o in onderdelen)
    return Resultaat(code, EENHEID_NAAM.get(insu, "?"), schaal, doc.versie, len(doc.entiteiten), lagen, geom,
                     onderdelen, stats, maten, (x0, y0, x1, y1))


def naar_oorsprong(res: Resultaat) -> None:
    """Verschuif alle onderdelen zodat het omsluitende kader in (0, 0) begint (zoals de bestaande geometrie)."""
    dx, dy = res.kader[0], res.kader[1]

    def v(pts):
        return [(round(x - dx, 6), round(y - dy, 6)) for x, y in pts]

    for o in res.onderdelen:
        o.vorm.buiten = v(o.vorm.buiten)
        o.vorm.gaten = [v(g) for g in o.vorm.gaten]
        k = o.vorm.kader
        o.vorm.kader = (k[0] - dx, k[1] - dy, k[2] - dx, k[3] - dy)
    res.kader = (0.0, 0.0, res.kader[2] - dx, res.kader[3] - dy)


def als_geojson(vormen: list[Vorm], decimalen: int = 5) -> dict:
    def ring(pts):
        r = [[round(x, decimalen), round(y, decimalen)] for x, y in pts]
        return r + [r[0]]
    return {"type": "MultiPolygon", "coordinates": [[ring(v.buiten)] + [ring(g) for g in v.gaten] for v in vormen]}
