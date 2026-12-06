"""Verzonnen profielen als DXF, voor de tests en de offline testbibliotheek.

Zelfde opbouw als een Reynaers-tekening (blokken voor buiten- en binnenschaal, polyamide strips met een arcering
op laag RI-HATCH-PI, een afgeronde hoek via bulge), maar met eigen maten: er staan geen tekeningen van een
fabrikant in de repository.
"""
from __future__ import annotations

import math


def _lw(punten, laag="RI-PROFILE", bulges=None):
    r = ["0", "LWPOLYLINE", "8", laag, "90", str(len(punten)), "70", "1"]
    for i, (x, y) in enumerate(punten):
        r += ["10", f"{x}", "20", f"{y}"]
        if bulges and bulges.get(i):
            r += ["42", f"{bulges[i]}"]
    return r


def _hatch(punten, laag):
    r = ["0", "HATCH", "8", laag, "2", "ANSI31", "70", "0", "91", "1", "92", "3", "72", "0", "73", "1",
         "93", str(len(punten))]
    for x, y in punten:
        r += ["10", f"{x}", "20", f"{y}"]
    return r + ["97", "0", "75", "0", "76", "1", "98", "0"]


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _klauwen(x_wand, richting, strips, dikte=2.0, diepte=3.0):
    """Punten langs een verticale wand (van onder naar boven) met klauwen rond de uiteinden van de strips, zodat
    de polyamide zoals in een echt profiel in de schaal vastzit. richting +1: klauwen naar rechts, -1: naar links."""
    x2 = x_wand + richting * diepte
    pts = []
    for y0, y1 in strips:
        pts += [(x_wand, y0 - dikte), (x2, y0 - dikte), (x2, y0), (x_wand, y0),
                (x_wand, y1), (x2, y1), (x2, y1 + dikte), (x_wand, y1 + dikte)]
    return pts


def _dxf(blokken: dict, insunits: int, breedte: float) -> bytes:
    r = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1032", "9", "$INSUNITS", "70", str(insunits),
         "0", "ENDSEC", "0", "SECTION", "2", "BLOCKS"]
    for naam, ents in blokken.items():
        r += ["0", "BLOCK", "8", "0", "2", naam, "70", "0", "10", "0", "20", "0", "3", naam] + ents + ["0", "ENDBLK"]
    r += ["0", "BLOCK", "8", "0", "2", "PROFIEL", "70", "0", "10", "0", "20", "0", "3", "PROFIEL"]
    for naam in blokken:
        r += ["0", "INSERT", "8", "0", "2", naam, "10", "0", "20", "0"]
    r += ["0", "ENDBLK", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES",
          "0", "LINE", "8", "RI-DIMENSION", "10", "0", "20", "-5", "11", f"{breedte}", "21", "-5",
          "0", "INSERT", "8", "0", "2", "PROFIEL", "10", "100", "20", "200",
          "0", "ENDSEC", "0", "EOF"]
    return ("\r\n".join(r) + "\r\n").encode("cp1252")


def profiel_a(insunits=4, schaal=1.0, met_arcering=True) -> bytes:
    """Kader 60 x 50 mm: binnenschaal links (0I5...), buitenschaal rechts (0E5...) met een afgeronde hoek (r 5),
    twee polyamide strips (0000001L/R) ertussen."""
    S = lambda pts: [(x * schaal, y * schaal) for x, y in pts]  # noqa: E731
    pa = lambda pts: _lw(S(pts)) + (_hatch(S(pts), "RI-HATCH-PI") if met_arcering else [])  # noqa: E731
    strips = [(4, 8), (42, 46)]
    rechts = _klauwen(38, -1, strips)[::-1]
    return _dxf({
        "0I5TEST": _lw(S([(0, 0), (22, 0)] + _klauwen(22, 1, strips) + [(22, 50), (0, 50)])) + _lw(S(_rect(2, 2, 20, 48))),
        "0E5TEST": _lw(S([(38, 0), (60, 0), (60, 45), (55, 50), (38, 50)] + rechts),
                       bulges={2: math.tan(math.radians(90) / 4)})
                   + _lw(S(_rect(40, 2, 58, 47))),
        "0000001L": pa(_rect(22, 4, 38, 8)),
        "0000001R": pa(_rect(22, 42, 38, 46)),
    }, insunits, 60 * schaal)


def profiel_b() -> bytes:
    """Kader 88 x 40 mm: buitenschaal met twee kamers en een lip, binnenschaal met één kamer en een lip,
    twee polyamide strips."""
    pa = lambda pts: _lw(pts) + _hatch(pts, "RI-HATCH-PI")  # noqa: E731
    strips = [(4, 8), (32, 36)]
    return _dxf({
        "0E5TWEE": _lw([(0, 0), (30, 0)] + _klauwen(30, 1, strips) + [(30, 40), (0, 40), (0, 30), (-4, 30), (-4, 27), (0, 27)])
                   + _lw(_rect(2, 2, 14, 38)) + _lw(_rect(16, 2, 28, 38)),
        "0I5TWEE": _lw([(50, 0), (80, 0), (80, 30), (84, 30), (84, 33), (80, 33), (80, 40), (50, 40)]
                       + _klauwen(50, -1, strips)[::-1])
                   + _lw(_rect(52, 2, 78, 38)),
        "0000002L": pa(_rect(30, 4, 50, 8)),
        "0000002R": pa(_rect(30, 32, 50, 36)),
    }, 4, 88)


VOORBEELDEN = {"TEST.0001.XX": ("test0001.dxf", profiel_a), "TEST.0002.XX": ("test0002.dxf", profiel_b)}
