"""Eén herkenningstaak: stappen met voortgang, resultaat en beelden (draait in een achtergrondthread)."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from collections import Counter

import cv2 as cv
import numpy as np

from . import ROOT  # noqa: F401
from . import segmentatie as sg
import herkenning as hk  # noqa: E402

STAPPEN = [
    ("opnames", "Opnames inlezen"),
    ("segmentatie", "Profielen op de foto zoeken (segmentatie)"),
    ("vectoren", "Vorm per segment berekenen (vorm_v1)"),
    ("kandidaten", "Kandidaten zoeken in Supabase (vector + beeldverhouding)"),
    ("ankers", "Overlay met vrije schaal (ankerpunten)"),
    ("schaal", "Gedeelde schaal bepalen"),
    ("maat", "Op maat zoeken in Supabase (breedte en hoogte, ±8 %)"),
    ("hoeken", "Samengevoegde segmenten: hoeken in mm"),
    ("herschatten", "Schaal herschatten"),
    ("dxf", "DXF op de foto tekenen"),
]

KLEUREN = [(60, 180, 255), (255, 140, 60), (80, 220, 80), (200, 90, 220), (60, 220, 230), (230, 90, 90),
           (150, 150, 255), (90, 200, 160), (255, 200, 90), (180, 120, 60)]  # BGR

PARAMS = {"top_k": 8, "anker_afstand": 0.6}  # zie README: de vector is bij echte profielen minder scherp


class Taak:
    def __init__(self, basismap: str | None = None, titel: str = "", stappen=None):
        self.id = uuid.uuid4().hex[:12]
        self.titel = titel
        self.map = tempfile.mkdtemp(prefix=f"herkenning_{self.id}_", dir=basismap)
        self.status = "wacht"
        self.fout: str | None = None
        self.start = time.time()
        self.einde: float | None = None
        self.resultaat: dict | None = None
        self.beelden: list[tuple[str, str]] = []   # (bestandsnaam, titel)
        self._lock = threading.Lock()
        self.stappen = {k: {"id": k, "titel": t, "status": "wacht", "regels": [], "start": None, "duur": None}
                        for k, t in (stappen or STAPPEN)}

    # -- voortgang -------------------------------------------------------------
    def melding(self, stap: str, tekst: str, status: str = "bezig") -> None:
        with self._lock:
            s = self.stappen.get(stap)
            if s is None:
                return
            nu = time.time()
            if s["start"] is None:
                s["start"] = nu
            if tekst:
                s["regels"].append(tekst)
                if len(s["regels"]) > 200:
                    del s["regels"][:50]
            if status in ("klaar", "fout", "overgeslagen"):
                s["status"], s["duur"] = status, round(nu - s["start"], 2)
            elif s["status"] in ("wacht", "klaar"):
                s["status"] = "bezig"

    def als_json(self) -> dict:
        with self._lock:
            return {"id": self.id, "titel": self.titel, "status": self.status, "fout": self.fout,
                    "duur": round((self.einde or time.time()) - self.start, 1),
                    "stappen": [dict(s, regels=list(s["regels"])) for s in self.stappen.values()],
                    "beelden": [{"naam": n, "titel": t} for n, t in self.beelden],
                    "resultaat": self.resultaat}

    def pad(self, naam: str) -> str:
        return os.path.join(self.map, os.path.basename(naam))

    def opruimen(self) -> None:
        shutil.rmtree(self.map, ignore_errors=True)

    def _bewaar(self, naam: str, img: np.ndarray, titel: str) -> None:
        ext = os.path.splitext(naam)[1]
        ok, buf = cv.imencode(ext, img, [cv.IMWRITE_JPEG_QUALITY, 90] if ext == ".jpg" else [])
        if ok:
            buf.tofile(self.pad(naam))
            with self._lock:
                self.beelden.append((naam, titel))

    # -- uitvoeren -------------------------------------------------------------
    def voer_uit(self, opnames, bib, zoeker=None, max_zijde: int = 2000,
                 dxf_link=None) -> None:
        self.status = "bezig"
        try:
            self._voer_uit(opnames, bib, zoeker, max_zijde, dxf_link)
            self.status = "klaar"
        except Exception as e:  # de fout tonen in de interface
            self.status, self.fout = "fout", f"{type(e).__name__}: {e}"
            traceback.print_exc()
            with self._lock:
                for s in self.stappen.values():
                    if s["status"] == "bezig":
                        s["status"] = "fout"
        finally:
            self.einde = time.time()
            with self._lock:
                for s in self.stappen.values():
                    if s["status"] == "bezig":
                        s["status"] = "klaar"
                    elif s["status"] == "wacht":
                        s["status"] = "overgeslagen"

    def _voer_uit(self, opnames, bib, zoeker, max_zijde, dxf_link):
        if callable(opnames):  # bv. een testfoto die nog gemaakt moet worden
            self.melding("opnames", "testopnames maken met de profielen uit de bibliotheek")
            opnames = opnames()
        fr = opnames["frontaal"]
        self.melding("opnames", f"frontale foto {fr.shape[1]} x {fr.shape[0]} px")
        extra = [k for k in sg.OPNAMES if k != "frontaal" and k in opnames]
        self.melding("opnames", "extra opnames: " + (", ".join(extra) if extra else "geen"), "klaar")

        s = sg.segmenteer(opnames, max_zijde)
        self.melding("segmentatie", f"methode: {s.methode}")
        for r in s.meldingen:
            self.melding("segmentatie", r)
        self._bewaar("foto.jpg", s.frontaal, "Foto")
        self._bewaar("segmenten.png", _kleur_segmenten(s), "Segmenten")
        n_seg = len([i for i in np.unique(s.segm) if i > 0])
        self.melding("segmentatie", "", "klaar" if n_seg else "fout")
        if not n_seg:
            self.resultaat = {"profielen": [], "plaatsingen": [], "schaal": None,
                              "opmerking": "geen materiaal gevonden op de foto"}
            return

        if not len(bib):
            raise RuntimeError("de bibliotheek is leeg: geen profielen om mee te vergelijken")
        polyamide = any(it.pa.any() for it in bib.items)
        res = hk.herken(s.frontaal, s.vast, s.segm, bib.items, zoeker=zoeker, melding=self.melding,
                        polyamide=polyamide, **PARAMS)
        if zoeker is not None and hasattr(zoeker, "aanroepen"):
            self.melding("kandidaten", f"{zoeker.aanroepen} zoekopdracht(en) naar Supabase in totaal")
        elif zoeker is None:
            self.melding("kandidaten", "offline: kandidaten lokaal vergeleken (zelfde filters als in Supabase)")

        self.melding("dxf", f"{len(res.plaatsingen)} profiel(en) op fotoschaal tekenen")
        self.resultaat = self._resultaat(s, res, bib, dxf_link)
        self.melding("dxf", "", "klaar")

    def _resultaat(self, s, res, bib, dxf_link) -> dict:
        if not res.plaatsingen:
            return {"profielen": [], "plaatsingen": [], "schaal": None,
                    "opmerking": "geen profiel herkend: geen enkel segment past zeker genoeg op een profiel "
                                 "uit de bibliotheek", "segmentatie": s.methode}
        # nummering van links boven naar rechts onder (rijen van ~een profielhoogte)
        pos = []
        for p in res.plaatsingen:
            ys, xs = np.nonzero(p.masker)
            pos.append((float(xs.mean()), float(ys.mean()), int(ys.min())))
        rij_h = max(1.0, np.median([np.sqrt(p.masker.sum()) for p in res.plaatsingen]))
        volgorde = sorted(range(len(pos)), key=lambda i: (round(pos[i][1] / (1.5 * rij_h)), pos[i][0]))
        plaatsingen = [res.plaatsingen[i] for i in volgorde]
        pos = [pos[i] for i in volgorde]
        res.plaatsingen = plaatsingen

        t1, t2, t3, stats = hk.vergelijk_op_foto(s.frontaal, s.vast, res, bib.items)
        artikels = list(dict.fromkeys(bib.op_naam[p.naam].artikelnummer for p in plaatsingen))
        kleur = {a: KLEUREN[i % len(KLEUREN)] for i, a in enumerate(artikels)}
        self._bewaar("herkend.jpg", _herkend_beeld(s, res, bib, kleur, pos), "Herkend")
        self._bewaar("dxf_tekening.png", t1, "DXF op fotoschaal")
        self._bewaar("dxf_rest.png", t3, "Rest na aftrekken")

        details = []
        for nr, p in enumerate(plaatsingen, start=1):
            info = bib.op_naam[p.naam]
            details.append({"nr": nr, "artikelnummer": info.artikelnummer, "omschrijving": info.omschrijving,
                            "methode": p.methode, "overlay": round(float(p.score), 3),
                            "randafstand_px": round(float(p.houding.get("chamfer", float("nan"))), 2),
                            "hoek": round(float(p.houding["theta"]) % 360, 1), "gespiegeld": bool(p.houding["spiegel"]),
                            "vectorafstand": None if not np.isfinite(p.afstand) else round(float(p.afstand), 3),
                            "x": round(pos[nr - 1][0] / s.factor), "y": round(pos[nr - 1][1] / s.factor),
                            "kleur": "#%02x%02x%02x" % kleur[info.artikelnummer][::-1]})
        for d, st in zip(details, stats["per_profiel"]):  # zelfde volgorde als res.plaatsingen
            d["op_foto_pct"] = round(float(st["op_foto_pct"]), 1)
        tel = Counter(d["artikelnummer"] for d in details)
        profielen = []
        for a in artikels:
            info = next(pi for pi in bib.profielen if pi.artikelnummer == a)
            bron = info.rij.get("bronbestand") or {}
            profielen.append({"artikelnummer": a, "omschrijving": info.omschrijving, "aantal": tel[a],
                              "nummers": [d["nr"] for d in details if d["artikelnummer"] == a],
                              "variant": info.rij.get("variant"), "leverancier": info.rij.get("leverancier"),
                              "dxf": bron.get("bestandsnaam"),
                              "dxf_url": dxf_link(info) if dxf_link and bron.get("pad") else None,
                              "kleur": "#%02x%02x%02x" % kleur[a][::-1]})
        return {"profielen": profielen, "plaatsingen": details, "schaal": round(float(res.schaal), 4),
                "mm_per_px": round(1 / float(res.schaal) / s.factor, 5), "segmentatie": s.methode,
                "verwerkingsfactor": round(s.factor, 4),
                "niet_verklaard_mm2": round(float(stats["rest_ver_mm2"]), 1),
                "ontbreekt_mm2": round(float(stats["ontbreekt_mm2"]), 1),
                "randbreedte_mm": round(float(stats["randbreedte_mm"]), 3)}


def _kleur_segmenten(s) -> np.ndarray:
    rng = np.random.default_rng(7)
    kl = rng.integers(70, 255, (int(s.segm.max()) + 1, 3)).astype(np.uint8)
    kl[0] = 0
    uit = (0.35 * s.frontaal).astype(np.uint8)
    m = s.segm > 0
    uit[m] = kl[s.segm[m]]
    uit[s.naden > 0] = (0, 0, 255)
    return uit


def _herkend_beeld(s, res, bib, kleur, pos) -> np.ndarray:
    """De foto met de DXF van elk herkend profiel (halfdoorzichtig + contour) en een genummerd label.
    Materiaal dat door geen enkel profiel verklaard wordt, staat in rood."""
    vorm = s.frontaal.shape[:2]
    uit = s.frontaal.astype(np.float32)
    alle = np.zeros(vorm, bool)
    tek = []
    for p in res.plaatsingen:
        d, pa, cont = hk.dxf_op_fotoschaal(bib.op_naam[p.naam].item, res.schaal, p.houding, vorm)
        k = np.array(kleur[bib.op_naam[p.naam].artikelnummer], np.float32)
        a = 0.45 * d[..., None]
        uit = uit * (1 - a) + k * a
        alle |= d >= 0.5
        tek.append((p, cont, k))
    uit = uit.astype(np.uint8)
    dicht = cv.dilate(alle.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(round(0.5 * res.schaal))))
    rest = (s.vast > 0) & (dicht == 0)
    uit[rest] = (0.4 * uit[rest] + 0.6 * np.array([40, 40, 230])).astype(np.uint8)
    for p, cont, k in tek:
        cv.polylines(uit, cont, True, tuple(int(c) for c in k), 1, cv.LINE_AA, shift=4)
    schaal = max(0.5, min(1.4, vorm[1] / 1600))
    for nr, (p, (x, y, ytop)) in enumerate(zip(res.plaatsingen, pos), start=1):
        tekst = str(nr)
        (tw, th), _ = cv.getTextSize(tekst, cv.FONT_HERSHEY_SIMPLEX, 0.8 * schaal, 2)
        r = int(max(tw, th) * 0.8) + 6
        c = (int(x), int(y))
        k = tuple(int(v) for v in kleur[bib.op_naam[p.naam].artikelnummer])
        cv.circle(uit, c, r, (20, 20, 20), -1, cv.LINE_AA)
        cv.circle(uit, c, r, k, 2, cv.LINE_AA)
        cv.putText(uit, tekst, (c[0] - tw // 2, c[1] + th // 2), cv.FONT_HERSHEY_SIMPLEX, 0.8 * schaal,
                   (255, 255, 255), 2, cv.LINE_AA)
    return uit
