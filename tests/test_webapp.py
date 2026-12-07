"""Tests voor de web-app (webapp/). Supabase wordt nagebootst met de testbibliotheek uit tests/data."""
import io
import json
import os
import sys
import time

import cv2 as cv
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from webapp import bibliotheek as bb  # noqa: E402
from webapp import config as cfg  # noqa: E402
from webapp import demo, segmentatie as sg  # noqa: E402
from webapp.app import TESTBIBLIOTHEEK, maak_app  # noqa: E402
import descriptor as ds  # noqa: E402
import herkenning as hk  # noqa: E402

KLANT = {"id": "6555e60f-ab43-43ee-bda2-915df11fe981", "code": "reynaers", "naam": "Reynaers Aluminium"}


@pytest.fixture(scope="module")
def rijen():
    return json.load(open(TESTBIBLIOTHEEK, encoding="utf-8"))


@pytest.fixture(scope="module")
def bib(rijen):
    return bb.Bibliotheek(rijen, KLANT)


class NepSupabase:
    """Bootst de REST-aanroepen na die de app gebruikt, met dezelfde filters als de SQL-functies."""

    def __init__(self, rijen, vectoren: bool = True):
        self.rijen = [dict(r) for r in rijen]
        self.aangemeld, self.service, self.email = True, False, "test@voorbeeld.be"
        self.aanroepen = []
        lokaal = bb.Bibliotheek(rijen, KLANT)
        self.blokken = {}
        for r, p in zip(self.rijen, lokaal.profielen):
            if vectoren:
                r["vector"] = bb.vector_als_tekst(p.item.vector)
                self.blokken[r["geometrie_id"]] = {"kenmerken": {k: float(v) for k, v in p.item.kenm.items()}}

    def aanmelden(self, email, wachtwoord):
        self.aangemeld, self.email = True, email

    def afmelden(self):
        self.aangemeld = False

    def select(self, tabel, query):
        assert tabel == "klant"
        return [KLANT]

    def signed_url(self, bucket, pad, seconden=3600):
        return f"https://voorbeeld.supabase.co/storage/v1/object/sign/{bucket}/{pad}?token=x"

    def rpc(self, functie, **p):
        self.aanroepen.append((functie, {k: v for k, v in p.items() if k != "p_vector"}))
        if functie == "profiel_bibliotheek":
            return self.rijen
        if functie == "bewaar_profiel_descriptor":
            raise bb_fout("Supabase 400: alleen een beheerder van deze klant mag descriptors bewaren")
        assert functie == bb.ZOEKFUNCTIE
        v = bb.vector_uit_tekst(p["p_vector"])
        uit = []
        for r in self.rijen:
            if not r.get("vector"):
                continue
            k = self.blokken[r["geometrie_id"]]["kenmerken"]
            b, h = k["breedte_mm"], k["hoogte_mm"]
            if p.get("p_aspect") and abs(b / h / p["p_aspect"] - 1) > p.get("p_aspect_tol", 0.15):
                continue
            tol = p.get("p_maat_tol", 0.08)
            if p.get("p_breedte_mm") and (abs(b / p["p_breedte_mm"] - 1) > tol or abs(h / p["p_hoogte_mm"] - 1) > tol):
                continue
            uit.append({"profiel_id": r["profiel_id"], "artikelnummer": r["artikelnummer"],
                        "omschrijving": r["omschrijving"], "variant": r["variant"],
                        "geometrie_id": r["geometrie_id"],
                        "afstand": ds.afstand(v, bb.vector_uit_tekst(r["vector"]))})
        return sorted(uit, key=lambda x: x["afstand"])[:p.get("p_aantal", 20)]


def bb_fout(tekst):
    from webapp.supabase_client import SupabaseFout
    return SupabaseFout(tekst)


def _evalueer(res, sc):
    juist = 0
    for i, naam in enumerate(sc.namen, start=1):
        g = (sc.label == i).astype(np.uint8)
        beste = max(res.plaatsingen, key=lambda p: min(hk.dekking(p.masker, g)), default=None)
        if beste and min(hk.dekking(beste.masker, g)) > 0.8 and beste.naam == naam:
            juist += 1
    return juist


# ---------------------------------------------------------------------------

def test_profiel_uit_supabase_geometrie(bib):
    assert len(bib) == 2 and not bib.fouten
    for p in bib.profielen:
        it = p.item
        assert it.pa.sum() > 0, "polyamide uit kwaliteit.onderdelen"
        # oppervlaktes zoals in profiel_kenmerken (DXF), binnen 2 %
        k = p.rij["kenmerken"]
        assert abs(it.kenm["opp_pa_mm2"] / k["oppervlakte_pa_mm2"] - 1) < 0.1
        assert abs((it.opp_mm2 - it.kenm["opp_pa_mm2"]) / k["oppervlakte_alu_mm2"] - 1) < 0.05
    assert ds.afstand(bib.items[0].vector, bib.items[1].vector) > 0.1


def test_zonder_rollen_alles_aluminium(rijen):
    r = dict(rijen[0], kwaliteit={})
    p = bb.profiel_uit_rij(r)
    assert {m for m, _ in p.lagen} <= {bb.pf.ALU, bb.pf.LEEG}


def test_supabase_zoeker_filters(bib, rijen):
    db = NepSupabase(rijen)
    b2 = bb.laad(db)
    assert all(p.vector_actueel for p in b2.profielen)
    z = bb.SupabaseZoeker(db, b2)
    v = b2.items[0].vector
    volgorde, afst = z.op_vorm(v, b2.items[0].kenm["breedte_mm"] / b2.items[0].kenm["hoogte_mm"])
    assert volgorde[0] == 0 and afst[0] < 1e-6
    assert len(volgorde) == 1, "het filter op beeldverhouding houdt het tweede profiel tegen"
    k1 = b2.items[1].kenm
    maat = z.op_maat(v, k1["breedte_mm"], k1["hoogte_mm"])
    assert [i for i, _ in maat] == [1]
    assert z.aanroepen == 2


def test_zoeker_zonder_vector_in_supabase(rijen):
    db = NepSupabase(rijen, vectoren=False)
    b2 = bb.laad(db)
    assert len(b2.te_bewaren) == 2
    z = bb.SupabaseZoeker(db, b2)
    k1 = b2.items[1].kenm
    volgorde, _ = z.op_vorm(b2.items[1].vector, k1["breedte_mm"] / k1["hoogte_mm"])
    assert volgorde and volgorde[0] == 1, "lokaal vergeleken als de vector in Supabase ontbreekt"


@pytest.mark.parametrize("volledig", [False, True])
def test_herkenning_op_testfoto(bib, rijen, volledig):
    opn, sc = demo.opnames([p.item.dxf for p in bib.profielen], 5, 0, volledig)
    s = sg.segmenteer(opn)
    zoeker = bb.SupabaseZoeker(NepSupabase(rijen), bib, top_k=8)
    res = hk.herken(s.frontaal, s.vast, s.segm, bib.items, zoeker=zoeker, top_k=8, anker_afstand=0.6)
    assert _evalueer(res, sc) == 5
    assert abs(res.schaal / sc.schaal - 1) < 0.01
    assert zoeker.aanroepen > 0


def test_opnames_moeten_even_groot_zijn():
    a = np.zeros((100, 200, 3), np.uint8)
    with pytest.raises(sg.OpnameFout):
        sg.segmenteer({"frontaal": a, "leeg": np.zeros((50, 200, 3), np.uint8)})


def _wacht(client, tid, max_s=180):
    t0 = time.time()
    while time.time() - t0 < max_s:
        t = client.get(f"/api/taak/{tid}").get_json()
        if t["status"] in ("klaar", "fout"):
            return t
        time.sleep(0.3)
    raise AssertionError("taak niet klaar")


def test_app_met_supabase_opladen(bib, rijen):
    db = NepSupabase(rijen)
    app = maak_app(cfg.Config(supabase_url="https://voorbeeld.supabase.co", supabase_key="x"), db=db)
    c = app.test_client()
    # aanmelden laadt de bibliotheek
    s = c.post("/api/aanmelden", json={"email": "a@b.be", "wachtwoord": "x"}).get_json()
    assert s["aangemeld"] and len(s["bibliotheek"]) == 2 and s["te_bewaren"] == 0
    assert c.get("/").status_code == 200

    opn, sc = demo.opnames([p.item.dxf for p in bib.profielen], 4, 1, False)
    ok, buf = cv.imencode(".png", opn["frontaal"])
    r = c.post("/api/herken", data={"frontaal": (io.BytesIO(buf.tobytes()), "foto.png")},
               content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    t = _wacht(c, r.get_json()["taak"])
    assert t["status"] == "klaar", t["fout"]
    stappen = {s["id"]: s["status"] for s in t["stappen"]}
    assert stappen["segmentatie"] == stappen["kandidaten"] == stappen["dxf"] == "klaar"
    res = t["resultaat"]
    assert sum(p["aantal"] for p in res["profielen"]) == 4
    verwacht = {a: sc.namen.count(a) for a in set(sc.namen)}
    assert {p["artikelnummer"]: p["aantal"] for p in res["profielen"]} == verwacht
    assert all(p["omschrijving"].startswith("Uit DXF") and p["dxf_url"] for p in res["profielen"])
    assert any(f == bb.ZOEKFUNCTIE for f, _ in db.aanroepen)
    for b in t["beelden"]:
        assert c.get(f"/api/taak/{t['id']}/beeld/{b['naam']}").status_code == 200
    # DXF-link: doorsturen naar een ondertekende URL van Storage
    r = c.get(res["profielen"][0]["dxf_url"])
    assert r.status_code == 302 and "/object/sign/bronbestanden/" in r.headers["Location"]
    # vectoren bewaren als lezer: nette fout
    r = c.post("/api/bibliotheek/bewaar", json={"alles": True})
    assert r.status_code == 403 and "beheerder" in r.get_json()["fout"]


def test_app_offline_demo():
    app = maak_app(cfg.Config())
    c = app.test_client()
    s = c.get("/api/status").get_json()
    assert s["offline"] and s["aangemeld"] and len(s["bibliotheek"]) == 2
    r = c.post("/api/demo", json={"aantal": 3, "volledige_set": True, "seed": 2})
    t = _wacht(c, r.get_json()["taak"])
    assert t["status"] == "klaar", t["fout"]
    assert sum(p["aantal"] for p in t["resultaat"]["profielen"]) == 3
    assert {b["naam"] for b in t["beelden"]} >= {"foto.jpg", "herkend.jpg", "segmenten.png", "dxf_tekening.png"}


def test_app_foute_upload():
    c = maak_app(cfg.Config()).test_client()
    r = c.post("/api/herken", data={"frontaal": (io.BytesIO(b"geen foto"), "x.jpg")},
               content_type="multipart/form-data")
    assert r.status_code == 400 and "leesbare foto" in r.get_json()["fout"]
    assert c.post("/api/herken", data={}, content_type="multipart/form-data").status_code == 400
