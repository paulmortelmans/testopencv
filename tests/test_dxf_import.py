"""Tests voor DXF opladen (webapp/dxf_lezer.py, webapp/dxf_import.py en de route /api/dxf).

De DXF's komen uit tests/voorbeeld_dxf.py (verzonnen profielen), zodat er geen tekeningen van een fabrikant in
de repository hoeven.
"""
import io
import json
import math
import os
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from webapp import config as cfg  # noqa: E402
from webapp import dxf_import as di  # noqa: E402
from webapp import dxf_lezer as dl  # noqa: E402
from webapp.app import maak_app  # noqa: E402

KLANT = {"id": "6555e60f-ab43-43ee-bda2-915df11fe981", "code": "reynaers", "naam": "Reynaers Aluminium"}


from voorbeeld_dxf import profiel_a as maak_dxf  # noqa: E402


# ---------------------------------------------------------------------------
# DXF-lezer
# ---------------------------------------------------------------------------

def test_lezer_onderdelen_en_rollen():
    res = dl.analyseer(maak_dxf())
    rollen = sorted((o.blok, o.rol) for o in res.onderdelen)
    assert rollen == [("0000001L", "polyamide"), ("0000001R", "polyamide"),
                      ("0E5TEST", "aluminium_buiten"), ("0I5TEST", "aluminium_binnen")]
    assert res.breedte == pytest.approx(60, abs=1e-6) and res.hoogte == pytest.approx(50, abs=1e-6)
    assert res.profiellagen == {"RI-PROFILE"}
    # polyamide: 2 x 16 x 4; binnenschaal 22 x 50 - 18 x 46
    assert res.oppervlakte(True) == pytest.approx(128, abs=1e-6)
    hoek = 25 - math.pi * 25 / 4  # afgeronde hoek r = 5 aan de buitenschaal
    alu = (22 * 50 - 18 * 46) + (22 * 50 - hoek - 18 * 45) + 8 * 3 * 2   # + 8 klauwen van 3 x 2 mm
    assert res.oppervlakte(False) == pytest.approx(alu, abs=0.01)
    assert all(len(o.vorm.gaten) == (0 if o.rol == "polyamide" else 1) for o in res.onderdelen)


def test_lezer_eenheid_en_regels():
    res = dl.analyseer(maak_dxf(insunits=5, schaal=0.1))   # tekening in cm
    assert res.eenheid == "cm" and res.breedte == pytest.approx(60, abs=1e-6)
    # zonder arcering: polyamide alleen als een regel op bloknaam bestaat
    res = dl.analyseer(maak_dxf(met_arcering=False))
    assert {o.rol for o in res.onderdelen if o.blok.startswith("00")} == {"aluminium"}
    regels = dl.STANDAARD_REGELS + [{"bron": "bloknaam", "patroon": "0000%", "rol": "polyamide", "prioriteit": 30}]
    res = dl.analyseer(maak_dxf(met_arcering=False), regels)
    assert {o.rol for o in res.onderdelen if o.blok.startswith("00")} == {"polyamide"}


def test_lezer_fouten():
    with pytest.raises(dl.DxfFout):
        dl.analyseer(b"dit is geen dxf")
    with pytest.raises(dl.DxfFout):
        dl.analyseer(b"AutoCAD Binary DXF\r\n\x1a\x00" + b"\x00" * 20)


def test_naar_oorsprong_en_geojson():
    res = dl.analyseer(maak_dxf())
    dl.naar_oorsprong(res)
    assert res.kader[:2] == (0.0, 0.0)
    g = dl.als_geojson([o.vorm for o in res.onderdelen])
    assert g["type"] == "MultiPolygon" and len(g["coordinates"]) == 4
    for poly in g["coordinates"]:
        assert all(r[0] == r[-1] for r in poly)                    # ringen gesloten
        assert dl.opp(poly[0][:-1]) > 0                              # buitenrand tegen de klok in
        assert all(dl.opp(r[:-1]) < 0 for r in poly[1:])             # gaten met de klok mee


def test_artikelnummer_en_pad():
    assert di.artikelnummer_uit_naam("0080192a_-_5.dxf") == "008.0192.XX"
    assert di.artikelnummer_uit_naam("kader.dxf") == "kader"
    assert di.opslagpad("reynaers", "Reynaers", None, "0080192a_-_5.dxf", "321c043bd4") == \
        "reynaers/dxf/reynaers/zonder-serie/0080192a-5-321c043b.dxf"
    assert di.opslagpad("reynaers", "Reynaers", "MasterLine 8", "0080192a-5-321c043b.dxf", "321c043bd4") == \
        "reynaers/dxf/reynaers/masterline-8/0080192a-5-321c043b.dxf"


# ---------------------------------------------------------------------------
# Berekening (zonder Supabase)
# ---------------------------------------------------------------------------

def test_berekening_offline_vult_velden():
    t = di.DxfTaak("test.dxf")
    t.voer_uit_dxf(maak_dxf(), "0080999a_-_1.dxf", {}, {"klant": KLANT})
    d = t.als_json()
    assert d["status"] == "klaar", d["fout"]
    stappen = {s["id"]: s["status"] for s in d["stappen"]}
    assert stappen["vector"] == "klaar" and stappen["database"] == "overgeslagen"
    assert len(d["vector"]) == 232 and abs(np.linalg.norm(d["vector"]) - 1) < 1e-3
    velden = {tb["tabel"]: {v["naam"]: v for v in tb["velden"]} for tb in d["velden"]}
    assert velden["profiel"]["artikelnummer"]["waarde"] == "008.0999.XX"
    assert velden["profiel_kenmerken"]["breedte_mm"]["waarde"] == "60"
    assert velden["profiel_kenmerken"]["n_polyamide"]["waarde"] == "2"
    assert velden["profiel_descriptor"]["descriptor_versie"]["waarde"] == "vorm_v1_ocv"
    assert len(velden["profiel_onderdeel"]) == 4
    assert all(tb["status"] == "niet opgeslagen" for tb in d["velden"] if tb["velden"])
    k = t.resultaat["inhoud"]["kenmerken"]
    assert k["n_kamers"] == 3                         # twee schalen + de holte tussen de strips
    assert 1.8 <= k["wanddikte_med_mm"] <= 2.2
    # kader 220, afgeronde hoek r = 5, en boven en onder een inkeping van 4 mm tussen de schalen
    assert k["omtrek_mm"] == pytest.approx(220 - 10 + math.pi * 5 / 2 + 2 * 2 * 4, abs=0.3)
    assert {"dxf_voorbeeld.png"} == {b["naam"] for b in d["beelden"]}


# ---------------------------------------------------------------------------
# Wegschrijven via een nagebootste Supabase
# ---------------------------------------------------------------------------

class NepSupabase:
    def __init__(self, fout_bij_import=False, bestaand_sha=None):
        self.aangemeld, self.service, self.email = True, False, "beheerder@voorbeeld.be"
        self.storage, self.aanroepen = {}, []
        self.fout_bij_import, self.bestaand_sha = fout_bij_import, bestaand_sha

    def aanmelden(self, email, wachtwoord):
        self.email = email

    def afmelden(self):
        self.aangemeld = False

    def select(self, tabel, query):
        self.aanroepen.append(("select", tabel, query))
        if tabel == "klant":
            return [KLANT]
        if tabel == "klant_dxf_regel":
            return dl.STANDAARD_REGELS
        if tabel == "bronbestand":
            if self.bestaand_sha and self.bestaand_sha in query:
                return [{"id": "b0000000-0000-0000-0000-000000000000", "bestandsnaam": "oud.dxf",
                         "opslag_pad": "reynaers/dxf/reynaers/zonder-serie/oud-12345678.dxf"}]
            return []
        raise AssertionError(tabel)

    def upload(self, bucket, pad, data, content_type):
        assert pad not in self.storage
        self.storage[pad] = data
        return {"Key": f"{bucket}/{pad}"}

    def verwijder(self, bucket, pad):
        self.storage.pop(pad)

    def rpc(self, functie, **p):
        self.aanroepen.append(("rpc", functie, p))
        if functie == "profiel_bibliotheek":
            return []
        assert functie == "importeer_dxf_profiel"
        if self.fout_bij_import:
            from webapp.supabase_client import SupabaseFout
            raise SupabaseFout("Supabase 400: alleen een beheerder van deze klant (of de service role) mag DXF's importeren")
        json.dumps(p)  # alles moet als JSON te versturen zijn
        k = p["p_kenmerken"]
        return {"bronbestand": {"id": "b1", "nieuw": self.bestaand_sha is None, "aangemaakt_op": "nu"},
                "profiel": {"id": "p1", "nieuw": True, "artikelnummer": p["p_profiel"]["artikelnummer"],
                            "omschrijving": p["p_profiel"]["omschrijving"], "status": "concept"},
                "profiel_geometrie": {"id": "g1", "bronbestand_id": "b1", "samengesteld": "ST_MultiPolygon, 4 delen",
                                      "st_area_mm2": 1234.5, "kader": "POLYGON(...)", "vervangen": []},
                "profiel_onderdeel": [{"id": f"o{i}xxxxxxxx", "bloknaam": o["bloknaam"], "rol": o["rol"],
                                       "oppervlakte_mm2": o["oppervlakte_mm2"], "st_area_mm2": o["oppervlakte_mm2"],
                                       "punten": 5} for i, o in enumerate(p["p_onderdelen"])],
                "profiel_kenmerken": {"geometrie_id": "g1", "aspect": k["breedte_mm"] / k["hoogte_mm"],
                                      "gewicht_alu_kg_m": k["oppervlakte_alu_mm2"] * 0.0027},
                "profiel_descriptor": {"id": 9, "descriptor_versie": "vorm_v1_ocv", "dim": 232, "geometrie_id": "g1"}}


def _app(db):
    c = cfg.Config(supabase_url="https://voorbeeld.supabase.co", supabase_key="x")
    app = maak_app(c, db)
    st = app.extensions["herkenning"]
    st.laad_bibliotheek()
    return app.test_client(), st


def _wacht(client, tid):
    for _ in range(200):
        d = client.get(f"/api/taak/{tid}").get_json()
        if d["status"] not in ("wacht", "bezig"):
            return d
        time.sleep(0.05)
    raise AssertionError("taak blijft bezig")


def _opladen(client, **velden):
    data = {"dxf": (io.BytesIO(maak_dxf()), "0080999a_-_1.dxf"), "vervang": "on", **velden}
    r = client.post("/api/dxf", data=data, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    return _wacht(client, r.get_json()["taak"])


def test_route_schrijft_naar_supabase():
    db = NepSupabase()
    client, _ = _app(db)
    d = _opladen(client, serie="Testlijn")
    assert d["status"] == "klaar", d["fout"]
    assert d["resultaat"]["opgeslagen"] is True
    assert list(db.storage) == ["reynaers/dxf/reynaers/testlijn/0080999a-1-" + list(db.storage)[0][-12:]]
    rpc = [a for a in db.aanroepen if a[:2] == ("rpc", "importeer_dxf_profiel")][0][2]
    assert rpc["p_klant_id"] == KLANT["id"] and rpc["p_vervang"] is True
    assert rpc["p_bron"]["opslag_pad"] in db.storage and rpc["p_bron"]["geupload_door"] == "beheerder@voorbeeld.be"
    assert rpc["p_descriptor"]["versie"] == "vorm_v1_ocv"
    assert len(json.loads(rpc["p_descriptor"]["vector"])) == 232
    assert rpc["p_geometrie"]["samengesteld"]["type"] == "MultiPolygon"
    status = {tb["tabel"]: tb["status"] for tb in d["velden"]}
    assert set(status.values()) == {"opgeslagen"}, status
    velden = {tb["tabel"]: {v["naam"]: v for v in tb["velden"]} for tb in d["velden"]}
    assert velden["profiel_descriptor"]["id"]["status"] == "opgeslagen"
    assert velden["profiel_kenmerken"]["aspect"]["waarde"] == "1.2"


def test_import_mislukt_storage_teruggedraaid():
    db = NepSupabase(fout_bij_import=True)
    client, _ = _app(db)
    d = _opladen(client)
    assert d["status"] == "fout" and "beheerder" in d["fout"]
    assert db.storage == {}                                    # opgeladen bestand weer weg
    status = {tb["tabel"]: tb["status"] for tb in d["velden"]}
    assert status["storage"] == "teruggedraaid"
    assert status["profiel_kenmerken"] == "niet opgeslagen"


def test_bestaand_bestand_niet_opnieuw_opgeladen():
    sha = __import__("hashlib").sha256(maak_dxf()).hexdigest()
    db = NepSupabase(bestaand_sha=sha)
    client, _ = _app(db)
    d = _opladen(client)
    assert d["status"] == "klaar", d["fout"]
    assert db.storage == {}
    rpc = [a for a in db.aanroepen if a[:2] == ("rpc", "importeer_dxf_profiel")][0][2]
    assert rpc["p_bron"]["opslag_pad"].endswith("oud-12345678.dxf")


def test_alleen_berekenen_schrijft_niets():
    db = NepSupabase()
    client, _ = _app(db)
    d = _opladen(client, alleen_berekenen="on")
    assert d["status"] == "klaar" and not d["resultaat"]["opgeslagen"]
    assert db.storage == {} and not [a for a in db.aanroepen if a[:2] == ("rpc", "importeer_dxf_profiel")]


def test_route_weigert_verkeerde_invoer():
    client, _ = _app(NepSupabase())
    r = client.post("/api/dxf", data={"dxf": (io.BytesIO(b"x"), "foto.png")}, content_type="multipart/form-data")
    assert r.status_code == 400
    r = client.post("/api/dxf", data={"dxf": (io.BytesIO(maak_dxf()), "a.dxf"), "variant": "boven"},
                    content_type="multipart/form-data")
    assert r.status_code == 400
    assert client.get("/api/dxf/voorstel?naam=0080525a_x.dxf").get_json()["artikelnummer"] == "008.0525.XX"
