"""Serverversie (HERKENNING_SERVER=1): elke browser zijn eigen sessie, aanmelding en zoekacties."""
import io
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_dxf_import import NepSupabase  # noqa: E402
from voorbeeld_dxf import profiel_a  # noqa: E402
from webapp import config as cfg  # noqa: E402
from webapp.app import maak_app  # noqa: E402


class NepGebruiker(NepSupabase):
    def __init__(self):
        super().__init__()
        self.aangemeld, self.email = False, None

    def aanmelden(self, email, wachtwoord):
        if wachtwoord != "geheim":
            from webapp.supabase_client import SupabaseFout
            raise SupabaseFout("Supabase 400: Invalid login credentials")
        self.aangemeld, self.email = True, email

    def afmelden(self):
        self.aangemeld, self.email = False, None


def _server(**extra):
    c = cfg.Config(supabase_url="https://voorbeeld.supabase.co", supabase_key="x", server=True, geheim="test",
                   veilige_cookie=False, **extra)
    clients = []
    app = maak_app(c, db_fabriek=lambda: clients.append(NepGebruiker()) or clients[-1])
    return app, clients


def _wacht(client, tid):
    for _ in range(200):
        d = client.get(f"/api/taak/{tid}").get_json()
        if d["status"] not in ("wacht", "bezig"):
            return d
        time.sleep(0.05)
    raise AssertionError("taak blijft bezig")


def test_elke_browser_eigen_aanmelding():
    app, dbs = _server()
    paul, hans = app.test_client(), app.test_client()
    assert paul.get("/api/status").get_json()["aangemeld"] is False
    r = paul.post("/api/aanmelden", json={"email": "paul@voorbeeld.be", "wachtwoord": "geheim"})
    assert r.status_code == 200 and r.get_json()["email"] == "paul@voorbeeld.be"
    s = hans.get("/api/status").get_json()
    assert s["aangemeld"] is False and s["email"] is None          # Hans ziet Paul's aanmelding niet
    assert hans.post("/api/aanmelden", json={"email": "hans@voorbeeld.be", "wachtwoord": "fout"}).status_code == 401
    assert paul.get("/api/status").get_json()["email"] == "paul@voorbeeld.be"
    assert len(app.extensions["sessies"]) == 2 and len(dbs) == 2
    assert paul.get("/gezond").get_json()["ok"] is True


def test_zoekacties_alleen_voor_eigen_sessie():
    app, _ = _server()
    paul, hans = app.test_client(), app.test_client()
    paul.post("/api/aanmelden", json={"email": "paul@voorbeeld.be", "wachtwoord": "geheim"})
    r = hans.post("/api/dxf", data={"dxf": (io.BytesIO(profiel_a()), "a.dxf")}, content_type="multipart/form-data")
    assert r.status_code == 401                                      # niet aangemeld: niets
    r = paul.post("/api/dxf", data={"dxf": (io.BytesIO(profiel_a()), "0080999a_-_1.dxf"), "alleen_berekenen": "on"},
                  content_type="multipart/form-data")
    tid = r.get_json()["taak"]
    assert _wacht(paul, tid)["status"] == "klaar"
    assert hans.get(f"/api/taak/{tid}").status_code == 404           # Hans kan Paul's resultaat niet openen
    assert hans.get(f"/api/taak/{tid}/beeld/dxf_voorbeeld.png").status_code == 404
    assert [t["id"] for t in paul.get("/api/status").get_json()["taken"]] == [tid]
    assert hans.get("/api/status").get_json()["taken"] == []


def test_server_negeert_service_key_en_toont_geen_paden():
    c = cfg.Config(supabase_url="https://voorbeeld.supabase.co", supabase_key="x", service_key="zeer-geheim",
                   server=True, geheim="test", veilige_cookie=False)
    app = maak_app(c)
    s = app.test_client().get("/api/status").get_json()
    assert s["service"] is False and s["aangemeld"] is False and s["env_pad"] is None and s["server"] is True
    r = app.test_client().get("/")
    assert r.headers["X-Frame-Options"] == "DENY"


def test_config_uit_omgeving(monkeypatch, tmp_path):
    monkeypatch.setenv("HERKENNING_SERVER", "1")
    monkeypatch.setenv("HERKENNING_GEHEIM", "abc")
    monkeypatch.setenv("SUPABASE_URL", "https://voorbeeld.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "")                           # leeg overschrijft .env niet
    (tmp_path / ".env").write_text("SUPABASE_KEY=uit-env-bestand\n", encoding="utf-8")
    c = cfg.laad(str(tmp_path / ".env"))
    assert c.server and c.geheim == "abc" and c.veilige_cookie and c.supabase_key == "uit-env-bestand"
