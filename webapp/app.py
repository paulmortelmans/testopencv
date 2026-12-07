"""Flask-app: foto opladen, stappen volgen, herkende profielen bekijken.

    python -m webapp            (of start_web.bat)  ->  http://127.0.0.1:5000

Zonder SUPABASE_URL in .env draait de app offline met de testbibliotheek uit tests/data (twee verzonnen
profielen, tests/voorbeeld_dxf.py), zodat de interface ook zonder verbinding te proberen is.
"""
from __future__ import annotations

import json
import os
import secrets
import threading
import time
import webbrowser

from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, session

from . import ROOT
from . import bibliotheek as bb
from . import config as cfg
from . import demo
from . import segmentatie as sg
from . import dxf_import as dxi
from . import dxf_lezer as dl
from .supabase_client import Supabase, SupabaseFout
from .taak import Taak

TESTBIBLIOTHEEK = os.path.join(ROOT, "tests", "data", "supabase_bibliotheek.json")
MAX_TAKEN = 20
SESSIE_DUUR_S = 12 * 3600       # serverversie: een sessie zonder activiteit vervalt na 12 uur
MAX_SESSIES = 200


class Toestand:
    """Alles van één gebruiker: Supabase-aanmelding, bibliotheek en zoekacties.

    Lokaal (start_web.bat) is er één Toestand voor de hele app. Op een server (HERKENNING_SERVER=1) krijgt elke
    browser zijn eigen Toestand via een sessiecookie, zodat gebruikers elkaars aanmelding en resultaten niet zien."""

    def __init__(self, c: cfg.Config, db: Supabase | None = None):
        self.cfg = c
        self.db = db
        self.gebruikt = time.time()
        self.bib: bb.Bibliotheek | None = None
        self.fout: str | None = None
        self.taken: dict[str, Taak] = {}
        self.lock = threading.Lock()
        if c.offline and db is None:
            self.bib = bb.Bibliotheek(json.load(open(TESTBIBLIOTHEEK, encoding="utf-8")),
                                      {"id": "offline", "code": "test", "naam": "Testbibliotheek (offline)"})
        elif db is None:
            service = None if c.server else (c.service_key or None)  # op een server nooit de service-role key
            self.db = Supabase(c.supabase_url, c.supabase_key, service)

    @property
    def offline(self) -> bool:
        return self.db is None

    def laad_bibliotheek(self) -> None:
        if self.offline:
            return
        self.bib = bb.laad(self.db, self.cfg.klant or None)
        self.fout = None

    def zoeker(self):
        return None if self.offline else bb.SupabaseZoeker(self.db, self.bib, top_k=8)

    def dxf_link(self, info) -> str | None:
        return None if self.offline else f"/api/dxf/{info.geometrie_id}"

    def nieuwe_taak(self, titel: str, t: Taak | None = None) -> Taak:
        t = t or Taak(titel=titel)
        with self.lock:
            self.taken[t.id] = t
            while len(self.taken) > MAX_TAKEN:
                oud = next(iter(self.taken))
                self.taken.pop(oud).opruimen()
        return t

    def status(self) -> dict:
        db = self.db
        return {"offline": self.offline, "aangemeld": self.offline or bool(db and db.aangemeld),
                "email": db.email if db else None, "service": bool(db and db.service),
                "supabase_url": self.cfg.supabase_url or None, "fout": self.fout,
                "klant": (self.bib.klant if self.bib is not None else None),
                "bibliotheek": self.bib.overzicht() if self.bib is not None else [],
                "bibliotheek_fouten": self.bib.fouten if self.bib is not None else [],
                "te_bewaren": len(self.bib.te_bewaren) if self.bib is not None and not self.offline else 0,
                "dxf_schrijven": (not self.offline) and bool(db and db.aangemeld),
                "env_pad": None if self.cfg.server else self.cfg.env_pad,
                "env_gevonden": self.cfg.env_gevonden, "server": self.cfg.server,
                "taken": [{"id": t.id, "titel": t.titel, "status": t.status, "soort": getattr(t, "soort", "foto")}
                          for t in reversed(self.taken.values())]}

    def opruimen(self) -> None:
        with self.lock:
            for t in self.taken.values():
                t.opruimen()
            self.taken.clear()

    def dxf_regels(self) -> list[dict] | None:
        """De DXF-regels van de klant (welk blok of welke arcering welke rol krijgt)."""
        if self.offline or self.bib is None or not self.bib.klant.get("id"):
            return None
        rijen = self.db.select("klant_dxf_regel", f"select=bron,patroon,rol,prioriteit&klant_id=eq.{self.bib.klant['id']}")
        return rijen or None


class Sessies:
    """Serverversie: een Toestand per browser (sessiecookie), met opruimen na SESSIE_DUUR_S zonder activiteit."""

    def __init__(self, c: cfg.Config, db_fabriek=None):
        self.cfg, self.db_fabriek = c, db_fabriek
        self.alle: dict[str, Toestand] = {}
        self.lock = threading.Lock()

    def __len__(self):
        return len(self.alle)

    def voor(self, sid: str) -> Toestand:
        nu = time.time()
        with self.lock:
            for k in [k for k, t in self.alle.items() if nu - t.gebruikt > SESSIE_DUUR_S]:
                self.alle.pop(k).opruimen()
            st = self.alle.get(sid)
            if st is None:
                while len(self.alle) >= MAX_SESSIES:
                    oudste = min(self.alle, key=lambda k: self.alle[k].gebruikt)
                    self.alle.pop(oudste).opruimen()
                st = self.alle[sid] = Toestand(self.cfg, self.db_fabriek() if self.db_fabriek else None)
            st.gebruikt = nu
            return st


def maak_app(c: cfg.Config | None = None, db: Supabase | None = None, db_fabriek=None) -> Flask:
    """db: een vaste Supabase-client (tests). db_fabriek: maakt per sessie een client (tests van de serverversie)."""
    c = c or cfg.laad()
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

    if c.server:
        app.secret_key = c.geheim or secrets.token_hex(32)
        app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                          SESSION_COOKIE_SECURE=c.veilige_cookie, PERMANENT_SESSION_LIFETIME=SESSIE_DUUR_S)
        sessies = Sessies(c, db_fabriek)
        app.extensions["sessies"] = sessies

        def toestand() -> Toestand:
            sid = session.get("sid")
            if not sid:
                sid = session["sid"] = secrets.token_urlsafe(24)
                session.permanent = True
            return sessies.voor(sid)
    else:
        enige = Toestand(c, db)
        app.extensions["herkenning"] = enige

        def toestand() -> Toestand:
            return enige

    st = None if c.server else toestand()
    if st is not None and not st.offline and (st.db.service or (c.email and c.wachtwoord)):
        try:
            if not st.db.service:
                st.db.aanmelden(c.email, c.wachtwoord)
            st.laad_bibliotheek()
        except Exception as e:
            st.fout = str(e)

    def fout(tekst, code=400):
        return jsonify({"fout": tekst}), code

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/gezond")
    def gezond():
        return jsonify({"ok": True, "sessies": len(app.extensions["sessies"]) if c.server else 1})

    @app.after_request
    def beveiliging(r):
        r.headers.setdefault("X-Content-Type-Options", "nosniff")
        r.headers.setdefault("X-Frame-Options", "DENY")
        r.headers.setdefault("Referrer-Policy", "same-origin")
        return r

    @app.get("/api/status")
    def status():
        st = toestand()
        return jsonify(st.status())

    @app.post("/api/aanmelden")
    def aanmelden():
        st = toestand()
        if st.offline:
            return fout("offline: geen Supabase ingesteld in .env")
        d = request.get_json(silent=True) or request.form
        try:
            st.db.aanmelden(d.get("email", ""), d.get("wachtwoord", ""))
            st.laad_bibliotheek()
        except (SupabaseFout, RuntimeError) as e:
            st.fout = str(e)
            return fout(str(e), 401)
        return jsonify(st.status())

    @app.post("/api/afmelden")
    def afmelden():
        st = toestand()
        if st.db:
            st.db.afmelden()
            st.bib = None
        return jsonify(st.status())

    @app.post("/api/bibliotheek/herladen")
    def herladen():
        st = toestand()
        try:
            st.laad_bibliotheek()
        except Exception as e:
            st.fout = str(e)
            return fout(str(e), 500)
        return jsonify(st.status())

    @app.post("/api/bibliotheek/bewaar")
    def bewaar():
        st = toestand()
        if st.offline or not st.bib:
            return fout("niet verbonden met Supabase")
        try:
            meldingen = bb.bewaar_vectoren(st.db, st.bib, alles=bool((request.get_json(silent=True) or {}).get("alles")))
        except SupabaseFout as e:
            return fout(f"{e}. Vectoren bewaren mag alleen een beheerder van de klant (of met de service-role key).", 403)
        return jsonify(dict(st.status(), meldingen=meldingen))

    def start(opnames, titel):
        st = toestand()
        if st.bib is None:
            return fout("eerst aanmelden: de bibliotheek is nog niet geladen", 401)
        t = st.nieuwe_taak(titel)
        zoeker = st.zoeker()
        threading.Thread(target=t.voer_uit, args=(opnames, st.bib, zoeker, c.max_zijde, st.dxf_link),
                         daemon=True).start()
        return jsonify({"taak": t.id})

    @app.post("/api/herken")
    def herken():
        st = toestand()
        opnames = {}
        for k in sg.OPNAMES:
            f = request.files.get(k)
            if f and f.filename:
                try:
                    opnames[k] = sg.lees(f.read())
                except sg.OpnameFout as e:
                    return fout(f"{k}: {e}")
        if "frontaal" not in opnames:
            return fout("kies minstens de foto (frontaal)")
        naam = request.files["frontaal"].filename
        return start(opnames, naam)

    @app.post("/api/demo")
    def demo_taak():
        st = toestand()
        if st.bib is None or not len(st.bib):
            return fout("eerst aanmelden: de bibliotheek is nog niet geladen", 401)
        d = request.get_json(silent=True) or {}
        aantal = max(1, min(6, int(d.get("aantal", 5))))
        volledig = bool(d.get("volledige_set", False))
        seed = int(d.get("seed", 0))
        profielen = [p.item.dxf for p in st.bib.profielen]
        titel = f"testfoto ({aantal} profielen, {'7 opnames' if volledig else '1 foto'}, seed {seed})"
        return start(lambda: demo.opnames(profielen, aantal, seed, volledig)[0], titel)

    @app.post("/api/dxf")
    def dxf_opladen():
        st = toestand()
        if st.bib is None:
            return fout("eerst aanmelden: de klant is nog niet gekend", 401)
        f = request.files.get("dxf")
        if not f or not f.filename:
            return fout("kies een DXF-bestand")
        if not f.filename.lower().endswith(".dxf"):
            return fout("alleen .dxf-bestanden")
        data = f.read()
        if not data:
            return fout("het bestand is leeg")
        v = request.form
        meta = {k: (v.get(k) or "").strip() for k in ("artikelnummer", "omschrijving", "leverancier", "serie",
                                                      "variant", "ontvangen_van", "opmerking", "eenheid")}
        if meta["variant"] not in ("", "links", "rechts"):
            return fout("variant: links, rechts of leeg")
        meta["vervang"] = v.get("vervang") in ("on", "1", "true")
        meta["alleen_berekenen"] = v.get("alleen_berekenen") in ("on", "1", "true")
        try:
            regels = st.dxf_regels()
        except SupabaseFout as e:
            return fout(f"DXF-regels ophalen: {e}", 502)
        db = st.db if not st.offline else None
        gebruiker = (db.email or ("service-role" if db.service else None)) if db else None
        ctx = {"db": db, "klant": st.bib.klant, "regels": regels, "bib": st.bib, "gebruiker": gebruiker}
        t = st.nieuwe_taak(f.filename, dxi.DxfTaak(f.filename))

        def draai():
            t.voer_uit_dxf(data, os.path.basename(f.filename), meta, ctx)
            if t.resultaat and t.resultaat.get("opgeslagen"):
                try:  # het nieuwe profiel meteen in de bibliotheek (en dus in de herkenning)
                    st.laad_bibliotheek()
                except Exception as e:
                    st.fout = str(e)

        threading.Thread(target=draai, daemon=True).start()
        return jsonify({"taak": t.id})

    @app.get("/api/dxf/voorstel")
    def dxf_voorstel():
        st = toestand()
        naam = request.args.get("naam", "")
        return jsonify({"artikelnummer": dxi.artikelnummer_uit_naam(naam),
                        "leverancier": "Reynaers" if st.bib is None or not st.bib.klant.get("naam") else
                        st.bib.klant["naam"].split()[0],
                        "eenheden": dl.EENHEID_NAAM})

    @app.get("/api/taak/<tid>")
    def taak(tid):
        st = toestand()
        t = st.taken.get(tid)
        if not t:
            abort(404)
        return jsonify(t.als_json())

    @app.get("/api/taak/<tid>/beeld/<naam>")
    def beeld(tid, naam):
        st = toestand()
        t = st.taken.get(tid)
        if not t or naam not in {n for n, _ in t.beelden}:
            abort(404)
        return send_file(t.pad(naam), max_age=0)

    @app.get("/api/dxf/<geometrie_id>")
    def dxf(geometrie_id):
        st = toestand()
        if st.offline or not st.bib:
            abort(404)
        i = st.bib.op_geometrie.get(geometrie_id)
        bron = (st.bib.profielen[i].rij.get("bronbestand") or {}) if i is not None else {}
        if not bron.get("pad"):
            abort(404)
        try:
            return redirect(st.db.signed_url(bron.get("bucket") or "bronbestanden", bron["pad"], 600))
        except SupabaseFout as e:
            return fout(str(e), 502)

    return app


def _poort_vrij(poort: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", poort)) != 0


def main() -> None:
    c = cfg.laad()
    url = f"http://127.0.0.1:{c.poort}"
    print(f"Instellingen: {c.env_pad} ({'gevonden' if c.env_gevonden else 'NIET GEVONDEN'})")
    if c.offline:
        print("  SUPABASE_URL of SUPABASE_KEY ontbreekt: de app draait offline met de testbibliotheek en slaat niets op.")
    else:
        print(f"  Supabase: {c.supabase_url} · sleutel {'ingevuld' if c.supabase_key else 'ONTBREEKT'}"
              + (f" · aanmelden als {c.email}" if c.email else " · aanmelden in de browser")
              + (" · service-role key" if c.service_key else ""))
    if not _poort_vrij(c.poort):
        print(f"\nPoort {c.poort} is al in gebruik: er draait nog een andere versie van de app.")
        print("Sluit dat andere zwarte venster (of beeindig python.exe in Taakbeheer) en start opnieuw.")
        print(f"Of kies een andere poort in .env, bv. HERKENNING_POORT=5001.")
        raise SystemExit(1)
    app = maak_app(c)
    print(f"Profielherkenning: {url}" + ("  (offline, testbibliotheek)" if c.offline else ""))
    if os.environ.get("HERKENNING_GEEN_BROWSER") is None:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=c.poort, threaded=True)
