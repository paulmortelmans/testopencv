"""Kleine Supabase-client over REST (PostgREST, Auth en Storage), zonder extra pakketten.

Aanmelden kan op twee manieren:
  - als gebruiker (e-mail + wachtwoord) met de publieke sleutel: RLS bepaalt wat je ziet;
  - met de service-role key (alleen lokaal, in .env): omzeilt RLS.
"""
from __future__ import annotations

import time
from urllib.parse import quote

import requests


class SupabaseFout(Exception):
    pass


def _fout(r: requests.Response) -> SupabaseFout:
    try:
        d = r.json()
        tekst = d.get("message") or d.get("msg") or d.get("error_description") or d.get("error") or r.text
    except ValueError:
        tekst = r.text
    return SupabaseFout(f"Supabase {r.status_code}: {tekst}")


class Supabase:
    def __init__(self, url: str, sleutel: str, service_key: str | None = None, sessie: requests.Session | None = None,
                 timeout: float = 30.0):
        if not url or not (sleutel or service_key):
            raise SupabaseFout("SUPABASE_URL en SUPABASE_KEY (of SUPABASE_SERVICE_KEY) zijn nodig")
        self.url = url.rstrip("/")
        self.sleutel = service_key or sleutel
        self.service = bool(service_key)
        self.http = sessie or requests.Session()
        self.timeout = timeout
        self.token: str | None = None
        self.refresh: str | None = None
        self.vervalt = 0.0
        self.email: str | None = None

    # -- aanmelden ------------------------------------------------------------
    @property
    def aangemeld(self) -> bool:
        return self.service or self.token is not None

    def aanmelden(self, email: str, wachtwoord: str) -> None:
        r = self.http.post(f"{self.url}/auth/v1/token?grant_type=password", timeout=self.timeout,
                           headers={"apikey": self.sleutel}, json={"email": email, "password": wachtwoord})
        if r.status_code != 200:
            raise _fout(r)
        self._sessie(r.json())
        self.email = email

    def afmelden(self) -> None:
        self.token = self.refresh = self.email = None

    def _sessie(self, d: dict) -> None:
        self.token, self.refresh = d["access_token"], d.get("refresh_token")
        self.vervalt = time.time() + float(d.get("expires_in", 3600)) - 60

    def _vernieuw(self) -> None:
        if self.service or not self.refresh or time.time() < self.vervalt:
            return
        r = self.http.post(f"{self.url}/auth/v1/token?grant_type=refresh_token", timeout=self.timeout,
                           headers={"apikey": self.sleutel}, json={"refresh_token": self.refresh})
        if r.status_code != 200:
            self.afmelden()
            raise SupabaseFout("sessie verlopen: meld opnieuw aan")
        self._sessie(r.json())

    def _headers(self) -> dict:
        self._vernieuw()
        if not self.aangemeld:
            raise SupabaseFout("niet aangemeld bij Supabase")
        return {"apikey": self.sleutel, "Authorization": f"Bearer {self.token or self.sleutel}"}

    # -- gegevens -------------------------------------------------------------
    def rpc(self, functie: str, **params):
        r = self.http.post(f"{self.url}/rest/v1/rpc/{functie}", headers=self._headers(), json=params,
                           timeout=self.timeout)
        if r.status_code >= 300:
            raise _fout(r)
        return r.json() if r.content else None

    def select(self, tabel: str, query: str = "select=*") -> list[dict]:
        r = self.http.get(f"{self.url}/rest/v1/{tabel}?{query}", headers=self._headers(), timeout=self.timeout)
        if r.status_code >= 300:
            raise _fout(r)
        return r.json()

    def signed_url(self, bucket: str, pad: str, seconden: int = 3600) -> str:
        r = self.http.post(f"{self.url}/storage/v1/object/sign/{quote(bucket)}/{quote(pad)}", headers=self._headers(),
                           json={"expiresIn": seconden}, timeout=self.timeout)
        if r.status_code >= 300:
            raise _fout(r)
        pad = r.json().get("signedURL") or r.json().get("signedUrl")
        return pad if pad.startswith("http") else f"{self.url}/storage/v1{pad}"

    def download(self, bucket: str, pad: str) -> bytes:
        r = self.http.get(f"{self.url}/storage/v1/object/authenticated/{quote(bucket)}/{quote(pad)}",
                          headers=self._headers(), timeout=self.timeout)
        if r.status_code >= 300:
            raise _fout(r)
        return r.content

    def upload(self, bucket: str, pad: str, data: bytes, content_type: str = "application/octet-stream") -> dict:
        """Bestand opladen in Storage (geen overschrijven: bestaat het pad al, dan een fout)."""
        r = self.http.post(f"{self.url}/storage/v1/object/{quote(bucket)}/{quote(pad)}", data=data,
                           headers=dict(self._headers(), **{"Content-Type": content_type, "x-upsert": "false"}),
                           timeout=max(self.timeout, 120))
        if r.status_code >= 300:
            raise _fout(r)
        return r.json() if r.content else {}

    def verwijder(self, bucket: str, pad: str) -> None:
        r = self.http.delete(f"{self.url}/storage/v1/object/{quote(bucket)}", headers=self._headers(),
                             json={"prefixes": [pad]}, timeout=self.timeout)
        if r.status_code >= 300:
            raise _fout(r)
