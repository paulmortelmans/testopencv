"""Instellingen uit de omgeving of uit een .env-bestand naast de repository (nooit in git)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from . import ROOT


def lees_env(pad: str) -> dict[str, str]:
    uit = {}
    if not os.path.exists(pad):
        return uit
    with open(pad, encoding="utf-8-sig") as f:  # -sig: ook met BOM (Kladblok)
        for regel in f:
            regel = regel.strip()
            if not regel or regel.startswith("#") or "=" not in regel:
                continue
            k, v = regel.split("=", 1)
            uit[k.strip()] = v.strip().strip('"').strip("'")
    return uit


@dataclass
class Config:
    supabase_url: str = ""
    supabase_key: str = ""          # publieke sleutel (publishable of anon)
    service_key: str = ""           # optioneel, geheim: omzeilt RLS
    email: str = ""                 # optioneel: automatisch aanmelden
    wachtwoord: str = ""
    klant: str = ""                 # klantcode, bv. reynaers (leeg = de eerste met toegang)
    poort: int = 5000
    max_zijde: int = 2000           # foto's worden voor de verwerking verkleind tot deze grootte
    env_pad: str = ""               # welk .env-bestand gelezen is (voor de foutzoeker)
    env_gevonden: bool = False
    server: bool = False            # HERKENNING_SERVER=1: online, een sessie per gebruiker, geen service-role key
    geheim: str = ""                # HERKENNING_GEHEIM: ondertekent de sessiecookies (vast houden bij herstarten)
    veilige_cookie: bool = True     # cookies alleen over https (zet HERKENNING_HTTPS=0 om lokaal de serverversie te testen)

    @property
    def offline(self) -> bool:
        return not (self.supabase_url and (self.supabase_key or self.service_key))


def laad(pad: str | None = None) -> Config:
    pad = os.path.abspath(pad or os.path.join(ROOT, ".env"))
    env = lees_env(pad)
    # omgevingsvariabelen gaan voor, maar een lege variabele wist een waarde uit .env niet
    env.update({k: v for k, v in os.environ.items() if k.startswith(("SUPABASE_", "HERKENNING_")) and v.strip()})
    return Config(
        env_pad=pad, env_gevonden=os.path.exists(pad),
        supabase_url=env.get("SUPABASE_URL", ""),
        supabase_key=env.get("SUPABASE_KEY", ""),
        service_key=env.get("SUPABASE_SERVICE_KEY", ""),
        email=env.get("SUPABASE_EMAIL", ""),
        wachtwoord=env.get("SUPABASE_WACHTWOORD", ""),
        klant=env.get("SUPABASE_KLANT", ""),
        poort=int(env.get("HERKENNING_POORT", "5000")),
        max_zijde=int(env.get("HERKENNING_MAX_ZIJDE", "2000")),
        server=env.get("HERKENNING_SERVER", "") in ("1", "true", "ja"),
        geheim=env.get("HERKENNING_GEHEIM", ""),
        veilige_cookie=env.get("HERKENNING_HTTPS", "1") not in ("0", "false", "nee"),
    )
