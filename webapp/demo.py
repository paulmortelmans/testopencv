"""Testopnames maken met de profielen uit de bibliotheek (gesimuleerd, zoals onderzoek/profielen.py).

Handig zolang er geen echte foto's zijn: de scène gebruikt de echte DXF-geometrie uit Supabase,
in een willekeurige houding, met één paar profielen dat tegen elkaar staat.
"""
from __future__ import annotations

import numpy as np

from . import ROOT  # noqa: F401
import profielen as pf  # noqa: E402

PLAATSEN = [(75, 80), (200, 80), (325, 80), (75, 220), (200, 220), (325, 220)]


def opstelling(profielen: list[pf.Profiel], aantal: int = 5, seed: int = 0, raken: bool = True):
    rng = np.random.default_rng(seed)
    keuze = [profielen[i % len(profielen)] for i in range(aantal)]
    rng.shuffle(keuze)

    def maak(schaal, vorm):
        bezet = np.zeros(vorm, bool)
        uit = []
        for j, p in enumerate(keuze[:len(PLAATSEN)]):
            pl = pf.Plaatsing(p, PLAATSEN[j], float(rng.uniform(-180, 180)), float(rng.uniform(0, 180)))
            if raken and j == len(keuze) - 1 and j >= 1 and PLAATSEN[j][1] == PLAATSEN[j - 1][1]:
                pl = pf.schuif_groep([pl], bezet, (-1, 0), vorm, schaal)[0]  # tegen zijn buur schuiven
            bezet |= pf._massief(pl, vorm, schaal)
            uit.append(pl)
        return uit

    return maak


def opnames(profielen: list[pf.Profiel], aantal: int = 5, seed: int = 0, volledige_set: bool = True,
            schaal: float = 4.0):
    """(opnames: dict naam -> BGR-beeld, scène). schaal in px/mm (4 = 1600 x 1200 px)."""
    sc = pf.bouw_scene(schaal=schaal, seed=seed, opstelling=opstelling(profielen, aantal, seed))
    z = 100 * seed
    uit = {"frontaal": pf.render(sc, "frontaal", seed=z + 1)}
    if volledige_set:
        uit["leeg"] = pf.render(sc, "frontaal", leeg=True, seed=z + 2)
        uit["omgeving"] = pf.render(sc, None, seed=z + 3)
        for i, k in enumerate(pf.RICHTINGEN):
            uit[k] = pf.render(sc, k, 45, seed=z + 20 + i)
    return uit, sc
