"""Maakt tests/data/supabase_bibliotheek.json: twee verzonnen profielen in het formaat van
public.profiel_bibliotheek() (zoals de app het uit Supabase krijgt).

    python tests/data/maak_testbibliotheek.py
"""
from __future__ import annotations

import json
import os
import sys

HIER = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HIER))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(HIER))

from voorbeeld_dxf import VOORBEELDEN  # noqa: E402
from webapp import bibliotheek as bb  # noqa: E402
from webapp import dxf_import as di  # noqa: E402

KLANT = {"id": "6555e60f-ab43-43ee-bda2-915df11fe981", "code": "reynaers", "naam": "Reynaers Aluminium"}


def rij(nr: int, artikel: str, naam: str, data: bytes) -> dict:
    t = di.DxfTaak(naam)
    t.voer_uit_dxf(data, naam, {"artikelnummer": artikel, "omschrijving": f"Uit DXF {naam[:-4]}"}, {"klant": KLANT})
    if t.status != "klaar":
        raise RuntimeError(t.fout)
    i = t.resultaat["inhoud"]
    k = dict(i["kenmerken"])
    k["aspect"] = k["breedte_mm"] / k["hoogte_mm"]
    k["gewicht_alu_kg_m"] = k["oppervlakte_alu_mm2"] * 0.0027
    return {"profiel_id": f"00000000-0000-0000-0000-00000000000{nr}", "artikelnummer": artikel,
            "omschrijving": i["profiel"]["omschrijving"], "leverancier": "Reynaers", "serie": None, "variant": None,
            "status": "concept", "geometrie_id": f"00000000-0000-0000-0000-0000000000a{nr}",
            "pipeline_versie": di.PIPELINE, "geometrie": i["geometrie"]["samengesteld"], "onderdelen": None,
            "kwaliteit": {"onderdelen": i["geometrie"]["kwaliteit"]["onderdelen"],
                          "R_mm": i["geometrie"]["kwaliteit"]["R_mm"]},
            "kenmerken": k,
            "bronbestand": {"bestandsnaam": naam, "bucket": di.BUCKET, "pad": i["bron"]["opslag_pad"]},
            "vector": None, "descriptor_op": None}  # zoals vóór het bewaren van vorm_v1_ocv


if __name__ == "__main__":
    rijen = [rij(n, a, naam, maak()) for n, (a, (naam, maak)) in enumerate(VOORBEELDEN.items(), start=1)]
    bb.Bibliotheek(rijen, KLANT)  # controle: moet zonder fouten laden
    with open(os.path.join(HIER, "supabase_bibliotheek.json"), "w", encoding="utf-8") as f:
        json.dump(rijen, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(rijen)} profielen geschreven")
