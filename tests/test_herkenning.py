import os
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "onderzoek"))

import descriptor as ds  # noqa: E402
import herkenning as hk  # noqa: E402
import profielen as pf  # noqa: E402


@pytest.fixture(scope="module")
def bib():
    return hk.bibliotheek()


def test_vector_invariant_voor_draaiing_spiegeling_en_schaal():
    mat, pa = hk.rasteriseer_profiel(pf.kaderprofiel())
    v0, blokken = ds.vorm_v1(mat, pa)
    assert v0.shape == (ds.DIM,) == (232,) and abs(np.linalg.norm(v0) - 1) < 1e-6
    assert ds.afstand(v0, ds.vorm_v1(np.rot90(mat).copy(), np.rot90(pa).copy())[0]) < 0.01
    assert ds.afstand(v0, ds.vorm_v1(mat[:, ::-1].copy(), pa[:, ::-1].copy())[0]) < 0.01
    klein = [cv.resize(x, None, fx=0.4, fy=0.4, interpolation=cv.INTER_NEAREST) for x in (mat, pa)]
    assert ds.afstand(v0, ds.vorm_v1(*klein)[0]) < 0.1


def test_kenmerken_in_mm():
    mat, pa = hk.rasteriseer_profiel(pf.koker())
    k = ds.kenmerken(mat, pa, 1 / hk.RES)
    assert abs(k["breedte_mm"] - 60) < 0.5 and abs(k["hoogte_mm"] - 40) < 0.5
    assert k["n_kamers"] == 2 and 1.5 < k["wand_med_mm"] < 3.5


def test_stemmen_vindt_houding(bib):
    it = next(b for b in bib if b.naam == "koker")
    schaal, theta, t = 4.0, 23.0, np.array([80.0, 60.0])
    foto = hk.plaats(it, schaal, theta, t, False, (600, 800))
    h_foto = hk._hoeken(foto, 1 / schaal)
    beste = hk.stem_houding(it.hoeken, h_foto)
    assert beste
    _, th, tx, ty = beste[0]
    assert abs((th - theta + 180) % 360 - 180) < 2.5 and np.hypot(tx - t[0], ty - t[1]) < 2.0


def test_pas_volledig_vindt_schaal(bib):
    it = next(b for b in bib if b.naam == "dorpel")
    for theta, spiegel in ((12.0, True), (133.0, False)):
        foto = hk.plaats(it, 3.7, theta, np.array([150.0, 150.0]), spiegel, (1100, 1100))
        score, h = hk.pas_volledig(it, foto)
        assert score > 0.95 and abs(h["schaal"] / 3.7 - 1) < 0.01 and h["spiegel"] == spiegel
        assert abs((h["theta"] - theta + 180) % 360 - 180) < 1.0


def test_herkenning_op_de_testscene(tmp_path):
    uit = hk.draai(str(tmp_path), seed=0, stil=True)
    assert uit["juist"] == 8
    assert abs(uit["schaalfout"]) < 0.01
    assert uit["alleen_vector"] < uit["juist"]
    for naam in ("herkenning.png", "dxf_tekening.png", "dxf_op_foto.png", "dxf_rest.png"):
        assert (tmp_path / naam).exists()
