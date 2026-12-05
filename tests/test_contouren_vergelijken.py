import os
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "onderzoek"))

import contouren_vergelijken as cvg  # noqa: E402

FOTO, GT = cvg.demo_beeld(320, 240)


@pytest.mark.parametrize("naam", list(cvg.PIJPLIJNEN))
def test_pijplijn_vorm_en_invoer_ongewijzigd(naam):
    kopie = FOTO.copy()
    uit = cvg.PIJPLIJNEN[naam](FOTO)
    assert uit.shape == FOTO.shape and uit.dtype == np.uint8
    assert np.array_equal(FOTO, kopie)


def test_shock_filter_maakt_rand_steiler():
    img = np.zeros((40, 80, 3), np.uint8)
    img[:, 40:] = 200
    vaag = cv.GaussianBlur(img, (0, 0), 3)
    scherp = cvg.shock_filter(vaag, iteraties=10)
    steilheid = lambda b: np.abs(np.diff(b[20, :, 0].astype(int))).max()  # noqa: E731
    assert steilheid(scherp) > 2 * steilheid(vaag)
    # geen overshoot: blijft binnen het oorspronkelijke bereik
    s, v = scherp[..., 0].astype(int), vaag[..., 0].astype(int)
    assert s.min() >= v.min() - 2 and s.max() <= v.max() + 2


def test_kleurgradient_ziet_kleurrand_met_gelijke_helderheid():
    img = np.zeros((20, 40, 3), np.uint8)
    img[:, :20] = (0, 150, 0)
    img[:, 20:] = (0, 0, 255)
    grijs = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    assert abs(int(grijs[0, 0]) - int(grijs[0, 39])) < 15  # nagenoeg even helder
    g = cvg.kleurgradient(img)
    assert g[:, 19:21].min() > 10 * (g[:, :15].max() + 1e-3)


def test_f_score():
    gt = np.zeros((50, 50), np.uint8)
    gt[25, 5:45] = 255
    assert cvg.f_score(gt, gt) == (1.0, 1.0, 1.0)
    verschoven = np.roll(gt, 1, axis=0)
    assert cvg.f_score(verschoven, gt, tolerantie=1.0)[2] == 1.0
    assert cvg.f_score(verschoven, gt, tolerantie=0.0)[2] == 0.0
    assert cvg.f_score(np.zeros_like(gt), gt) == (0.0, 0.0, 0.0)


def test_ontruisen_verslaat_origineel_op_demo():
    m_orig, _ = cvg.meet_randen(FOTO, GT)
    m_combi, _ = cvg.meet_randen(cvg.PIJPLIJNEN["combi_snel"](FOTO), GT)
    assert m_combi["f1"] > m_orig["f1"] + 0.3


def test_main_demo(tmp_path):
    assert cvg.main(["--demo", "--uit", str(tmp_path), "--runs", "1", "--alleen", "origineel", "combi_snel"]) == 0
    for naam in ("overzicht.png", "metingen.csv", "combi_snel.png", "combi_snel_randen.png", "referentieranden.png"):
        assert (tmp_path / naam).exists()
    kop = (tmp_path / "metingen.csv").read_text(encoding="utf-8").splitlines()[0]
    assert kop.endswith("f1")
