import os
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "onderzoek"))

import meerdere_fotos as mf  # noqa: E402
import profielen as pf  # noqa: E402
import profielen_testen as pt  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return pf.bouw_scene()


def _contact(label, a, b):
    m = np.zeros(label.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        x, y = label[:label.shape[0] - dy, :label.shape[1] - dx], label[dy:, dx:]
        m[:label.shape[0] - dy, :label.shape[1] - dx] |= ((x == a) & (y == b)) | ((x == b) & (y == a))
    return m


def test_scene_bevat_acht_profielen_die_elkaar_raken(scene):
    assert scene.namen == ["kader", "vleugel", "glaslat", "tussenstijl", "koker", "dorpel", "U-profiel", "hoekprofiel"]
    lab = scene.label
    assert set(np.unique(lab)) == set(range(9))
    i = {n: k + 1 for k, n in enumerate(scene.namen)}
    for a, b in (("kader", "vleugel"), ("glaslat", "vleugel"), ("U-profiel", "hoekprofiel")):
        assert _contact(lab, i[a], i[b]).sum() > 10, (a, b)
    # geen schuim meer en de vleugel heeft geen glasaanslag boven de buitenschaal
    assert set(np.unique(scene.materiaal)) == {pf.LEEG, pf.ALU, pf.PA, pf.RUBBER}


def test_schaduw_langs_de_lamp():
    m = np.zeros((5, 20), bool)
    m[:, 5] = True
    links = pf._schaduw(m, (-1, 0), 3)  # lamp links: schaduw rechts van het object
    assert links[2, 6:9].all() and not links[2, 9] and not links[2, :5].any()
    rechts = pf._schaduw(m, (1, 0), 3)
    assert rechts[2, 2:5].all() and not rechts[2, 6:].any()


def test_render_belichting(scene):
    fr = mf._grijs(pf.render(scene, "frontaal"))
    lab, mat = scene.label, scene.materiaal
    assert fr[(lab > 0) & (mat == pf.ALU)].mean() > 2 * fr[lab == 0].mean()
    lamp = mf._grijs(pf.render(scene, "links", 45))
    kamer = (lab == 0) & (cv.distanceTransform((lab == 0).astype(np.uint8), cv.DIST_L2, 3) > 5)
    assert lamp[kamer].mean() < fr[kamer].mean()  # werkbank grotendeels in de schaduw


def test_massief_en_naden(scene):
    fr = pf.render(scene, "frontaal", seed=1)
    leeg = pf.render(scene, "frontaal", leeg=True, seed=2)
    om = pf.render(scene, None, seed=3)
    lampen = {k: pf.render(scene, k, 45, seed=20 + i) for i, k in enumerate(pf.RICHTINGEN)}
    masker = mf.achtergrond_masker(leeg, fr, 200, 0)
    vast = pt.massief_uit_flitsen(lampen, om, masker)
    lab, mat = scene.label, scene.materiaal
    fg = lab > 0
    assert (fg & (vast > 0)).sum() / (fg | (vast > 0)).sum() > 0.75
    assert (vast[(lab > 0) & (mat == pf.PA)] > 0).mean() > 0.9  # zwarte strips zijn geen kamer
    naad = pt.naden(fr, vast)
    i = {n: k + 1 for k, n in enumerate(scene.namen)}
    c = _contact(lab, i["kader"], i["vleugel"])
    gevonden = cv.dilate(naad, np.ones((5, 5), np.uint8)) > 0
    assert gevonden[c].mean() > 0.5


def test_profiel_score():
    label = np.zeros((60, 80), np.uint8)
    label[10:50, 10:18] = 1
    label[10:50, 18:26] = 2
    assert pt.profiel_score(label.astype(np.int32), label)["gescheiden"] == 2
    samen = (label > 0).astype(np.int32)
    assert pt.profiel_score(samen, label)["gescheiden"] == 0


def test_volledige_test(tmp_path):
    res = {r["variant"]: r for r in pt.testen(str(tmp_path), stil=True)}
    assert res["lampen 45° + leeg + naden"]["gescheiden"] >= 6
    assert res["lampen 45° + leeg + naden"]["gescheiden"] > res["1 foto (combi_snel)"]["gescheiden"]
    for naam in ("overzicht.png", "opnames.png", "uitleg.png", "segmentatie_beste.png", "metingen.csv"):
        assert (tmp_path / naam).exists()
