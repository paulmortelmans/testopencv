import os
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "onderzoek"))

import contouren_vergelijken as cvg  # noqa: E402
import meerdere_fotos as mf  # noqa: E402
import simulatie as sim  # noqa: E402

SCENE = sim.maak_scene()
GT_RAND, GT_CONTACT = sim.referentie(SCENE.label)
OMGEVING = sim.render(SCENE, None, seed=30)


def _textuur(h=200, w=260, seed=0):
    rng = np.random.default_rng(seed)
    t = cv.resize(rng.uniform(0, 255, (h // 8, w // 8, 3)).astype(np.float32), (w, h), interpolation=cv.INTER_CUBIC)
    return np.clip(t, 0, 255).astype(np.uint8)


def test_lijn_uit_herstelt_verschuiving():
    a = _textuur()
    m = np.float32([[1, 0, 3.0], [0, 1, -2.0]])
    b = cv.warpAffine(a, m, (a.shape[1], a.shape[0]), borderMode=cv.BORDER_REPLICATE)
    _, b2 = mf.lijn_uit([a, b])
    binnen = (slice(10, -10), slice(10, -10))
    assert np.abs(b2[binnen].astype(int) - a[binnen].astype(int)).mean() < 2.0
    assert np.abs(b[binnen].astype(int) - a[binnen].astype(int)).mean() > 5.0


def test_burst_vermindert_ruis():
    rng = np.random.default_rng(1)
    schoon = _textuur()
    fotos = [np.clip(schoon + rng.normal(0, 12, schoon.shape), 0, 255).astype(np.uint8) for _ in range(4)]
    samen = mf.burst_samenvoegen(fotos, uitlijnen=False)
    assert cv.PSNR(samen, schoon) > cv.PSNR(fotos[0], schoon) + 4.0  # theoretisch +6 dB bij 4 foto's


def test_burst_negeert_bewegend_stuk():
    rng = np.random.default_rng(2)
    schoon = np.full((100, 100, 3), 120, np.uint8)
    fotos = [np.clip(schoon + rng.normal(0, 3, schoon.shape), 0, 255).astype(np.uint8) for _ in range(3)]
    fotos[2][40:60, 40:60] = 255  # iets wat alleen in de derde foto zit
    samen = mf.burst_samenvoegen(fotos, uitlijnen=False)
    assert samen[40:60, 40:60].mean() < 130


def test_achtergrond_masker_houdt_ringgat_open():
    voor = sim.render(SCENE, "frontaal", seed=10)
    leeg = sim.render(mf._lege_tafel(SCENE), "frontaal", seed=11)
    m = mf.achtergrond_masker(leeg, voor)
    fg = SCENE.label > 0
    assert (fg & (m > 0)).sum() / (fg | (m > 0)).sum() > 0.85
    assert SCENE.label[360, 190] == 0 and m[360, 190] == 0  # gat van ring A is tafel


def test_multiflash_vindt_dieptegrenzen_en_negeert_opdruk():
    flits = {k: sim.render(SCENE, k, 85, seed=20 + i) for i, k in enumerate(sim.RICHTINGEN)}
    randen, _ = mf.multiflash(flits, OMGEVING)
    _, rc_contact, _ = cvg.f_score(randen, GT_CONTACT, 1.5)
    assert rc_contact > 0.6
    binnen_doos = cv.erode((SCENE.label == 5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert (randen[binnen_doos] > 0).mean() < 0.01  # de opdruk geeft geen dieptegrenzen


def test_multiflash_tekenconventie():
    """Object links van een vlak, flits links: de rand ligt aan de rechterkant van het object."""
    h = np.zeros((60, 120), np.float32)
    h[20:40, 30:60] = 20
    sc = sim.Scene(h, (h > 0).astype(np.uint8), np.full((60, 120, 3), 0.6, np.float32))
    flits = {k: sim.render(sc, k, 75, ruis=0.0) for k in ("links", "rechts")}
    randen, _ = mf.multiflash(flits, sim.render(sc, None, ruis=0.0))
    kolommen = np.where(randen[30] > 0)[0]
    assert any(abs(k - 59.5) <= 1.5 for k in kolommen) and any(abs(k - 29.5) <= 1.5 for k in kolommen)
    assert not any(62 < k < 120 for k in kolommen)  # het einde van de schaduw is geen rand


def test_fotostereo_normalen():
    lampen = {k: sim.render(SCENE, k, 45, seed=50 + i) for i, k in enumerate(sim.RICHTINGEN)}
    n, rho = mf.fotostereo(lampen, 45, OMGEVING)
    echt = sim._normalen(SCENE.hoogte)
    fout = np.degrees(np.arccos(np.clip((n * echt).sum(2), -1, 1)))
    assert np.median(fout[SCENE.label > 0]) < 5.0
    with pytest.raises(ValueError):
        mf.fotostereo({"links": lampen["links"], "rechts": lampen["rechts"]})


def test_beweging_scheidt_verschoven_object():
    img = _textuur(120, 160, seed=3)
    na = img.copy()
    na[30:90, 85:145] = np.roll(img, (2, 4), (0, 1))[30:90, 85:145]  # rechterhelft schuift
    band, flow = mf.beweging(img, na)
    assert np.median(flow[40:80, 95:135, 0]) > 2.5
    assert np.abs(np.median(flow[40:80, 20:60, 0])) < 0.5
    assert (band[40:80, 78:92] > 0).any()


def test_segmenteer_en_score():
    label = np.zeros((80, 120), np.uint8)
    label[10:70, 10:55] = 1
    label[10:70, 55:110] = 2
    randen = np.zeros_like(label)
    randen[:, 55] = 255
    beeld = np.full((80, 120, 3), 128, np.uint8)
    segm = mf.segmenteer((label > 0).astype(np.uint8) * 255, randen, beeld, min_opp=20, sluit=1)
    s = mf.segment_score(segm, label)
    assert s["gescheiden"] == 2 and s["gem_iou"] > 0.95


def test_demo(tmp_path):
    res = {r["variant"]: r for r in mf.demo(str(tmp_path), stil=True)}
    assert res["fotostereo + leeg"]["gescheiden"] == 5
    assert res["multi-flash + leeg"]["gem_iou"] > res["1 foto (combi_snel)"]["gem_iou"] + 0.1
    r0 = next(iter(res.values()))
    assert r0["psnr_burst"] > r0["psnr_1"] + 3
    for naam in ("overzicht.png", "opnames.png", "referentie.png", "normaalkaart.png", "metingen.csv"):
        assert (tmp_path / naam).exists()
