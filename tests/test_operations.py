import os
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fotolab.operations import OPERATIONS, UserError, read_image, write_image  # noqa: E402
from fotolab.session import Session  # noqa: E402


def maak_testbeeld(w=320, h=240):
    rng = np.random.default_rng(1)
    img = np.full((h, w, 3), 40, np.uint8)
    cv.rectangle(img, (20, 20), (140, 140), (60, 90, 200), -1)
    cv.circle(img, (230, 120), 60, (200, 160, 60), -1)
    cv.circle(img, (230, 120), 20, (40, 40, 40), -1)  # gat
    pts = np.array([[160, 200], [200, 150], [240, 200]], np.int32)
    cv.fillPoly(img, [pts], (230, 230, 230))
    cv.circle(img, (60, 200), 5, (255, 255, 255), -1)  # heldere vlek
    noise = rng.normal(0, 8, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


IMG = maak_testbeeld()


def variaties(op):
    """Standaardwaarden + per parameter de minimum-, maximum- en alle keuzewaarden."""
    yield op.defaults()
    for p in op.params:
        if p.kind in ("int", "float"):
            for v in (p.min, p.max):
                d = op.defaults()
                d[p.key] = v
                yield d
        elif p.kind == "choice":
            for c in p.choices:
                d = op.defaults()
                d[p.key] = c
                yield d
        elif p.kind == "bool":
            d = op.defaults()
            d[p.key] = not p.default
            yield d


@pytest.mark.parametrize("op", OPERATIONS, ids=lambda o: o.key)
def test_bewerking(op):
    if op.unavailable_reason():
        with pytest.raises(UserError):
            op.run(IMG, op.defaults())
        pytest.skip(op.unavailable_reason())
    if op.key == "superres":
        with pytest.raises(UserError):
            op.run(IMG, op.defaults())
        return
    for params in variaties(op):
        if op.key == "piramide" and params.get("richting", "").startswith("pyrUp") and params.get("stappen") == 3:
            pass  # 320x240 -> 2560x1920, prima
        res = op.run(IMG, params)
        assert res.image.dtype == np.uint8, (op.key, params)
        assert res.image.ndim == 3 and res.image.shape[2] == 3, (op.key, params)
        assert isinstance(res.info, str)


def test_oneven_kernels():
    from fotolab.operations import BY_KEY
    p = [q for q in BY_KEY["median"].params if q.key == "grootte"][0]
    assert p.coerce(4) == 5
    assert p.coerce(31) == 31
    assert p.coerce(32) == 31


def test_contouren_gevonden():
    from fotolab.operations import BY_KEY
    params = BY_KEY["contouren"].defaults() | {"binarisatie": "Vaste drempel", "drempelwaarde": 80, "modus": "TREE"}
    res = BY_KEY["contouren"].run(IMG, params)
    aantal = int(res.info.split("\n")[0].split(":")[1])
    assert aantal >= 3


def test_sessie(tmp_path):
    s = Session(preview_max=200)
    pad = tmp_path / "fötö met spatie.png"  # speciale tekens zoals op Windows
    write_image(str(pad), IMG)
    s.load(str(pad))
    assert s.preview_base().shape[1] == 200
    from fotolab.operations import BY_KEY
    s.apply(BY_KEY["gamma"], {"gamma": 1.5})
    s.apply(BY_KEY["schalen"], {"schaal": 0.5, "interpolatie": "AREA"})
    assert s.working.shape[:2] == (120, 160)
    assert len(s.steps) == 2 and "Gamma" in s.steps[0].label()
    s.undo()
    assert s.working.shape[:2] == (240, 320)
    uit = tmp_path / "uit.jpg"
    s.save(str(uit))
    assert read_image(str(uit)).shape == (240, 320, 3)
    s.export_steps(str(tmp_path / "stappen.json"))
    s.reset()
    assert not s.steps and np.array_equal(s.working, IMG)


@pytest.mark.parametrize("op", [o for o in OPERATIONS if not o.unavailable_reason() and o.key != "superres"],
                         ids=lambda o: o.key)
def test_invoer_blijft_ongewijzigd(op):
    kopie = IMG.copy()
    op.run(IMG, op.defaults())
    assert np.array_equal(IMG, kopie), op.key
