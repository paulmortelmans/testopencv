"""Rooktest van de echte Tkinter-interface. Wordt overgeslagen zonder Tkinter of scherm."""
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tk = pytest.importorskip("tkinter")

from fotolab.operations import BY_KEY, write_image  # noqa: E402
from test_operations import maak_testbeeld  # noqa: E402


@pytest.fixture
def app(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("geen scherm beschikbaar")
    root.withdraw()
    from fotolab.app import App
    a = App(root)
    pad = tmp_path / "test.png"
    write_image(str(pad), maak_testbeeld())
    a.session.load(str(pad))
    yield a
    root.destroy()


def wacht(a, voorwaarde, timeout=20):
    eind = time.time() + timeout
    while time.time() < eind:
        a.root.update()
        if voorwaarde():
            return True
        time.sleep(0.02)
    return False


def test_voorbeeld_toepassen_ongedaan(app):
    app.select(BY_KEY["gamma"])
    assert wacht(app, lambda: app.result is not None)
    app.vars["gamma"][1].set(2.0)
    app._changed()
    eerste = app.result
    assert wacht(app, lambda: app.result is not eerste)
    app.apply()
    assert wacht(app, lambda: len(app.session.steps) == 1)
    assert app.steps_list.size() == 1
    app.undo()
    assert app.steps_list.size() == 0


def test_alle_knoppen(app):
    for key, knop in app.buttons.items():
        op = BY_KEY[key]
        knop.invoke()
        assert app.op is op
        if op.unavailable_reason() or key == "superres":
            continue
        assert wacht(app, lambda: (app.result is not None or app.error is not None) and not app._busy), key
        assert app.error is None, (key, app.error)
