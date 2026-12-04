"""Toestand van een bewerkingssessie, los van de interface (zodat het testbaar is)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np

from .operations import BY_KEY, Operation, Result, UserError, read_image, write_image


@dataclass
class Step:
    key: str
    params: dict[str, Any]

    def label(self) -> str:
        op = BY_KEY[self.key]
        delen = []
        for p in op.params:
            v = self.params.get(p.key)
            if p.kind == "file":
                v = v.replace("\\", "/").rsplit("/", 1)[-1] if v else "-"
            elif isinstance(v, float):
                v = f"{v:g}"
            delen.append(f"{p.key}={v}")
        return f"{op.name} ({', '.join(delen)})" if delen else op.name


class Session:
    MAX_UNDO = 20

    def __init__(self, preview_max: int = 1600):
        self.preview_max = preview_max
        self.full_res_preview = False
        self.path: str | None = None
        self.original: np.ndarray | None = None
        self.working: np.ndarray | None = None
        self._undo: list[tuple[np.ndarray, Step]] = []
        self.steps: list[Step] = []
        self._preview_cache: np.ndarray | None = None

    # -- laden / opslaan ------------------------------------------------------
    @property
    def loaded(self) -> bool:
        return self.working is not None

    def load(self, path: str) -> None:
        img = read_image(path)
        self.load_array(img)
        self.path = path

    def load_array(self, img: np.ndarray) -> None:
        self.original = img
        self.working = img.copy()
        self._undo.clear()
        self.steps.clear()
        self._preview_cache = None

    def save(self, path: str, jpeg_kwaliteit: int = 95) -> None:
        self._require()
        write_image(path, self.working, jpeg_kwaliteit)

    def export_steps(self, path: str) -> None:
        data = {
            "bron": self.path,
            "stappen": [{"bewerking": s.key, "naam": BY_KEY[s.key].name, "parameters": s.params} for s in self.steps],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # -- voorbeeld ------------------------------------------------------------
    def preview_scale(self) -> float:
        self._require()
        h, w = self.working.shape[:2]
        if self.full_res_preview or max(h, w) <= self.preview_max:
            return 1.0
        return self.preview_max / max(h, w)

    def preview_base(self) -> np.ndarray:
        """Het huidige werkbeeld, verkleind voor een snel live voorbeeld."""
        self._require()
        if self._preview_cache is None:
            s = self.preview_scale()
            if s == 1.0:
                self._preview_cache = self.working
            else:
                h, w = self.working.shape[:2]
                self._preview_cache = cv.resize(self.working, (round(w * s), round(h * s)),
                                                interpolation=cv.INTER_AREA)
        return self._preview_cache

    def set_full_res_preview(self, value: bool) -> None:
        self.full_res_preview = value
        self._preview_cache = None

    def preview(self, op: Operation, params: dict[str, Any]) -> Result:
        return op.run(self.preview_base(), params)

    # -- toepassen / ongedaan maken ------------------------------------------
    def compute_full(self, op: Operation, params: dict[str, Any]) -> Result:
        """Bewerking op volledige resolutie (zonder de sessie te wijzigen)."""
        self._require()
        return op.run(self.working, params)

    def commit(self, op: Operation, params: dict[str, Any], result: Result) -> Step:
        step = Step(op.key, op.coerce(params))
        self._undo.append((self.working, step))
        if len(self._undo) > self.MAX_UNDO:
            self._undo.pop(0)
        self.working = result.image
        self.steps.append(step)
        self._preview_cache = None
        return step

    def apply(self, op: Operation, params: dict[str, Any]) -> Step:
        return self.commit(op, params, self.compute_full(op, params))

    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo(self) -> None:
        if not self._undo:
            return
        self.working, _ = self._undo.pop()
        if self.steps:
            self.steps.pop()
        self._preview_cache = None

    def reset(self) -> None:
        self._require()
        self.load_array(self.original)

    def _require(self) -> None:
        if self.working is None:
            raise UserError("Open eerst een foto.")
