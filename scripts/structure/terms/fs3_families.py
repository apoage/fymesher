"""FS3's deformed and horn families on the FS1b term interface (FYM-FS1b step 5).

FS3 (FS3) wrote deformed.py and horn.py with their own region dict and their own loss
(`_fs3_core.common_loss`: diagonal units, min of 7 silhouettes, unsigned normals). GLM-R12 point 1: two losses are
not one search. Here those modules only PROPOSE and FIT parameters (their least-squares on the SDF is their fitter,
like the curve fit of a profile); every decision (which term, accept or not, MDL price) uses the ONE common loss of
terms/__init__.py on the emission at the fit level, exactly like every other family.

Guards (GLM-R12 point 3): a horn or a deformed term whose emission at the fit level is not closed (boundary edges)
is refused (loss = inf); a bend folds when |bend| x half-length reaches the bend radius, so the fold is refused too.
curves.py (0 of 10 recovered on noisy / voxel input) and repeat.py (emits only the pattern, not the object) are NOT
registered: FS3's hand-back measured them weak; they stay callable as modules.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from terms import Candidate, Emission, Fit, Level, Region, TermFamily, common_loss, fit_level, register

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:   # FS3's modules import each other as plain modules from this directory
    sys.path.insert(0, str(_HERE))

import _fs3_core as core  # noqa: E402
import deformed as _D  # noqa: E402
import horn as _H  # noqa: E402

FS3_SAMPLES = 8000        # FS3 region samples (its fitters' input); a fixed budget, FS3's seed 0
MAX_FACES = 60000         # deformed / horn are single-part shapes: a region above this is left to the other families


def _boundary_edges(F: np.ndarray) -> int:
    if len(F) == 0:
        return 0
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum())


def _fs3_region(region: Region) -> dict[str, Any]:
    if "fs3" not in region._cache:
        region._cache["fs3"] = core.make_region(region.V, region.F, n=FS3_SAMPLES, seed=0)
    return region._cache["fs3"]


def _clean(p: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe params (numpy -> lists / floats)."""
    out = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        elif isinstance(v, dict):
            out[k] = _clean(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [x.tolist() if isinstance(x, np.ndarray) else (x.item() if isinstance(x, (np.floating, np.integer)) else x)
                      for x in v]
        else:
            out[k] = v
    return out


class _FS3Term(TermFamily):
    mod: Any = None
    expensive = True

    def propose(self, region: Region) -> list[Candidate]:
        if len(region.F) > MAX_FACES or len(region.F) < 20:
            return []
        return [Candidate(self.name, {"search": True})]

    def _emit_raw(self, params: dict[str, Any], resolution: float) -> tuple[np.ndarray, np.ndarray]:
        (V, F), _g = self.mod.emit(params, 0, res=max(resolution, 1e-9))
        return np.asarray(V, float), np.asarray(F, np.int64)

    def _refuse(self, params: dict[str, Any], why: str) -> Fit:
        return Fit(self.name, dict(params, refused=why), math.inf, {"refused": 1.0})

    def fit(self, cand: Candidate, region: Region) -> Fit:
        p, _fs3_loss = self.mod.search(_fs3_region(region), seed=0)
        p = _clean(p)
        p.pop("init", None)
        if p.get("kind") == "none":
            return self._refuse(p, "no spine")
        why = self.fold(p)
        if why:
            return self._refuse(p, why)
        V, F = self._emit_raw(p, fit_level(region).resolution)
        if len(F) == 0 or _boundary_edges(F):
            return self._refuse(p, "emission not closed")
        loss, parts = common_loss(region, V, F)
        return Fit(self.name, p, loss, parts)

    def fold(self, p: dict[str, Any]) -> str:
        return ""

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        V, F = self._emit_raw(params, level.resolution)
        return Emission(V, F)


class DeformedTerm(_FS3Term):
    """Rounded box / rounded cylinder with taper, twist, bend (FS3 deformed.py)."""
    name = "deformed"
    mod = _D

    def fold(self, p: dict[str, Any]) -> str:
        # deformed._bend_fwd: curvature k = bend / (2 h) about the local x side; the inner side (x = a) folds when
        # k x a >= 1, and the two ends overlap when the bend angle k x 2 h passes a full turn
        a, b, h = p["half"]
        k = abs(float(p.get("bend", 0.0))) / (2 * max(h, 1e-12))
        if k * a >= 0.95:
            return "bend folds"
        return "bend overlaps" if k * 2 * h >= 2 * math.pi * 0.95 else ""

    def describe(self, params: dict[str, Any]) -> str:
        return _D.describe(params)

    def complexity(self, params: dict[str, Any]) -> int:
        n = 3 + 3 + (2 if params.get("kind") == "rcyl" else 3) + 1
        n += sum(1 for v in params.get("taper", [0, 0]) if abs(v) > 1e-9)
        n += int(abs(params.get("twist", 0.0)) > 1e-9) + int(abs(params.get("bend", 0.0)) > 1e-9)
        return n


class HornTerm(_FS3Term):
    """Tube along a B-spline spine with a quadratic radius (FS3 horn.py)."""
    name = "horn"
    mod = _H

    def describe(self, params: dict[str, Any]) -> str:
        return _H.describe(params)

    def complexity(self, params: dict[str, Any]) -> int:
        return 3 * len(params.get("ctrl", [])) + len(params.get("radius", []))


register(DeformedTerm())
register(HornTerm())
