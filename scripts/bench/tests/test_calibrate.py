"""FYM-INT300 (ROUTER_v02 5.6, L14): calibrate.py recovers KNOWN injected artefacts, degrade.py flags only a
well-formed calibration, the JSON carries numbers only, and run.py still refuses dishonest rows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
for _p in (BENCH_DIR, BENCH_DIR / "gen", BENCH_DIR / "tests"):
    sys.path.insert(0, str(_p))

import calibrate  # noqa: E402
import degrade as degrade_mod  # noqa: E402
from geom import write_mesh  # noqa: E402

SIDE = 1.0
DIAG = SIDE * np.sqrt(3.0)


def _weld(V, F):
    key = np.round(V, 9)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    return U, inv.reshape(-1)[F]


def _box(n=48, half=0.5):
    """Welded cube surface, n x n quads per side, outward faces."""
    Vs, Fs, off = [], [], 0
    t = np.linspace(-half, half, n + 1)
    a, b = np.meshgrid(t, t, indexing="ij")
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    for ax in range(3):
        for s in (-1.0, 1.0):
            P = np.empty((n + 1, n + 1, 3))
            P[..., ax] = s * half
            P[..., (ax + 1) % 3] = a
            P[..., (ax + 2) % 3] = b
            f = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            if s < 0:
                f = f[:, ::-1]
            Vs.append(P.reshape(-1, 3))
            Fs.append(f + off)
            off += (n + 1) ** 2
    return _weld(np.vstack(Vs), np.vstack(Fs))


def _cylinder(r=0.3, length=1.0, nt=96, nz=64, noise=0.0, seed=0):
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    z = np.linspace(-length / 2, length / 2, nz + 1)
    T, Z = np.meshgrid(th, z, indexing="ij")
    R = r + np.random.default_rng(seed).normal(size=T.shape) * noise
    V = np.stack([R * np.cos(T), R * np.sin(T), Z], -1).reshape(-1, 3)
    idx = np.arange(nt * (nz + 1)).reshape(nt, nz + 1)
    nxt = np.roll(idx, -1, axis=0)
    q = np.stack([idx[:, :-1], nxt[:, :-1], nxt[:, 1:], idx[:, 1:]], -1).reshape(-1, 4)
    return V, np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def _measure(tmp_path, meshes, name="m"):
    models = []
    for i, (V, F) in enumerate(meshes):
        p = tmp_path / f"{name}_secretname{i}.obj"
        write_mesh(p, V, F)
        models.append({"id": f"secretid-{name}-{i}", "provenance": "generated", "path": str(p)})
    listing = tmp_path / f"{name}_models.json"
    listing.write_text(json.dumps({"schema": calibrate.MODELS_SCHEMA, "models": models}))
    out = tmp_path / f"{name}_cal.json"
    assert calibrate.main(["--models", str(listing), "--out", str(out)]) == 0
    return out, json.loads(out.read_text())


def _p50(doc, stat):
    return doc["statistics"][stat]["quantiles"]["p50"]


def test_recovers_planar_noise(tmp_path):
    V, F = _box()
    sigma = 0.002 * DIAG
    inner = (np.isclose(np.abs(V), 0.5).sum(1) == 1)
    ax = np.argmax(np.abs(V), axis=1)
    d = np.random.default_rng(1).normal(size=len(V)) * sigma * inner
    V = V.copy()
    V[np.arange(len(V)), ax] += d
    _, doc = _measure(tmp_path, [(V, F)])
    assert _p50(doc, "plane_offset_rel_d") == pytest.approx(0.002, rel=0.25)
    assert doc["jitter_p95_rel_d"] == pytest.approx(1.96 * 0.002, rel=0.25)
    assert _p50(doc, "plane_normal_spread_deg") > 1.0


def test_recovers_cylinder_radius_residual(tmp_path):
    V, F = _cylinder(noise=0.002)
    d = float(np.linalg.norm(V.max(0) - V.min(0)))
    _, doc = _measure(tmp_path, [(V, F)])
    assert _p50(doc, "hoop_radius_residual_rel_d") == pytest.approx(0.002 / d, rel=0.3)
    assert _p50(doc, "hoop_radius_residual_rel_r") == pytest.approx(0.002 / 0.3, rel=0.3)
    assert _p50(doc, "hoop_axis_residual_rel_d") < 0.0005


def test_recovers_straight_edge_wobble(tmp_path):
    V, F = _box(n=64)
    amp, lam = 0.002 * DIAG, 0.1 * DIAG
    V = V.copy()
    V0 = V.copy()
    for ax in range(3):  # every edge direction wobbles
        V[:, (ax + 1) % 3] += amp * np.sin(2 * np.pi * V0[:, ax] / lam)
    _, doc = _measure(tmp_path, [(V, F)])
    assert _p50(doc, "edge_wobble_mid_rel_d") == pytest.approx(0.002 / np.sqrt(2), rel=0.3)


def test_recovers_rounding_radius(tmp_path):
    V, F = _box(n=96)
    r = 0.04
    core = np.clip(V, -0.5 + r, 0.5 - r)
    off = V - core
    V = core + r * off / np.linalg.norm(off, axis=1)[:, None]
    d = float(np.linalg.norm(V.max(0) - V.min(0)))
    _, doc = _measure(tmp_path, [(V, F)])
    assert _p50(doc, "rounding_radius_rel_d") == pytest.approx(r / d, rel=0.3)
    assert _p50(doc, "rounding_radius_cv") < 0.3


def test_recovers_double_wall_offset(tmp_path):
    V, F = _box()
    t = 0.01 * DIAG
    V2, F2 = _box(half=0.5 - t)
    _, doc = _measure(tmp_path, [(np.vstack([V, V2]), np.vstack([F, F2[:, ::-1] + len(V)]))])
    assert _p50(doc, "double_wall_offset_rel_d") == pytest.approx(0.01, rel=0.2)


def test_unsupported_statistic_is_skipped_and_counted_never_padded(tmp_path):
    _, doc = _measure(tmp_path, [_box(n=32)])
    s = doc["statistics"]["hoop_radius_residual_rel_d"]
    assert s == {"quantiles": None, "n_samples": 0, "n_meshes": 0, "n_meshes_skipped": 1}
    assert not degrade_mod.well_formed(doc)


def _full(tmp_path, name="full"):
    """A set that supports every statistic."""
    V, F = _box()
    t = 0.01 * DIAG
    V2, F2 = _box(half=0.5 - t)
    double = (np.vstack([V, V2]), np.vstack([F, F2[:, ::-1] + len(V)]))
    return _measure(tmp_path, [double, _cylinder(noise=0.001)], name)


def test_json_is_numbers_only_no_file_names_and_deterministic(tmp_path):
    out, doc = _full(tmp_path)
    out2, _ = _full(tmp_path)
    assert out.read_bytes() == out2.read_bytes()
    text = out.read_text()
    for banned in ("secret", ".obj", ".glb", "/", str(tmp_path)):
        assert banned not in text.replace(calibrate.SCHEMA, "")

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                assert k in calibrate.KEYS, k
                walk(v)
        else:
            assert x is None or x == calibrate.SCHEMA or (isinstance(x, (int, float)) and np.isfinite(x)), x

    walk(doc)
    assert degrade_mod.well_formed(doc), doc


def _truth():
    from shapes import finalize

    truth, V, F = finalize("box_00", check=False)
    return truth, (V, F)


def _degrade(calibration):
    truth, clean = _truth()
    ops = {"relation_jitter": {}, "wobble": {}, "lumpy_rounding": {}, "remesh": {"target_tris": 3000},
           "surface_noise": {}}
    return degrade_mod.degrade(truth, ops, 0, clean=clean, calibration=calibration)[2]


def test_degrade_flag_true_only_with_a_well_formed_file(tmp_path):
    out, doc = _full(tmp_path)
    log = _degrade(out)
    assert log["degrader_calibrated"] is True and "UNCALIBRATED" not in log["calibration"].upper()
    noise = next(o for o in log["ops"] if o["op"] == "surface_noise")
    q = doc["statistics"]["plane_offset_rel_d"]["quantiles"]
    assert q["p25"] <= noise["sigma_rel"] <= q["p75"]
    assert noise["calibration"] == "calibrated"

    for body in (None, "not json", "[]", json.dumps({"schema": calibrate.SCHEMA, "jitter_p95_rel_d": 0.002})):
        p = tmp_path / "bad.json"
        if body is None:
            p = tmp_path / "missing.json"
        else:
            p.write_text(body)
        log = _degrade(p)
        assert log["degrader_calibrated"] is False and "UNCALIBRATED" in log["calibration"], body

    broken = json.loads(out.read_text())
    q = broken["statistics"]["plane_offset_rel_d"]["quantiles"]
    q["p05"], q["p95"] = q["p95"] * 2 + 1, q["p05"]  # not monotone
    p = tmp_path / "nonmono.json"
    p.write_text(json.dumps(broken))
    assert _degrade(p)["degrader_calibrated"] is False
    del broken["statistics"]["double_wall_offset_rel_d"]
    assert not degrade_mod.well_formed(broken)


def test_run_py_refusals_hold_with_a_calibrate_written_file(tmp_path):
    """The four refusals FYM-INT296 proved (design bump, generated bump, NaN, unlisted arm)."""
    import test_win_rule as tw

    out, _ = _full(tmp_path)
    items = [("dbump", "design", "bump", 0.001), ("gbump", "generated-no-truth", "bump", None),
             ("dnan", "design", "nan", 0.001), ("gok", "generated-no-truth", "ok", None)]
    rows, _ = tw._pair_run(tmp_path, items, calibration=out.read_text(),
                           arms=("builtin:decimate-vis", "builtin:unlisted"))
    for item in ("dbump", "gbump", "dnan"):
        assert rows[(item, "builtin:decimate-vis")]["guard"] == "fail"
        assert not tw._wins(rows, item)
    for item in ("dbump", "gbump", "dnan", "gok"):
        assert rows[(item, "builtin:unlisted")]["guard"] != "pass"
        assert not tw._wins(rows, item, "builtin:unlisted")
    assert rows[("gok", "builtin:decimate-vis")]["guard"] == "pass"


def test_an_empty_band_stays_invented_and_is_named_an_empty_statistic_family_refuses(tmp_path):
    out, doc = _full(tmp_path)
    empty = {"quantiles": None, "n_samples": 0, "n_meshes": 0, "n_meshes_skipped": 2}
    doc["statistics"]["edge_wobble_long_rel_d"] = dict(empty)
    p = tmp_path / "noband.json"
    p.write_text(json.dumps(doc))
    log = _degrade(p)
    assert log["degrader_calibrated"] is True
    wob = next(o for o in log["ops"] if o["op"] == "wobble")
    assert wob["calibration"] == "UNCALIBRATED" and wob["params"]["amp_rel"] == degrade_mod.DEFAULTS["wobble"]["amp_rel"]
    assert "wobble.amp_rel" in log["uncalibrated_params"]

    lying = json.loads(json.dumps(doc))  # null quantiles that claim samples are malformed
    lying["statistics"]["edge_wobble_long_rel_d"]["n_samples"] = 3
    assert not degrade_mod.well_formed(lying)
    for band in ("mid", "short"):
        doc["statistics"][f"edge_wobble_{band}_rel_d"] = dict(empty)
    assert not degrade_mod.well_formed(doc)  # no wobble measurement at all
