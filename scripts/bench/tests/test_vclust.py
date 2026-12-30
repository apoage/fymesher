"""Unit tests for the QEM vertex-clustering baseline (`scripts/bench/baselines/vclust.py`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from baselines import vclust  # noqa: E402
import _safety as S  # noqa: E402

VCLUST = BENCH_DIR / "baselines" / "vclust.py"


def _subdivided_cube(levels: int = 3) -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    for _ in range(levels):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        es = np.sort(e, axis=1)
        uniq, inv = np.unique(es, axis=0, return_inverse=True)
        mid = 0.5 * (v[uniq[:, 0]] + v[uniq[:, 1]])
        m = len(f)
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = len(v) + inv[:m], len(v) + inv[m:2 * m], len(v) + inv[2 * m:]
        v = np.concatenate([v, mid])
        f = np.concatenate(
            [
                np.stack([a, ab, ca], 1),
                np.stack([ab, b, bc], 1),
                np.stack([ca, bc, c], 1),
                np.stack([ab, bc, ca], 1),
            ]
        )
    return v, f


def test_vclust_budget_accuracy_and_determinism(tmp_path):
    v, f = _subdivided_cube(levels=4)  # 3072 triangles
    src = tmp_path / "cube.glb"
    vclust.write_mesh(src, v, f)

    out1 = tmp_path / "out1.glb"
    out2 = tmp_path / "out2.glb"
    r1 = subprocess.run([sys.executable, str(VCLUST), str(src), "-o", str(out1), "--target-faces", "200"],
                        capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, str(VCLUST), str(src), "-o", str(out2), "--target-faces", "200"],
                        capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    assert out1.read_bytes() == out2.read_bytes()

    rep = json.loads(r1.stdout)
    assert 0 < rep["faces_out"] <= int(200 * 1.02)
    vo, fo = vclust.read_mesh(out1)
    assert len(fo) == rep["faces_out"]
    # QEM cell representatives stay on the unit cube's planes within tiny tolerance.
    dist_to_cube = np.minimum(np.abs(vo), np.abs(1.0 - vo)).min(axis=1)
    assert float(dist_to_cube.max()) < 1e-4


def test_vclust_refuses_unsafe_output_paths(tmp_path, monkeypatch):
    home = tmp_path / "fakehome"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    gitwt = tmp_path / "gitwt"
    (gitwt / ".git").mkdir(parents=True)

    v, f = _subdivided_cube(levels=1)
    src = tmp_path / "in.glb"
    vclust.write_mesh(src, v, f)

    for bad in (S.REPO / "vclust_should_not_exist.glb", gitwt / "out.glb", home / "out.glb"):
        r = subprocess.run(
            [sys.executable, str(VCLUST), str(src), "-o", str(bad), "--target-faces", "12"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 2
        assert "unsafe" in r.stderr
        assert "\n" not in r.stderr.strip()
        assert not bad.exists()


def test_vclust_rejects_bad_budget_and_missing_input(tmp_path):
    v, f = _subdivided_cube(levels=1)
    src = tmp_path / "in.glb"
    vclust.write_mesh(src, v, f)

    r_bad_budget = subprocess.run(
        [sys.executable, str(VCLUST), str(src), "-o", str(tmp_path / "o.glb"), "--target-faces", "0"],
        capture_output=True,
        text=True,
    )
    assert r_bad_budget.returncode == 2
    assert not (tmp_path / "o.glb").exists()

    r_missing = subprocess.run(
        [sys.executable, str(VCLUST), str(tmp_path / "missing.glb"), "-o", str(tmp_path / "o2.glb"), "--target-faces", "12"],
        capture_output=True,
        text=True,
    )
    assert r_missing.returncode == 2
    assert not (tmp_path / "o2.glb").exists()
