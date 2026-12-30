"""FYM-T30: benchmark harness output-vs-input protection, stale-result ownership, and P3 win-rule / --out hardening.

Every refusal test uses a fake HOME inside tmp_path and asserts:
- exit code 2
- single-line stderr message
- victim file's sha256 unchanged
- nothing new created and nothing unlinked on disk (full directory tree snapshot equal before/after)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import score as score_mod  # noqa: E402

RUN_PY = BENCH_DIR / "run.py"
SCORE_PY = BENCH_DIR / "score.py"

_OBJ_TETRA = (
    "v 0 0 0\n"
    "v 1 0 0\n"
    "v 0 1 0\n"
    "v 0 0 1\n"
    "f 1 3 2\n"
    "f 1 2 4\n"
    "f 2 3 4\n"
    "f 3 1 4\n"
)

_FAKE_METRICS = {
    "mean_vis": 0.01,
    "haus_vis": 0.02,
    "sil_iou_min": 0.98,
    "sil_contour_px_max": 1.0,
    "normal_dev_vis_deg": 0.5,
    "hidden_tri_share": 0.0,
    "hidden_area_share": 0.0,
    "sliver_area_share": 0.0,
    "sliver_tri_share": 0.0,
    "area_out": 1.0,
    "manifold": True,
    "watertight": True,
    "pinch_vertices": 0,
    "components_out": 1,
    "boundary_edges": 0,
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _snapshot(root: Path) -> list[tuple[str, bool, str | None]]:
    """Capture every path under root: (relpath, is_symlink, sha256 if regular non-symlink file else None)."""
    out: list[tuple[str, bool, str | None]] = []
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        sym = p.is_symlink()
        digest = _sha256(p) if (not sym and p.is_file()) else None
        out.append((rel, sym, digest))
    return out


def _make_fake_bin(bin_dir: Path) -> Path:
    """Fast fake fymesher binary supporting --version, decimate, and bench-score."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    fake = bin_dir / "fake_fymesher"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('fake 0.1.0')\n"
        "    sys.exit(0)\n"
        "if sys.argv[1] == 'decimate':\n"
        "    out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        f"    out.write_text({_OBJ_TETRA!r}, encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "if sys.argv[1] == 'bench-score':\n"
        "    truth = 'design' if '--design' in sys.argv else 'input'\n"
        f"    print(json.dumps({{'status': 'ok', 'truth': truth, 'tris_out': 4, 'metrics': {_FAKE_METRICS!r},"
        "                      'truth_to_candidate': {'mean_vis': 0.01}}))\n"
        "    sys.exit(0)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake


def _env_with_home(home: Path) -> dict[str, str]:
    return dict(os.environ, HOME=str(home))


@pytest.fixture
def world(tmp_path: Path):
    """Self-contained fixture: fake HOME, dataset with manifest/meshes/design, external ref/design, safe dir, fake bin."""
    home = tmp_path / "fakehome"
    home.mkdir()
    syn = tmp_path / "syn"
    (syn / "meshes").mkdir(parents=True)
    mesh = syn / "meshes" / "box_00__clean.obj"
    mesh.write_text(_OBJ_TETRA, encoding="utf-8")
    design = syn / "meshes" / "box_00__design.obj"
    design.write_text(_OBJ_TETRA, encoding="utf-8")

    ext = tmp_path / "external"
    ext.mkdir()
    ext_ref = ext / "ext_ref.obj"
    ext_ref.write_text(_OBJ_TETRA, encoding="utf-8")
    ext_design = ext / "ext_design.obj"
    ext_design.write_text(_OBJ_TETRA, encoding="utf-8")

    manifest = syn / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "set": "t30_set",
                "items": [
                    {
                        "id": "box_00",
                        "shape_id": "box_00",
                        "mesh": "meshes/box_00__clean.obj",
                        "design": "meshes/box_00__design.obj",
                        "truth": "design",
                    },
                    {
                        "id": "ext_01",
                        "shape_id": "ext_01",
                        "mesh": str(ext_ref),
                        "design": str(ext_design),
                        "truth": "design",
                    },
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    safe = tmp_path / "safe"
    safe.mkdir()
    fake_bin = _make_fake_bin(tmp_path / "bin")
    return {
        "tmp": tmp_path,
        "home": home,
        "env": _env_with_home(home),
        "syn": syn,
        "manifest": manifest,
        "mesh": mesh,
        "design": design,
        "ext": ext,
        "ext_ref": ext_ref,
        "ext_design": ext_design,
        "safe": safe,
        "bin": fake_bin,
    }


def _make_completed_run(world: dict, out_dir: Path) -> Path:
    """Create a completed run directory via run.py --no-score so score.py can be tested against it."""
    r = subprocess.run(
        [
            sys.executable,
            str(RUN_PY),
            "--manifest",
            str(world["manifest"]),
            "--out",
            str(out_dir),
            "--arms",
            "qem",
            "--budgets",
            "100",
            "--bin",
            str(world["bin"]),
            "--no-score",
        ],
        capture_output=True,
        text=True,
        env=world["env"],
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert (out_dir / "run_manifest.json").is_file()
    return out_dir


def _assert_one_line_refusal(r: subprocess.CompletedProcess, prefix: str) -> str:
    assert r.returncode == 2, f"expected rc=2, got rc={r.returncode}; stderr={r.stderr!r}"
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 1, f"expected 1 stderr line, got {len(lines)}: {r.stderr!r}"
    assert lines[0].startswith(prefix), f"expected {prefix!r} prefix, got {lines[0]!r}"
    return lines[0]


# ---- FIX (1): run.py --csv protection ----


def test_run_csv_equals_manifest_refused(world):
    out = world["tmp"] / "out_man"
    victim = world["manifest"]
    h_before = _sha256(victim)
    snap_before = _snapshot(world["tmp"])
    r = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(victim),
            "--out", str(out),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(victim),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg = _assert_one_line_refusal(r, "run:")
    assert "unsafe" in msg and "input manifest" in msg
    assert victim.is_file() and _sha256(victim) == h_before
    assert not out.exists()
    assert _snapshot(world["tmp"]) == snap_before

    # Also when --manifest lives outside --data-dir (so data-dir check alone cannot mask it).
    ext_man = world["ext"] / "separate_manifest.json"
    ext_man.write_text(victim.read_text(encoding="utf-8"), encoding="utf-8")
    h_ext = _sha256(ext_man)
    snap_before2 = _snapshot(world["tmp"])
    r2 = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(ext_man),
            "--data-dir", str(world["syn"]),
            "--out", str(out),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(ext_man),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg2 = _assert_one_line_refusal(r2, "run:")
    assert "unsafe" in msg2 and "input manifest" in msg2
    assert ext_man.is_file() and _sha256(ext_man) == h_ext
    assert not out.exists()
    assert _snapshot(world["tmp"]) == snap_before2


def test_run_csv_equals_data_dir_mesh_refused(world):
    out = world["tmp"] / "out_mesh"
    victim = world["mesh"]
    h_before = _sha256(victim)
    snap_before = _snapshot(world["tmp"])
    r = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(out),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(victim),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg = _assert_one_line_refusal(r, "run:")
    assert "unsafe" in msg
    assert victim.is_file() and _sha256(victim) == h_before
    assert not out.exists()
    assert _snapshot(world["tmp"]) == snap_before


def test_run_csv_new_file_inside_data_dir_refused(world):
    out = world["tmp"] / "out_new_in_data"
    target = world["syn"] / "brand_new.csv"
    snap_before = _snapshot(world["tmp"])
    r = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(out),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(target),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg = _assert_one_line_refusal(r, "run:")
    assert "unsafe" in msg and "dataset" in msg
    assert not target.exists() and not out.exists()
    assert _snapshot(world["tmp"]) == snap_before


def test_run_csv_equals_external_entry_reference_or_design_refused(world):
    for label, key, victim in (("ref", "reference", world["ext_ref"]), ("design", "design", world["ext_design"])):
        out = world["tmp"] / f"out_ext_{label}"
        h_before = _sha256(victim)
        snap_before = _snapshot(world["tmp"])
        r = subprocess.run(
            [
                sys.executable, str(RUN_PY),
                "--manifest", str(world["manifest"]),
                "--out", str(out),
                "--arms", "qem", "--budgets", "100",
                "--bin", str(world["bin"]),
                "--csv", str(victim),
            ],
            capture_output=True, text=True, env=world["env"], timeout=60,
        )
        msg = _assert_one_line_refusal(r, "run:")
        assert "unsafe" in msg and f"manifest entry {key}" in msg
        assert victim.is_file() and _sha256(victim) == h_before
        assert not out.exists()
        assert _snapshot(world["tmp"]) == snap_before


def test_run_csv_equals_run_manifest_refused(world):
    out = _make_completed_run(world, world["tmp"] / "out_rm")
    victim = out / "run_manifest.json"
    h_before = _sha256(victim)
    snap_before = _snapshot(world["tmp"])
    r = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(out),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(victim),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg = _assert_one_line_refusal(r, "run:")
    assert "unsafe" in msg and "equals the run manifest" in msg
    assert victim.is_file() and _sha256(victim) == h_before
    assert _snapshot(world["tmp"]) == snap_before

    # Also on a fresh --out where run_manifest.json does not exist yet.
    fresh_out = world["tmp"] / "out_rm_fresh"
    snap_before2 = _snapshot(world["tmp"])
    r2 = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(fresh_out),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(fresh_out / "run_manifest.json"),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg2 = _assert_one_line_refusal(r2, "run:")
    assert "unsafe" in msg2 and "equals the run manifest" in msg2
    assert not fresh_out.exists()
    assert _snapshot(world["tmp"]) == snap_before2


def test_run_csv_under_outputs_dir_refused(world):
    out = _make_completed_run(world, world["tmp"] / "out_under_outputs")
    doc = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    cand = Path(doc["entries"][0]["candidate"])
    assert cand.is_file()
    for target in (cand, out / "outputs" / "extra.csv"):
        h_before = _sha256(cand)
        snap_before = _snapshot(world["tmp"])
        r = subprocess.run(
            [
                sys.executable, str(RUN_PY),
                "--manifest", str(world["manifest"]),
                "--out", str(out),
                "--arms", "qem", "--budgets", "100",
                "--bin", str(world["bin"]),
                "--csv", str(target),
            ],
            capture_output=True, text=True, env=world["env"], timeout=60,
        )
        msg = _assert_one_line_refusal(r, "run:")
        assert "unsafe" in msg and "outputs" in msg
        assert cand.is_file() and _sha256(cand) == h_before
        assert _snapshot(world["tmp"]) == snap_before


def test_run_csv_via_symlinked_dir_and_dotdot_refused(world):
    sym_data = world["tmp"] / "sym_data"
    sym_data.symlink_to(world["syn"])
    out = _make_completed_run(world, world["tmp"] / "out_sym_dd")
    sym_out = world["tmp"] / "sym_out"
    sym_out.symlink_to(out)

    cases = [
        ("symlinked_dir_mesh", sym_data / "meshes" / "box_00__clean.obj", world["mesh"]),
        ("symlinked_dir_new", sym_data / "new_via_sym.csv", world["manifest"]),
        ("dotdot_manifest", world["safe"] / ".." / "syn" / "manifest.json", world["manifest"]),
        ("dotdot_run_manifest", out / "sub" / ".." / "run_manifest.json", out / "run_manifest.json"),
        ("symlinked_out_outputs", sym_out / "outputs" / "nested.csv", out / "run_manifest.json"),
    ]
    for label, target, victim in cases:
        h_before = _sha256(victim)
        snap_before = _snapshot(world["tmp"])
        r = subprocess.run(
            [
                sys.executable, str(RUN_PY),
                "--manifest", str(world["manifest"]),
                "--out", str(out),
                "--arms", "qem", "--budgets", "100",
                "--bin", str(world["bin"]),
                "--csv", str(target),
            ],
            capture_output=True, text=True, env=world["env"], timeout=60,
        )
        msg = _assert_one_line_refusal(r, "run:")
        assert "unsafe" in msg, (label, msg)
        assert victim.is_file() and _sha256(victim) == h_before, label
        assert _snapshot(world["tmp"]) == snap_before, label


# ---- FIX (1): score.py --out protection ----


def test_score_out_equals_candidate_reference_design_or_run_manifest_refused(world):
    out = _make_completed_run(world, world["tmp"] / "run_for_score")
    doc = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    cand = Path(doc["entries"][0]["candidate"])
    ref = Path(doc["entries"][0]["reference"])
    design = Path(doc["entries"][0]["design"])
    ext_ref = Path(doc["entries"][1]["reference"])
    ext_design = Path(doc["entries"][1]["design"])
    run_man = out / "run_manifest.json"

    sym_data = world["tmp"] / "sym_data_sc"
    sym_data.symlink_to(world["syn"])

    targets = [
        ("candidate", cand, cand),
        ("reference", ref, ref),
        ("design", design, design),
        ("ext_reference", ext_ref, ext_ref),
        ("ext_design", ext_design, ext_design),
        ("run_manifest", run_man, run_man),
        ("input_manifest", world["manifest"], world["manifest"]),
        ("under_outputs", out / "outputs" / "nope.csv", cand),
        ("symlinked_data", sym_data / "new_score.csv", ref),
        ("dotdot_run_manifest", out / "sub" / ".." / "run_manifest.json", run_man),
    ]
    for label, target, victim in targets:
        h_before = _sha256(victim)
        snap_before = _snapshot(world["tmp"])
        r = subprocess.run(
            [
                sys.executable, str(SCORE_PY),
                "--run-dir", str(out),
                "--out", str(target),
                "--bin", str(world["bin"]),
            ],
            capture_output=True, text=True, env=world["env"], timeout=60,
        )
        msg = _assert_one_line_refusal(r, "score:")
        assert "unsafe" in msg, (label, msg)
        assert victim.is_file() and _sha256(victim) == h_before, label
        assert _snapshot(world["tmp"]) == snap_before, label


# ---- FIX (2): stale-result ownership (only replace harness CSV / harness run_manifest.json) ----


def test_unrelated_existing_text_file_at_target_refused(world):
    unrelated = world["safe"] / "notes.txt"
    unrelated.write_text("important user notes\nline 2\n", encoding="utf-8")
    h_before = _sha256(unrelated)

    # 1) run.py --csv <unrelated>
    out_fresh = world["tmp"] / "out_unrel"
    snap_before = _snapshot(world["tmp"])
    r1 = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(out_fresh),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(unrelated),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg1 = _assert_one_line_refusal(r1, "run:")
    assert "unsafe" in msg1 and "fymesher.bench_csv/1" in msg1
    assert unrelated.is_file() and _sha256(unrelated) == h_before
    assert not out_fresh.exists()
    assert _snapshot(world["tmp"]) == snap_before

    # 2) score.py --out <unrelated>
    done_run = _make_completed_run(world, world["tmp"] / "done_for_unrel")
    snap_before2 = _snapshot(world["tmp"])
    r2 = subprocess.run(
        [
            sys.executable, str(SCORE_PY),
            "--run-dir", str(done_run),
            "--out", str(unrelated),
            "--bin", str(world["bin"]),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg2 = _assert_one_line_refusal(r2, "score:")
    assert "unsafe" in msg2 and "fymesher.bench_csv/1" in msg2
    assert unrelated.is_file() and _sha256(unrelated) == h_before
    assert _snapshot(world["tmp"]) == snap_before2

    # 3) run.py --out <dir> containing a non-harness run_manifest.json
    foreign_dir = world["tmp"] / "foreign_manifest_dir"
    foreign_dir.mkdir()
    foreign_man = foreign_dir / "run_manifest.json"
    foreign_man.write_text('{"other": "tool"}\n', encoding="utf-8")
    h_man = _sha256(foreign_man)
    snap_before3 = _snapshot(world["tmp"])
    r3 = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(foreign_dir),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg3 = _assert_one_line_refusal(r3, "run:")
    assert "unsafe" in msg3 and "fymesher.bench_run/1" in msg3
    assert foreign_man.is_file() and _sha256(foreign_man) == h_man
    assert _snapshot(world["tmp"]) == snap_before3


def test_existing_harness_csv_at_target_is_replaced(world):
    """Positive: an existing file starting with '# schema: fymesher.bench_csv/1' IS replaced by run.py and score.py."""
    csv_target = world["safe"] / "existing_harness.csv"
    old_text = "# schema: fymesher.bench_csv/1\n# set: stale_old\nset,item\nstale_old,old_item\n"
    csv_target.write_text(old_text, encoding="utf-8")
    h_old = _sha256(csv_target)

    out = world["tmp"] / "out_pos"
    r1 = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(out),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            "--csv", str(csv_target),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    assert r1.returncode == 0, r1.stderr
    assert _sha256(csv_target) != h_old
    meta1, rows1 = score_mod.read_csv(csv_target)
    assert dict(meta1)["schema"] == score_mod.CSV_SCHEMA
    assert dict(meta1)["set"] == "t30_set"
    assert len(rows1) == 2

    # Replace again via score.py --out targeting the harness CSV.
    csv_target.write_text(old_text, encoding="utf-8")
    r2 = subprocess.run(
        [
            sys.executable, str(SCORE_PY),
            "--run-dir", str(out),
            "--out", str(csv_target),
            "--bin", str(world["bin"]),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    assert r2.returncode == 0, r2.stderr
    assert _sha256(csv_target) != h_old
    meta2, rows2 = score_mod.read_csv(csv_target)
    assert dict(meta2)["schema"] == score_mod.CSV_SCHEMA
    assert len(rows2) == 2


# ---- FIX (3): P3-C, P3-D, P3-E ----


def _valid_pair(**overrides) -> tuple[dict, dict]:
    comp = {
        "set": "s",
        "item": "x",
        "truth": "input",
        "arm": "qem",
        "rc": 0,
        "status": "ok",
        "budget": 500,
        "tris_out": 500,
        "mean_vis": 0.010,
        "t2c_mean_vis": 0.010,
        "haus_vis": 0.030,
        "sil_iou_min": 0.96,
        "sil_contour_px_max": 2.0,
        "normal_dev_vis_deg": 0.5,
        "normal_dev_vis_p95_deg": 2.0,
        "back_facing_vis_share": 0.0,
        "bake_wrong_share": 0.0,
        "hidden_tri_share": 0.0,
        "hidden_area_share": 0.0,
        "sliver_area_share": 0.0,
        "sliver_tri_share": 0.0,
        "area_ratio": 1.0,
        "component_coverage": 1.0,
        "manifold": True,
        "watertight": True,
        "pinch_vertices": 0,
        "components_out": 1,
        "boundary_edges": 0,
        "guard": "",
    }
    comp.update(overrides)
    cand = dict(
        comp,
        arm="ours",
        mean_vis=comp["mean_vis"] * 0.80,
        t2c_mean_vis=comp["t2c_mean_vis"] * 0.80,
        haus_vis=comp["haus_vis"] * 0.85,
    )
    return cand, comp


def test_p3c_score_win_fails_closed_when_identity_keys_absent_on_both_rows():
    cand, comp = _valid_pair()
    assert score_mod.win(cand, comp) == (True, [])

    # Missing each of item / set / truth on BOTH rows must refuse.
    for key in ("item", "set", "truth"):
        c, k = dict(cand), dict(comp)
        c.pop(key)
        k.pop(key)
        ok, reasons = score_mod.win(c, k)
        assert ok is False, f"expected refusal when {key} absent on both rows"
        assert any(key in r for r in reasons), reasons

    # Missing all three on both rows must refuse.
    c_all, k_all = dict(cand), dict(comp)
    for key in ("item", "set", "truth"):
        c_all.pop(key)
        k_all.pop(key)
    ok_all, reasons_all = score_mod.win(c_all, k_all)
    assert ok_all is False and len(reasons_all) >= 3

    # best_comparator also skips rows lacking set or truth.
    for key in ("set", "truth"):
        row = dict(comp)
        row.pop(key)
        assert score_mod.best_comparator([row], item="x", budget=500) is None


def test_p3d_score_win_huge_int_and_absurd_float_refused_without_exception():
    cand, comp = _valid_pair()
    assert score_mod.win(cand, comp) == (True, [])

    # Huge integers (10**400, string form, 10**5000) must refuse cleanly (no OverflowError / ValueError).
    huge_cases = [
        ("boundary_edges", 10**400),
        ("boundary_edges", "1" + "0" * 400),
        ("pinch_vertices", 10**400),
        ("components_out", 10**400),
        ("budget", 10**400),
        ("tris_out", 10**400),
        ("rc", 10**5000),
    ]
    for col, val in huge_cases:
        c1, k1 = dict(cand, **{col: val}), dict(comp)
        ok1, r1 = score_mod.win(c1, k1)
        assert ok1 is False and r1, (col, val)
        c2, k2 = dict(cand), dict(comp, **{col: val})
        ok2, r2 = score_mod.win(c2, k2)
        assert ok2 is False and r2, (col, val)
        c3, k3 = dict(cand, **{col: val}), dict(comp, **{col: val})
        ok3, r3 = score_mod.win(c3, k3)
        assert ok3 is False and r3, (col, val)

    # best_comparator skips huge-int and absurd-float rows without exception.
    assert score_mod.best_comparator([dict(comp, boundary_edges=10**400)], item="x", budget=500) is None
    assert score_mod.best_comparator([dict(comp, sil_contour_px_max=1e308)], item="x", budget=500) is None

    # Absurd / non-finite floats (sil_contour_px_max 1e308 or > 725 px frame diag; distance 1e308) refused.
    for col, val in (
        ("sil_contour_px_max", 1e308),
        ("sil_contour_px_max", 726.0),
        ("sil_contour_px_max", float("inf")),
        ("mean_vis", 1e308),
        ("t2c_mean_vis", 1e308),
        ("haus_vis", 1e308),
    ):
        c, k = dict(cand, **{col: val}), dict(comp, **{col: val})
        if col == "mean_vis":
            c[col] = val * 0.5
        ok, reasons = score_mod.win(c, k)
        assert ok is False and any(col in r for r in reasons), (col, val, reasons)

    # Valid upper boundary for sil_contour_px_max (<= 725.0) is accepted.
    c_ok, k_ok = _valid_pair(sil_contour_px_max=724.0)
    assert score_mod.win(c_ok, k_ok) == (True, [])


def test_p3e_out_naming_existing_file_is_one_clear_line_exit_2(world):
    victim = world["safe"] / "already_a_file.txt"
    victim.write_text("do not touch\n", encoding="utf-8")
    h_before = _sha256(victim)
    snap_before = _snapshot(world["tmp"])

    # 1) run.py --out <existing file>
    r1 = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(victim),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg1 = _assert_one_line_refusal(r1, "run:")
    assert "--out" in msg1 and "not a directory" in msg1 and "Errno 17" not in msg1
    assert victim.is_file() and _sha256(victim) == h_before
    assert _snapshot(world["tmp"]) == snap_before

    # 2) run.py --out <existing file>/sub
    r2 = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(world["manifest"]),
            "--out", str(victim / "sub"),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg2 = _assert_one_line_refusal(r2, "run:")
    assert "--out" in msg2 and "not a directory" in msg2
    assert _sha256(victim) == h_before
    assert _snapshot(world["tmp"]) == snap_before

    # 3) score.py --run-dir <existing file>
    r3 = subprocess.run(
        [
            sys.executable, str(SCORE_PY),
            "--run-dir", str(victim),
            "--bin", str(world["bin"]),
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg3 = _assert_one_line_refusal(r3, "score:")
    assert "--run-dir" in msg3 and "not a directory" in msg3 and "Errno 17" not in msg3
    assert _sha256(victim) == h_before
    assert _snapshot(world["tmp"]) == snap_before


# ---- REV-FYM-T30: gaps found by mutation (hard links, planted .partial, recorded manifest, string ints, dangling --out) ----

_HARNESS_CSV_TEXT = "# schema: fymesher.bench_csv/1\n# set: old\nset,item\nold,item\n"


def _run_cmd(world, *extra, manifest=None):
    return subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(manifest or world["manifest"]),
            "--arms", "qem", "--budgets", "100",
            "--bin", str(world["bin"]),
            *extra,
        ],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )


def test_rev_hard_linked_harness_csv_at_target_refused(world):
    """A harness CSV with a second hard link is not replaced (run --csv and score --out), nothing changes."""
    csv = world["safe"] / "linked.csv"
    csv.write_text(_HARNESS_CSV_TEXT, encoding="utf-8")
    twin = world["safe"] / "twin.csv"
    os.link(csv, twin)
    snap = _snapshot(world["tmp"])
    r1 = _run_cmd(world, "--out", str(world["tmp"] / "o1"), "--csv", str(csv))
    _assert_one_line_refusal(r1, "run:")
    assert _snapshot(world["tmp"]) == snap
    done = _make_completed_run(world, world["tmp"] / "done_hl")
    snap = _snapshot(world["tmp"])
    r2 = subprocess.run(
        [sys.executable, str(SCORE_PY), "--run-dir", str(done), "--out", str(csv), "--bin", str(world["bin"])],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    _assert_one_line_refusal(r2, "score:")
    assert _snapshot(world["tmp"]) == snap
    # the same for a run_manifest.json that has a second link
    foreign = world["tmp"] / "hl_out"
    foreign.mkdir()
    (foreign / "run_manifest.json").write_text('{"schema": "fymesher.bench_run/1"}\n', encoding="utf-8")
    os.link(foreign / "run_manifest.json", world["safe"] / "man_twin.json")
    snap = _snapshot(world["tmp"])
    r3 = _run_cmd(world, "--out", str(foreign))
    _assert_one_line_refusal(r3, "run:")
    assert _snapshot(world["tmp"]) == snap


def test_rev_csv_equal_to_out_dir_names_the_reason(world):
    out = world["tmp"] / "o_same"
    r = _run_cmd(world, "--out", str(out), "--csv", str(out))
    msg = _assert_one_line_refusal(r, "run:")
    assert "equals output directory" in msg
    assert not out.exists()


def test_rev_planted_partial_next_to_new_csv_is_not_unlinked(world):
    csv = world["safe"] / "fresh.csv"
    planted = world["safe"] / "fresh.csv.partial"
    planted.write_text("precious\n", encoding="utf-8")
    snap = _snapshot(world["tmp"])
    r = _run_cmd(world, "--out", str(world["tmp"] / "o_p"), "--csv", str(csv))
    _assert_one_line_refusal(r, "run:")
    assert planted.read_text(encoding="utf-8") == "precious\n"
    assert _snapshot(world["tmp"]) == snap


def test_rev_csv_partial_equal_to_input_manifest_names_the_reason(world):
    mdir = world["tmp"] / "mdir"
    mdir.mkdir()
    man = mdir / "r.csv.partial"
    man.write_text(world["manifest"].read_text(encoding="utf-8").replace("meshes/", str(world["syn"] / "meshes") + "/"), encoding="utf-8")
    snap = _snapshot(world["tmp"])
    r = _run_cmd(world, "--data-dir", str(world["syn"]), "--out", str(world["tmp"] / "o_m"), "--csv", str(mdir / "r.csv"), manifest=man)
    msg = _assert_one_line_refusal(r, "run:")
    assert "input manifest" in msg
    assert _snapshot(world["tmp"]) == snap


def test_rev_score_out_equal_to_recorded_input_manifest_names_the_reason(world):
    mdir = world["tmp"] / "mdir2"
    mdir.mkdir()
    man = mdir / "m.json"
    man.write_text(world["manifest"].read_text(encoding="utf-8"), encoding="utf-8")
    out = world["tmp"] / "done_m"
    r0 = _run_cmd(world, "--data-dir", str(world["syn"]), "--out", str(out), "--no-score", manifest=man)
    assert r0.returncode == 0, r0.stderr
    snap = _snapshot(world["tmp"])
    r = subprocess.run(
        [sys.executable, str(SCORE_PY), "--run-dir", str(out), "--out", str(man), "--bin", str(world["bin"])],
        capture_output=True, text=True, env=world["env"], timeout=60,
    )
    msg = _assert_one_line_refusal(r, "score:")
    assert "input manifest" in msg
    assert _snapshot(world["tmp"]) == snap


def test_rev_win_huge_integer_strings_refused_without_exception():
    cand, comp = _valid_pair()
    for col in ("rc", "budget", "tris_out"):
        for val in ("1" + "0" * 400, str(2**53 + 1)):
            for c, k in ((dict(cand, **{col: val}), dict(comp)), (dict(cand), dict(comp, **{col: val}))):
                ok, reasons = score_mod.win(c, k)
                assert ok is False and reasons, (col, val)
    assert score_mod._as_int("1" + "0" * 400) is None
    assert score_mod._as_int(str(2**53 + 1)) is None
    assert score_mod._as_int(str(2**53)) == 2**53


def test_rev_out_dangling_symlink_is_one_clear_line(world):
    link = world["safe"] / "dangling"
    os.symlink(world["safe"] / "nowhere", link)
    snap = _snapshot(world["tmp"])
    r = _run_cmd(world, "--out", str(link))
    msg = _assert_one_line_refusal(r, "run:")
    assert "dangling symlink" in msg
    assert _snapshot(world["tmp"]) == snap
