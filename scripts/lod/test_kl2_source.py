"""FYM-KL2: make_lods.py `--source auto|generated|authored` (precedence explicit switch > source hint > route default >
default), the authored-asset guard of `--route aggressive`, and the per-LOD inner-parts skins on the K1 base."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aggressive  # noqa: E402
import make_lods  # noqa: E402
from test_make_lods import textured  # noqa: E402


def ns(*argv):
    return make_lods.build_parser().parse_args(["--in", "a.glb", "--out", "o", *argv])


@pytest.mark.parametrize("argv,route,ip", [
    ((), "auto", "keep"),                                              # default: the conservative line
    (("--source", "auto"), "auto", "keep"),
    (("--source", "generated"), "aggressive", "drop"),                  # the hint
    (("--source", "authored"), "auto", "keep"),
    (("--route", "aggressive"), "aggressive", "drop"),                  # the route's own default
    (("--route", "aggressive", "--source", "authored"), "aggressive", "keep"),  # hint > route default
    (("--source", "generated", "--route", "bake"), "bake", "drop"),     # explicit route > hint
    (("--source", "generated", "--inner-parts", "keep,drop"), "aggressive", "keep,drop"),  # explicit inner parts > hint
    (("--source", "generated", "--inner-parts", "drop-from:2"), "aggressive", "drop-from:2"),
])
def test_kl2_precedence(argv, route, ip):
    a = ns(*argv)
    assert make_lods.resolve_route(a) == route and make_lods.resolve_inner_parts(a) == ip


def test_kl2_help_and_bad_source():
    h = " ".join(make_lods.build_parser().format_help().split())
    assert "--source {auto,generated,authored}" in h and make_lods.SOURCE_ADVICE in h
    with pytest.raises(SystemExit):
        ns("--source", "ai")


def _fake_bake_run(seen, looks_generated):
    def run(cmd, timeout, cwd=None):
        cmd = [str(c) for c in cmd]
        seen.append(cmd)
        if cmd[1].endswith("route.py"):
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "route.json").write_text(json.dumps({
                "inner_parts": {"policy": "keep", "outcome": "kept",
                                "generated_shell": {"fired": looks_generated, "advisory": True}},
                "consolidate": {"rule_fired": False}}))
        return 9, "", "stop", 0.0
    return run


@pytest.mark.parametrize("source,flag", [("auto", None), ("generated", "generated"), ("authored", "authored")])
def test_kl2_route_py_gets_the_hint_only_when_given(tmp_path, monkeypatch, source, flag):
    seen: list[list[str]] = []
    monkeypatch.setattr(make_lods, "_run", _fake_bake_run(seen, False))
    make_lods.run_bake("fymesher", Path("in.glb"), 100, tmp_path, 256, 3, 60.0, "keep", source)
    rcmd = seen[0]
    if flag is None:
        assert "--source" not in rcmd  # auto: the exact command before KL2
    else:
        assert rcmd[rcmd.index("--source") + 1] == flag


def test_kl2_auto_prints_the_advice_and_keeps_lods_json(tmp_path, monkeypatch, capsys):
    src = textured(tmp_path, "m.glb", grid=10)
    cli = tmp_path / "fake_fymesher"
    cli.write_text("#!/bin/sh\nexit 0\n")
    cli.chmod(0o755)

    def fake_bake(c, inp, target, wd, tex, k, cap, ip="keep", source="auto"):
        wd.mkdir(parents=True, exist_ok=True)
        m = wd / "low_baked.glb"
        m.write_bytes(src.read_bytes())
        return {"ok": True, "mesh": str(m), "faces": target, "missed_pct": 0.0,
                "route": {"rc": 0, "looks_generated": True}, "report": {}}
    monkeypatch.setattr(make_lods, "run_bake", fake_bake)
    rc = make_lods.main(["--in", str(src), "--out", str(tmp_path / "o"), "--lods", "50", "--route", "bake",
                         "--fymesher", str(cli)])
    assert rc == 0 and make_lods.SOURCE_ADVICE in capsys.readouterr().err
    doc = json.loads((tmp_path / "o" / "lods.json").read_text())
    assert "source" not in doc and "looks_generated" not in json.dumps(doc)
    rc = make_lods.main(["--in", str(src), "--out", str(tmp_path / "g"), "--lods", "50", "--route", "bake",
                         "--source", "authored", "--fymesher", str(cli)])
    assert rc == 0 and make_lods.SOURCE_ADVICE not in capsys.readouterr().err
    assert json.loads((tmp_path / "g" / "lods.json").read_text())["source"]["hint"] == "authored"


def _guard_run(sil_min, diag_out, diag_in=3.39):
    def run(cmd, timeout, cwd=None):
        cmd = [str(c) for c in cmd]
        if cmd[1] == "bench-score":
            return 0, json.dumps({"metrics": {"sil_iou_min": sil_min, "sil_iou_mean": sil_min}}), "", 0.1
        raise AssertionError(cmd)
    prep = {"diagnose": {"bbox_diag": diag_in},
            "skins": {"drop": {"clean_mesh": "c.glb", "clean": {"facts": {"bbox_diag": diag_out}}}}}
    return run, prep


@pytest.mark.parametrize("sil,diag_out,ok", [
    (0.06, 1.82, False),   # traffic cone (KL1 set c): both bounds
    (0.48, 3.39, False),   # lantern: silhouette only (bbox unchanged)
    (0.834, 3.143, False),  # glass vase (flowers lost): silhouette only, bbox ratio 0.927
    (0.95, 2.90, False),   # bbox only
    (0.984, 3.39, True),   # generated baseball hat: kept
    (0.90, 3.051, True),   # exactly on both bounds: kept
])
def test_kl2_guard_bounds(sil, diag_out, ok):
    run, prep = _guard_run(sil, diag_out)
    g = aggressive.guard(run, "cli", Path("in.glb"), prep)
    assert g["ok"] is ok and (ok or "inner_parts drop" in g["why"]), g


def test_kl2_guard_unmeasured_does_not_refuse():
    def run(cmd, timeout, cwd=None):
        return 1, "", "boom", 0.1
    prep = {"diagnose": {"bbox_diag": 1.0},
            "skins": {"drop": {"clean_mesh": "c.glb", "clean": {"facts": {"bbox_diag": 1.0}}}}}
    g = aggressive.guard(run, "cli", Path("in.glb"), prep)
    assert g["ok"] and g["skins"]["drop"]["not_measured"] == "bench-score exit 1"


@pytest.mark.parametrize("dw_share,inv_p99,kc_used,kc_p99,expected_ok", [
    (0.035, 0.1051, False, 0.1051, False),  # FYM-KL2v: khr-water-bottle (single-walled, open cavity lidded 10.5% > 3%)
    (0.0,   0.045,  False, None,   False),  # open curved leaf card lidded (single-walled, > 3%)
    (0.035, 0.03,   False, None,   True),   # single-walled exactly at 3.0% bound: allowed
    (0.999, 0.0726, True,  0.0,    True),   # trellis2-bowl: keep_closed chosen -> chosen skin invents 0%
    (0.05,  0.08,   True,  0.01,   True),   # single-walled where keep_closed reduced invented below 3%: allowed
    (0.982, 0.1732, False, 0.1732, True),   # trellis2-baseball-hat: double-walled generated shell (>= 0.2): allowed
])
def test_kl2v_guard_second_bound_catches_single_walled_lidded_cavity(dw_share, inv_p99, kc_used, kc_p99, expected_ok):
    run, prep = _guard_run(0.9988, 3.39)
    prep["diagnose"]["double_walls_area_share"] = dw_share
    sk = prep["skins"]["drop"]
    sk["invented"] = {"p99_rel": inv_p99, "max_rel": inv_p99}
    if kc_p99 is not None:
        sk["keep_closed_alternative"] = {"used": kc_used, "invented": {"p99_rel": kc_p99, "max_rel": kc_p99}}
    g = aggressive.guard(run, "cli", Path("in.glb"), prep)
    assert g["ok"] is expected_ok, g
    if not expected_ok:
        assert "invents" in g["why"] and "single-walled" in g["why"]


@pytest.mark.parametrize("source,refused", [("auto", True), ("authored", True), ("generated", False)])
def test_kl2_aggressive_refuses_an_authored_asset_unless_source_generated(tmp_path, monkeypatch, capsys, source,
                                                                          refused):
    src = textured(tmp_path, "m.glb", grid=10)
    cli = tmp_path / "fake_fymesher"
    cli.write_text("#!/bin/sh\nexit 0\n")
    cli.chmod(0o755)
    guarded = []
    monkeypatch.setattr(aggressive, "prepare", lambda *a, **k: {"ok": True, "skins": {}, "diagnose": {}})
    monkeypatch.setattr(aggressive, "guard", lambda *a, **k: guarded.append(1) or {
        "ok": False, "why": "inner_parts drop: silhouette IoU min 0.060 (< 0.9)"})
    monkeypatch.setattr(make_lods, "run_aggressive_lod", lambda *a, **k: {"name": "LOD1", "file": None})
    argv = ["--in", str(src), "--out", str(tmp_path / "o"), "--lods", "50", "--route", "aggressive",
            "--fymesher", str(cli)] + (["--source", source] if source != "auto" else [])
    rc = make_lods.main(argv)
    err = capsys.readouterr().err
    if refused:
        assert rc == 2 and "would drop visible parts" in err and "--source generated" in err
        assert not (tmp_path / "o" / "LOD1.glb").exists() and not (tmp_path / "o" / "lods.json").exists()
    else:
        assert guarded == [] and rc != 2


def test_kl2_per_lod_inner_parts_make_one_skin_per_policy(tmp_path):
    calls = []

    def run(cmd, timeout, cwd=None):
        cmd = [str(c) for c in cmd]
        if cmd[1] == "diagnose":
            return 0, json.dumps({"mesh": {"bbox_diag": 1.0, "faces": 10}}), "", 0.1
        if cmd[1] == "clean":
            calls.append(json.loads(cmd[cmd.index("--params") + 1]))
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"x")
            return 0, "{}", "", 0.1
        if cmd[1] == "info":
            return 0, json.dumps({"watertight": {"faces": 10, "watertight": True}, "topology": {"components": 1}}), "", 0.1
        if cmd[1] == "dist":  # FYM-KL2 step 3: the skin invents nothing here
            return 0, json.dumps({"distance": {"ref_to_cand": {"p99": 0.0, "max": 0.0}}}), "", 0.1
        raise AssertionError(cmd)
    prep = aggressive.prepare(run, "cli", tmp_path / "in.glb", tmp_path / "w", [400, 200, 100],
                              ["keep", "drop", "drop"])
    assert prep["ok"] and set(prep["skins"]) == {"keep", "drop"}
    assert calls == [{"close": "outer"}, {"close": "outer", "inner_parts": "drop"}]  # K1: clean keeps by default
    assert prep["skins"]["drop"]["targets"] == [200, 100] and prep["skins"]["keep"]["targets"] == [400]
    assert aggressive.skin_for(prep, "drop")["clean_mesh"].endswith("skin_drop/clean.glb")
    assert aggressive.skin_for(prep, "keep")["clean_mesh"] == prep["clean_mesh"]


def _skin_run(alt_watertight=True, p99_main=0.09, p99_alt=0.0):
    calls = []

    def run(cmd, timeout, cwd=None):
        cmd = [str(c) for c in cmd]
        calls.append(cmd[1])
        if cmd[1] == "diagnose":
            return 0, json.dumps({"mesh": {"bbox_diag": 1.25, "faces": 10}}), "", 0.1
        if cmd[1] == "clean":
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"x")
            return 0, "{}", "", 0.1
        if cmd[1] == "info":
            wt = alt_watertight or not cmd[2].endswith("keep_closed.glb")
            return 0, json.dumps({"watertight": {"faces": 10, "watertight": wt}, "topology": {"components": 1}}), "", 0.1
        if cmd[1] == "dist":
            p = p99_alt if cmd[2].endswith("keep_closed.glb") else p99_main
            return 0, json.dumps({"distance": {"ref_to_cand": {"p99": p, "max": p}}}), "", 0.1
        raise AssertionError(cmd)
    return run, calls


def test_kl2_a_skin_that_invents_a_lid_is_replaced_by_the_keep_closed_skin(tmp_path):
    run, calls = _skin_run()
    prep = aggressive.prepare(run, "cli", tmp_path / "in.glb", tmp_path / "w", [100])
    sk = prep["skins"]["drop"]
    assert sk["invented"]["p99_rel"] == pytest.approx(0.072) and sk["keep_closed_alternative"]["used"]
    assert sk["keep_closed_alternative"]["params"] == {"close": "outer", "inner_parts": "drop", "keep_closed": True}
    assert sk["clean_mesh"].endswith("clean_keep_closed.glb") and prep["clean_mesh"] == sk["clean_mesh"]


@pytest.mark.parametrize("kw,why", [({"alt_watertight": False}, "not watertight"),
                                    ({"p99_alt": 0.2}, "does not invent less")])
def test_kl2_the_keep_closed_skin_must_be_watertight_and_invent_less(tmp_path, kw, why):
    run, _ = _skin_run(**kw)
    sk = aggressive.prepare(run, "cli", tmp_path / "in.glb", tmp_path / "w", [100])["skins"]["drop"]
    assert not sk["keep_closed_alternative"]["used"] and sk["keep_closed_alternative"]["why"] == why
    assert sk["clean_mesh"].endswith("/clean.glb")


def test_kl2_a_skin_that_invents_little_is_kept_without_a_second_clean(tmp_path):
    run, calls = _skin_run(p99_main=0.02 * 1.25)  # exactly on the bound: kept
    sk = aggressive.prepare(run, "cli", tmp_path / "in.glb", tmp_path / "w", [100])["skins"]["drop"]
    assert "keep_closed_alternative" not in sk and calls.count("clean") == 1
