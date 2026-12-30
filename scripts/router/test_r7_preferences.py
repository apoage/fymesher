"""FYM-R7: two router guarantees behind switches (defaults = the router before FYM-R7).

`--wt-preference banded|absolute|wide`: banded = FYM-R5v's preference (only when the consolidation arm fired, +1 dB band);
absolute = on every route a guard-passing watertight candidate beats a guard-passing open one; wide = on every route
within +3 dB. `--keep-inner-parts on`: the FYM-R6 inner-parts check on EVERY arm's would-be winner (lazy), unless every
purpose drops interiors by design (low_poly: labelled `interior_dropped_by_design`).

Pure-python tests use a fake backend (scripts/router/test_route.py's Fake + a per-arm `diagnose`); the CLI test runs the
real `fymesher diagnose` on the lamp-with-bulb fixture (scripts/diagnose/dg2_fixtures.py)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import purpose as purpose_mod  # noqa: E402
import route  # noqa: E402
from test_route import BIN, SELF, metrics, needs_cli, _assert_routed_mesh_keeps_the_reported_inner_parts  # noqa: E402
from test_r5_consolidate import FakeCons, _tree  # noqa: E402

CONS = route.CONSOLIDATE_ARMS["tris"]
# Boundaryless non-manifold input (e.g. double_shell_00__gen): 'watertight lost' does not apply, no open boundary to preserve
NM_IN = dict(SELF, watertight=False, boundary_edges=0, nonmanifold_edges=2)
OPEN_IN = dict(SELF, watertight=False, boundary_edges=4)  # an open input with boundary edges: absolute skips unless consolidation fired


def _sig(inner=0, ds=0.0, cav=0, comps=2):
    return {"double_shell_area_share": ds, "offset_shells": 0, "inner_parts": inner, "inner_parts_small": 0,
            "cavities": cav, "components": comps, "source": "diagnose route_signals"}


class FakeDiag(FakeCons):
    """measure_layers: the input gets `in_sig`; a candidate gets `inner[arm]` inner parts (default: the input's)."""

    def __init__(self, *a, in_sig=None, inner=None, **kw):
        super().__init__(*a, sig=in_sig, **kw)
        self.in_sig = in_sig or _sig()
        self.inner = inner or {}
        self.layer_calls: list[str] = []

    def measure_layers(self, mesh):
        self.layer_calls.append(Path(mesh).name)
        if Path(mesh).name == "in.glb":
            return dict(self.in_sig), [["diagnose", str(mesh)]]
        arm = json.loads(Path(mesh).read_text(encoding="utf-8"))["arm"]
        return _sig(inner=self.inner.get(arm, self.in_sig["inner_parts"])) | {"seconds": 0.01}, [["diagnose", str(mesh)]]


def _table(**over):
    t = {a: metrics(0.010 + 0.001 * i, watertight=False) for i, a in enumerate("ABCDE")}
    t[route.COMPARATOR_ARM] = metrics(0.02, watertight=False)
    t[CONS] = metrics(0.011, watertight=True)
    t.update(over)
    return t


def _route(tmp_path, table, *, in_sig=None, inner=None, selfrow=NM_IN, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeDiag(tmp_path, table, in_sig=in_sig, inner=inner, selfrow=selfrow)
    kw.setdefault("consolidate", "off")
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3, **kw)
    return doc, be


def _row(doc, arm):
    return next(r for r in doc["candidates"] if r["arm"] == arm)


# ---------------------------------------------------------------- defaults (FYM-R7v: wt-preference=absolute, consolidate=off, keep-inner-parts=off)
def test_r7_defaults_are_todays_router():
    # FYM-K1 (changed on purpose): inner parts are kept by default (owner decision 2026-12-16)
    assert route.DEFAULT_WT_PREFERENCE == "absolute" and route.DEFAULT_INNER_PARTS == "keep"
    assert route.WT_MAX_LOSS_DB == 1.0 and route.WT_WIDE_MAX_LOSS_DB == 3.0
    assert set(route.WT_PREFERENCE_MODES) == {"banded", "absolute", "wide"}
    assert route.wt_preference_band("absolute") == math.inf


def test_r7_default_route_has_no_new_keys_and_no_diagnose(tmp_path):
    # Explicit banded + keep-inner-parts off reproduces pre-R7 route.json schema (no watertight_preference / keep_inner_parts)
    # FYM-K1: pinned to --inner-parts drop (the router before K1: no inner-parts check, no diagnose)
    doc, be = _route(tmp_path / "banded", _table(B=metrics(0.0105, watertight=True)), inner={"A": 0},
                     selfrow=OPEN_IN, wt_preference="banded", inner_parts="drop")
    assert doc["winner"]["arm"] == "A"
    assert "watertight_preference" not in doc and "keep_inner_parts" not in doc
    assert be.layer_calls == [] and doc["consolidate"] == {"mode": "off", "fired": False, "arm": None}
    # Default route (wt_preference=absolute) on open input also keeps open A (skipped_open_input) and makes no diagnose call
    doc_def, be_def = _route(tmp_path / "def", _table(B=metrics(0.0105, watertight=True)), inner={"A": 0},
                             selfrow=OPEN_IN, inner_parts="drop")
    assert doc_def["winner"]["arm"] == "A" and "keep_inner_parts" not in doc_def
    assert doc_def["watertight_preference"]["verdict"] == "skipped_open_input"
    assert be_def.layer_calls == [] and doc_def["consolidate"] == {"mode": "off", "fired": False, "arm": None}


# ---------------------------------------------------------------- watertight preference
def test_r7_absolute_prefers_a_passing_watertight_candidate_on_every_route(tmp_path):
    doc, _ = _route(tmp_path, _table(B=metrics(0.0105, watertight=True)), wt_preference="absolute")
    assert doc["winner"]["arm"] == "B"
    wp = doc["watertight_preference"]
    assert wp["mode"] == "absolute" and wp["verdict"] == "watertight_preferred" and wp["max_loss_db"] is None
    assert wp["loss_db"] == pytest.approx(20 * math.log10(0.0105 / 0.010), abs=1e-3)
    assert route.wt_preference_reason("absolute") in _row(doc, "A")["guard_reasons"]


def test_r7_absolute_has_no_band_wide_has_3_db(tmp_path):
    t = _table(B=metrics(0.0125, watertight=True))  # +1.94 dB: beyond banded's 1 dB, inside wide's 3 dB
    doc_a, _ = _route(tmp_path / "a", t, wt_preference="absolute")
    doc_w, _ = _route(tmp_path / "w", t, wt_preference="wide")
    assert doc_a["winner"]["arm"] == doc_w["winner"]["arm"] == "B"
    t2 = _table(B=metrics(0.0150, watertight=True))  # +3.52 dB
    doc_w2, _ = _route(tmp_path / "w2", t2, wt_preference="wide")
    doc_a2, _ = _route(tmp_path / "a2", t2, wt_preference="absolute")
    assert doc_w2["winner"]["arm"] == "A" and doc_a2["winner"]["arm"] == "B"
    wp = doc_w2["watertight_preference"]
    assert wp["verdict"] == "watertight_skipped" and wp["skipped_loss_db"] == pytest.approx(3.5218, abs=1e-3)


def test_r7_no_watertight_candidate_is_not_applicable(tmp_path):
    doc, _ = _route(tmp_path, _table(), wt_preference="absolute")
    assert doc["winner"]["arm"] == "A" and doc["watertight_preference"]["verdict"] == "not_applicable"


def test_r7_the_r6_cell_banded_less_watertight_absolute_not(tmp_path):
    # FYM-R6's double_shell_00__gen: the arm fired, the consolidated candidate is OPEN and best, a watertight leaf pick
    # passes 1.037 dB worse: banded (today) skips the preference (> 1 dB) and crowns the open row; absolute does not.
    t = _table(**{CONS: metrics(0.0005805, watertight=False, boundary_edges=4),
                  "A": metrics(0.0006541, watertight=True)})
    ds = _sig(ds=0.99)
    doc_b, _ = _route(tmp_path / "b", t, in_sig=ds, consolidate="auto", wt_preference="banded")
    doc_a, _ = _route(tmp_path / "a", t, in_sig=ds, consolidate="auto")  # default is now absolute
    assert doc_b["winner"]["arm"] == CONS
    assert doc_b["consolidate"]["watertight_preference"]["skipped_loss_db"] == pytest.approx(1.0372, abs=1e-3)
    assert doc_a["winner"]["arm"] == "A" and doc_a["watertight_preference"]["verdict"] == "watertight_preferred"
    assert "watertight_preference" not in doc_a["consolidate"]  # the banded record only exists in banded mode


def test_r7_closed_input_absolute_changes_nothing(tmp_path):
    # closed input: every open candidate already fails 'watertight lost', so the preference has nothing to demote
    t = _table(B=metrics(0.0105, watertight=True))
    doc, _ = _route(tmp_path, t, selfrow=SELF, wt_preference="absolute")
    assert "watertight lost" in _row(doc, "A")["guard_reasons"]
    assert doc["winner"]["arm"] == "B" and doc["watertight_preference"]["demoted_rows"] == []


# ---------------------------------------------------------------- inner parts on every arm
def test_r7_keep_inner_parts_blocks_any_arm_that_drops_them_and_is_lazy(tmp_path):
    # lamp with a bulb: A (best) drops the 2 inner parts, B keeps them, C is never checked
    doc, be = _route(tmp_path, _table(), in_sig=_sig(inner=2, comps=3), inner={"A": 0, "B": 2, "C": 0},
                     keep_inner_parts="on")
    assert doc["winner"]["arm"] == "B"
    a = _row(doc, "A")
    assert a["inner_parts_lost"] is True and route.KEEP_INNER_PARTS_REASON in a["guard_reasons"]
    ki = doc["inner_parts"]  # FYM-K1: the record is `inner_parts` (was `keep_inner_parts`)
    assert ki["input_inner_parts"] == 2 and [c["arm"] for c in ki["checked"]] == ["A", "B"]
    assert [c["inner_parts_lost"] for c in ki["checked"]] == [True, False]
    assert be.layer_calls[0] == "in.glb" and len(be.layer_calls) == 3  # input + A + B, not C


def test_r7_keep_inner_parts_off_lets_the_dropping_arm_win(tmp_path):
    doc, be = _route(tmp_path, _table(), in_sig=_sig(inner=2, comps=3), inner={"A": 0}, keep_inner_parts="off")
    assert doc["winner"]["arm"] == "A" and be.layer_calls == []


def test_r7_keep_inner_parts_input_without_inner_parts_costs_one_diagnose(tmp_path):
    doc, be = _route(tmp_path, _table(), in_sig=_sig(inner=0, comps=1), inner={"A": 0}, keep_inner_parts="on")
    assert doc["winner"]["arm"] == "A" and be.layer_calls == ["in.glb"]
    assert doc["inner_parts"]["checked"][0]["inner_parts_lost"] is False


def test_r7_keep_inner_parts_reuses_the_layers_rule_input_diagnose(tmp_path):
    doc, be = _route(tmp_path, _table(), in_sig=_sig(inner=1, comps=2), inner={"A": 1}, keep_inner_parts="on",
                     consolidate="auto")
    assert doc["consolidate"]["verdict"] == "not fired" and doc["winner"]["arm"] == "A"
    assert len(be.layer_calls) == 2 and be.layer_calls.count("in.glb") == 1  # rule's input diagnose reused + A


def test_r7_all_passing_rows_drop_inner_parts_is_no_candidate(tmp_path):
    # FYM-K1 (changed on purpose): never exit 3 only because of inner parts: the fallback returns the best one, lost
    inner = {a: 0 for a in ("A", "B", "C", route.COMPARATOR_ARM)}
    doc, _ = _route(tmp_path, _table(), in_sig=_sig(inner=1), inner=inner, keep_inner_parts="on")
    assert doc["status"] == "ok" and doc["winner"]["arm"] == "A" and doc["inner_parts"]["outcome"] == "lost"
    assert all(_row(doc, a)["inner_parts_lost"] for a in ("A", "B", "C"))


def test_r7_watertight_preference_is_reapplied_after_an_inner_parts_removal(tmp_path):
    # A open 0.010 keeps the parts; B watertight 0.0105 drops them; C watertight 0.012 keeps them
    t = _table(B=metrics(0.0105, watertight=True), C=metrics(0.012, watertight=True))
    doc, _ = _route(tmp_path / "1", t, in_sig=_sig(inner=1), inner={"B": 0}, keep_inner_parts="on",
                    wt_preference="absolute")
    assert doc["winner"]["arm"] == "C"
    # without C no watertight row is left: the open A is no longer demoted and wins
    t2 = _table(B=metrics(0.0105, watertight=True))
    doc2, _ = _route(tmp_path / "2", t2, in_sig=_sig(inner=1), inner={"B": 0}, keep_inner_parts="on",
                     wt_preference="absolute")
    assert doc2["winner"]["arm"] == "A"
    assert route.wt_preference_reason("absolute") not in _row(doc2, "A")["guard_reasons"]


def test_r7_inner_parts_policy_is_data_in_the_purpose_files():
    # FYM-F3: the dead helper interior_drop_by_design() is gone; route() reads ip_pol["policy"] from these files
    # FYM-K1: the policy is data in the purpose rule files
    assert {n: purpose_mod.load(n).get("inner_parts", {}).get("policy") for n in purpose_mod.available()} == {
        "low_poly": "drop", "static_prop": "keep"}


def test_r7_by_design_purpose_keeps_the_winner_and_labels_it(tmp_path):
    # static_prop's selection, low_poly's interior rule (FYM-K1: from the purpose file's data; no switch)
    pplan = dict(purpose_mod.plan(None), names=["low_poly"], inner_parts=purpose_mod.plan(["low_poly"])["inner_parts"])
    doc, _ = _route(tmp_path, _table(), in_sig=_sig(inner=2), inner={"A": 0}, purpose_plan=pplan)
    a = _row(doc, "A")
    assert doc["winner"]["arm"] == "A" and a["interior_dropped_by_design"] is True
    assert route.KEEP_INNER_PARTS_REASON not in a["guard_reasons"]
    assert doc["inner_parts"]["source"] == "purpose" and doc["inner_parts"]["outcome"] == "dropped_by_design"
    assert doc["inner_parts"]["interior_dropped_by_design"] is True


def test_r7_static_pick_is_checked_too(tmp_path):
    doc, _ = _route(tmp_path, _table(), in_sig=_sig(inner=1), inner={"A": 0}, keep_inner_parts="on", arbiter=False)
    # FYM-K1 (changed on purpose): the static pick stays, labelled lost (never exit 3 only because of inner parts)
    assert doc["status"] == "ok" and _row(doc, "A")["inner_parts_lost"] is True
    assert doc["inner_parts"]["outcome"] == "lost"


def test_r7_select_with_preferences_is_bounded_and_pure():
    rows = [{"arm": a, "guard_reasons": [], "metrics": metrics(0.01 + i * 0.001, watertight=False)}
            for i, a in enumerate("ABCD")]
    calls = []

    def lost(i):
        calls.append(i)
        return True, {}

    w, _, wt, ip = route.select_with_preferences(rows, select_fn=lambda rs: (route.pick_winner(rs), {}),
                                                 keep_inner=True, inner_lost_fn=lost)
    assert w is None and calls == [0, 1, 2, 3] and wt is None and len(ip["checked"]) == 4


@pytest.mark.parametrize("kw", [{"wt_preference": "nope"}, {"keep_inner_parts": "yes"}])
def test_r7_bad_switch_is_refused(tmp_path, kw):
    with pytest.raises(route.Refused):
        _route(tmp_path, _table(), **kw)


def test_r7_cli_flags_parse(tmp_path):
    with pytest.raises(SystemExit):
        route.main(["--in", "x", "--budget", "10", "--out", str(tmp_path / "o"), "--wt-preference", "maybe"])


# ---------------------------------------------------------------- real CLI
@needs_cli
def test_r7_cli_lamp_bulb_keep_inner_parts(tmp_path):
    fx = tmp_path / "fx"
    subprocess.run([sys.executable, str(HERE.parent / "diagnose" / "dg2_fixtures.py"), str(fx)], check=True,
                   capture_output=True, timeout=300)
    out = tmp_path / "routed"
    rc = route.main(["--in", str(fx / "synth-lamp-bulb.obj"), "--budget", "1200", "--out", str(out),
                     "--keep-inner-parts", "on", "--wt-preference", "absolute", "--fymesher", BIN])
    assert rc in (0, 3)
    doc = json.loads((out / "route.json").read_text(encoding="utf-8"))
    ki = doc["inner_parts"]  # FYM-K1: record renamed; kept = volume share >= INNER_KEEP_ALL_SHARE
    assert ki["input_inner_parts"] >= 1 and ki["checked"]
    if doc["winner"] and ki["outcome"] == "kept":
        w = doc["winner"]["arm"]
        last = ki["checked"][-1]
        assert last["arm"] == w and last["inner_parts_lost"] is False
        assert last["kept_share"] >= route.INNER_KEEP_ALL_SHARE
        # FYM-STR8P (STR5c section 1: kept_share / inner_parts_lost were read from route.json only): the routed file
        # must have the parts the report claims (face count, input bounds, components, kept volume share)
        _assert_routed_mesh_keeps_the_reported_inner_parts(fx / "synth-lamp-bulb.obj", doc)
    for c in ki["checked"][:-1]:
        assert c["inner_parts_lost"] is True
        assert route.KEEP_INNER_PARTS_REASON in doc["candidates"][c["row"]]["guard_reasons"]
