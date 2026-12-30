"""FYM-R6: `route.py --consolidate auto` decides from `fymesher diagnose`'s route_signals (FYM-DG2's layers rule,
`--consolidate-rule layers`, the default rule); `--consolidate on` forces the arm; the inner-parts safety net.

Pure-python tests use a fake backend; the CLI tests run the real `fymesher diagnose` (it must report `route_signals`,
FYM-DG2) on small synthetic fixtures (scripts/diagnose/dg2_fixtures.py) and find the CLI like test_route.py
(FYMESHER_BIN set but missing = fail; truly absent = skip)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "diagnose"))
import route  # noqa: E402
from test_route import BIN, SELF, metrics, needs_cli  # noqa: E402
from test_r5_consolidate import FakeCons, _table, _tree, box, write_obj  # noqa: E402

CONS = route.CONSOLIDATE_ARMS["tris"]


def _sig(ds=0.0, inner=0, cav=0, small=0, off=0, comps=2):
    return {"double_shell_area_share": ds, "offset_shells": off, "inner_parts": inner, "inner_parts_small": small,
            "cavities": cav, "components": comps, "source": "diagnose route_signals"}


DOUBLE_SHELL = _sig(ds=0.99, off=1)
BULB_IN_LAMP = _sig(inner=2, comps=3)
PLAIN = _sig(comps=1)


class FakeLayers(FakeCons):
    """measure_layers: the input gets `sig`; a candidate path gets `out_sig` (the safety net's second call)."""

    def __init__(self, *a, out_sig=None, **kw):
        super().__init__(*a, **kw)
        self.out_sig = out_sig
        self.layer_calls: list[str] = []

    def measure_layers(self, mesh):
        self.layer_calls.append(str(mesh))
        s = self.sig if Path(mesh).name == "in.glb" else (self.out_sig if self.out_sig is not None else self.sig)
        return dict(s), [["diagnose", str(mesh)]]


def _route(tmp_path, table, sig, out_sig=None, **kw):
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeLayers(tmp_path, table, sig=sig, out_sig=out_sig, selfrow=dict(SELF, watertight=False, boundary_edges=4))
    kw.setdefault("consolidate", "auto")
    # FYM-K1: these tests count the consolidation rule's CLI calls; pinned to the router before K1 (--inner-parts drop:
    # no inner-parts check). The K1 default (keep) is tested in test_k1_inner_parts.py.
    kw.setdefault("inner_parts", "drop")
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3, **kw)
    return doc, be


# ---------------------------------------------------------------- the rule (pure)
@pytest.mark.parametrize("sig,fires,rule", [
    (DOUBLE_SHELL, True, "double_shell_without_inner_parts"),
    (_sig(ds=0.5), True, "double_shell_without_inner_parts"),
    (_sig(cav=3), True, "cavities_without_inner_parts"),
    (_sig(ds=0.99, inner=1), False, None),  # a deliberate inner part blocks every rule
    (_sig(cav=9, inner=1), False, None),
    (_sig(ds=0.49, cav=2), False, None),
    (_sig(ds=0.2, cav=2, small=50), False, None),  # debris-sized inner parts neither fire nor block
    (BULB_IN_LAMP, False, None),
])
def test_r6_layers_rule_table(sig, fires, rule):
    fired, trace = route.consolidation_fires(sig, route.LAYERS_RULES)
    assert fired is fires
    assert [r["rule"] for r in trace if r["holds"]][:1] == ([rule] if rule else [])


def test_r6_layers_rule_thresholds_are_dg2s():
    t = {(r["id"], x["prop"]): (x["op"], x["value"]) for r in route.LAYERS_RULES for x in r["tests"]}
    assert t[("double_shell_without_inner_parts", "inner_parts")] == ("==", 0)
    assert t[("double_shell_without_inner_parts", "double_shell_area_share")] == (">=", 0.5)
    assert t[("cavities_without_inner_parts", "inner_parts")] == ("==", 0)
    assert t[("cavities_without_inner_parts", "cavities")] == (">=", 3)
    assert route.DEFAULT_CONSOLIDATE_RULE == "layers" and route.DEFAULT_CONSOLIDATE == "off"


def test_r6_layers_signals_from_a_report_and_missing_report_never_fires():
    doc = {"components": {"count": 3}, "route_signals": {"double_shell_area_share": 0.0, "offset_shells": 0,
                                                          "inner_parts": 2, "inner_parts_small": 0, "cavities": 0}}
    s = route.layers_signals(doc)
    assert s["inner_parts"] == 2 and s["components"] == 3
    for bad in (None, {}, {"route_signals": None}):
        s = route.layers_signals(bad)
        assert s["inner_parts"] is None and route.consolidation_fires(s, route.LAYERS_RULES)[0] is False


def test_r6_inner_parts_lost_verdict():
    assert route.inner_parts_lost(_sig(inner=2), _sig(inner=0)) is True
    assert route.inner_parts_lost(_sig(inner=2), _sig(inner=1)) is True
    assert route.inner_parts_lost(_sig(inner=2), {"inner_parts": None}) is True  # unknown output never passes
    assert route.inner_parts_lost(_sig(inner=2), _sig(inner=2)) is False
    assert route.inner_parts_lost(_sig(inner=0, small=40), _sig(inner=0)) is False  # debris may go
    assert route.inner_parts_lost({"inner_parts": None}, _sig()) is None


# ---------------------------------------------------------------- route() with a fake backend
def test_r6_default_rule_is_one_diagnose_call_and_route_json_records_it(tmp_path):
    doc, be = _route(tmp_path, _table(), DOUBLE_SHELL)
    c = doc["consolidate"]
    assert c["rule"] == "layers" and c["fired"] and c["rule_fired"] and c["verdict"] == "fired"
    assert c["signals"]["double_shell_area_share"] == 0.99 and c["arm"] == CONS
    assert [r["rule"] for r in c["rules"] if r["holds"]] == ["double_shell_without_inner_parts"]
    assert be.cons_calls == 0  # the FYM-R5 measurement (info --weld + visibility) is not run
    assert be.layer_calls[0].endswith("in.glb") and len(c["commands"]) == 1
    assert CONS in be.ran and be.ran[:3] == ["A", "B", "C"]
    # input has no inner part: the net judges and passes the candidate
    assert c["safety_net"]["inner_parts_lost"] is False


def test_r6_not_fired_routes_exactly_as_off(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    doc_auto, be_auto = _route(tmp_path / "a", _table(), BULB_IN_LAMP)
    doc_off, be_off = _route(tmp_path / "b", _table(), BULB_IN_LAMP, consolidate="off")
    assert be_auto.ran == be_off.ran and CONS not in be_auto.ran
    assert doc_auto["winner"]["arm"] == doc_off["winner"]["arm"] == "A"
    assert doc_auto["consolidate"]["verdict"] == "not fired" and "safety_net" not in doc_auto["consolidate"]
    assert be_off.layer_calls == [] and doc_off["consolidate"] == {"mode": "off", "fired": False, "arm": None}


def test_r6_rule_r5_stays_selectable(tmp_path):
    gen = {"components": 19, "components_welded": 19, "components_fully_hidden": 17,
           "largest_component_area_share": 0.9996}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    doc, be = _route(tmp_path / "a", _table(), gen, consolidate_rule="r5")
    assert doc["consolidate"]["rule"] == "r5" and doc["consolidate"]["fired"] and be.cons_calls == 1
    with pytest.raises(route.Refused):
        _route(tmp_path / "b", _table(), gen, consolidate_rule="nope")


def test_r6_forced_on_runs_the_arm_without_the_rule(tmp_path):
    doc, be = _route(tmp_path, _table(), PLAIN, consolidate="on")
    c = doc["consolidate"]
    assert c["fired"] and not c["rule_fired"] and c["verdict"].startswith("forced")
    row = next(r for r in doc["candidates"] if r["arm"] == CONS)
    assert "forced" in row["why"]


def test_r6_safety_net_candidate_that_drops_inner_parts_cannot_win(tmp_path):
    # forced on a lamp with a bulb: the consolidated candidate (best score, watertight) dropped both inner parts
    tbl = _table(**{CONS: metrics(0.005, watertight=True)})
    doc, be = _route(tmp_path, tbl, BULB_IN_LAMP, out_sig=_sig(inner=0, comps=1), consolidate="on")
    row = next(r for r in doc["candidates"] if r["arm"] == CONS)
    assert row["inner_parts_lost"] is True and route.INNER_PARTS_LOST_REASON in row["guard_reasons"]
    assert doc["winner"]["arm"] != CONS
    net = doc["consolidate"]["safety_net"]
    assert net["input_inner_parts"] == 2 and net["output_inner_parts"] == 0 and net["inner_parts_lost"] is True
    assert be.layer_calls[0].endswith("in.glb") and be.layer_calls[1] == row["candidate_path"]


def test_r6_safety_net_keeps_a_candidate_that_kept_the_inner_parts(tmp_path):
    tbl = _table(**{CONS: metrics(0.005, watertight=True)})
    doc, _ = _route(tmp_path, tbl, BULB_IN_LAMP, out_sig=_sig(inner=2, comps=3), consolidate="on")
    assert doc["winner"]["arm"] == CONS and doc["consolidate"]["safety_net"]["inner_parts_lost"] is False


def test_r6_safety_net_also_guards_rule_r5(tmp_path):
    gen = {"components": 3, "components_welded": 3, "components_fully_hidden": 2, "largest_component_area_share": 0.9}
    tbl = _table(**{CONS: metrics(0.005, watertight=True)})
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeLayers(tmp_path, tbl, sig=gen, out_sig=_sig(inner=0), selfrow=dict(SELF, watertight=False, boundary_edges=4))
    be.measure_layers = lambda m, _s=be: (dict(BULB_IN_LAMP if Path(m).name == "in.glb" else _sig()),  # noqa: E731
                                          [["diagnose", str(m)]])
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3, consolidate="auto",
                      consolidate_rule="r5")
    assert doc["consolidate"]["fired"] and doc["consolidate"]["safety_net"]["inner_parts_lost"] is True
    assert doc["winner"]["arm"] != CONS


# ---------------------------------------------------------------- real CLI (diagnose with route_signals)
def _fixtures(tmp_path: Path) -> Path:
    d = tmp_path / "fx"
    subprocess.run([sys.executable, str(HERE.parent / "diagnose" / "dg2_fixtures.py"), str(d)], check=True,
                   capture_output=True, timeout=300)
    return d


@needs_cli
def test_r6_cli_layers_signal_bulb_does_not_fire_double_shell_does(tmp_path):
    fx = _fixtures(tmp_path)
    be = route.CliBackend(BIN, tmp_path / "work")
    sig, cmds = be.measure_layers(fx / "synth-lamp-bulb.obj")
    assert cmds == [[BIN, "diagnose", str(fx / "synth-lamp-bulb.obj")]] and "errors" not in sig
    assert sig["inner_parts"] >= 1 and route.consolidation_fires(sig, route.LAYERS_RULES)[0] is False
    shell = write_obj(tmp_path / "double_shell.obj", [box((0, 0, 0), (1, 1, 1), n=8),
                                                      box((0.01, 0.01, 0.01), (0.99, 0.99, 0.99), n=8, inward=True)])
    sig2, _ = be.measure_layers(shell)
    fired, trace = route.consolidation_fires(sig2, route.LAYERS_RULES)
    assert fired, (sig2, trace)


@needs_cli
def test_r6_cli_forced_arm_on_lamp_bulb_is_caught_by_the_safety_net(tmp_path, meshfile):
    fx = _fixtures(tmp_path)
    out = tmp_path / "routed"
    rc = route.main(["--in", str(fx / "synth-lamp-bulb.obj"), "--budget", "1200", "--out", str(out),
                     "--consolidate", "on", "--fymesher", BIN])
    assert rc in (0, 3)
    doc = json.loads((out / "route.json").read_text(encoding="utf-8"))
    c = doc["consolidate"]
    assert c["verdict"].startswith("forced") and c["rule"] == "layers" and c["rule_fired"] is False
    row = next(r for r in doc["candidates"] if r["arm"] == CONS)
    if row.get("candidate_path"):  # the arm produced a mesh: the net must have judged it
        assert c["safety_net"]["input_inner_parts"] >= 1
        assert c["safety_net"]["inner_parts_lost"] is True and route.INNER_PARTS_LOST_REASON in row["guard_reasons"]
        assert (doc["winner"] or {}).get("arm") != CONS
    # FYM-STR1: the routed mesh on disk: the winner's triangle count, within the budget, closed like the input
    w = doc["winner"]
    m, src = meshfile(w["mesh"]), meshfile(fx / "synth-lamp-bulb.obj")
    assert m.tris == w["tris_out"] <= 1200 < src.tris, (m.tris, w["tris_out"], src.tris)
    assert src.boundary_edges == 0 and m.boundary_edges == 0, (src.boundary_edges, m.boundary_edges)
