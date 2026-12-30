"""FYM-K1 (owner decision 2026-12-16): the router KEEPS deliberate inner parts by default; `--inner-parts drop` is the
aggressive result; which one applies depends on the target (the purpose rule file's `inner_parts.policy`); the explicit
switch overrides it; FYM-R7's `--keep-inner-parts on|off` is an alias. Kept = volume share >= INNER_KEEP_ALL_SHARE
(not the count); a generated shell's nested bits are not deliberate; when no candidate keeps them all the fallback
order INNER_PARTS_FALLBACK applies (never exit 3 only because of inner parts).

Fixtures (fake backend, test_r7_preferences.py's pattern): lamp with bulb, housing with screws, bottle with liquid, a
generated double shell with debris, a prop where every candidate drops something; plus one real-CLI lamp route."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import purpose as purpose_mod  # noqa: E402
import route  # noqa: E402
from test_route import BIN, metrics, needs_cli, _assert_routed_mesh_keeps_the_reported_inner_parts  # noqa: E402
from test_r5_consolidate import _tree  # noqa: E402
from test_r7_preferences import NM_IN, FakeDiag, _row, _sig, _table  # noqa: E402


def sig(inner=0, vol=0.0, ds=0.0, cav=0, comps=2):
    return _sig(inner=inner, ds=ds, cav=cav, comps=comps) | {"inner_part_components": inner, "inner_part_volume": vol}


class FakeVol(FakeDiag):
    """A candidate gets `out[arm]` (a sig dict; default: the input's)."""

    def __init__(self, *a, out=None, **kw):
        super().__init__(*a, **kw)
        self.out = out or {}

    def measure_layers(self, mesh):
        self.layer_calls.append(Path(mesh).name)
        if Path(mesh).name == "in.glb":
            return dict(self.in_sig), [["diagnose", str(mesh)]]
        arm = json.loads(Path(mesh).read_text(encoding="utf-8"))["arm"]
        return dict(self.out.get(arm, self.in_sig)) | {"seconds": 0.01}, [["diagnose", str(mesh)]]


def _route(tmp_path, table, *, in_sig, out=None, selfrow=NM_IN, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeVol(tmp_path, table, in_sig=in_sig, out=out, selfrow=selfrow)
    kw.setdefault("consolidate", "off")
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3, **kw)
    return doc, be


LAMP = sig(inner=1, vol=0.11, comps=2)  # shade + bulb
HOUSING = sig(inner=4, vol=0.04, comps=5)  # housing + 4 screws of 0.01 each


def test_k1_default_keeps_the_bulb_without_any_switch(tmp_path):
    doc, be = _route(tmp_path, _table(), in_sig=LAMP, out={"A": sig(), "B": LAMP})
    assert doc["winner"]["arm"] == "B" and doc["winner"]["inner_parts"] == "kept"
    ip = doc["inner_parts"]
    # the default purpose static_prop states keep in its rule file (source purpose; `default` = a file without it)
    assert (ip["policy"], ip["source"], ip["outcome"]) == ("keep", "purpose", "kept")
    assert ip["purposes"] == {"static_prop": "keep"}
    assert ip["keep_all_share"] == route.INNER_KEEP_ALL_SHARE and ip["input_inner_part_volume"] == 0.11
    assert route.KEEP_INNER_PARTS_REASON in _row(doc, "A")["guard_reasons"]
    assert be.layer_calls == ["in.glb", "A", "B"] or be.layer_calls[0] == "in.glb"


def test_k1_volume_share_not_count_housing_with_screws(tmp_path):
    # A keeps 3 of 4 screws (75 % of the volume): lost; B keeps all 4 but one smaller (0.0395 / 0.04 = 98.8 %): kept
    doc, _ = _route(tmp_path, _table(), in_sig=HOUSING,
                    out={"A": sig(inner=3, vol=0.03), "B": sig(inner=4, vol=0.0395)})
    assert doc["winner"]["arm"] == "B"
    shares = {c["arm"]: c["kept_share"] for c in doc["inner_parts"]["checked"]}
    assert shares == {"A": 0.75, "B": pytest.approx(0.9875)}


def test_k1_tiny_parts_do_not_outweigh_a_liquid_bottle(tmp_path):
    # bottle with a liquid fill (vol 9.0) and 9 tiny nested parts (0.01 each): A loses the tiny ones only -> kept
    # (a count rule would block it: 1 of 10); B loses the liquid -> lost
    bottle = sig(inner=10, vol=9.09)
    doc, _ = _route(tmp_path, _table(), in_sig=bottle, out={"A": sig(inner=1, vol=9.0), "B": sig(inner=9, vol=0.09)})
    assert doc["winner"]["arm"] == "A" and doc["inner_parts"]["outcome"] == "kept"


def test_k1v_generated_shell_rule_is_advisory_default_keeps_and_drop_removes(tmp_path):
    # FYM-K1v (owner rule: conservative default): double_shell_area_share >= 0.5 or cavities >= 3 is recorded as
    # advisory in route.json (`generated_shell.fired`, `advisory: True`), NEVER silently disabling inner-part protection
    # under `--inner-parts keep` (thin sheet-metal props ph-drill-press-01 / ph-rusted-wheel-rim-01 and multi-chamber
    # housings hit those thresholds). Only `--inner-parts drop` (or a purpose whose policy is drop) removes them.
    gen = sig(inner=2, vol=0.5, ds=0.92)
    doc, _ = _route(tmp_path, _table(), in_sig=gen, out={"A": sig(), "B": gen})
    assert doc["winner"]["arm"] == "B" and doc["inner_parts"]["outcome"] == "kept"
    ip = doc["inner_parts"]
    assert ip["generated_shell"]["fired"] is True and ip["generated_shell"]["advisory"] is True
    assert [r["rule"] for r in ip["generated_shell"]["rules"] if r["holds"]] == ["double_shell"]
    doc2, _ = _route(tmp_path / "cav", _table(), in_sig=sig(inner=1, vol=0.1, cav=3),
                     out={"A": sig(), "B": sig(inner=1, vol=0.1, cav=3)})
    assert doc2["winner"]["arm"] == "B" and doc2["inner_parts"]["generated_shell"]["fired"] is True
    assert doc2["inner_parts"]["generated_shell"]["advisory"] is True and doc2["inner_parts"]["outcome"] == "kept"
    # below both thresholds: generated_shell.fired is False, part still kept
    doc3, _ = _route(tmp_path / "neg", _table(), in_sig=sig(inner=1, vol=0.1, ds=0.49, cav=2),
                     out={"A": sig(), "B": sig(inner=1, vol=0.1)})
    assert doc3["winner"]["arm"] == "B" and doc3["inner_parts"]["generated_shell"]["fired"] is False
    # explicit `--inner-parts drop` removes them
    doc_drop, _ = _route(tmp_path / "drop", _table(), in_sig=gen, out={"A": sig(), "B": gen}, inner_parts="drop")
    assert doc_drop["winner"]["arm"] == "A"


def test_k1_every_candidate_drops_something_largest_share_wins(tmp_path):
    outs = {"A": sig(inner=2, vol=0.02), "B": sig(inner=3, vol=0.03), "C": sig(), route.COMPARATOR_ARM: sig()}
    doc, _ = _route(tmp_path, _table(), in_sig=HOUSING, out=outs)
    assert doc["status"] == "ok" and doc["winner"]["arm"] == "B"
    ip = doc["inner_parts"]
    assert ip["outcome"] == "partially_kept" and ip["fallback"]["step"] == "largest_share"
    assert _row(doc, "B")["inner_parts_partially_kept"] == 0.75 and not _row(doc, "B")["guard_reasons"]
    assert route.KEEP_INNER_PARTS_REASON in _row(doc, "A")["guard_reasons"]
    # ties on the share: lowest mean_vis
    outs2 = {"A": sig(inner=2, vol=0.02), "B": sig(inner=2, vol=0.02), "C": sig(), route.COMPARATOR_ARM: sig()}
    doc2, _ = _route(tmp_path / "tie", _table(), in_sig=HOUSING, out=outs2)
    assert doc2["winner"]["arm"] == "A"


def test_k1_every_candidate_loses_all_best_one_is_returned_with_a_warning(tmp_path, capsys):
    outs = {a: sig() for a in ("A", "B", "C", "D", "E", route.COMPARATOR_ARM)}
    doc, _ = _route(tmp_path, _table(), in_sig=LAMP, out=outs)
    assert doc["status"] == "ok" and doc["winner"]["arm"] == "A"
    assert doc["inner_parts"]["outcome"] == "lost" and doc["inner_parts"]["fallback"]["step"] == "best_lost"
    assert "warning: every guard-passing candidate" in capsys.readouterr().err


def test_k1_fallback_prefers_watertight_when_the_preference_is_active(tmp_path):
    t = _table(B=metrics(0.0105, watertight=True))
    outs = {"A": sig(inner=2, vol=0.03), "B": sig(inner=1, vol=0.01), "C": sig(), route.COMPARATOR_ARM: sig()}
    doc, _ = _route(tmp_path, t, in_sig=HOUSING, out=outs, wt_preference="absolute")
    assert doc["winner"]["arm"] == "B" and doc["inner_parts"]["fallback"].get("watertight_only") is True


def test_k1_purpose_policy_is_data_and_the_switch_overrides_it(tmp_path):
    lp = purpose_mod.plan(["low_poly"])["inner_parts"]
    assert lp["policy"] == "drop" and purpose_mod.plan(None)["inner_parts"]["policy"] == "keep"
    assert purpose_mod.plan(["low_poly", "static_prop"])["inner_parts"]["policy"] == "keep"  # keep wins
    pplan = dict(purpose_mod.plan(None), names=["low_poly"], inner_parts=lp)
    doc, _ = _route(tmp_path / "p", _table(), in_sig=LAMP, out={"A": sig()}, purpose_plan=pplan)
    assert doc["winner"]["arm"] == "A" and doc["inner_parts"]["source"] == "purpose"
    assert doc["inner_parts"]["outcome"] == "dropped_by_design"
    doc2, _ = _route(tmp_path / "s", _table(), in_sig=LAMP, out={"A": sig()}, purpose_plan=pplan, inner_parts="keep")
    assert doc2["winner"]["arm"] == "B" and doc2["inner_parts"]["source"] == "switch"


def test_k1_drop_switch_is_the_router_before_k1(tmp_path):
    doc, be = _route(tmp_path, _table(), in_sig=LAMP, out={"A": sig()}, inner_parts="drop")
    assert doc["winner"]["arm"] == "A" and be.layer_calls == []
    assert doc["inner_parts"]["policy"] == "drop" and doc["inner_parts"]["outcome"] == "not_checked"
    doc2, be2 = _route(tmp_path / "alias", _table(), in_sig=LAMP, out={"A": sig()}, keep_inner_parts="off")
    assert doc2["winner"]["arm"] == "A" and be2.layer_calls == [] and "alias" in doc2["inner_parts"]["why"]


@pytest.mark.parametrize("kw", [{"inner_parts": "remove"}, {"inner_parts": "keep", "keep_inner_parts": "off"},
                                {"inner_parts": "drop", "keep_inner_parts": "on"}, {"keep_inner_parts": "yes"}])
def test_k1_bad_or_contradicting_switch_is_refused(tmp_path, kw):
    with pytest.raises(route.Refused):
        _route(tmp_path, _table(), in_sig=LAMP, **kw)


def test_k1_input_without_inner_parts_routes_as_before(tmp_path):
    a, _ = _route(tmp_path / "k", _table(), in_sig=sig())
    b, be = _route(tmp_path / "d", _table(), in_sig=sig(), inner_parts="drop")
    assert a["winner"]["arm"] == b["winner"]["arm"] == "A" and a["inner_parts"]["outcome"] == "no_inner_parts"


def test_k1_shares():
    assert route.inner_parts_kept_share(sig(inner=2, vol=1.0), sig(inner=1, vol=0.95)) == pytest.approx(0.95)
    assert route.inner_parts_kept_share(sig(inner=2, vol=1.0), sig(inner=3, vol=2.0)) == 1.0
    assert route.inner_parts_kept_share({"inner_parts": 2}, {"inner_parts": 1}) == 0.5  # an old CLI: the count
    assert route.inner_parts_kept_share(sig(inner=0), None) == 1.0
    assert route.inner_parts_kept_share({"inner_parts": None}, sig()) is None
    assert route.inner_parts_kept_share(sig(inner=1, vol=1.0), None) == 0.0


def test_k1_cli_help_names_the_vocabulary(capsys):
    with pytest.raises(SystemExit):
        route.main(["--help"])
    out = capsys.readouterr().out
    assert "--inner-parts {keep,drop}" in out and "--keep-inner-parts {on,off}" in out


@needs_cli
def test_k1_cli_lamp_bulb_default_keeps_the_bulb(tmp_path):
    fx = tmp_path / "fx"
    subprocess.run([sys.executable, str(HERE.parent / "diagnose" / "dg2_fixtures.py"), str(fx)], check=True,
                   capture_output=True, timeout=300)
    out = tmp_path / "routed"
    rc = route.main(["--in", str(fx / "synth-lamp-bulb.obj"), "--budget", "1200", "--out", str(out), "--fymesher", BIN])
    assert rc == 0
    doc = json.loads((out / "route.json").read_text(encoding="utf-8"))
    ip = doc["inner_parts"]
    assert ip["policy"] == "keep" and ip["source"] == "purpose" and ip["input_inner_parts"] >= 1
    assert isinstance(ip["input_inner_part_volume"], float) and ip["input_inner_part_volume"] > 0
    assert ip["outcome"] in ("kept", "partially_kept"), ip
    if ip["outcome"] == "kept":
        assert ip["checked"][-1]["kept_share"] >= route.INNER_KEEP_ALL_SHARE
        # FYM-STR8P (STR5c section 1: the kept bulb was read from `inner_parts.outcome` only): the routed file must
        # have the parts the report claims: face count, input bounds, component count and kept volume share
        _assert_routed_mesh_keeps_the_reported_inner_parts(fx / "synth-lamp-bulb.obj", doc)


def test_k1_policy_resolution_without_a_purpose_entry_is_keep():
    assert route.inner_parts_policy(None, None, {}) == {
        "policy": "keep", "source": "default",
        "why": "owner decision 2026-12-16: deliberate inner parts are kept by default"}
    assert route.inner_parts_policy(None, "on", purpose_mod.plan(["low_poly"]))["policy"] == "keep"
    assert route.inner_parts_policy("drop", None, purpose_mod.plan(None))["source"] == "switch"
