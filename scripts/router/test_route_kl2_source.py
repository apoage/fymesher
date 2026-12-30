"""FYM-KL2: route.py `--source auto|generated|authored` uses aggressive cleanup for generated inputs by request only.
Precedence: explicit switch > source hint > purpose > default. auto = the router before
KL2 (route.json unchanged; only a stderr advice when the generated signal it measured anyway fires).

Fixtures: the fake backend of test_k1_inner_parts.py (lamp with a bulb; a generated double shell)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import purpose as purpose_mod  # noqa: E402
import route  # noqa: E402
from test_k1_inner_parts import LAMP, FakeVol, sig  # noqa: E402
from test_r5_consolidate import _tree  # noqa: E402
from test_r7_preferences import CONS, NM_IN, _table  # noqa: E402

GEN = sig(inner=2, vol=0.5, ds=0.92)  # a generated double shell with nested debris: generated_shell fires


def _route(tmp_path, *, in_sig, out=None, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeVol(tmp_path, _table(), in_sig=in_sig, out=out, selfrow=NM_IN)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3, **kw)
    return doc, be


def test_kl2_resolve_consolidate_precedence():
    assert route.resolve_consolidate(None) == ("off", "default")
    assert route.resolve_consolidate(None, "auto") == ("off", "default")
    assert route.resolve_consolidate(None, "generated") == ("on", "source_hint")
    assert route.resolve_consolidate(None, "authored") == ("off", "source_hint")
    assert route.resolve_consolidate("auto", "authored") == ("auto", "switch")  # switch > hint
    assert route.resolve_consolidate("off", "generated") == ("off", "switch")
    with pytest.raises(route.Refused):
        route.resolve_consolidate(None, "ai")


def test_kl2_inner_parts_precedence_switch_hint_purpose_default():
    lp = purpose_mod.plan(["low_poly"])  # purpose policy drop
    sp = purpose_mod.plan(None)  # static_prop: keep
    assert route.inner_parts_policy(None, None, sp)["policy"] == "keep"
    assert route.inner_parts_policy(None, None, lp)["source"] == "purpose"
    g = route.inner_parts_policy(None, None, sp, "generated")
    assert (g["policy"], g["source"]) == ("drop", "source_hint")  # hint > purpose (and > default)
    a = route.inner_parts_policy(None, None, lp, "authored")
    assert (a["policy"], a["source"]) == ("keep", "source_hint")  # authored beats low_poly's drop
    s = route.inner_parts_policy("keep", None, sp, "generated")
    assert (s["policy"], s["source"]) == ("keep", "switch")  # switch > hint
    assert route.inner_parts_policy(None, "on", lp, "generated")["policy"] == "keep"  # the alias is a switch too
    assert route.inner_parts_policy(None, None, lp, "auto")["source"] == "purpose"  # auto: the router before KL2


def test_kl2_generated_forces_consolidation_and_drops_inner_parts(tmp_path):
    doc, be = _route(tmp_path, in_sig=GEN, out={"A": sig(), "B": GEN}, source="generated")
    assert doc["consolidate"]["mode"] == "on" and doc["consolidate"]["fired"] is True
    assert doc["consolidate"]["arm"] == CONS
    assert doc["inner_parts"]["policy"] == "drop" and doc["inner_parts"]["source"] == "source_hint"
    assert doc["source"]["hint"] == "generated" and doc["source"]["consolidate_origin"] == "source_hint"
    # the closed consolidation candidate (watertight, input open-free) wins under the absolute preference
    assert doc["winner"]["arm"] == CONS


def test_kl2_authored_is_conservative_even_when_the_signal_fires(tmp_path):
    lp = purpose_mod.plan(["low_poly"])["inner_parts"]  # a purpose whose policy is drop: the hint beats it
    pplan = dict(purpose_mod.plan(None), names=["low_poly"], inner_parts=lp)
    doc, _ = _route(tmp_path, in_sig=GEN, out={"A": sig(), "B": GEN}, source="authored", purpose_plan=pplan)
    assert doc["consolidate"]["mode"] == "off" and doc["consolidate"]["arm"] is None
    assert doc["inner_parts"]["policy"] == "keep" and doc["inner_parts"]["source"] == "source_hint"
    assert doc["winner"]["arm"] != "A"  # A loses the nested parts: kept under keep


def test_kl2_explicit_switches_beat_the_hint(tmp_path):
    doc, _ = _route(tmp_path, in_sig=LAMP, out={"A": sig()}, source="generated", consolidate="off",
                    inner_parts="keep")
    assert doc["consolidate"]["mode"] == "off" and doc["inner_parts"]["policy"] == "keep"
    assert doc["source"]["consolidate_origin"] == "switch" and doc["source"]["inner_parts_origin"] == "switch"
    assert doc["winner"]["arm"] == "B"


def _strip(doc):
    d = json.loads(json.dumps(doc, default=str))
    for k in ("seconds_total",):
        d.pop(k, None)
    d["inner_parts"].pop("seconds", None)
    for c in d.get("candidates") or []:
        c.pop("seconds", None)
    return d


def test_kl2_auto_is_the_router_before_kl2_and_prints_advice_only(tmp_path, capsys):
    # FYM-FIX299 (F1): the advice needs the STRICT rule (no inner parts); GEN has nested parts and stays silent
    strict = sig(inner=0, vol=0.0, ds=0.92)
    _route(tmp_path / "nested", in_sig=GEN, out={"A": sig(), "B": GEN})
    assert route.SOURCE_ADVICE not in capsys.readouterr().err
    before, _ = _route(tmp_path / "old", in_sig=strict, out={"A": strict, "B": strict}, consolidate="off")
    capsys.readouterr()
    auto, _ = _route(tmp_path / "auto", in_sig=strict, out={"A": strict, "B": strict})
    err = capsys.readouterr().err
    assert "source" not in auto
    a, b = _strip(auto), _strip(before)
    assert json.dumps(a, sort_keys=True).replace("/auto/", "/old/") == json.dumps(b, sort_keys=True)
    assert route.SOURCE_ADVICE in err  # the strict layers rule holds on the measured input
    _route(tmp_path / "plain", in_sig=LAMP, out={"A": sig()})
    assert route.SOURCE_ADVICE not in capsys.readouterr().err  # a lamp with a bulb: no advice


def test_kl2_cli_help_and_refusal(tmp_path, capsys):
    with pytest.raises(SystemExit):
        route.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())  # argparse wraps the help text
    assert "--source {auto,generated,authored}" in out and route.SOURCE_ADVICE in out
    with pytest.raises(SystemExit):
        route.main(["--in", "x", "--budget", "10", "--out", "o", "--source", "ai"])
