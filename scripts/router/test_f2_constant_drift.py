"""FYM-F2 (GLM-LD4): the generated-shell thresholds live in Rust (diagnose/layers.rs, the source of truth) and are
copied into the router's LAYERS_RULES and into the plan's caution text. Fail when a copy drifts."""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route  # noqa: E402

ROOT = HERE.parents[1]
LAYERS = (ROOT / "crates/fymesher-core/src/diagnose/layers.rs").read_text(encoding="utf-8")
PLAN = (ROOT / "crates/fymesher-core/src/diagnose/plan.rs").read_text(encoding="utf-8")
DIAG = (ROOT / "crates/fymesher-core/src/diagnose/mod.rs").read_text(encoding="utf-8")


def rust_const(src: str, name: str) -> float:
    m = re.search(rf"pub const {name}:\s*\w+\s*=\s*([0-9._e-]+)\s*;", src)
    assert m, f"{name} not found"
    return float(m.group(1).replace("_", ""))


def rule_value(prop: str) -> float:
    vals = {t["value"] for r in route.LAYERS_RULES for t in r["tests"] if t["prop"] == prop and t["op"] == ">="}
    assert len(vals) == 1, (prop, vals)
    return float(vals.pop())


def test_router_layers_rule_thresholds_equal_the_rust_constants():
    assert rule_value("double_shell_area_share") == rust_const(LAYERS, "GENERATED_SHELL_MIN_DS_SHARE")
    assert rule_value("cavities") == rust_const(LAYERS, "GENERATED_SHELL_MIN_CAVITIES")


def test_plan_caution_text_names_the_rust_thresholds():
    ds = rust_const(LAYERS, "GENERATED_SHELL_MIN_DS_SHARE")
    cav = int(rust_const(LAYERS, "GENERATED_SHELL_MIN_CAVITIES"))
    m = re.search(r"CAUTION_GENERATED_SHELL: &str = \"([^\"]*)\"", PLAN)
    assert m
    assert f"double_shell_area_share >= {ds:g}" in m.group(1)
    assert f"{cav}+ cavities" in m.group(1)


def test_router_debris_share_comment_equals_the_rust_default():
    rust = re.search(r"debris_area_share:\s*([0-9.e-]+)\s*,", DIAG)
    assert rust
    assert f"debris share {float(rust.group(1)):g}" in (HERE / "route.py").read_text(encoding="utf-8")
