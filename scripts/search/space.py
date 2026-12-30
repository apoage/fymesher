"""Recipe search space, module registry model, static M3 legality, progressive widening, and hand priors.

Supports both:
  1. The real fymesher CLI registry (`fymesher modules --json`, 16 modules on main), and
  2. Any synthetic/fake registry (e.g. 3-module unit-test registry with no CLI required).

Legality mirrors `crates/fymesher-core/src/router/bind.rs` (ROUTER_v02 M3 rules 1-5):
  - Required slots must have a live producer since the last surface-mutating Transform (or be a base kind).
  - Surface-mutating Transforms invalidate all previously produced Main-scope analyses.
  - `quad.route_a` transitions the surface from Tri to Poly; no Tri module may run after Poly.
  - Optional `verify_recipe_plan_with_cli` cross-checks a compiled recipe JSON against `fymesher run` on a
    non-existent input (plan validation runs before `Asset::load`).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

BASE_ANALYSIS_KINDS = frozenset({"EdgeTable", "Topology", "Components", "Bvh", "BaseMeasures"})
EXECUTABLE_KINDS = frozenset({"Analysis", "Transform", "Regulariser"})
MUTATING_KINDS = frozenset({"Transform", "Regulariser"})

# Surface transition table for builtin modules that emit Poly instead of Tri.
POLY_OUTPUT_MODULES = frozenset({"quad.route_a"})


def _freeze_value(v: Any) -> Any:
    if isinstance(v, dict):
        return tuple(sorted((str(k), _freeze_value(val)) for k, val in v.items()))
    if isinstance(v, list):
        return tuple(_freeze_value(x) for x in v)
    return v


def _unfreeze_value(v: Any) -> Any:
    if isinstance(v, tuple):
        if v and all(isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], str) for x in v):
            return {k: _unfreeze_value(val) for k, val in v}
        return [_unfreeze_value(x) for x in v]
    return v


def freeze_dict(d: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((str(k), _freeze_value(v)) for k, v in d.items()))


def unfreeze_dict(items: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    return {k: _unfreeze_value(v) for k, v in items}


@dataclass(frozen=True)
class SlotSpec:
    name: str
    kind: str
    scope: str = "Main"
    required: bool = False


@dataclass(frozen=True)
class ParamGrid:
    """Discretized grid for one parameter inside its documented bounds."""

    name: str
    default: Any
    tier0: tuple[Any, ...]  # default + up to 2 principal neighbours
    all_values: tuple[Any, ...]  # 3-5 discretized values inside documented bounds
    continuous: bool = True


@dataclass(frozen=True)
class ModuleSpec:
    id: str
    kind: str
    inputs: tuple[SlotSpec, ...] = ()
    provides: tuple[str, ...] = ()
    output_surface: str = "same"  # "same" | "tri" | "poly"
    can_target_budget: bool = False
    budget_field: str | None = None
    is_budget_list: bool = False
    allow_intermediate: bool = False
    cost: str = "Light"
    param_grids: tuple[ParamGrid, ...] = ()
    tier0_presets: tuple[dict[str, Any], ...] = ()
    tier1_presets: tuple[dict[str, Any], ...] = ()
    # Optional dict of params that only matter when a given optional slot is UNBOUND (e.g. crease_deg when creases unbound)
    slot_overridden_params: tuple[tuple[str, str], ...] = ()

    def grid_map(self) -> dict[str, ParamGrid]:
        return {g.name: g for g in self.param_grids}


@dataclass(frozen=True)
class Action:
    """One legal transition in the recipe prefix search tree."""

    kind: str  # "step" | "set_weld"
    module: str = ""
    params: tuple[tuple[str, Any], ...] = ()
    target_mode: str = "none"  # "none" | "intermediate_4x" | "intermediate_2x" | "budget" | "polish"
    weld: tuple[tuple[str, Any], ...] = ()
    tier: int = 0
    prior_tag: str = ""

    def key(self) -> tuple[Any, ...]:
        """Identity key ignoring tier/prior_tag (two identical actions from different sources deduplicate)."""
        return (self.kind, self.module, self.params, self.target_mode, self.weld)

    def params_dict(self) -> dict[str, Any]:
        return unfreeze_dict(self.params)

    def weld_dict(self) -> dict[str, Any]:
        return unfreeze_dict(self.weld)

    def short_label(self) -> str:
        if self.kind == "set_weld":
            wd = self.weld_dict()
            if wd.get("mode") == "tol":
                return f"weld({wd.get('tol')})"
            return f"weld({wd.get('mode', 'exact')})"
        pd = self.params_dict()
        # Compact human summary of key parameters
        items = [f"{k}={v}" for k, v in sorted(pd.items()) if k not in ("target_faces", "budgets")]
        pstr = ",".join(items[:4])
        tstr = "" if self.target_mode == "none" else f"@{self.target_mode}"
        return f"{self.module}{tstr}({pstr})"


DEFAULT_WELD: tuple[tuple[str, Any], ...] = (("mode", "exact"),)


@dataclass(frozen=True)
class RecipePrefix:
    """A node in the search tree: load weld + ordered list of step actions."""

    load_weld: tuple[tuple[str, Any], ...] = DEFAULT_WELD
    steps: tuple[Action, ...] = ()

    @property
    def depth(self) -> int:
        return len(self.steps)

    def apply(self, action: Action) -> "RecipePrefix":
        if action.kind == "set_weld":
            return RecipePrefix(load_weld=action.weld, steps=self.steps)
        return RecipePrefix(load_weld=self.load_weld, steps=self.steps + (action,))

    def canonical_obj(self) -> dict[str, Any]:
        return {
            "load_weld": unfreeze_dict(self.load_weld),
            "steps": [
                {
                    "module": s.module,
                    "params": s.params_dict(),
                    "target_mode": s.target_mode,
                }
                for s in self.steps
            ],
        }

    def prefix_hash(self) -> str:
        blob = json.dumps(self.canonical_obj(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:24]

    def signature(self) -> str:
        w = unfreeze_dict(self.load_weld)
        wstr = f"weld={w.get('mode')}" + (f":{w.get('tol')}" if "tol" in w else "")
        sstr = " -> ".join(s.short_label() for s in self.steps)
        return f"[{wstr}] {sstr}" if sstr else f"[{wstr}] (empty)"


@dataclass
class PrefixState:
    """Static binding/surface state after executing a prefix (mirrors bind.rs M3 rules 1-5)."""

    surface: str = "tri"  # "tri" | "poly"
    live_analyses: dict[str, str] = field(default_factory=dict)  # AnalysisKind -> step_id
    unconsumed_analyses: set[str] = field(default_factory=set)
    last_target_level: int = 0  # 0=none, 1=4x, 2=2x, 3=budget, 4=polish
    has_clean: bool = False
    is_terminal_ready: bool = False
    last_transform_idx: int = -1  # index in prefix.steps of last surface-mutating Transform
    valid: bool = True
    error: str = ""


class RegistryModel:
    """Registry of modules, slot schemas, and parameter discretization."""

    def __init__(self, modules: Sequence[ModuleSpec], weld_options: Sequence[dict[str, Any]] | None = None):
        self.modules: dict[str, ModuleSpec] = {m.id: m for m in modules}
        self.module_order: tuple[str, ...] = tuple(sorted(self.modules.keys()))
        if weld_options is None:
            self.weld_options: tuple[tuple[tuple[str, Any], ...], ...] = (
                freeze_dict({"mode": "tol", "tol": 1e-5}),
                freeze_dict({"mode": "tol", "tol": 1e-4}),
                freeze_dict({"mode": "raw"}),
            )
        else:
            self.weld_options = tuple(freeze_dict(w) for w in weld_options)

    def get(self, module_id: str) -> ModuleSpec | None:
        return self.modules.get(module_id)

    def simulate(self, prefix: RecipePrefix) -> PrefixState:
        """Statically check prefix legality and compute live slots / surface state (M3 rules 1-5)."""
        st = PrefixState()
        for idx, act in enumerate(prefix.steps):
            if act.kind != "step":
                st.valid = False
                st.error = f"step {idx}: unexpected action kind {act.kind!r}"
                return st
            spec = self.modules.get(act.module)
            if spec is None:
                st.valid = False
                st.error = f"step {idx}: unknown module {act.module!r}"
                return st
            if spec.kind not in EXECUTABLE_KINDS:
                st.valid = False
                st.error = f"step {idx}: module {act.module!r} has non-executable kind {spec.kind}"
                return st
            if st.surface != "tri":
                st.valid = False
                st.error = f"step {idx}: module {act.module!r} requires Tri surface, got {st.surface}"
                return st
            # Check required input slots (M3 rules 2-5)
            for slot in spec.inputs:
                if slot.scope.lower() != "main":
                    if slot.required and slot.kind not in BASE_ANALYSIS_KINDS:
                        st.valid = False
                        st.error = f"step {idx}: required Ref slot {slot.name} unsupported"
                        return st
                    continue
                if slot.kind in st.live_analyses:
                    st.unconsumed_analyses.discard(slot.kind)
                elif slot.kind in BASE_ANALYSIS_KINDS:
                    pass
                elif slot.required:
                    st.valid = False
                    st.error = f"step {idx}: module {act.module!r} requires slot {slot.name} ({slot.kind}) with no live producer"
                    return st

            step_id = f"s{idx}"
            if spec.kind in MUTATING_KINDS:
                st.live_analyses.clear()
                st.unconsumed_analyses.clear()
                st.last_transform_idx = idx
                if spec.output_surface == "poly":
                    st.surface = "poly"
                else:
                    st.surface = "tri"
                if act.module == "clean.t210":
                    st.has_clean = True
                lvl = _target_level(act.target_mode)
                if lvl > 0:
                    st.last_target_level = lvl
                st.is_terminal_ready = act.target_mode in ("budget", "polish")
            else:
                # Analysis
                for prov in spec.provides:
                    st.live_analyses[prov] = step_id
                    st.unconsumed_analyses.add(prov)
                st.is_terminal_ready = False
        return st

    def is_action_legal(
        self,
        prefix: RecipePrefix,
        action: Action,
        *,
        max_depth: int = 6,
        allow_polish: bool = True,
    ) -> tuple[bool, str]:
        """Check whether appending `action` to `prefix` is legal and non-redundant."""
        if action.kind == "set_weld":
            if prefix.depth != 0:
                return False, "set_weld only legal at depth 0"
            if prefix.load_weld != DEFAULT_WELD:
                return False, "load_weld already set"
            if action.weld == DEFAULT_WELD:
                return False, "redundant default weld"
            return True, ""

        if prefix.depth >= max_depth:
            return False, f"depth limit {max_depth} reached"

        st = self.simulate(prefix)
        if not st.valid:
            return False, st.error
        if st.surface != "tri":
            return False, "cannot extend Poly surface"

        spec = self.modules.get(action.module)
        if spec is None:
            return False, f"unknown module {action.module!r}"
        if spec.kind not in EXECUTABLE_KINDS:
            return False, f"module {action.module!r} kind {spec.kind} not searchable"

        # Check required inputs against live analyses
        for slot in spec.inputs:
            if slot.scope.lower() == "main" and slot.required:
                if slot.kind not in st.live_analyses and slot.kind not in BASE_ANALYSIS_KINDS:
                    return False, f"missing required input {slot.name} ({slot.kind})"

        # At last depth slot, must produce a budgeted terminal mesh
        if prefix.depth == max_depth - 1 and action.target_mode not in ("budget", "polish"):
            return False, "final stage at max_depth must target budget"

        # Anti-redundancy & monotonic stage ordering
        if spec.kind == "Analysis":
            # Skip analysis if it produces nothing any registered Transform consumes
            if not self._any_consumer_exists(spec.provides):
                return False, f"analysis {action.module} has no consumer in registry"
            # Do not overwrite an unconsumed live analysis of the same kind
            if any(p in st.unconsumed_analyses for p in spec.provides):
                return False, f"redundant analysis {action.module}: unconsumed analysis already live"
            # Do not run analysis after polish (already at max post-budget stage)
            if st.last_target_level >= 4:
                return False, "no analysis after polish stage"
            if st.last_target_level >= 3 and not allow_polish:
                return False, "no analysis after budget stage when polish disabled"
            return True, ""

        # Transform rules
        if not spec.can_target_budget:
            if any(prev.module == action.module for prev in prefix.steps):
                return False, f"unbudgeted transform {action.module} already ran in prefix"
            if st.last_target_level >= 1:
                return False, f"unbudgeted transform {action.module} only allowed before budgeted transforms"
            if st.unconsumed_analyses:
                return False, f"{action.module} would discard unused live analysis"
            return True, ""

        # Budgeted or intermediate transform
        if action.module == "quad.route_a":
            # quad.route_a runs its own internal predecimate + S1b working copy + field + extraction;
            # only allow at root or directly after one unbudgeted clean/pinch step (never after budgeted steps).
            if st.last_target_level >= 1 or prefix.depth > 1:
                return False, "quad.route_a only legal at depth <= 1 before any budgeted transform"
        lvl = _target_level(action.target_mode)
        if spec.can_target_budget:
            if lvl == 0:
                return False, f"budgeted module {action.module} needs target_mode"
            if action.target_mode in ("intermediate_4x", "intermediate_2x"):
                if not spec.allow_intermediate:
                    return False, f"{action.module} does not allow intermediate target"
                if prefix.depth >= max_depth - 1:
                    return False, "no room after intermediate stage"
                if lvl <= st.last_target_level:
                    return False, "intermediate target must strictly progress toward budget"
            elif action.target_mode == "budget":
                if st.last_target_level >= 3:
                    return False, "already reached budget (use polish mode if extending)"
            elif action.target_mode == "polish":
                if not allow_polish or st.last_target_level != 3:
                    return False, "polish only immediately after a budget stage"
                if spec.output_surface == "poly":
                    return False, "poly module cannot be polish"
        return True, ""

    def _any_consumer_exists(self, provides: Sequence[str]) -> bool:
        prov_set = set(provides)
        for m in self.modules.values():
            if m.kind in MUTATING_KINDS:
                for slot in m.inputs:
                    if slot.kind in prov_set:
                        return True
        return False

    def resolve_params_for_budget(
        self,
        action: Action,
        budget_tris: int,
        input_tris: int | None = None,
    ) -> dict[str, Any]:
        """Substitute budget placeholder into concrete JSON parameters for `fymesher run`."""
        spec = self.modules[action.module]
        pd = action.params_dict()
        if spec.can_target_budget and spec.budget_field:
            if action.target_mode in ("budget", "polish"):
                val: Any = "$budget.tris"
            elif action.target_mode in ("intermediate_2x", "intermediate_4x"):
                val = intermediate_target(action.target_mode, budget_tris, input_tris)
            else:
                val = "$budget.tris"
            pd[spec.budget_field] = [val] if spec.is_budget_list else val
        return pd

    def compile_recipe(
        self,
        prefix: RecipePrefix,
        *,
        recipe_id: str,
        budget_tris: int,
        doc: str = "",
        input_tris: int | None = None,
        start_step: int = 0,
        save_intermediate_transforms: bool = False,
        override_load_weld: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[tuple[int, str]], str]:
        """Compile `prefix[start_step:]` into a valid `recipe: 1` JSON dict.

        Returns `(recipe_dict, intermediate_saves, final_mesh_relpath)` where `intermediate_saves` is a list of
        `(prefix_len, rel_path)` for each intermediate Tri Transform saved during execution.
        """
        st = self.simulate(prefix)
        if not st.valid:
            raise ValueError(f"cannot compile invalid prefix: {st.error}")
        if not prefix.steps[start_step:]:
            raise ValueError("cannot compile empty step slice")

        weld = override_load_weld if override_load_weld is not None else unfreeze_dict(prefix.load_weld)
        steps_json: list[dict[str, Any]] = []
        inter_saves: list[tuple[int, str]] = []
        last_idx = len(prefix.steps) - 1

        # Track live analyses within the compiled slice for explicit binding clarity
        live_in_slice: dict[str, str] = {}
        for i in range(start_step, len(prefix.steps)):
            act = prefix.steps[i]
            spec = self.modules[act.module]
            step_id = f"s{i}"
            params = self.resolve_params_for_budget(act, budget_tris, input_tris=input_tris)
            inputs_map: dict[str, str] = {}
            for slot in spec.inputs:
                if slot.scope.lower() == "main" and slot.kind in live_in_slice:
                    inputs_map[slot.name] = live_in_slice[slot.kind]
            entry: dict[str, Any] = {
                "do": "run",
                "id": step_id,
                "module": act.module,
                "params": params,
            }
            if inputs_map:
                entry["inputs"] = inputs_map
            steps_json.append(entry)

            if spec.kind in MUTATING_KINDS:
                live_in_slice.clear()
                if save_intermediate_transforms and i < last_idx and spec.output_surface != "poly":
                    rel = f"inter_{i}.glb"
                    steps_json.append({"do": "save", "id": f"save_inter_{i}", "path": rel, "what": "surface"})
                    inter_saves.append((i + 1, rel))
            else:
                for prov in spec.provides:
                    live_in_slice[prov] = step_id

        if st.surface == "poly":
            steps_json.append(
                {
                    "do": "save",
                    "id": "out",
                    "path": "quad_out",
                    "what": "artefact:quad_lod_dir",
                    "writer": "quad.lod_dir",
                }
            )
            final_rel = "quad_out/lod0_v01.glb"
        else:
            steps_json.append({"do": "save", "id": "out", "path": "out.glb", "what": "surface"})
            final_rel = "out.glb"

        recipe = {
            "recipe": 1,
            "id": recipe_id,
            "doc": doc or prefix.signature(),
            "budget": {"tris": int(budget_tris), "tolerance": 1.05},
            "load": {"weld": weld, "provenance": "unknown"},
            "steps": steps_json,
        }
        return recipe, inter_saves, final_rel


def intermediate_target(mode: str, budget_tris: int, input_tris: int | None = None) -> int:
    """Face target of an intermediate stage: 2x / 4x the final budget, capped below the input size.

    The one formula behind both the search (`resolve_params_for_budget`) and the exported recipes
    (scripts/search/export_contract.py), so an exported recipe instantiated at a cell's budget compiles to the
    recipe that was scored there.
    """
    if mode == "intermediate_2x":
        t = max(budget_tris + 1, budget_tris * 2)
        if input_tris is not None and input_tris > budget_tris:
            t = min(t, max(budget_tris + 1, int(input_tris * 0.75)))
        return int(t)
    if mode == "intermediate_4x":
        t = max(budget_tris + 2, budget_tris * 4)
        if input_tris is not None and input_tris > budget_tris:
            t = min(t, max(budget_tris + 2, int(input_tris * 0.85)))
        return int(t)
    raise ValueError(f"not an intermediate target mode: {mode!r}")


def _target_level(mode: str) -> int:
    return {
        "none": 0,
        "intermediate_4x": 1,
        "intermediate_2x": 2,
        "budget": 3,
        "polish": 4,
    }.get(mode, 0)


def verify_recipe_plan_with_cli(fymesher_bin: str, recipe_dict: Mapping[str, Any], tmp_dir: Path | None = None) -> tuple[bool, str]:
    """Cheaply ask the real CLI to validate a recipe plan on a guaranteed non-existent input path."""
    with tempfile.TemporaryDirectory(dir=str(tmp_dir) if tmp_dir else None, prefix="fym_plan_") as td:
        td_p = Path(td)
        rec_p = td_p / "cand.json"
        rec_p.write_text(json.dumps(recipe_dict), encoding="utf-8")
        out_d = td_p / "out"
        missing_mesh = td_p / "does_not_exist_plan_probe.glb"
        proc = subprocess.run(
            [fymesher_bin, "run", str(rec_p), str(missing_mesh), "-o", str(out_d)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        err = (proc.stderr or "").strip()
        # `plan_recipe` runs BEFORE `Asset::load`: reaching "not found" on the probe mesh means the plan is valid!
        if "not found" in err and "does_not_exist_plan_probe.glb" in err:
            return True, ""
        return False, err or f"unexpected rc={proc.returncode}"


# -------------------------------------------------------------------------------------- Builtin 16-module space


def build_fymesher_registry(modules_json: Mapping[str, Any] | None = None) -> RegistryModel:
    """Build the search RegistryModel for fymesher's 16 builtin modules with discretized parameter grids.

    If `modules_json` (output of `fymesher modules --json`) is supplied, verifies every searchable module exists
    in the binary and pulls its declared input slots / provides / kind directly from the CLI JSON.
    """
    cli_by_id: dict[str, Mapping[str, Any]] = {}
    if modules_json is not None:
        for m in modules_json.get("modules", []):
            cli_by_id[str(m["id"])] = m

    def _slots_and_provides(
        mod_id: str,
        default_kind: str,
        default_inputs: Sequence[SlotSpec],
        default_provides: Sequence[str],
    ) -> tuple[str, tuple[SlotSpec, ...], tuple[str, ...]]:
        if mod_id not in cli_by_id:
            return default_kind, tuple(default_inputs), tuple(default_provides)
        cm = cli_by_id[mod_id]
        kind = str(cm.get("kind", default_kind))
        slots = tuple(
            SlotSpec(
                name=str(s["name"]),
                kind=str(s["kind"]),
                scope="Main" if str(s.get("scope", "Main")).lower() == "main" else str(s.get("scope")),
                required=bool(s.get("required", False)),
            )
            for s in cm.get("inputs", [])
        )
        provs = tuple(str(x) for x in cm.get("provides", []))
        return kind, slots, provs

    specs: list[ModuleSpec] = []

    # 1. analysis.visibility
    k, ins, provs = _slots_and_provides("analysis.visibility", "Analysis", [], ["Visibility", "Measures"])
    specs.append(
        ModuleSpec(
            id="analysis.visibility",
            kind=k,
            inputs=ins,
            provides=provs,
            param_grids=(
                ParamGrid("dirs", 64, (64, 32, 128), (16, 32, 64, 128), continuous=False),
            ),
            tier0_presets=({"dirs": 64},),
            tier1_presets=({"dirs": 32}, {"dirs": 128}),
        )
    )

    # 2. features.dihedral
    k, ins, provs = _slots_and_provides("features.dihedral", "Analysis", [], ["Features"])
    specs.append(
        ModuleSpec(
            id="features.dihedral",
            kind=k,
            inputs=ins,
            provides=provs,
            param_grids=(
                ParamGrid("angle_deg", 35.0, (35.0, 60.0, 179.0), (15.0, 25.0, 35.0, 60.0, 179.0), continuous=True),
            ),
            tier0_presets=(
                {"angle_deg": 35.0},
                {"angle_deg": 60.0},
                {"angle_deg": 179.0},  # border-only lock (R35/R36)
            ),
            tier1_presets=(
                {"angle_deg": 15.0},
                {"angle_deg": 25.0},
                {"angle_deg": 90.0},
            ),
        )
    )

    # 3. features.voting
    k, ins, provs = _slots_and_provides("features.voting", "Analysis", [], ["Features"])
    specs.append(
        ModuleSpec(
            id="features.voting",
            kind=k,
            inputs=ins,
            provides=provs,
            param_grids=(
                ParamGrid("angle_hi", 35.0, (35.0, 25.0, 55.0), (20.0, 25.0, 35.0, 55.0, 75.0), continuous=True),
                ParamGrid("angle_lo", 20.0, (20.0, 12.0, 35.0), (10.0, 12.0, 20.0, 35.0), continuous=True),
                ParamGrid("rings", 2, (2, 1, 3), (1, 2, 3), continuous=False),
            ),
            tier0_presets=(
                {"angle_hi": 35.0, "angle_lo": 20.0, "rings": 2},
                {"angle_hi": 55.0, "angle_lo": 35.0, "rings": 2},
                {"angle_hi": 25.0, "angle_lo": 15.0, "rings": 1},
            ),
            tier1_presets=(
                {"angle_hi": 35.0, "angle_lo": 20.0, "rings": 3},
                {"angle_hi": 45.0, "angle_lo": 25.0, "rings": 2},
                {"angle_hi": 75.0, "angle_lo": 45.0, "rings": 2},
            ),
        )
    )

    # 4. topo.split_pinch
    k, ins, provs = _slots_and_provides("topo.split_pinch", "Transform", [], [])
    specs.append(
        ModuleSpec(
            id="topo.split_pinch",
            kind=k,
            inputs=ins,
            provides=provs,
            output_surface="tri",
            tier0_presets=({},),
        )
    )

    # 5. clean.t210
    k, ins, provs = _slots_and_provides("clean.t210", "Transform", [], [])
    specs.append(
        ModuleSpec(
            id="clean.t210",
            kind=k,
            inputs=ins,
            provides=provs,
            output_surface="tri",
            param_grids=(
                ParamGrid("passes", 4, (2, 1, 4), (1, 2, 4), continuous=False),
                ParamGrid("seal", True, (True, False), (True, False), continuous=False),
                ParamGrid("strip", True, (True, False), (True, False), continuous=False),
                ParamGrid("strip_max_tris", 64, (64, 16, 256), (16, 64, 256), continuous=False),
            ),
            tier0_presets=(
                {"passes": 2, "seal": True, "strip": True},
                {"passes": 1, "seal": False, "strip": True},
                {"passes": 2, "seal": False, "strip": False},
            ),
            tier1_presets=(
                {"passes": 4, "seal": True, "strip": True},
                {"passes": 1, "seal": True, "strip": True, "strip_max_tris": 16},
                {"passes": 2, "seal": True, "strip": True, "strip_max_tris": 256},
                {"passes": 1, "seal": False, "strip": True, "strip_max_tris": 256},
            ),
        )
    )

    # 6. decimate.qem
    k, ins, provs = _slots_and_provides(
        "decimate.qem",
        "Transform",
        [SlotSpec("creases", "Features", "Main", False)],
        [],
    )
    specs.append(
        ModuleSpec(
            id="decimate.qem",
            kind=k,
            inputs=ins,
            provides=provs,
            output_surface="tri",
            can_target_budget=True,
            budget_field="target_faces",
            allow_intermediate=True,
            param_grids=(
                ParamGrid("crease_deg", 35.0, (35.0, 60.0, 179.0), (20.0, 35.0, 60.0, 90.0, 179.0), continuous=True),
                ParamGrid("crease_weight", 100.0, (100.0, 10.0, 0.5), (0.0, 0.5, 5.0, 25.0, 100.0, 400.0), continuous=True),
                ParamGrid("max_normal_turn_deg", 60.0, (60.0, 90.0, 120.0), (45.0, 60.0, 90.0, 120.0, 180.0), continuous=True),
                ParamGrid("min_angle_deg", 0.0, (0.0, 2.5, 5.0), (0.0, 1.0, 2.5, 5.0, 10.0), continuous=True),
            ),
            tier0_presets=(
                {"crease_deg": 35.0, "crease_weight": 100.0, "max_normal_turn_deg": 60.0, "min_angle_deg": 0.0},
                {"crease_deg": 60.0, "crease_weight": 0.5, "max_normal_turn_deg": 90.0, "min_angle_deg": 0.0},
                {"crease_deg": 179.0, "crease_weight": 50.0, "max_normal_turn_deg": 85.0, "min_angle_deg": 0.0},
            ),
            tier1_presets=(
                {"crease_deg": 35.0, "crease_weight": 25.0, "max_normal_turn_deg": 75.0, "min_angle_deg": 0.0},
                {"crease_deg": 35.0, "crease_weight": 5.0, "max_normal_turn_deg": 90.0, "min_angle_deg": 2.5},
                {"crease_deg": 60.0, "crease_weight": 0.0, "max_normal_turn_deg": 120.0, "min_angle_deg": 0.0},
                {"crease_deg": 60.0, "crease_weight": 10.0, "max_normal_turn_deg": 60.0, "min_angle_deg": 2.5},
                {"crease_deg": 25.0, "crease_weight": 100.0, "max_normal_turn_deg": 90.0, "min_angle_deg": 0.0},
                {"crease_deg": 179.0, "crease_weight": 200.0, "max_normal_turn_deg": 60.0, "min_angle_deg": 0.0},
                {"crease_deg": 45.0, "crease_weight": 10.0, "max_normal_turn_deg": 60.0, "min_angle_deg": 5.0},
                {"crease_deg": 60.0, "crease_weight": 0.0, "max_normal_turn_deg": 180.0, "min_angle_deg": 0.0},
            ),
            slot_overridden_params=(("Features", "crease_deg"),),
        )
    )

    # 7. decimate.qem_vis
    k, ins, provs = _slots_and_provides(
        "decimate.qem_vis",
        "Transform",
        [
            SlotSpec("vis", "Visibility", "Main", True),
            SlotSpec("creases", "Features", "Main", False),
        ],
        [],
    )
    specs.append(
        ModuleSpec(
            id="decimate.qem_vis",
            kind=k,
            inputs=ins,
            provides=provs,
            output_surface="tri",
            can_target_budget=True,
            budget_field="target_faces",
            allow_intermediate=True,
            param_grids=(
                ParamGrid("w_floor", 0.125, (0.125, 0.01, 0.25), (0.001, 0.01, 0.05, 0.125, 0.25, 0.5), continuous=True),
                ParamGrid("vis_low", 0.02, (0.02, 0.005, 0.05), (0.005, 0.02, 0.05), continuous=True),
                ParamGrid("vis_high", 0.25, (0.25, 0.15, 0.5), (0.15, 0.25, 0.5), continuous=True),
                ParamGrid("crease_deg", 35.0, (35.0, 60.0, 179.0), (35.0, 60.0, 179.0), continuous=True),
                ParamGrid("crease_weight", 100.0, (100.0, 1.0, 25.0), (0.0, 0.5, 1.0, 25.0, 100.0), continuous=True),
                ParamGrid("max_normal_turn_deg", 60.0, (60.0, 90.0, 120.0), (60.0, 85.0, 90.0, 120.0, 180.0), continuous=True),
                ParamGrid("min_angle_deg", 0.0, (0.0, 2.5, 5.0), (0.0, 2.5, 5.0), continuous=True),
            ),
            tier0_presets=(
                {
                    "w_floor": 0.125,
                    "vis_low": 0.02,
                    "vis_high": 0.25,
                    "crease_deg": 35.0,
                    "crease_weight": 100.0,
                    "max_normal_turn_deg": 60.0,
                    "min_angle_deg": 0.0,
                },
                {
                    "w_floor": 0.01,
                    "vis_low": 0.02,
                    "vis_high": 0.25,
                    "crease_deg": 60.0,
                    "crease_weight": 0.5,
                    "max_normal_turn_deg": 90.0,
                    "min_angle_deg": 0.0,
                },
                {
                    "w_floor": 0.125,
                    "vis_low": 0.02,
                    "vis_high": 0.25,
                    "crease_deg": 60.0,
                    "crease_weight": 1.0,
                    "max_normal_turn_deg": 85.0,
                    "min_angle_deg": 0.0,
                },
            ),
            tier1_presets=(
                {
                    "w_floor": 0.001,
                    "vis_low": 0.02,
                    "vis_high": 0.25,
                    "crease_deg": 60.0,
                    "crease_weight": 0.0,
                    "max_normal_turn_deg": 120.0,
                    "min_angle_deg": 0.0,
                },
                {
                    "w_floor": 0.05,
                    "vis_low": 0.02,
                    "vis_high": 0.25,
                    "crease_deg": 35.0,
                    "crease_weight": 25.0,
                    "max_normal_turn_deg": 85.0,
                    "min_angle_deg": 0.0,
                },
                {
                    "w_floor": 0.25,
                    "vis_low": 0.02,
                    "vis_high": 0.25,
                    "crease_deg": 60.0,
                    "crease_weight": 0.5,
                    "max_normal_turn_deg": 90.0,
                    "min_angle_deg": 0.0,
                },
                {
                    "w_floor": 0.01,
                    "vis_low": 0.005,
                    "vis_high": 0.15,
                    "crease_deg": 179.0,
                    "crease_weight": 50.0,
                    "max_normal_turn_deg": 85.0,
                    "min_angle_deg": 0.0,
                },
                {
                    "w_floor": 0.05,
                    "vis_low": 0.05,
                    "vis_high": 0.5,
                    "crease_deg": 35.0,
                    "crease_weight": 10.0,
                    "max_normal_turn_deg": 90.0,
                    "min_angle_deg": 2.5,
                },
            ),
            slot_overridden_params=(("Features", "crease_deg"),),
        )
    )

    # 8. decimate.work
    k, ins, provs = _slots_and_provides("decimate.work", "Transform", [], [])
    specs.append(
        ModuleSpec(
            id="decimate.work",
            kind=k,
            inputs=ins,
            provides=provs,
            output_surface="tri",
            can_target_budget=True,
            budget_field="target_faces",
            allow_intermediate=True,
            param_grids=(
                ParamGrid("creases", "chains", ("chains", "dihedral", "none"), ("chains", "dihedral", "none"), continuous=False),
                ParamGrid("crease_weight", 0.5, (0.5, 0.0, 10.0), (0.0, 0.5, 10.0, 50.0), continuous=True),
                ParamGrid("fair", True, (True, False), (True, False), continuous=False),
                ParamGrid("min_angle_deg", 1.0, (1.0, 0.0, 3.0), (0.0, 1.0, 3.0), continuous=True),
            ),
            tier0_presets=(
                {"creases": "chains", "crease_weight": 0.5, "fair": True, "min_angle_deg": 1.0},
                {"creases": "none", "crease_weight": 0.0, "fair": True, "min_angle_deg": 0.0},
                {"creases": "dihedral", "crease_weight": 10.0, "fair": False, "min_angle_deg": 0.0},
            ),
            tier1_presets=(
                {"creases": "chains", "crease_weight": 0.5, "fair": False, "min_angle_deg": 0.0},
                {"creases": "none", "crease_weight": 0.0, "fair": True, "min_angle_deg": 3.0, "confetti_faces": 16},
            ),
        )
    )

    # 9. remesh.tri (includes FYM-D2 guarded mode, repair_input, qem_trim!)
    k, ins, provs = _slots_and_provides(
        "remesh.tri",
        "Transform",
        [SlotSpec("features", "Features", "Main", False)],
        [],
    )
    specs.append(
        ModuleSpec(
            id="remesh.tri",
            kind=k,
            inputs=ins,
            provides=provs,
            output_surface="tri",
            can_target_budget=True,
            budget_field="target_faces",
            allow_intermediate=True,
            cost="Heavy",
            param_grids=(
                ParamGrid("guarded", True, (True,), (True, False), continuous=False),
                ParamGrid("feature_angle", 35.0, (35.0, 60.0, 179.0), (25.0, 35.0, 60.0, 179.0), continuous=True),
                ParamGrid("smoothing", 0.5, (0.5, 0.25, 0.8), (0.25, 0.5, 0.8), continuous=True),
                ParamGrid("iterations", 10, (10, 5, 15), (5, 10, 15), continuous=False),
                ParamGrid("max_normal_turn_deg", 60.0, (60.0, 90.0, 45.0), (45.0, 60.0, 90.0), continuous=True),
                ParamGrid("min_angle_deg", 0.0, (0.0, 3.0, 5.0), (0.0, 3.0, 5.0), continuous=True),
            ),
            tier0_presets=(
                {
                    "guarded": True,
                    "repair_input": True,
                    "qem_trim": True,
                    "iterations": 10,
                    "feature_angle": 35.0,
                    "smoothing": 0.5,
                    "max_normal_turn_deg": 60.0,
                    "min_angle_deg": 0.0,
                },
                {
                    "guarded": True,
                    "repair_input": True,
                    "qem_trim": True,
                    "iterations": 6,
                    "feature_angle": 60.0,
                    "smoothing": 0.25,
                    "max_normal_turn_deg": 90.0,
                    "min_angle_deg": 3.0,
                },
                {
                    "guarded": True,
                    "repair_input": True,
                    "qem_trim": True,
                    "iterations": 10,
                    "feature_angle": 179.0,
                    "smoothing": 0.5,
                    "max_normal_turn_deg": 90.0,
                    "min_angle_deg": 0.0,
                },
            ),
            tier1_presets=(
                {
                    "guarded": True,
                    "repair_input": True,
                    "qem_trim": False,
                    "iterations": 10,
                    "feature_angle": 35.0,
                    "smoothing": 0.5,
                    "max_normal_turn_deg": 60.0,
                    "min_angle_deg": 5.0,
                },
                {
                    "guarded": True,
                    "repair_input": True,
                    "qem_trim": True,
                    "iterations": 15,
                    "feature_angle": 35.0,
                    "smoothing": 0.8,
                    "max_normal_turn_deg": 60.0,
                    "min_angle_deg": 3.0,
                },
                {
                    "guarded": True,
                    "repair_input": True,
                    "qem_trim": True,
                    "iterations": 5,
                    "feature_angle": 25.0,
                    "smoothing": 0.25,
                    "max_normal_turn_deg": 45.0,
                    "min_angle_deg": 0.0,
                },
            ),
            slot_overridden_params=(("Features", "feature_angle"),),
        )
    )

    # 10. quad.route_a (terminal only; outputs Poly)
    k, ins, provs = _slots_and_provides("quad.route_a", "Transform", [], [])
    specs.append(
        ModuleSpec(
            id="quad.route_a",
            kind=k,
            inputs=ins,
            provides=provs,
            output_surface="poly",
            can_target_budget=True,
            budget_field="budgets",
            is_budget_list=True,
            allow_intermediate=False,
            cost="Heavy",
            param_grids=(
                ParamGrid("mode", "quad-dominant", ("quad-dominant", "quad"), ("quad-dominant", "quad"), continuous=False),
                ParamGrid("work_mode", "s1b", ("s1b", "qem"), ("s1b", "qem"), continuous=False),
            ),
            tier0_presets=(
                {"mode": "quad-dominant", "work_mode": "s1b", "close": {"mode": "auto"}, "refit_enabled": True},
                {"mode": "quad-dominant", "work_mode": "qem", "close": {"mode": "always"}, "refit_enabled": True},
            ),
            tier1_presets=(
                {"mode": "quad", "work_mode": "s1b", "close": {"mode": "auto"}, "refit_enabled": True},
                {"mode": "quad-dominant", "work_mode": "s1b", "close": {"mode": "off"}, "refit_enabled": True},
            ),
        )
    )

    # Keep non-searchable/observer modules registered so legality checks and prior parsing recognize them
    observer_defaults: tuple[tuple[str, str], ...] = (
        ("field.cross", "Analysis"),
        ("metric.dist", "Metric"),
        ("metric.guide_check", "Metric"),
        ("metric.info", "Metric"),
        ("metric.mirror_asym", "Metric"),
        ("metric.quality", "Metric"),
    )
    for obs_id, obs_kind in observer_defaults:
        cm = cli_by_id.get(obs_id)
        if cm is not None:
            specs.append(
                ModuleSpec(
                    id=obs_id,
                    kind=str(cm.get("kind", obs_kind)),
                    inputs=tuple(
                        SlotSpec(str(s["name"]), str(s["kind"]), str(s.get("scope", "Main")), bool(s.get("required", False)))
                        for s in cm.get("inputs", [])
                    ),
                    provides=tuple(str(x) for x in cm.get("provides", [])),
                )
            )
        else:
            specs.append(ModuleSpec(id=obs_id, kind=obs_kind))

    return RegistryModel(specs)


# -------------------------------------------------------------------------------------- Action Generation & Priors


class PriorTable:
    """Prefix-conditioned action ordering extracted from hand-written recipes."""

    def __init__(self) -> None:
        # Maps prefix_hash -> list of (Action, source_name) in priority order
        self._by_prefix: dict[str, list[tuple[Action, str]]] = {}
        self.hand_prefixes: list[tuple[str, RecipePrefix]] = []

    def add_recipe_prefix(self, name: str, prefix: RecipePrefix) -> None:
        self.hand_prefixes.append((name, prefix))
        cur = RecipePrefix()
        if prefix.load_weld != DEFAULT_WELD:
            w_act = Action(kind="set_weld", weld=prefix.load_weld, tier=0, prior_tag=f"prior:{name}")
            self._push(cur, w_act, name)
            cur = cur.apply(w_act)
        for st in prefix.steps:
            p_act = Action(
                kind=st.kind,
                module=st.module,
                params=st.params,
                target_mode=st.target_mode,
                weld=st.weld,
                tier=0,
                prior_tag=f"prior:{name}",
            )
            self._push(cur, p_act, name)
            cur = cur.apply(p_act)

    def _push(self, prefix: RecipePrefix, action: Action, name: str) -> None:
        h = prefix.prefix_hash()
        lst = self._by_prefix.setdefault(h, [])
        ak = action.key()
        if not any(a.key() == ak for a, _ in lst):
            lst.append((action, name))

    def actions_for(self, prefix: RecipePrefix) -> list[Action]:
        return [a for a, _ in self._by_prefix.get(prefix.prefix_hash(), [])]


def recipe_dict_to_prefix(
    recipe: Mapping[str, Any],
    registry: RegistryModel,
    *,
    budget_tris: int | None = None,
) -> RecipePrefix | None:
    """Convert a `recipe: 1` JSON dict into a `RecipePrefix` if all its non-metric steps are in `registry`."""
    steps_raw = recipe.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        return None
    load_weld_dict = (recipe.get("load") or {}).get("weld") or {"mode": "exact"}
    load_weld = freeze_dict(load_weld_dict)

    actions: list[Action] = []
    saw_budget = False
    for st in steps_raw:
        if st.get("do") != "run":
            continue
        mod_id = str(st.get("module", ""))
        spec = registry.get(mod_id)
        if spec is None:
            return None
        if spec.kind == "Metric":
            continue  # Pure observer; scoring is done via bench-score
        if spec.kind not in EXECUTABLE_KINDS:
            return None
        params_raw = dict(st.get("params") or {})
        target_mode = "none"
        if spec.can_target_budget and spec.budget_field:
            bf = spec.budget_field
            bval = params_raw.pop(bf, None)
            if saw_budget:
                target_mode = "polish"
            elif budget_tris and isinstance(bval, (int, float)) and bval >= 1.5 * budget_tris:
                target_mode = "intermediate_2x"
            else:
                target_mode = "budget"
                saw_budget = True
        act = Action(
            kind="step",
            module=mod_id,
            params=freeze_dict(params_raw),
            target_mode=target_mode,
            tier=0,
        )
        actions.append(act)

    if not actions:
        return None
    # Strip trailing analyses that have no consumer step after them (e.g. R09/R15 trailing features.dihedral)
    while actions and registry.modules[actions[-1].module].kind == "Analysis":
        actions.pop()
    if not actions:
        return None

    prefix = RecipePrefix(load_weld=load_weld, steps=tuple(actions))
    sim = registry.simulate(prefix)
    if not sim.valid or not sim.is_terminal_ready:
        return None
    return prefix


def load_hand_priors_from_repo(
    registry: RegistryModel,
    *,
    repo_root: Path,
    include_git_branches: bool = True,
    max_quad_budget: int | None = None,
    budget_tris: int | None = None,
) -> tuple[PriorTable, list[tuple[str, str, dict[str, Any], RecipePrefix]]]:
    """Load compatible hand recipes (builtins + recipes/game + recipes/spec) into a PriorTable and list.

    Returns `(prior_table, [(source_group, recipe_id, raw_recipe_dict, prefix), ...])`.
    """
    table = PriorTable()
    loaded: list[tuple[str, str, dict[str, Any], RecipePrefix]] = []
    seen_hashes: set[str] = set()

    def _register(group: str, rid: str, doc: dict[str, Any]) -> None:
        pref = recipe_dict_to_prefix(doc, registry, budget_tris=budget_tris)
        if pref is None:
            return
        if max_quad_budget is not None and budget_tris is not None and budget_tris > max_quad_budget:
            if any(s.module == "quad.route_a" for s in pref.steps):
                return
        h = pref.prefix_hash()
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        table.add_recipe_prefix(rid, pref)
        loaded.append((group, rid, doc, pref))

    # 1. Core budgeted builtins (always available on main)
    builtins: list[tuple[str, dict[str, Any]]] = [
        (
            "builtin:decimate",
            {
                "recipe": 1,
                "id": "builtin-decimate",
                "load": {"weld": {"mode": "exact"}},
                "steps": [{"do": "run", "id": "dec", "module": "decimate.qem", "params": {"target_faces": "$budget.tris"}}],
            },
        ),
        (
            "builtin:decimate-vis",
            {
                "recipe": 1,
                "id": "builtin-decimate-vis",
                "load": {"weld": {"mode": "exact"}},
                "steps": [
                    {"do": "run", "id": "vis", "module": "analysis.visibility", "params": {"dirs": 64}},
                    {
                        "do": "run",
                        "id": "dec",
                        "module": "decimate.qem_vis",
                        "params": {"target_faces": "$budget.tris"},
                        "inputs": {"vis": "vis"},
                    },
                ],
            },
        ),
        (
            "builtin:remesh-budget",
            {
                "recipe": 1,
                "id": "builtin-remesh-budget",
                "load": {"weld": {"mode": "exact"}},
                "steps": [
                    {
                        "do": "run",
                        "id": "remesh",
                        "module": "remesh.tri",
                        # Same params as the CLI builtin (crates/fymesher-core/recipes/remesh_budget.json).
                        "params": {
                            "target_faces": "$budget.tris",
                            "iterations": 8,
                            "feature_angle": 40.0,
                            "features": "dihedral",
                            "budget_iterations": 5,
                            "guarded": True,
                            "smoothing": 0.5,
                            "max_normal_turn_deg": 60.0,
                            "min_angle_deg": 5.0,
                            "repair_input": True,
                            "qem_trim": True,
                        },
                    }
                ],
            },
        ),
        (
            "builtin:work",
            {
                "recipe": 1,
                "id": "builtin-work",
                "load": {"weld": {"mode": "exact"}},
                "steps": [{"do": "run", "id": "work", "module": "decimate.work", "params": {"target_faces": "$budget.tris"}}],
            },
        ),
        (
            "builtin:remesh-quad-dominant",
            {
                "recipe": 1,
                "id": "builtin-remesh-quad-dominant",
                "load": {"weld": {"mode": "exact"}},
                "steps": [
                    {
                        "do": "run",
                        "id": "quad",
                        "module": "quad.route_a",
                        "params": {"budgets": ["$budget.tris"], "mode": "quad-dominant"},
                    }
                ],
            },
        ),
    ]
    for rid, doc in builtins:
        _register("builtin", rid, doc)

    # 2. Local recipes/{game,spec} if present in worktree, else read-only from the main branch
    sources: list[tuple[str, str, str]] = [
        ("game", "recipes/game", "main"),
        ("spec", "recipes/spec", "main"),
    ]
    for group, rel_dir, branch in sources:
        local_dir = repo_root / rel_dir
        if local_dir.is_dir():
            for p in sorted(local_dir.glob("*.json")):
                if p.name == "routing_v0.json":
                    continue
                try:
                    doc = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                _register(group, f"{group}:{p.stem}", doc)
        elif include_git_branches:
            try:
                files = subprocess.check_output(
                    ["git", "ls-tree", "-r", "--name-only", branch, "--", rel_dir],
                    cwd=str(repo_root),
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).splitlines()
            except subprocess.CalledProcessError:
                files = []
            for f in sorted(files):
                if not f.endswith(".json") or f.endswith("routing_v0.json"):
                    continue
                try:
                    raw = subprocess.check_output(
                        ["git", "show", f"{branch}:{f}"],
                        cwd=str(repo_root),
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    doc = json.loads(raw)
                except (subprocess.CalledProcessError, ValueError):
                    continue
                _register(group, f"{group}:{Path(f).stem}", doc)

    return table, loaded


def generate_local_param_neighbors(
    registry: RegistryModel,
    action: Action,
    prefix: RecipePrefix,
    *,
    max_depth: int = 6,
) -> list[Action]:
    """Generate 1-parameter continuous neighbours (±1 grid step inside bounds) around a promising action."""
    if action.kind != "step":
        return []
    spec = registry.get(action.module)
    if spec is None or not spec.param_grids:
        return []
    st = registry.simulate(prefix)
    overridden = {pname for skind, pname in spec.slot_overridden_params if skind in st.live_analyses}
    base_params = action.params_dict()
    neighbors: list[Action] = []
    seen = {action.key()}

    for grid in spec.param_grids:
        if grid.name in overridden:
            continue
        cur_val = base_params.get(grid.name, grid.default)
        vals = list(grid.all_values)
        if cur_val in vals:
            idx = vals.index(cur_val)
            cand_indices = [i for i in (idx - 1, idx + 1) if 0 <= i < len(vals)]
        else:
            cand_indices = list(range(len(vals)))
        for ci in cand_indices:
            new_p = dict(base_params)
            new_p[grid.name] = vals[ci]
            # Maintain vis_low < vis_high invariant for decimate.qem_vis
            if action.module == "decimate.qem_vis":
                vl = float(new_p.get("vis_low", 0.02))
                vh = float(new_p.get("vis_high", 0.25))
                if vl >= vh:
                    continue
            cand = Action(
                kind="step",
                module=action.module,
                params=freeze_dict(new_p),
                target_mode=action.target_mode,
                tier=1,
            )
            ok, _ = registry.is_action_legal(prefix, cand, max_depth=max_depth)
            if ok and cand.key() not in seen:
                seen.add(cand.key())
                neighbors.append(cand)
    return neighbors


def legal_actions(
    registry: RegistryModel,
    prefix: RecipePrefix,
    *,
    priors: PriorTable | None = None,
    max_depth: int = 6,
    allow_intermediate: bool = True,
    allow_polish: bool = True,
    allow_quad: bool = True,
) -> tuple[list[Action], list[Action]]:
    """Return `(tier0_actions, tier1_actions)` legal from `prefix`, deduplicated with priors ordered first."""
    st = registry.simulate(prefix)
    if not st.valid or st.surface != "tri" or prefix.depth >= max_depth:
        return [], []

    tier0: list[Action] = []
    tier1: list[Action] = []
    seen: set[tuple[Any, ...]] = set()

    def _add(act: Action, bucket: list[Action]) -> None:
        if not allow_quad and act.module == "quad.route_a":
            return
        ok, _ = registry.is_action_legal(prefix, act, max_depth=max_depth, allow_polish=allow_polish)
        if not ok:
            return
        k = act.key()
        if k in seen:
            return
        seen.add(k)
        bucket.append(act)

    # 1. Hand-recipe priors FIRST in tier0, interleaved round-robin across (kind, module, target_mode)
    #    families so initial exploration covers every structural family before redundant param variants.
    if priors is not None:
        raw_priors = priors.actions_for(prefix)
        fam_buckets: list[list[Action]] = []
        fam_idx: dict[tuple[str, str, str], int] = {}
        for pa in raw_priors:
            fk = (pa.kind, pa.module, pa.target_mode)
            if fk not in fam_idx:
                fam_idx[fk] = len(fam_buckets)
                fam_buckets.append([])
            fam_buckets[fam_idx[fk]].append(pa)
        # Round-robin: first 2 variants per family go into tier0; extra variants go into tier1 (progressive widening)
        max_len = max((len(b) for b in fam_buckets), default=0)
        for slot_i in range(max_len):
            for b in fam_buckets:
                if slot_i < len(b):
                    _add(b[slot_i], tier0 if slot_i < 2 else tier1)

    # 2. Root-level weld variants (tier0 so search can immediately branch into tol/raw)
    if prefix.depth == 0 and prefix.load_weld == DEFAULT_WELD:
        for w in registry.weld_options:
            _add(Action(kind="set_weld", weld=w, tier=0), tier0)

    # 3. Module presets (tier0 = default + 2 neighbours; tier1 = extended discretized grid)
    for mod_id in registry.module_order:
        spec = registry.modules[mod_id]
        if spec.kind not in EXECUTABLE_KINDS:
            continue
        if not allow_quad and mod_id == "quad.route_a":
            continue

        overridden = {pname for skind, pname in spec.slot_overridden_params if skind in st.live_analyses}

        def _clean_preset(p: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
            if not overridden:
                return freeze_dict(p)
            return freeze_dict({k: v for k, v in p.items() if k not in overridden})

        if spec.can_target_budget:
            # Budget target (terminal-ready)
            if st.last_target_level < 3:
                for p in spec.tier0_presets or ({},):
                    _add(Action(kind="step", module=mod_id, params=_clean_preset(p), target_mode="budget", tier=0), tier0)
                for p in spec.tier1_presets:
                    _add(Action(kind="step", module=mod_id, params=_clean_preset(p), target_mode="budget", tier=1), tier1)
            # Optional post-budget polish (1 step max; e.g. QEM -> guarded remesh or guarded remesh -> QEM)
            elif allow_polish and st.last_target_level == 3 and spec.output_surface != "poly":
                for p in (spec.tier0_presets or ({},))[:2]:
                    _add(Action(kind="step", module=mod_id, params=_clean_preset(p), target_mode="polish", tier=1), tier1)

            # Intermediate stepped reduction (2x, 4x) for multi-stage recipes
            if allow_intermediate and spec.allow_intermediate and prefix.depth < max_depth - 1 and st.last_target_level < 2:
                # 2x intermediate from default + 1 neighbour in tier0/tier1
                t0_int = (spec.tier0_presets or ({},))[:2]
                for idx_p, p in enumerate(t0_int):
                    bkt = tier0 if idx_p == 0 else tier1
                    _add(
                        Action(
                            kind="step",
                            module=mod_id,
                            params=_clean_preset(p),
                            target_mode="intermediate_2x",
                            tier=0 if idx_p == 0 else 1,
                        ),
                        bkt,
                    )
                if st.last_target_level == 0 and prefix.depth < max_depth - 2:
                    p0 = (spec.tier0_presets or ({},))[0]
                    _add(
                        Action(
                            kind="step",
                            module=mod_id,
                            params=_clean_preset(p0),
                            target_mode="intermediate_4x",
                            tier=1,
                        ),
                        tier1,
                    )
        else:
            for p in spec.tier0_presets or ({},):
                _add(Action(kind="step", module=mod_id, params=_clean_preset(p), target_mode="none", tier=0), tier0)
            for p in spec.tier1_presets:
                _add(Action(kind="step", module=mod_id, params=_clean_preset(p), target_mode="none", tier=1), tier1)

    return tier0, tier1


def default_completion_actions(
    registry: RegistryModel,
    prefix: RecipePrefix,
    *,
    priors: PriorTable | None = None,
    max_depth: int = 6,
    allow_quad: bool = True,
) -> list[Action]:
    """Pick a fast, deterministic legal completion sequence from a non-terminal prefix to a terminal budget mesh."""
    cur = prefix
    added: list[Action] = []
    while cur.depth < max_depth:
        st = registry.simulate(cur)
        if not st.valid:
            return []
        if st.is_terminal_ready:
            return added
        t0, t1 = legal_actions(
            registry,
            cur,
            priors=priors,
            max_depth=max_depth,
            allow_intermediate=False,
            allow_polish=False,
            allow_quad=allow_quad,
        )
        all_acts = t0 + t1
        # Prefer a direct budget-targeting transform that consumes any live analysis!
        live = set(st.live_analyses.keys())
        budget_acts = [a for a in all_acts if a.kind == "step" and a.target_mode == "budget"]
        if budget_acts:
            # Score by: (consumes live analysis, is prior, fast Light cost)
            def _rank(a: Action) -> tuple[int, int, int]:
                sp = registry.modules[a.module]
                consumes = sum(1 for sl in sp.inputs if sl.kind in live)
                is_prior = 1 if a.prior_tag else 0
                is_light = 1 if sp.cost == "Light" else 0
                return (consumes, is_prior, is_light)

            budget_acts.sort(key=_rank, reverse=True)
            chosen = budget_acts[0]
        elif all_acts:
            # Need an analysis first (e.g. Visibility or PrepInfo) to unlock a budget-targeting transform
            needed_kinds: set[str] = set()
            for m in registry.modules.values():
                if m.can_target_budget:
                    for sl in m.inputs:
                        if sl.required and sl.kind not in live:
                            needed_kinds.add(sl.kind)
            analysis_acts = [
                a
                for a in all_acts
                if a.kind == "step"
                and registry.modules[a.module].kind == "Analysis"
                and any(p in needed_kinds for p in registry.modules[a.module].provides)
            ]
            if analysis_acts:
                chosen = analysis_acts[0]
            else:
                step_acts = [a for a in all_acts if a.kind == "step" and registry.modules[a.module].kind == "Analysis"]
                if not step_acts:
                    step_acts = [a for a in all_acts if a.kind == "step"]
                if not step_acts:
                    return []
                chosen = step_acts[0]
        else:
            return []
        cur = cur.apply(chosen)
        added.append(chosen)
    st = registry.simulate(cur)
    return added if (st.valid and st.is_terminal_ready) else []
