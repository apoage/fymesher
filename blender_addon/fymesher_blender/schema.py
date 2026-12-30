"""Pure-Python schema loader, parameter-bound parser, topological sorter, and recipe <-> node graph IR
for `fymesher_blender` (no bpy import).

Reads `fymesher modules --json` and `fymesher recipes --json` live from the CLI when available, with a
bundled `modules_snapshot.json` fallback so registration works even before `FYMESHER_BIN` is configured.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import mesh_bridge

SNAPSHOT_PATH = Path(__file__).resolve().parent / "modules_snapshot.json"

INT32_MAX = 2_147_483_647
INT32_MIN = -2_147_483_647

SOCKET_KIND_MAP: dict[str, str] = {
    "Surface": "FymSocketSurface",
    "Visibility": "FymSocketVisibility",
    "Features": "FymSocketFeatures",
    "CrossField": "FymSocketCrossField",
    "Guides": "FymSocketGuides",
    "Measures": "FymSocketMeasures",
    "Report": "FymSocketReport",
}

SOCKET_COLORS: dict[str, tuple[float, float, float, float]] = {
    "FymSocketSurface": (0.15, 0.85, 0.55, 1.0),
    "FymSocketVisibility": (0.95, 0.65, 0.15, 1.0),
    "FymSocketFeatures": (0.95, 0.25, 0.30, 1.0),
    "FymSocketCrossField": (0.65, 0.35, 0.95, 1.0),
    "FymSocketGuides": (0.20, 0.75, 0.95, 1.0),
    "FymSocketMeasures": (0.90, 0.85, 0.25, 1.0),
    "FymSocketReport": (0.65, 0.65, 0.65, 1.0),
}

_MODULES_CACHE: dict[str, dict[str, Any]] = {}
_RECIPES_CACHE: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Live schema loading from `fymesher modules --json` / `fymesher recipes --json`


def clear_schema_cache() -> None:
    _MODULES_CACHE.clear()
    _RECIPES_CACHE.clear()


def load_modules_spec(
    cli_exe: str | None = None,
    *,
    timeout_s: float = 30.0,
    allow_snapshot: bool = True,
) -> dict[str, Any]:
    """Load the module catalogue from `fymesher modules --json` (cached per CLI path), falling back to the
    bundled snapshot only when no CLI is found and `allow_snapshot` is True."""
    exe = cli_exe or mesh_bridge.find_cli()
    if exe:
        if exe not in _MODULES_CACHE:
            res = mesh_bridge.run_cli(["modules", "--json"], timeout_s=timeout_s, exe=exe)
            data = json.loads(res.stdout)
            data["_source"] = f"cli:{exe}"
            _MODULES_CACHE[exe] = data
        return _MODULES_CACHE[exe]
    if allow_snapshot and SNAPSHOT_PATH.is_file():
        key = "__snapshot__"
        if key not in _MODULES_CACHE:
            data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
            data["_source"] = f"snapshot:{SNAPSHOT_PATH.name}"
            _MODULES_CACHE[key] = data
        return _MODULES_CACHE[key]
    raise RuntimeError("fymesher CLI not found and no bundled modules_snapshot.json available")


def load_recipes_spec(cli_exe: str | None = None, *, timeout_s: float = 30.0) -> dict[str, Any]:
    """Load all embedded builtin recipes from `fymesher recipes --json`."""
    exe = cli_exe or mesh_bridge.find_cli()
    if not exe:
        raise RuntimeError("fymesher CLI not found (set FYMESHER_BIN or put `fymesher` on PATH)")
    if exe not in _RECIPES_CACHE:
        res = mesh_bridge.run_cli(["recipes", "--json"], timeout_s=timeout_s, exe=exe)
        _RECIPES_CACHE[exe] = json.loads(res.stdout)
    return _RECIPES_CACHE[exe]


def modules_by_id(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["id"]: m for m in spec.get("modules", [])}


def module_bl_idname(mod_id: str) -> str:
    """Deterministic Blender `bl_idname` for a fymesher module ID (e.g. `analysis.visibility` -> `FymNode_analysis_visibility`)."""
    clean = re.sub(r"[^A-Za-z0-9_]", "_", mod_id)
    return f"FymNode_{clean}"


def param_prop_name(param_name: str) -> str:
    """Blender RNA property name for a module parameter (prefixed to avoid collisions with bpy.types.Node attrs)."""
    return "p_" + re.sub(r"[^A-Za-z0-9_]", "_", param_name)


# ---------------------------------------------------------------------------------------------------------------------
# Parameter schema & bounds parsing from `modules --json`


_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE_INC = re.compile(rf"({_NUM})\s*\.\.=\s*({_NUM})")
_RANGE_BRACKET = re.compile(rf"([\[(])\s*({_NUM})\s*,\s*({_NUM})\s*([\])])")
_GE = re.compile(rf">=\s*({_NUM})")
_GT = re.compile(rf"(?<![<>!])>\s*({_NUM})")
_LE = re.compile(rf"<=\s*({_NUM})")
_ENUM_LIST = re.compile(r":\s*([a-z0-9_-]+(?:\s*\|\s*[a-z0-9_-]+)+)", re.IGNORECASE)


def _parse_num(s: str) -> float:
    return float(s)


def parse_bounds(doc: str, kind: str) -> tuple[float | int | None, float | int | None]:
    """Extract numeric (min, max) bounds from a `ParamDoc.doc` string."""
    lo: float | None = None
    hi: float | None = None
    m = _RANGE_INC.search(doc)
    if m:
        lo, hi = _parse_num(m.group(1)), _parse_num(m.group(2))
    else:
        mb = _RANGE_BRACKET.search(doc)
        if mb:
            lo = _parse_num(mb.group(2))
            hi = _parse_num(mb.group(3))
        else:
            mge = _GE.search(doc)
            if mge:
                lo = _parse_num(mge.group(1))
            else:
                mgt = _GT.search(doc)
                if mgt:
                    v = _parse_num(mgt.group(1))
                    lo = (v + 1) if kind == "int" else (v if v > 0 else 1e-9)
            mle = _LE.search(doc)
            if mle:
                hi = _parse_num(mle.group(1))

    if kind == "int":
        lo_i = max(0, int(lo)) if lo is not None else 0
        hi_i = min(INT32_MAX, int(hi)) if hi is not None else INT32_MAX
        if lo_i > hi_i:
            lo_i, hi_i = 0, INT32_MAX
        return lo_i, hi_i
    return lo, hi


def parse_param_spec(pdoc: dict[str, Any]) -> dict[str, Any]:
    """Convert one `ParamDoc` entry `{name, ty, default, doc}` into a typed Blender property specification."""
    name = str(pdoc["name"])
    ty = str(pdoc["ty"])
    doc = str(pdoc.get("doc", ""))
    raw_def = str(pdoc.get("default", "null"))

    def _json_def() -> Any:
        try:
            return json.loads(raw_def)
        except json.JSONDecodeError:
            return None

    if ty == "bool":
        val = bool(_json_def())
        return {"name": name, "prop_name": param_prop_name(name), "kind": "bool", "ty": ty, "default": val,
                "min": None, "max": None, "enum_items": None, "doc": doc, "raw_default": raw_def}

    if ty in ("usize", "u64", "isize", "i64", "u32", "i32"):
        val = _json_def()
        ival = int(val) if isinstance(val, (int, float)) else 0
        lo, hi = parse_bounds(doc, "int")
        if ty.startswith("i"):
            lo = INT32_MIN if lo == 0 and ">=" not in doc and "..=" not in doc else lo
        if ival < INT32_MIN or ival > INT32_MAX:
            # Overflow for Blender 32-bit IntProperty -> keep exact JSON string
            return {"name": name, "prop_name": param_prop_name(name), "kind": "json", "ty": ty,
                    "default": raw_def, "min": None, "max": None, "enum_items": None, "doc": doc, "raw_default": raw_def}
        if lo is not None and ival < lo:
            lo = ival
        if hi is not None and ival > hi:
            hi = ival
        return {"name": name, "prop_name": param_prop_name(name), "kind": "int", "ty": ty, "default": ival,
                "min": lo, "max": hi, "enum_items": None, "doc": doc, "raw_default": raw_def}

    if ty in ("f64", "f32"):
        val = _json_def()
        fval = float(val) if isinstance(val, (int, float)) else 0.0
        lo, hi = parse_bounds(doc, "float")
        if lo is not None and fval < lo:
            lo = fval
        if hi is not None and fval > hi:
            hi = fval
        return {"name": name, "prop_name": param_prop_name(name), "kind": "float", "ty": ty, "default": fval,
                "min": lo, "max": hi, "enum_items": None, "doc": doc, "raw_default": raw_def}

    if ty == "QuadMode":
        sval = str(_json_def() or "quad-dominant")
        items = [("quad", "quad", "All-quad output"), ("quad-dominant", "quad-dominant", "Quad-dominant output")]
        return {"name": name, "prop_name": param_prop_name(name), "kind": "enum", "ty": ty, "default": sval,
                "min": None, "max": None, "enum_items": items, "doc": doc, "raw_default": raw_def}

    if ty == "str":
        sval = str(_json_def() or "")
        me = _ENUM_LIST.search(doc)
        if me:
            opts = [o.strip() for o in me.group(1).split("|") if o.strip()]
            if sval and sval not in opts:
                opts.append(sval)
            items = [(o, o, "") for o in opts]
            return {"name": name, "prop_name": param_prop_name(name), "kind": "enum", "ty": ty,
                    "default": sval or opts[0], "min": None, "max": None, "enum_items": items,
                    "doc": doc, "raw_default": raw_def}
        return {"name": name, "prop_name": param_prop_name(name), "kind": "string", "ty": ty, "default": sval,
                "min": None, "max": None, "enum_items": None, "doc": doc, "raw_default": raw_def}

    # Complex / Option<T> / Vec<T> / struct params -> JSON string property (preserves null, $budget.tris, arrays, objects)
    jdef = "" if raw_def in ("null", "{...}") else raw_def
    return {"name": name, "prop_name": param_prop_name(name), "kind": "json", "ty": ty, "default": jdef,
            "min": None, "max": None, "enum_items": None, "doc": doc, "raw_default": raw_def}


def module_param_specs(mod: dict[str, Any]) -> list[dict[str, Any]]:
    return [parse_param_spec(p) for p in mod.get("params", [])]


# ---------------------------------------------------------------------------------------------------------------------
# Recipe normalisation, Graph IR <-> Recipe JSON round trip, topological sort, caching


def normalize_recipe(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalise a recipe dict (from `fymesher recipes --json` or a `.json` file) into canonical `"recipe": 1` form."""
    load_in = raw.get("load")
    if load_in is None:
        load = {"provenance": "unknown", "weld": {"mode": "exact"}}
    else:
        weld_in = load_in.get("weld", {"mode": "exact"})
        weld: dict[str, Any] = {"mode": weld_in.get("mode", "exact")}
        if "tol" in weld_in and weld_in["tol"] is not None:
            weld["tol"] = float(weld_in["tol"])
        load = {"provenance": load_in.get("provenance", "unknown"), "weld": weld}

    budget_in = raw.get("budget")
    if budget_in is None:
        budget = None
    else:
        budget = {
            "lods": budget_in.get("lods"),
            "screen": budget_in.get("screen"),
            "tolerance": float(budget_in.get("tolerance", 1.02)),
            "tris": budget_in.get("tris"),
        }

    steps: list[dict[str, Any]] = []
    for st in raw.get("steps", []):
        do = st.get("do")
        if do == "run":
            steps.append({
                "do": "run",
                "id": st["id"],
                "module": st["module"],
                "params": st.get("params", None),
                "inputs": dict(sorted((st.get("inputs") or {}).items())),
                "ref": st.get("ref", None),
                "when": st.get("when", None),
            })
        elif do == "save":
            entry: dict[str, Any] = {
                "do": "save",
                "path": st["path"],
                "what": st.get("what", None),
                "writer": st.get("writer", None),
            }
            if st.get("id") is not None:
                entry["id"] = st["id"]
            else:
                entry["id"] = None
            steps.append(entry)
        else:
            steps.append(dict(st))

    return {
        "recipe": int(raw.get("recipe", 1)),
        "id": str(raw["id"]),
        "doc": str(raw.get("doc", "")),
        "budget": budget,
        "load": load,
        "steps": steps,
    }


def _slot_kind_for_module_input(mod: dict[str, Any], slot_name: str) -> str:
    for inp in mod.get("inputs", []):
        if inp["name"] == slot_name:
            return str(inp["kind"])
    return "Surface"


def _step_has_two_mesh_candidate(mod_id: str) -> bool:
    return mod_id in ("metric.dist", "metric.quality", "metric.guide_check")


def recipe_to_graph(raw_recipe: dict[str, Any], mod_map: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Convert a `"recipe": 1` dict into the canonical Graph IR used by `FymesherNodeTree`."""
    rec = normalize_recipe(raw_recipe)
    nodes: list[dict[str, Any]] = []
    links: list[dict[str, str]] = []

    nodes.append({
        "id": "__input__",
        "kind": "INPUT",
        "step_order": -1,
    })

    last_run_id = "__input__"
    save_idx = 0
    for idx, st in enumerate(rec["steps"]):
        do = st["do"]
        if do == "run":
            sid = str(st["id"])
            mod_id = str(st["module"])
            if mod_id not in mod_map:
                raise ValueError(f"unknown module '{mod_id}' in step '{sid}'")
            mod = mod_map[mod_id]
            nodes.append({
                "id": sid,
                "kind": "MODULE",
                "step_id": sid,
                "module": mod_id,
                "params": st.get("params", None),
                "ref": st.get("ref", None),
                "when": st.get("when", None),
                "step_order": idx,
            })
            # Surface chain link
            links.append({
                "from_node": last_run_id,
                "from_socket": "Surface",
                "to_node": sid,
                "to_socket": "Surface",
            })
            if _step_has_two_mesh_candidate(mod_id):
                links.append({
                    "from_node": "__input__",
                    "from_socket": "Candidate",
                    "to_node": sid,
                    "to_socket": "Candidate",
                })
            # Explicit typed Analysis slot links
            for slot_name, prod_id in sorted((st.get("inputs") or {}).items()):
                skind = _slot_kind_for_module_input(mod, slot_name)
                links.append({
                    "from_node": str(prod_id),
                    "from_socket": skind,
                    "to_node": sid,
                    "to_socket": slot_name,
                })
            last_run_id = sid
        elif do == "save":
            oid = f"__save_{save_idx}__"
            save_idx += 1
            nodes.append({
                "id": oid,
                "kind": "OUTPUT",
                "step_id": st.get("id"),
                "save_path": st["path"],
                "save_what": st.get("what"),
                "save_writer": st.get("writer"),
                "step_order": idx,
            })
            links.append({
                "from_node": last_run_id,
                "from_socket": "Surface",
                "to_node": oid,
                "to_socket": "Surface",
            })
        else:
            raise ValueError(f"unsupported step kind '{do}' in recipe '{rec['id']}'")

    return {
        "recipe": rec["recipe"],
        "id": rec["id"],
        "doc": rec["doc"],
        "budget": rec["budget"],
        "load": rec["load"],
        "nodes": nodes,
        "links": links,
    }


def topo_sort_graph(nodes: Sequence[dict[str, Any]], links: Sequence[dict[str, str]]) -> list[str]:
    """Deterministic Kahn topological sort over node IDs. Raises ValueError on cycle."""
    node_map = {n["id"]: n for n in nodes}
    indeg: dict[str, int] = {nid: 0 for nid in node_map}
    out_edges: dict[str, list[str]] = {nid: [] for nid in node_map}
    seen_pairs: set[tuple[str, str]] = set()
    for lk in links:
        u, v = lk["from_node"], lk["to_node"]
        if u not in node_map or v not in node_map:
            continue
        if (u, v) in seen_pairs:
            continue
        seen_pairs.add((u, v))
        out_edges[u].append(v)
        indeg[v] += 1

    def _sort_key(nid: str) -> tuple[int, int, str]:
        n = node_map[nid]
        kord = {"INPUT": 0, "MODULE": 1, "OUTPUT": 2}.get(n.get("kind", "MODULE"), 1)
        return (int(n.get("step_order", 10_000)), kord, nid)

    ready = sorted((nid for nid, d in indeg.items() if d == 0), key=_sort_key)
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in out_edges[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=_sort_key)

    if len(order) != len(node_map):
        remaining = sorted(nid for nid, d in indeg.items() if d > 0)
        raise ValueError(f"cycle detected in node graph involving: {', '.join(remaining)}")
    return order


def graph_to_recipe(graph: dict[str, Any], mod_map: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Convert Graph IR back into canonical `"recipe": 1` JSON dict (round-trip equal with `recipe_to_graph`)."""
    nodes = graph.get("nodes", [])
    links = graph.get("links", [])
    node_map = {n["id"]: n for n in nodes}
    order = topo_sort_graph(nodes, links)

    # Map (to_node, to_socket) -> from_node
    incoming: dict[tuple[str, str], str] = {}
    for lk in links:
        incoming[(lk["to_node"], lk["to_socket"])] = lk["from_node"]

    # Map node_id -> step_id for MODULE nodes
    node_step_id = {n["id"]: str(n.get("step_id") or n["id"]) for n in nodes if n.get("kind") == "MODULE"}

    steps: list[dict[str, Any]] = []
    for nid in order:
        n = node_map[nid]
        kind = n.get("kind")
        if kind == "MODULE":
            mod_id = str(n["module"])
            if mod_id not in mod_map:
                raise ValueError(f"unknown module '{mod_id}' on node '{nid}'")
            mod = mod_map[mod_id]
            inputs_map: dict[str, str] = {}
            for inp in mod.get("inputs", []):
                sname = inp["name"]
                src = incoming.get((nid, sname))
                if src is not None and src in node_step_id:
                    inputs_map[sname] = node_step_id[src]
            # Also capture any extra non-Surface/non-Candidate input links
            for (to_n, to_s), src in incoming.items():
                if to_n == nid and to_s not in ("Surface", "Candidate") and to_s not in inputs_map:
                    if src in node_step_id:
                        inputs_map[to_s] = node_step_id[src]
            steps.append({
                "do": "run",
                "id": node_step_id[nid],
                "module": mod_id,
                "params": n.get("params", None),
                "inputs": dict(sorted(inputs_map.items())),
                "ref": n.get("ref", None),
                "when": n.get("when", None),
            })
        elif kind == "OUTPUT":
            steps.append({
                "do": "save",
                "id": n.get("step_id", None),
                "path": str(n.get("save_path") or "out.glb"),
                "what": n.get("save_what", None),
                "writer": n.get("save_writer", None),
            })

    return normalize_recipe({
        "recipe": graph.get("recipe", 1),
        "id": graph.get("id") or "custom",
        "doc": graph.get("doc") or "",
        "budget": graph.get("budget"),
        "load": graph.get("load"),
        "steps": steps,
    })


def ancestors_of(target_ids: Sequence[str], links: Sequence[dict[str, str]]) -> set[str]:
    """Return the set of node IDs consisting of `target_ids` and all their upstream ancestors."""
    rev: dict[str, list[str]] = {}
    for lk in links:
        rev.setdefault(lk["to_node"], []).append(lk["from_node"])
    keep: set[str] = set(target_ids)
    q = deque(target_ids)
    while q:
        cur = q.popleft()
        for prev in rev.get(cur, ()):
            if prev not in keep:
                keep.add(prev)
                q.append(prev)
    return keep


def compute_node_cache_keys(
    graph: dict[str, Any],
    input_mesh_hash: str,
    candidate_mesh_hash: str = "",
) -> dict[str, str]:
    """Compute a deterministic SHA-256 cache key per node in topological order."""
    nodes = graph.get("nodes", [])
    links = graph.get("links", [])
    node_map = {n["id"]: n for n in nodes}
    order = topo_sort_graph(nodes, links)
    inc_by_node: dict[str, list[tuple[str, str, str]]] = {n["id"]: [] for n in nodes}
    for lk in links:
        if lk["to_node"] in inc_by_node and lk["from_node"] in node_map:
            inc_by_node[lk["to_node"]].append((lk["to_socket"], lk["from_node"], lk["from_socket"]))

    keys: dict[str, str] = {}
    shared_meta = json.dumps({"load": graph.get("load"), "budget": graph.get("budget")}, sort_keys=True)
    for nid in order:
        n = node_map[nid]
        h = hashlib.sha256()
        h.update(shared_meta.encode("utf-8"))
        kind = n.get("kind")
        if kind == "INPUT":
            h.update(f"INPUT|{input_mesh_hash}|{candidate_mesh_hash}".encode("utf-8"))
        elif kind == "MODULE":
            up = [(ts, keys[fn], fs) for ts, fn, fs in sorted(inc_by_node[nid])]
            payload = {
                "kind": "MODULE",
                "module": n["module"],
                "step_id": n.get("step_id"),
                "params": n.get("params"),
                "ref": n.get("ref"),
                "upstream": up,
            }
            h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
        else:
            up = [(ts, keys[fn], fs) for ts, fn, fs in sorted(inc_by_node[nid])]
            payload = {
                "kind": "OUTPUT",
                "save_path": n.get("save_path"),
                "save_what": n.get("save_what"),
                "save_writer": n.get("save_writer"),
                "upstream": up,
            }
            h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
        keys[nid] = h.hexdigest()[:24]
    return keys


def build_execution_recipe(
    graph: dict[str, Any],
    target_node_id: str,
    mod_map: Mapping[str, dict[str, Any]],
    *,
    save_analysis_sidecars: bool = True,
    fallback_surface_path: str = "__fym_surface.obj",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a runnable `"recipe": 1` JSON dict for executing `graph` up to `target_node_id`.

    Returns `(recipe_dict, plan_meta)` where `plan_meta` names the expected output surface file (if any)
    and any analysis sidecar files (`scores_files`, `features_files`, `quad_dir`).
    """
    nodes = graph.get("nodes", [])
    links = graph.get("links", [])
    node_map = {n["id"]: n for n in nodes}
    if target_node_id not in node_map:
        raise ValueError(f"target node '{target_node_id}' not in graph")

    keep = ancestors_of([target_node_id], links)
    sub_nodes = [n for n in nodes if n["id"] in keep]
    sub_links = [lk for lk in links if lk["from_node"] in keep and lk["to_node"] in keep]
    sub_graph = dict(graph, nodes=sub_nodes, links=sub_links)
    base_rec = graph_to_recipe(sub_graph, mod_map)

    target_node = node_map[target_node_id]
    final_steps: list[dict[str, Any]] = []
    used_paths: set[str] = {st["path"] for st in base_rec["steps"] if st["do"] == "save"}
    scores_files: dict[str, str] = {}
    features_files: dict[str, str] = {}
    surface_path: str | None = None
    quad_dir: str | None = None
    last_mod_id: str | None = None

    for st in base_rec["steps"]:
        final_steps.append(st)
        if st["do"] == "run":
            sid = st["id"]
            mid = st["module"]
            last_mod_id = mid
            if save_analysis_sidecars:
                provides = mod_map.get(mid, {}).get("provides", [])
                if "Visibility" in provides:
                    p = f"__fym_scores_{sid}.json"
                    if p not in used_paths:
                        used_paths.add(p)
                        final_steps.append({"do": "save", "id": f"__save_vis_{sid}", "path": p,
                                            "what": f"scores:{sid}", "writer": None})
                        scores_files[sid] = p
                if "Features" in provides:
                    p = f"__fym_features_{sid}.json"
                    if p not in used_paths:
                        used_paths.add(p)
                        final_steps.append({"do": "save", "id": f"__save_feat_{sid}", "path": p,
                                            "what": f"features:{sid}", "writer": None})
                        features_files[sid] = p
        elif st["do"] == "save":
            what = st.get("what") or "surface"
            if what == "surface":
                surface_path = st["path"]
            elif what == "artefact:quad_lod_dir" or st.get("writer") == "quad.lod_dir":
                quad_dir = st["path"]

    # If targeting a MODULE node directly (preview) or no save exists yet, add appropriate save step
    if surface_path is None and quad_dir is None and last_mod_id is not None:
        if last_mod_id == "quad.route_a":
            qd = "__fym_quad"
            final_steps.append({"do": "save", "id": "__save_quad", "path": qd,
                                "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"})
            quad_dir = qd
        else:
            mkind = mod_map.get(last_mod_id, {}).get("kind")
            if mkind == "Transform":
                sp = fallback_surface_path
                final_steps.append({"do": "save", "id": "__save_surface", "path": sp,
                                    "what": "surface", "writer": None})
                surface_path = sp

    # Strip `id: null` on save steps if not needed, keep valid schema
    cleaned_steps: list[dict[str, Any]] = []
    for st in final_steps:
        if st["do"] == "save":
            s2 = {"do": "save", "path": st["path"], "what": st.get("what"), "writer": st.get("writer")}
            if st.get("id") is not None:
                s2["id"] = st["id"]
            cleaned_steps.append(s2)
        else:
            cleaned_steps.append(st)

    exec_rec = {
        "recipe": base_rec["recipe"],
        "id": base_rec["id"],
        "doc": base_rec["doc"],
        "budget": base_rec["budget"],
        "load": base_rec["load"],
        "steps": cleaned_steps,
    }
    meta = {
        "target_node_id": target_node_id,
        "target_kind": target_node.get("kind"),
        "last_module": last_mod_id,
        "surface_path": surface_path,
        "quad_dir": quad_dir,
        "scores_files": scores_files,
        "features_files": features_files,
    }
    return exec_rec, meta
