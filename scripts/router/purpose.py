"""Purpose rule files for the router (FYM-RT6): `route.py --purpose <name>` (repeatable) + `--screen-px N`.

Design: docs/research/TOPOLOGY_BY_PURPOSE_v01.md section 6. One hand-written, readable rule file per purpose under
`recipes/tree/purpose/<name>.json` (schema `fymesher.purpose_rules/1`). A rule file says, for one target use:
  - `want`: the default output kind (an explicit `--want` wins);
  - `families.allowed`: the recipe families that may run and win ("all" or a list of route.FAMILY_BY_MODULE names);
  - `guards`: today's guards (route.guard_reasons, scripts/bench/score.py) listed one per line with their card, and
    whether the purpose keeps, scales or relaxes them. Only the change kinds in GUARD_CHANGES are executable; any other
    `change` value is refused (fail closed);
  - `select`: `lowest_mean_vis` (today) or `lexicographic` = an ordered list of keys, each with a tie band: the
    lexicographic semiorder (Tversky 1969, "Intransitivity of preferences", Psych. Review 76: compare on the first key,
    values within the band count as equal and the next key decides). Implemented as successive filtering: keep the rows
    within `band` of the best value of key 1, then of key 2, ... ; the earliest remaining row wins (same tie rule as
    route.pick_winner);
  - `inner_parts` (FYM-K1): `{policy: keep | drop, card, why}`: whether this target keeps deliberate inner parts (a
    lamp's bulb, a bottle's liquid) or drops them by design (the owner's 'aggressive'); absent = keep. Several purposes:
    drop only when EVERY named purpose drops (keep wins). An explicit `route.py --inner-parts` overrides it;
  - `cards`: every card of the purpose with its measure, or `measure: null` when nothing measures it today (listed so
    the file shows the gap; ignored by the router).
Every line carries its card id (TOPOLOGY_BY_PURPOSE_v01.md section 2) and its evidence.

Default purpose `static_prop` = exactly the router before FYM-RT6 (guards unchanged, lowest mean_vis wins).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]
PURPOSE_SCHEMA = "fymesher.purpose_rules/1"
PURPOSE_DIR = REPO / "recipes" / "tree" / "purpose"
DEFAULT_PURPOSE = "static_prop"
DEFAULT_SCREEN_PX = 256  # TOPOLOGY_BY_PURPOSE_v01.md section 6: the object's size on screen at its switch distance
# bench-score silhouettes (crates/fymesher-core/src/metrics.rs BenchParams): 512 px frames whose side is the
# reference's larger projected extent x (1 + 2 x 0.05). The object's larger extent therefore spans 512 / 1.1 px, and a
# contour deviation of d px in that frame is d x N / (512 / 1.1) px when the object is N px large on screen.
SIL_FRAME_PX = 512
SIL_MARGIN = 0.05
OBJECT_PX_IN_FRAME = SIL_FRAME_PX / (1.0 + 2.0 * SIL_MARGIN)
FREE_PX = 1.0  # a contour deviation below 1 px at the screen size is free (LF_SCREEN_ERROR_1PX)
M2_MAX_TRIS = 2000  # M2 (pure python greedy collapses, 128 directions) costs ~60 s at 1,280 triangles; above: not measured
M2_DIRECTIONS = 128  # TOPOLOGY_BY_PURPOSE_v01.md section 3: "Use 128 directions"

# Today's guards, in the order route.guard_reasons() checks them (ids used by the rule files; test_purpose.py checks
# that every rule file lists exactly these).
GUARD_IDS = (
    "usable",                 # status ok, 0 < tris_out <= 1.02 x budget, mean_vis present
    "manifold_kept",
    "watertight_kept",
    "opened",                 # FYM-WT1: the arm's own post-condition (closed input -> open output, not open_by_design)
    "hidden_area_share",
    "sliver_area_share",
    "sliver_tri_share",
    "boundary_edges",
    "area_ratio",
    "component_coverage",
    "normal_dev_vis_deg",
    "cmp_haus_vis",           # comparative (builtin:decimate passes its own absolute guards)
    "cmp_sil_iou_min",
    "cmp_sil_contour_px_max",
    "cmp_pinch_vertices",
    "cmp_components_out",
    "abs_pinch_vertices",     # comparator absent
    "abs_components_out",
    "abs_shape",
    "abs_selfcheck",
)
GUARD_CHANGES = ("kept", "screen_scaled")  # screen_scaled: only for cmp_sil_contour_px_max (tolerance = 1 px at N)
SELECT_MODES = ("lowest_mean_vis", "lexicographic")
INNER_PARTS_POLICIES = ("keep", "drop")  # FYM-K1 (route.INNER_PARTS_MODES)
DEFAULT_INNER_PARTS_POLICY = "keep"
KNOWN_FAMILIES = ("voxel", "remesh", "quad", "multipart", "qem_vis", "work", "qem", "structure")  # structure: FYM-FS1b


def contour_px_at_screen(px_frame: float | None, screen_px: int) -> float | None:
    """bench-score's worst-view contour deviation (512 px frame) as pixels at an object size of `screen_px`."""
    if px_frame is None:
        return None
    return float(px_frame) * float(screen_px) / OBJECT_PX_IN_FRAME


def contour_tol_frame_px(screen_px: int) -> float:
    """The comparative contour tolerance in frame pixels that equals FREE_PX at `screen_px`."""
    return FREE_PX * OBJECT_PX_IN_FRAME / float(screen_px)


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ---------------------------------------------------------------- measures (select keys)
# name -> (direction, needs_mesh, text). Values come from a row's bench-score metrics, except m2_free_share (mesh).
MEASURES: dict[str, tuple[str, bool, str]] = {
    "budget_reached": ("max", False, "1 when 0 < tris_out <= 1.02 x budget, else 0"),
    "sil_iou_min": ("max", False, "bench-score worst-view silhouette IoU (32 directions, 512 px frame)"),
    "contour_px_at_screen": ("min", False, "bench-score worst-view contour deviation scaled to --screen-px; "
                                           "below 1 px = 0 (free)"),
    "m2_free_share": ("min", True, "share of triangles removable by greedy collapses that change no pixel of 64 "
                                   "silhouette masks (128 Fibonacci directions) at --screen-px "
                                   "(scripts/topo_purpose/silhouette_budget.py silhouette_free_collapses)"),
    "mean_vis": ("min", False, "bench-score visible mean distance (tie-break)"),
}


def measure_value(name: str, metrics: Mapping[str, Any], *, budget: int, screen_px: int) -> float | None:
    if name == "budget_reached":
        t = _num(metrics.get("tris_out"))
        return None if t is None else float(0 < t <= 1.02 * budget)
    if name == "sil_iou_min":
        return _num(metrics.get("sil_iou_min"))
    if name == "contour_px_at_screen":
        c = contour_px_at_screen(_num(metrics.get("sil_contour_px_max")), screen_px)
        return None if c is None else (0.0 if c < FREE_PX else c)
    if name == "mean_vis":
        return _num(metrics.get("mean_vis"))
    raise ValueError(f"measure {name!r} is not a metric measure")


_M2_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def m2_free_share(mesh_path: str | Path, screen_px: int, *, max_tris: int = M2_MAX_TRIS) -> dict[str, Any]:
    """M2 of one mesh: {value, tris, removed, seconds} or {value: None, reason}. Cached per (path, screen_px)."""
    key = (str(mesh_path), int(screen_px))
    if key in _M2_CACHE:
        return _M2_CACHE[key]
    import time
    t0 = time.monotonic()
    try:
        tp = str(REPO / "scripts" / "topo_purpose")
        if tp not in sys.path:
            sys.path.insert(0, tp)
        import silhouette_budget as sb  # numpy + trimesh (repo venv)
        V, F = sb.load_mesh(str(mesh_path))
        if len(F) == 0:
            res = {"value": None, "reason": "empty mesh"}
        elif len(F) > max_tris:
            res = {"value": None, "reason": f"{len(F)} triangles > M2 cap {max_tris} (cost ~60 s per 1,280)"}
        else:
            c, r = sb.bounding_sphere(V)
            views = sb.Views(sb.unique_silhouette_dirs(sb.fibonacci_dirs(M2_DIRECTIONS)), c, r, int(screen_px))
            m = sb.silhouette_free_collapses(V, F, views)
            res = {"value": float(m["tris_removed"]) / float(len(F)), "tris": int(len(F)),
                   "removed": int(m["tris_removed"])}
    except Exception as e:  # noqa: BLE001  (stored-cell placeholders, missing numpy/trimesh, unreadable mesh)
        res = {"value": None, "reason": f"not measured: {type(e).__name__}: {str(e)[:160]}"}
    res["seconds"] = round(time.monotonic() - t0, 2)
    _M2_CACHE[key] = res
    return res


# ---------------------------------------------------------------- rule files
class PurposeError(ValueError):
    pass


def available() -> list[str]:
    return sorted(p.stem for p in PURPOSE_DIR.glob("*.json"))


def load(name: str, directory: Path = PURPOSE_DIR) -> dict[str, Any]:
    p = Path(directory) / f"{name}.json"
    if not p.is_file():
        raise PurposeError(f"no rule file for purpose {name!r} ({p.relative_to(REPO) if p.is_relative_to(REPO) else p});"
                           f" available: {', '.join(available()) or 'none'}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    validate(doc, name)
    return doc


def validate(doc: Mapping[str, Any], name: str) -> None:
    def bad(msg: str) -> PurposeError:
        return PurposeError(f"purpose rule file {name!r}: {msg}")
    if doc.get("schema") != PURPOSE_SCHEMA:
        raise bad(f"schema must be {PURPOSE_SCHEMA}")
    if doc.get("purpose") != name:
        raise bad(f"purpose field {doc.get('purpose')!r} != file name")
    if doc.get("want") not in ("tris", "quads"):
        raise bad("want must be tris or quads")
    fam = (doc.get("families") or {}).get("allowed")
    if fam != "all" and not (isinstance(fam, list) and fam and all(f in KNOWN_FAMILIES for f in fam)):
        raise bad(f"families.allowed must be 'all' or a non-empty list of {KNOWN_FAMILIES}")
    if "open_by_design" in doc or any("open_by_design" in g for g in doc.get("guards") or [] if isinstance(g, dict)):
        # FYM-WT1: only a card arm's own recipe may label its output open; a purpose can never relax the rule
        raise bad("open_by_design is not a purpose field: a card arm declares it in its recipe (fail closed)")
    gids = [g.get("id") for g in doc.get("guards") or []]
    if tuple(gids) != GUARD_IDS:
        raise bad(f"guards must list exactly {GUARD_IDS} in order (got {gids})")
    for g in doc["guards"]:
        if g.get("change") not in GUARD_CHANGES:
            raise bad(f"guard {g['id']}: change {g.get('change')!r} not in {GUARD_CHANGES} (fail closed)")
        if g["change"] == "screen_scaled" and g["id"] != "cmp_sil_contour_px_max":
            raise bad(f"guard {g['id']}: screen_scaled applies to cmp_sil_contour_px_max only")
        if not g.get("card") or not g.get("evidence"):
            raise bad(f"guard {g['id']}: card and evidence are required")
    sel = doc.get("select") or {}
    if sel.get("mode") not in SELECT_MODES:
        raise bad(f"select.mode must be one of {SELECT_MODES}")
    if sel["mode"] == "lexicographic":
        keys = sel.get("keys") or []
        if not keys or keys[-1].get("measure") != "mean_vis":
            raise bad("lexicographic select needs keys ending with mean_vis (the deterministic tie-break)")
        for k in keys:
            if k.get("measure") not in MEASURES:
                raise bad(f"select key {k.get('measure')!r} not in {tuple(MEASURES)}")
            if not isinstance(k.get("band"), (int, float)) or k["band"] < 0:
                raise bad(f"select key {k['measure']}: band must be a number >= 0")
            if not k.get("card") or not k.get("evidence"):
                raise bad(f"select key {k['measure']}: card and evidence are required")
    ip = doc.get("inner_parts")
    if ip is not None:
        if not isinstance(ip, Mapping) or ip.get("policy") not in INNER_PARTS_POLICIES:
            raise bad(f"inner_parts.policy must be one of {INNER_PARTS_POLICIES}")
        if not ip.get("card") or not ip.get("why"):
            raise bad("inner_parts: card and why are required")
    for c in doc.get("cards") or []:
        if not c.get("id") or "measure" not in c:
            raise bad(f"card entry {c} needs id and measure (null when not measured today)")


def plan(names: Sequence[str] | None, screen_px: int = DEFAULT_SCREEN_PX,
         directory: Path = PURPOSE_DIR) -> dict[str, Any]:
    """Combine the named purposes. Several purposes: families = intersection, a guard is changed only when EVERY named
    purpose changes it the same way (the stricter rule wins), selection = the first named purpose's (rankings do not
    merge; recorded)."""
    names = list(names or [DEFAULT_PURPOSE])
    if len(set(names)) != len(names):
        raise PurposeError(f"--purpose named twice: {names}")
    if not (isinstance(screen_px, int) and screen_px >= 1):
        raise PurposeError(f"--screen-px must be an integer >= 1 (got {screen_px})")
    docs = [load(n, directory) for n in names]
    allowed: set[str] | None = None
    for d in docs:
        a = d["families"]["allowed"]
        if a != "all":
            allowed = set(a) if allowed is None else allowed & set(a)
    if allowed is not None and not allowed:
        raise PurposeError(f"purposes {names} allow no common recipe family")
    changes = {g["id"]: g["change"] for g in docs[0]["guards"]}
    for d in docs[1:]:
        for g in d["guards"]:
            if changes.get(g["id"]) != g["change"]:
                changes[g["id"]] = "kept"
    wants = {d["want"] for d in docs}
    per = {n: (d.get("inner_parts") or {}).get("policy", DEFAULT_INNER_PARTS_POLICY) for n, d in zip(names, docs)}
    ip_policy = "drop" if all(v == "drop" for v in per.values()) else "keep"
    ip_why = "; ".join(f"{n}: {(d.get('inner_parts') or {}).get('why', 'no inner_parts entry: keep')}"
                       for n, d in zip(names, docs))
    return {
        "names": names,
        "rule_files": [f"recipes/tree/purpose/{n}.json" for n in names],
        "screen_px": screen_px,
        "want": docs[0]["want"] if len(wants) == 1 else "quads",
        "families_allowed": sorted(allowed) if allowed is not None else "all",
        "guard_changes": {g: c for g, c in changes.items() if c != "kept"},
        "select": docs[0]["select"],
        "select_from": names[0],
        "inner_parts": {"policy": ip_policy, "per_purpose": per, "why": ip_why},
    }


def contour_tol(pl: Mapping[str, Any] | None) -> float:
    """The comparative sil_contour_px_max tolerance (frame px) the plan asks for (1.0 = today)."""
    if pl and pl.get("guard_changes", {}).get("cmp_sil_contour_px_max") == "screen_scaled":
        return contour_tol_frame_px(int(pl["screen_px"]))
    return 1.0


def family_allowed(pl: Mapping[str, Any] | None, family: str) -> bool:
    if not pl or pl.get("families_allowed") == "all":
        return True
    return family in pl["families_allowed"]


def select(rows: Sequence[Mapping[str, Any]], pl: Mapping[str, Any], budget: int, *,
           m2: bool = True, m2_fn: Callable[[str, int], Mapping[str, Any]] | None = None
           ) -> tuple[int | None, dict[str, Any]]:
    """Winner index among guard-passing rows by the plan's select rule, and the trace written to route.json."""
    sel = pl["select"]
    alive = [i for i, r in enumerate(rows) if not r["guard_reasons"] and _num((r.get("metrics") or {}).get("mean_vis"))
             is not None]
    trace: dict[str, Any] = {"mode": sel["mode"], "from": pl.get("select_from"), "passing": list(alive), "keys": []}
    if sel["mode"] == "lowest_mean_vis":
        w = min(alive, key=lambda i: (float(rows[i]["metrics"]["mean_vis"]), i)) if alive else None
        trace["winner_index"] = w
        return w, trace
    sp = int(pl["screen_px"])
    m2_fn = m2_fn or (lambda p, s: m2_free_share(p, s))
    for key in sel["keys"]:
        name, band = key["measure"], float(key["band"])
        direction, needs_mesh, _ = MEASURES[name]
        kt: dict[str, Any] = {"measure": name, "band": band, "direction": direction, "card": key.get("card"),
                              "in": list(alive)}
        if len(alive) <= 1:
            kt["skipped"] = "one row left"
            trace["keys"].append(kt)
            continue
        vals: dict[int, float | None] = {}
        if needs_mesh:
            if not m2:
                kt["skipped"] = "M2 switched off (--m2 off)"
                trace["keys"].append(kt)
                continue
            notes = {}
            for i in alive:
                res = m2_fn(str(rows[i].get("candidate_path") or ""), sp)
                vals[i] = res.get("value")
                notes[i] = {k: v for k, v in res.items() if k != "value"}
            kt["m2"] = notes
        else:
            for i in alive:
                vals[i] = measure_value(name, rows[i].get("metrics") or {}, budget=budget, screen_px=sp)
        kt["values"] = {i: vals[i] for i in alive}
        have = [i for i in alive if vals[i] is not None]
        if not have:
            kt["skipped"] = "not measured on any passing row"
            trace["keys"].append(kt)
            continue
        if needs_mesh and len(have) < len(alive):
            # a mesh measure missing on some rows (over the M2 cap, unreadable): no fair comparison -> key skipped
            kt["skipped"] = f"not measured on rows {[i for i in alive if vals[i] is None]}"
            trace["keys"].append(kt)
            continue
        best = max(vals[i] for i in have) if direction == "max" else min(vals[i] for i in have)  # type: ignore[type-var]
        if direction == "max":
            keep = [i for i in have if vals[i] >= best - band]  # type: ignore[operator]
        else:
            keep = [i for i in have if vals[i] <= best + band]  # type: ignore[operator]
        kt["best"] = best
        kt["out"] = keep
        dropped_missing = [i for i in alive if vals[i] is None]
        if dropped_missing:
            kt["dropped_unmeasured"] = dropped_missing
        alive = keep
        trace["keys"].append(kt)
    w = alive[0] if alive else None
    trace["winner_index"] = w
    return w, trace
