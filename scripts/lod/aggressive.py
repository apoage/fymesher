"""FYM-KL1: the AGGRESSIVE LOD route for generated props (geometry only; the input's UVs are thrown away on purpose).

Made for AI-generated / photogrammetry-style props whose colour and UV patches split the surface, that carry hidden inner
layers, double walls and inside-out shells (the keep-UV route stops at its UV layout floor, the bake route's plain
decimation shatters or stalls on them). Every step is a command already on main; nothing here touches a mesh in Python:

  once per input
    1. `fymesher diagnose IN` (no visibility pass): bbox diagonal, double-wall share and gap (for the bake cage)
    2. `fymesher clean IN --params {"close": "outer"}`: the loader welds coincident vertices by POSITION (glTF splits
       them at every UV / colour seam), then T210 clean drops the hidden layers, closing rounds (MeshFix-style erosion +
       re-fill, forced last seal) and `skin.outer` (buried parts dropped): one closed outer skin (FYM-C1)
  per LOD, the first geometry attempt that reaches the budget (faces <= target + 2 %) and is watertight wins
    a. `fymesher decimate CLEAN --target-faces N` (a closed input stays closed, FYM-WT1)
    b. handle closing: the clean skin's tunnels (generated meshes carry hundreds: genus 1,000+ measured) floor a
       topology-preserving decimation; `fymesher quad CLEAN --budgets <all targets> --params {"close": {"mode":
       "always"}}` runs the S1c morphological closing (close.rs: voxel closing + projection back onto the surface)
       and writes its working copy work_v01.glb once per input; then `fymesher decimate WORK --target-faces N`.
       FYM-KL2: a radius LADDER (max_close 1, 2, 3; CLOSE_RADII), smallest first, each rung only when the previous
       one did not reach the budget watertight (less webbing of nearby parts at small budgets)
    c. `fymesher voxel CLEAN --faces N` (outer-shell voxel remesh + QEM)
  then
    3. `fymesher uv LOW --texture-size <tex> --margin-px 8`: new UVs (0 flipped / 0 overlapping)
    4. `scripts/bake/bake.py --high IN --low LOW_UV --unwrap none --cage <c>`: every map baked from the ORIGINAL; on a
       double-walled source (diagnose double_walls.area_share >= 0.2) the cage is measured, not the fixed 2 %:
       c = clamp(max(2 x wall gap, 1.25 x p99 distance LOW -> IN), 0.2 % .. 2 % of the diagonal)

Inner parts (FYM-KL2 on the K1 base, where `clean` keeps deliberate inner parts by default): per LOD `drop` (the route's
default: clean params + `"inner_parts": "drop"`) or `keep` (clean's default, K1); make_lods' `--inner-parts` grammar
(keep | drop | comma list | drop-from:N). One clean skin per policy the chain uses (each made once).

Opt-in function search (`make_lods.py --functions PY`, FYM-KL1 step 3): per LOD, `scripts/structure/run.py --budget N
--decline-exit --engine terms --families +brep_patches` (FYM-FS1 / FS11 / FS12: found terms emitted at the budget, the rest cooked)
runs on a decimation of the clean skin to min(200,000, 16 x N) faces (the original is too big for a Python process);
its mesh replaces the decimation only when it is watertight, within the budget and wins or ties on visible error
(`fymesher bench-score` mean_vis against the ORIGINAL, tie = within 5 %). A decline (exit 10) is a recorded result.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

INNER_PARTS = ("keep", "drop")
BUDGET_TOL_PCT = 2.0
DOUBLE_WALL_SHARE = 0.2
CAGE_MIN_REL, CAGE_MAX_REL = 0.002, 0.02
CLEAN_PARAMS = {"close": "outer"}  # + "inner_parts": "drop" for the drop policy (K1: clean keeps by default)
CLOSE_PARAMS = {"close": {"mode": "always"}}  # KL1: radius 1..3 (close.rs max_close default 3)
# FYM-KL2 step 2 (webbing): KL1's closing at radius up to 3 cells (cell 0.6 % of the diagonal: gaps up to ~4 % of the
# diagonal filled) webbed nearby hanging parts into sheets at small budgets (game prop A at 1600 / 500). The closing now
# runs as a RADIUS LADDER, smallest first, and only as far as the budget needs: per LOD the first watertight attempt that
# reaches the budget wins, so a LOD that a radius-1 closing (gaps up to ~3 cells) already brings under its budget never
# sees the wider fills. Rung r = `close.max_close: r` (close.rs tries radius 1..r and keeps the one with the fewest
# handles left); rung 3 = KL1's parameters exactly. Each rung's working copy is made once per input (cached).
CLOSE_RADII = (1, 2, 3)
CLI_WRITTEN = (0, 4)  # FYM-BH1: the CLI wrote its output (4 = EXIT_BUDGET_MISSED: over its budget; missed_pct decides)


def close_params(r: int) -> dict:
    return CLOSE_PARAMS if r >= 3 else {"close": {"mode": "always", "max_close": int(r)}}
FUNCTIONS_MAX_INPUT = 200_000
FUNCTIONS_TIE = 1.05
ATTEMPTS = ("decimate",) + tuple(f"closed_r{r}" for r in CLOSE_RADII) + ("voxel",)

Run = Callable[..., tuple]


def _json(s: str) -> Any:
    try:
        return json.loads(s)
    except ValueError:
        return None


def _last(s: str) -> str:
    lines = [x for x in (s or "").strip().splitlines() if x.strip()]
    return lines[-1][:300] if lines else ""


def mesh_facts(run: Run, cli: str, mesh: Path) -> dict | None:
    """faces / components / boundary / non-manifold edges / watertight of a mesh (`fymesher info`)."""
    rc, so, _se, _dt = run([cli, "info", mesh], 900)
    d = _json(so) if rc == 0 else None
    if not d:
        return None
    w, t = d.get("watertight") or {}, d.get("topology") or {}
    return {"faces": int(w.get("faces", t.get("faces", 0))), "components": t.get("components"),
            "boundary_edges": w.get("boundary_edges"), "nonmanifold_edges": w.get("nonmanifold_edges"),
            "euler": t.get("euler"), "watertight": bool(w.get("watertight")), "bbox_diag": d.get("bbox_diag")}


def missed_pct(faces: int, target: int) -> float:
    return round(100.0 * (faces - target) / target, 3)


# FYM-KL2 step 3 (capped bowl): on a generated bowl whose wall is one closed component folded back on itself (two slabs,
# the gap open only at the rim: FYM-GM3's finding), clean drops the hidden gap faces, which opens the two rim loops, and
# `close: outer` then FILLS them: a lid over the bowl (skin -> input p99 distance 7.3 % of the diagonal; -4 to -11 dB).
# GM3's skin.self_shell (bridge the rim loops) is not on this base. Rule: when the skin INVENTS surface (p99 distance
# skin -> input above INVENTED_MAX of the diagonal, `fymesher dist`), a second skin with clean's `keep_closed: true`
# (FYM-GM1b: dropped regions whose border lies on open loops are put back, so the wall stays as it was) is made; it
# replaces the first when it is watertight and invents less. Checked against rendered error in the KL2 study.
INVENTED_MAX = 0.02
# FYM-KL2 step 4: the route bakes with bake.py's nearest-point fallback for missed texels (`--miss-fallback nearest`);
# ray_miss_pct stays the share no cage ray reached, fallback_pct is reported next to it (lods.json report)
MISS_FALLBACK = "nearest"


def clean_params(policy: str) -> dict:
    return dict(CLEAN_PARAMS, inner_parts="drop") if policy == "drop" else dict(CLEAN_PARAMS)


def prepare(run: Run, cli: str, src: Path, wd: Path, targets: list[int], policies: list[str] | None = None,
            *, solid: bool = False, guard_folds: bool = False, close_reject_crossings: bool = False) -> dict:
    """Once per input: diagnose + one clean (close outer) per inner-parts policy the chain uses.
    Returns {'ok', 'diagnose', 'skins': {policy: skin}, 'clean', 'clean_mesh' (the first policy's skin), ...}.
    For solid bodies diagnose only, and pass the geometry source through as 'solid_input'."""
    wd.mkdir(parents=True, exist_ok=True)
    policies = list(policies or ["drop"] * len(targets))
    res: dict[str, Any] = {"ok": False, "targets": list(targets), "dir": str(wd), "policies": policies}
    rc, so, se, dt = run([cli, "diagnose", src, "--json", wd / "diagnose.json"], 1800)
    d = _json(so) or {}
    dw = d.get("double_walls") or {}
    res["diagnose"] = {"rc": rc, "seconds": round(dt, 3), "bbox_diag": (d.get("mesh") or {}).get("bbox_diag"),
                       "faces": (d.get("mesh") or {}).get("faces"),
                       "vertices_loaded": (d.get("loaded") or {}).get("vertices"),
                       "vertices_welded": (d.get("mesh") or {}).get("vertices"),
                       "components": (d.get("components") or {}).get("count"),
                       "nonmanifold_edges": ((d.get("nonmanifold") or {}).get("edges")),
                       "inside_out_components": (d.get("orientation") or {}).get("inside_out_components"),
                       "double_walls_area_share": dw.get("area_share"), "double_walls_gap": dw.get("gap")}
    if solid:
        # Preserve the thin wall for voxel's thickness test. Cleaning first can seal only parts of the hollow.
        return dict(res, ok=True, solid_input=str(src))
    res["skins"] = {}
    for pol in dict.fromkeys(policies):
        sk_dir = wd if pol == policies[0] else wd / f"skin_{pol}"
        sk = _make_skin(run, cli, src, sk_dir, pol, res["diagnose"].get("bbox_diag"), close_reject_crossings)
        if guard_folds:
            sk["guard_folds"] = True
        sk.update(targets=[t for t, p in zip(targets, policies) if p == pol], diagnose=res["diagnose"])
        res["skins"][pol] = sk
        if not sk.get("ok"):
            res["error"] = f"inner_parts {pol}: {sk.get('error')}"
            return res
    first = res["skins"][policies[0]]
    res.update(ok=True, clean=first["clean"], clean_mesh=first["clean_mesh"])
    return res


def skin_for(prep: dict, policy: str) -> dict:
    """The per-policy skin dict (has 'clean_mesh', 'dir', 'targets', 'diagnose'); old single-skin preps pass through."""
    return (prep.get("skins") or {}).get(policy) or prep


def invented(run: Run, cli: str, skin: Path, src: Path, diag: float | None) -> dict:
    """How much surface the skin invents: `fymesher dist SKIN IN` (skin samples -> input), p99 / max over the diagonal."""
    rc, so, _se, dt = run([cli, "dist", skin, src], 1800)
    d = (_json(so) or {}).get("distance") if rc == 0 else None
    try:
        x = d["ref_to_cand"]
        return {"p99_rel": round(float(x["p99"]) / float(diag), 5), "max_rel": round(float(x["max"]) / float(diag), 5),
                "seconds": round(dt, 3)}
    except (TypeError, KeyError, ValueError, ZeroDivisionError):
        return {"error": f"dist exit {rc}", "seconds": round(dt, 3)}


def _choose_skin(run: Run, cli: str, src: Path, wd: Path, res: dict, diag: float | None) -> None:
    """FYM-KL2 step 3: replace an inventing skin by the keep_closed skin when that one is watertight and invents less."""
    inv = invented(run, cli, Path(res["clean_mesh"]), src, diag)
    res["invented"] = inv
    if "p99_rel" not in inv or inv["p99_rel"] <= INVENTED_MAX:
        return
    clean = res["clean"]
    params = dict(clean.get("retry", clean)["params"], keep_closed=True)
    alt = wd / "clean_keep_closed.glb"
    rc, so, se, dt = run([cli, "clean", src, "-o", alt, "--params", json.dumps(params),
                          "--report", wd / "clean_keep_closed_report.json"], 3600)
    ch: dict[str, Any] = {"rc": rc, "seconds": round(dt, 3), "params": params, "used": False}
    res["keep_closed_alternative"] = ch
    if rc != 0 or not alt.is_file():
        ch["error"] = f"clean exit {rc}: {_last(se)}"
        return
    f = mesh_facts(run, cli, alt)
    ch["facts"] = f
    if not (f and f["watertight"]):
        ch["why"] = "not watertight"
        return
    inv2 = invented(run, cli, alt, src, diag)
    ch["invented"] = inv2
    if "p99_rel" in inv2 and inv2["p99_rel"] < inv["p99_rel"]:
        ch["used"] = True
        res["clean_mesh"] = str(alt)
        res["clean"]["facts"] = f
        res["clean"]["skin"] = "keep_closed (the close: outer skin invented surface)"
    else:
        ch["why"] = "does not invent less"


def _make_skin(run: Run, cli: str, src: Path, wd: Path, policy: str, diag: float | None = None,
               close_reject_crossings: bool = False) -> dict:
    wd.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"ok": False, "dir": str(wd), "inner_parts": policy}
    params = clean_params(policy)
    if close_reject_crossings:
        params["close_reject_crossings"] = True
    clean = wd / "clean.glb"
    rc, so, se, dt = run([cli, "clean", src, "-o", clean, "--params", json.dumps(params),
                          "--report", wd / "clean_report.json"], 3600)
    res["clean"] = {"rc": rc, "seconds": round(dt, 3), "params": params,
                    "command": "fymesher clean IN -o clean.glb --params '%s'" % json.dumps(params)}
    if rc == 3:
        # the WATERTIGHT RULE fired: `close: outer` opened a closed input (seen on a public generated model). A closed
        # input needs no closing: retry without `close` (it keeps a closed input closed, FYM-C2), else use the input.
        res["clean"]["first_error"] = _last(se)
        clean.unlink(missing_ok=True)
        rparams = {k: v for k, v in params.items() if k not in ("close", "close_reject_crossings")}
        cmd = [cli, "clean", src, "-o", clean, "--report", wd / "clean_report.json"]
        if rparams:
            cmd += ["--params", json.dumps(rparams)]
        rc, so, se, dt2 = run(cmd, 3600)
        res["clean"].update(retry={"rc": rc, "seconds": round(dt2, 3), "params": rparams,
                                   "command": "fymesher clean IN -o clean.glb"
                                   + (" --params '%s'" % json.dumps(rparams) if rparams else "")})
        if rc != 0 or not clean.is_file():
            inp = mesh_facts(run, cli, src)
            if inp and inp["watertight"]:
                res["clean"]["retry"]["fallback"] = "the input is watertight: used as the clean skin"
                shutil.copyfile(src, clean)  # make_lods hands this module a .glb (non-.glb inputs are converted)
                rc = 0
    if rc != 0 or not clean.is_file():
        res["error"] = f"clean exit {rc}: {_last(se)}"
        return res
    facts = mesh_facts(run, cli, clean)
    res["clean"]["facts"] = facts
    if not facts:
        res["error"] = "clean output cannot be read"
        return res
    res.update(ok=True, clean_mesh=str(clean))
    if diag:
        _choose_skin(run, cli, src, wd, res, diag)
    return res


# FYM-KL2 step 5: the guard for AUTHORED assets. The aggressive route is for generated props; on a deliberate multi-part
# asset its clean skin drops visible parts (FYM-KL1 set c). Bounds picked from KL1's data (clean skin vs input, `fymesher
# bench-score` silhouette IoU over its views, min; bbox diagonal ratio), before any KL2 study run:
#   generated + game props A/B: sil_iou_min >= 0.98 (baseball hat 0.984), bbox ratio 1.000 (all 11)
#   authored: traffic cone 0.06 / 0.535, toy car 0.17 / 0.406, lantern 0.48 / 1.000, glass vase 0.83 / 0.927;
#             boombox, milk truck, chair, water bottle >= 0.998 / 1.000 (nothing visible lost: not refused)
GUARD_SIL_IOU_MIN = 0.9
GUARD_BBOX_RATIO_MIN = 0.9
# FYM-KL2v step 2(d): silhouette IoU misses an open concavity / nozzle capped inside the outer contour (`khr-water-bottle`
# sil_iou_min 0.9988, bbox_ratio 1.000, yet clean invents a 10.5%-diagonal lid and loses 6-7 dB) or an open curved sheet.
# Zero-extra-call second bound: when the input is single-walled (`double_walls_area_share < DOUBLE_WALL_SHARE`, 0.2) and
# the chosen clean skin still invents `p99_rel > 3 %` of the diagonal, refuse as an open authored asset (0/17 false
# refusals across 15 public generated models + game props A/B: single-walled generated max = 0.25 %).
GUARD_SINGLE_WALL_INVENTED_MAX = 0.03


def _chosen_invented_p99(sk: dict) -> float | None:
    kc = sk.get("keep_closed_alternative") or {}
    inv = (kc.get("invented") if kc.get("used") else sk.get("invented")) or {}
    v = inv.get("p99_rel")
    return float(v) if isinstance(v, (int, float)) else None


def guard(run: Run, cli: str, src: Path, prep: dict) -> dict:
    """{'ok', 'skins': {policy: {sil_iou_min, sil_iou_mean, bbox_ratio, invented_p99_rel, why[]}}, 'why'}: a skin FAILS
    when it lost more than the bounds above of the input's silhouette or bbox diagonal, or lidded a single-walled open
    cavity (> GUARD_SINGLE_WALL_INVENTED_MAX). A measurement that cannot be made is recorded (`not_measured`) and does
    not refuse."""
    dg = prep.get("diagnose") or {}
    dw_share = dg.get("double_walls_area_share")
    single_walled = not (isinstance(dw_share, (int, float)) and dw_share >= DOUBLE_WALL_SHARE)
    res: dict[str, Any] = {"ok": True, "bounds": {"sil_iou_min": GUARD_SIL_IOU_MIN,
                                                  "bbox_ratio_min": GUARD_BBOX_RATIO_MIN,
                                                  "single_wall_invented_p99_max": GUARD_SINGLE_WALL_INVENTED_MAX},
                           "single_walled": single_walled, "skins": {}}
    diag_in = dg.get("bbox_diag")
    for pol, sk in (prep.get("skins") or {}).items():
        g: dict[str, Any] = {"why": []}
        diag_out = ((sk.get("clean") or {}).get("facts") or {}).get("bbox_diag")
        if diag_in and diag_out:
            g["bbox_ratio"] = round(float(diag_out) / float(diag_in), 4)
            if g["bbox_ratio"] < GUARD_BBOX_RATIO_MIN:
                g["why"].append(f"bbox diagonal {diag_out:.4g} of {diag_in:.4g} (< {GUARD_BBOX_RATIO_MIN:g})")
        inv_p99 = _chosen_invented_p99(sk)
        if inv_p99 is not None:
            g["invented_p99_rel"] = round(inv_p99, 5)
            if single_walled and inv_p99 > GUARD_SINGLE_WALL_INVENTED_MAX:
                g["why"].append(f"clean skin invents {inv_p99 * 100:.1f}% of the diagonal "
                                f"(> {GUARD_SINGLE_WALL_INVENTED_MAX * 100:g}% on a single-walled input)")
        rc, so, _se, dt = run([cli, "bench-score", src, sk["clean_mesh"]], 1800)
        m = ((_json(so) or {}).get("metrics") or {}) if rc == 0 else {}
        g["seconds"] = round(dt, 3)
        if m.get("sil_iou_min") is None:
            g["not_measured"] = f"bench-score exit {rc}"
        else:
            g.update(sil_iou_min=round(float(m["sil_iou_min"]), 4), sil_iou_mean=round(float(m["sil_iou_mean"]), 4))
            if g["sil_iou_min"] < GUARD_SIL_IOU_MIN:
                g["why"].append(f"silhouette IoU min {g['sil_iou_min']:.3f} (< {GUARD_SIL_IOU_MIN:g})")
        res["skins"][pol] = g
        if g["why"]:
            res["ok"] = False
    if not res["ok"]:
        res["why"] = "; ".join(f"inner_parts {p}: " + ", ".join(g["why"]) for p, g in res["skins"].items() if g["why"])
    return res


def _closed_work(run: Run, cli: str, prep: dict, wd: Path, r: int = 3) -> Path | None:
    """Once per input and radius (cached in prep): the S1c handle-closed working copy of the clean skin (fymesher quad)."""
    key = "closed_work" if r >= 3 else f"closed_work_r{r}"
    if key in prep:
        p = prep[key].get("mesh")
        return Path(p) if p else None
    qd = wd / ("closed" if r >= 3 else f"closed_r{r}")
    budgets = ",".join(str(t) for t in sorted(set(prep["targets"]), reverse=True))
    params = close_params(r)
    rc, so, se, dt = run([cli, "quad", prep["clean_mesh"], "--budgets", budgets, "--params", json.dumps(params),
                          "-o", qd], 3600)
    work = qd / "work_v01.glb"
    info: dict[str, Any] = {"rc": rc, "seconds": round(dt, 3), "budgets": budgets, "radius_max": r,
                            "command": f"fymesher quad clean.glb --budgets {budgets} --params '{json.dumps(params)}'"}
    try:
        rep = json.loads((qd / "quad_report.json").read_text())
        info["close"] = (rep.get("report") or {}).get("close")
    except (OSError, ValueError):
        pass
    if work.is_file():
        info["mesh"] = str(work)
        info["facts"] = mesh_facts(run, cli, work)
    else:
        info["error"] = f"quad exit {rc}: {_last(se)}"
    prep[key] = info
    return work if work.is_file() else None


def _attempt(run: Run, cli: str, kind: str, prep: dict, target: int, wd: Path) -> dict:
    out = wd / f"{kind}.glb"
    a: dict[str, Any] = {"attempt": kind}
    if kind == "decimate":
        cmd = [cli, "decimate", prep["clean_mesh"], "--target-faces", target, "-o", out]
    elif kind == "voxel_solid":
        cmd = [cli, "voxel", prep["solid_input"], "--solid", "--faces", target, "-o", out]
    elif kind.startswith("closed_r") or kind == "closed_decimate":
        r = int(kind[len("closed_r"):]) if kind.startswith("closed_r") else 3
        key = "closed_work" if r >= 3 else f"closed_work_r{r}"
        work = _closed_work(run, cli, prep, Path(prep["dir"]), r)
        if work is None:
            a["error"] = "no handle-closed working copy: " + str(prep[key].get("error"))
            return a
        wf = (prep[key].get("facts") or {}).get("faces") or 0
        if 0 < wf <= target:
            out.write_bytes(work.read_bytes())
            cmd = None
        else:
            cmd = [cli, "decimate", work, "--target-faces", target, "-o", out]
    else:
        cmd = [cli, "voxel", prep["clean_mesh"], "--faces", target, "-o", out]
    if cmd is not None:
        if cmd[1] == "decimate" and prep.get("guard_folds"):
            cmd.append("--guard-folds")
        rc, so, se, dt = run(cmd, 1800)
        a.update(rc=rc, seconds=round(dt, 3))
        if rc not in CLI_WRITTEN or not out.is_file():
            a["error"] = f"{kind} exit {rc}: {_last(se)}"
            return a
    f = mesh_facts(run, cli, out)
    if not f:
        a["error"] = f"{kind}: output cannot be read"
        return a
    a.update(mesh=str(out), **f, missed_pct=missed_pct(f["faces"], target))
    a["reached"] = a["missed_pct"] <= BUDGET_TOL_PCT
    return a


def geometry(run: Run, cli: str, prep: dict, target: int, wd: Path, inner_parts: str = "drop") -> dict:
    """The first attempt that reaches the budget AND is watertight; else the watertight one with the fewest faces
    (reported as missed), else the fewest faces."""
    wd.mkdir(parents=True, exist_ok=True)
    prep = skin_for(prep, inner_parts)
    tries = []
    for kind in (("voxel_solid",) if "solid_input" in prep else ATTEMPTS):
        a = _attempt(run, cli, kind, prep, target, wd)
        tries.append(a)
        if a.get("mesh") and a.get("reached") and a.get("watertight"):
            return {"ok": True, "pick": kind, "attempts": tries, **{k: a[k] for k in ("mesh", "faces", "missed_pct")}}
    good = [a for a in tries if a.get("mesh")]
    if not good:
        return {"ok": False, "attempts": tries, "error": "no geometry attempt produced a mesh"}
    best = min(good, key=lambda a: (not a.get("watertight"), a["faces"]))
    return {"ok": True, "pick": best["attempt"], "attempts": tries, "missed": True,
            **{k: best[k] for k in ("mesh", "faces", "missed_pct")}}


def mean_vis(run: Run, cli: str, ref: Path, mesh: Path) -> float | None:
    rc, so, _se, _dt = run([cli, "bench-score", ref, mesh], 1800)
    try:
        return float(json.loads(so)["metrics"]["mean_vis"])
    except (ValueError, KeyError, TypeError):
        return None


def functions_candidate(run: Run, cli: str, py: str, src: Path, prep: dict, geo: dict, target: int, wd: Path) -> dict:
    """FYM-KL1 step 3 (opt-in): the function search as a candidate beside the decimation (see the module doc)."""
    fd = wd / "functions"
    fd.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"kept": False}
    n_in = min(FUNCTIONS_MAX_INPUT, 16 * target)
    base = fd / "input.glb"
    flags = ["--guard-folds"] if prep.get("guard_folds") else []
    rc, _so, se, _dt = run([cli, "decimate", prep["clean_mesh"], "--target-faces", n_in, "-o", base, *flags], 1800)
    if rc not in CLI_WRITTEN or not base.is_file():
        res["error"] = f"input decimate exit {rc}: {_last(se)}"
        return res
    script = Path(__file__).resolve().parents[1] / "structure" / "run.py"
    rc, _so, se, dt = run([py, script, "--in", base, "--out", fd / "run", "--budget", target, "--decline-exit",
                           "--engine", "terms", "--families", "+brep_patches", "--fymesher", cli, "--timeout", 900], 1200)
    res.update(rc=rc, seconds=round(dt, 3), input_faces=n_in)
    out = fd / "run" / "structure.obj"
    if rc == 10:
        res["status"] = "declined"
        return res
    if rc != 0 or not out.is_file():
        res.update(status="failed", error=f"run.py exit {rc}: {_last(se)}")
        return res
    f = mesh_facts(run, cli, out) or {}
    res.update(status="emitted", faces=f.get("faces"), watertight=f.get("watertight"), components=f.get("components"))
    mv_f, mv_g = mean_vis(run, cli, src, out), mean_vis(run, cli, src, Path(geo["mesh"]))
    res.update(mean_vis=mv_f, mean_vis_decimation=mv_g)
    within = f.get("faces") is not None and f["faces"] <= target * (1 + BUDGET_TOL_PCT / 100)
    wins = mv_f is not None and mv_g is not None and mv_f <= mv_g * FUNCTIONS_TIE
    res["kept"] = bool(within and f.get("watertight") and wins)
    if res["kept"]:
        res["mesh"] = str(out)  # `fymesher uv` reads the .obj and writes the .glb the bake takes
    return res


def cage_for(prep: dict, dist_p99: float | None) -> tuple[str, dict]:
    """'auto' on a single-walled source; on a double-walled one a cage from the measured wall gap and deviation."""
    dg = prep.get("diagnose") or {}
    share, gap, diag = dg.get("double_walls_area_share"), dg.get("double_walls_gap"), dg.get("bbox_diag")
    why = {"double_walls_area_share": share, "wall_gap": gap, "bbox_diag": diag, "dist_p99_low_to_high": dist_p99}
    if not (share and gap and diag) or share < DOUBLE_WALL_SHARE:
        return "auto", dict(why, mode="auto (single-walled source: 2 % of the diagonal)")
    c = max(2.0 * gap, 1.25 * (dist_p99 or 0.0))
    c = min(max(c, CAGE_MIN_REL * diag), CAGE_MAX_REL * diag)
    return f"{c:.6g}", dict(why, mode="measured (double-walled source)", cage=round(c, 6))


def dist_p99(run: Run, cli: str, low: Path, high: Path) -> float | None:
    rc, so, _se, _dt = run([cli, "dist", low, high], 900)
    d = _json(so) if rc == 0 else None
    try:
        return float(d["distance"]["ref_to_cand"]["p99"])
    except (TypeError, KeyError, ValueError):
        return None


def finish(run: Run, cli: str, py: str, bake_py: Path, src: Path, prep: dict, geo: dict, target: int, wd: Path,
           tex: int) -> dict:
    """uv + bake from the original. Returns the candidate dict make_lods expects (ok, mesh, faces, missed_pct)."""
    res: dict[str, Any] = {"ok": False, "geometry": geo}
    low = Path(geo["mesh"])
    uvm = wd / "low_uv.glb"
    rc, so, se, dt = run([cli, "uv", low, "-o", uvm, "--texture-size", tex, "--margin-px", 8], 1800)
    res["uv"] = {"rc": rc, "seconds": round(dt, 3), "report": _json(so)}
    if rc != 0 or not uvm.is_file():
        res["error"] = f"fymesher uv exit {rc}: {_last(se)}"
        return res
    p99 = dist_p99(run, cli, low, src)
    cage, cage_why = cage_for(prep, p99)
    res["cage"] = cage_why
    rc, so, se, dt = run([py, bake_py, "--high", src, "--low", uvm, "--out", wd / "bake", "--size", tex,
                          "--unwrap", "none", "--cage", cage, "--miss-fallback", MISS_FALLBACK], 7200)
    res["bake"] = {"rc": rc, "seconds": round(dt, 3), "cage": cage, "miss_fallback": MISS_FALLBACK}
    mesh = wd / "bake" / "low_baked.glb"
    if rc != 0 or not mesh.is_file():
        res["error"] = f"bake.py exit {rc}: {_last(se)}"
        return res
    try:
        rep = json.loads((wd / "bake" / "bake_report.json").read_text())
    except (OSError, ValueError):
        rep = {}
    final = mesh_facts(run, cli, mesh) or {}
    faces = int(rep.get("low_faces") or final.get("faces") or 0)
    res.update(ok=True, mesh=str(mesh), faces=faces, missed_pct=missed_pct(faces, target),
               watertight=final.get("watertight"), components=final.get("components"),
               report={"ray_miss_pct": {k: (v or {}).get("ray_miss_pct") for k, v in (rep.get("maps") or {}).items()
                                        if isinstance(v, dict)},
                       # FYM-KL2: texels the rays missed that took the nearest high point's value (colour maps)
                       "fallback_pct": {k: (v or {}).get("fallback_pct") for k, v in (rep.get("maps") or {}).items()
                                        if isinstance(v, dict)},
                       **{k: rep.get(k) for k in ("size", "unwrap", "uv_overlap_pct", "warnings", "seconds")}})
    return res
