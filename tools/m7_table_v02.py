#!/usr/bin/env python3
"""FYM-M7c table v02: router arm of the frozen binary (main 9613979, slug route_k3) vs the router of CURRENT main
(slug route_k3_main, tools/m7_route_main_v02.py), next to M6, the oracle and the best single arms.

Input: the summary json written by tools/m7_table_v01.py (it evaluates every row against the project's ref_vc with the M6 gate).
Output: docs/m6/BENCH_m7_v02.md (+ an optional hand-written --extra-md appended verbatim). No hand-copied numbers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

FY_ROOT = Path(__file__).resolve().parents[1]
PROP_ORDER = ("barrel", "crate", "cooler", "shotgun", "shambler")
OLD, NEW = "route_k3", "route_k3_main"
GATE_KEYS = ("budget", "iou", "rake", "f1", "col_strict")


def fmt_mult(v: Any) -> str:
    return "-" if v is None else f"{v:+.1f}"


def pfs(ev: dict[str, Any] | None) -> str:
    if not ev:
        return "-"
    return "/".join("P" if ev.get(k) else "F" for k in GATE_KEYS)


def cell_word(row: dict[str, Any] | None) -> str:
    if not row:
        return "not run"
    ev = row.get("eval_ref_vc") or {}
    if row.get("status") != "ok" or not row.get("tris"):
        return f"{row.get('status')} (rc {row.get('rc')})"
    if ev.get("pass_gate_strict"):
        return "PASS"
    if ev.get("pass_gate_col005"):
        return "PASS(+.005)"
    return "fail: " + ",".join(ev.get("blockers_strict") or [])


def selection_stats(rows_by: dict, oracle: dict, slug: str) -> dict[str, int]:
    """Router selection quality: of the cells where a passing (strict / +.005) non-router arm exists, on how many did
    the router return a passing mesh."""
    out = {"cells_with_pass_strict": 0, "picked_pass_strict": 0, "cells_with_pass_col005": 0, "picked_pass_col005": 0,
           "rc3_or_timeout": 0, "picked_failing": 0, "passed": 0}
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            o = oracle.get(f"{s}_L{L}")
            oe = (o or {}).get("eval") or {}
            r = rows_by.get((s, slug, L))
            ev = (r or {}).get("eval_ref_vc") or {}
            if r is None or r.get("status") != "ok" or not r.get("tris"):
                out["rc3_or_timeout"] += 1
            elif ev.get("pass_gate_strict"):
                out["passed"] += 1
            else:
                out["picked_failing"] += 1
            if oe.get("pass_gate_strict"):
                out["cells_with_pass_strict"] += 1
                out["picked_pass_strict"] += int(bool(ev.get("pass_gate_strict")))
            if oe.get("pass_gate_col005"):
                out["cells_with_pass_col005"] += 1
                out["picked_pass_col005"] += int(bool(ev.get("pass_gate_col005")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, help="json from tools/m7_table_v01.py")
    ap.add_argument("--md-out", required=True)
    ap.add_argument("--old-bin", default="out/m7_v01/bin/fymesher_m7 (main 9613979)")
    ap.add_argument("--new-bin", default=None, help="v02 mode: binary label of the current-main router arm")
    ap.add_argument("--extra-md", default=None)
    ap.add_argument("--v03-root", default=None, help="FYM-M7d: out/m7_v03 (attribute arms); writes the v03 table")
    ap.add_argument("--m6-summary", default=None, help="v03 mode: M6 bench_summary_v01.json (game ref_vc rows)")
    ap.add_argument("--json-out", default=None, help="v03 mode: machine-readable v03 summary")
    ap.add_argument("--bin-label", default="out/m7_v03/bin/fymesher-d07b459 (main d07b459)")
    ap.add_argument("--v04-root", default=None, help="FYM-M7e: out/m7_v04 (seam_mode free arms); writes the v04 table")
    ap.add_argument("--v03-json", default=None, help="v04 mode: out/m7_v03/bench_summary_m7_v03.json (v03 arm rows)")
    a = ap.parse_args()
    if a.v04_root:
        if not (a.m6_summary and a.v03_json):
            ap.error("--v04-root needs --m6-summary and --v03-json")
        v04_main(a)
        return
    if a.v03_root:
        if not a.m6_summary:
            ap.error("--v03-root needs --m6-summary")
        v03_main(a)
        return
    if not a.new_bin:
        ap.error("--new-bin is required in v02 mode")
    S = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    rows_by = {(r["short"], r["slug"], r["lod"]): r for r in S["rows"]}
    sums = {d["slug"]: d for d in S["arm_summaries"]}
    oracle = S["oracle_all"]

    singles = [d for d in S["arm_summaries"] if not d["slug"].startswith(("oracle", "route_"))]
    singles.sort(key=lambda d: (-d["lods_strict"], -d["lods_col005"], -(d["median_rake_mult"] or -1e9)))
    best_singles = singles[:3]

    md: list[str] = []
    md.append("# FYM-M7c re-bench v02: router of CURRENT main vs the frozen M7 router (game 5 props, M6 gate)")
    md.append("")
    sum_p = Path(a.summary)
    sum_disp = (
        str(sum_p.resolve().relative_to(FY_ROOT))
        if sum_p.is_absolute() and sum_p.resolve().is_relative_to(FY_ROOT)
        else (sum_p.name if sum_p.is_absolute() else str(sum_p))
    )
    md.append(f"Generated from `{sum_disp}` (written by `tools/m7_table_v01.py`, generated {S.get('generated_at')}). "
              f"v01 (`docs/m6/BENCH_m7_v01.md`) stays as written; this file adds the router arm of current main.")
    md.append("")
    md.append(f"- `route_k3` (old): `scripts/router/route.py` of main 9613979, binary `{a.old_bin}`, k=3, time cap 1800 s.")
    md.append(f"- `route_k3_main` (new): `scripts/router/route.py` + `recipes/tree/router_v1.json` of current main, "
              f"binary `{a.new_bin}`; defaults (k=3, `--pick diverse`, `--second-try closest`), `--time-cap-s 1200`, "
              "outer `timeout -s KILL 1500 prlimit --as=12e9`; a timeout / rc 3 is a recorded result, not retried.")
    md.append("- Gate (ROADMAP M6, same code as v01): tris <= 1.02x budget, S1 IoU >= ref - 0.01, raking MAD <= ref + 0.001, "
              "crease F1 >= ref, colour MAD <= ref (strict; +0.005 noise floor shown), shambler joint loops (no arm has them). "
              "Raking margin m = (ref - cand) / 0.001 (>= -1 ties).")
    md.append("")
    md.append("## 1. Summary")
    md.append("")
    md.append("| arm | props pass of 5 (strict / +.005) | prop-LODs pass of 15 (strict / +.005) | worst blocking metric (strict) | raking margin best / median / worst (x0.001) |")
    md.append("|---|---:|---:|---|---|")
    order = [("M6 best (history)", S["m6_best_summary"]), ("oracle_all (post-hoc ceiling)", sums.get("oracle_all")),
             ("route_k3 OLD (9613979)", sums.get(OLD)), ("route_k3_main NEW (current main)", sums.get(NEW))]
    order += [(f"best single: {d['slug']}", d) for d in best_singles]
    for label, d in order:
        if not d:
            md.append(f"| {label} | - | - | - | - |")
            continue
        md.append(f"| {label} | {d['props_strict']} / {d['props_col005']} | {d['lods_strict']} / {d['lods_col005']} | "
                  f"{d['worst_blocker_strict']} | {fmt_mult(d['best_rake_mult'])} / {fmt_mult(d['median_rake_mult'])} / "
                  f"{fmt_mult(d['worst_rake_mult'])} |")
    md.append("")

    md.append("## 2. Per cell: old router vs current-main router vs oracle")
    md.append("")
    md.append("| prop | LOD | OLD winner | OLD B/I/R/F/C | OLD rake m | OLD result | NEW winner | NEW wall s | NEW B/I/R/F/C | NEW rake m | NEW result | NEW rc-3 best-failing mesh (info only) | oracle arm | oracle result |")
    md.append("|---|---:|---|---|---:|---|---|---:|---|---:|---|---|---|---|")
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            ro, rn = rows_by.get((s, OLD, L)), rows_by.get((s, NEW, L))
            eo = (ro or {}).get("eval_ref_vc")
            en = (rn or {}).get("eval_ref_vc")
            rb = rows_by.get((s, "route_k3_main_bf", L))
            bfw = f"`{rb.get('winner_arm')}` {rb.get('tris')}/{rb.get('budget')}: {cell_word(rb)}" if rb else "-"
            o = oracle.get(f"{s}_L{L}")
            ow = o["slug"] if o else "none"
            ores = cell_word(o["row"] | {"eval_ref_vc": o["eval"]}) if o else "no eligible mesh"
            md.append(
                f"| {s} | L{L} | `{(ro or {}).get('winner_arm') or '-'}` | {pfs(eo if ro and ro.get('tris') else None)} | "
                f"{fmt_mult((eo or {}).get('m_rake'))} | {cell_word(ro)} | `{(rn or {}).get('winner_arm') or '-'}` | "
                f"{(rn or {}).get('wall_s', '-')} | {pfs(en if rn and rn.get('tris') else None)} | {fmt_mult((en or {}).get('m_rake'))} | "
                f"{cell_word(rn)} | {bfw} | `{ow}` | {ores} |"
            )
    md.append("")

    md.append("## 3. Router selection quality")
    md.append("")
    md.append("| router | passed (strict) | returned a failing mesh | rc 3 / timeout / no mesh | cells where a strict-passing arm exists: router passed | same at +.005 colour |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for slug in (OLD, NEW):
        st = selection_stats(rows_by, oracle, slug)
        md.append(f"| `{slug}` | {st['passed']}/15 | {st['picked_failing']}/15 | {st['rc3_or_timeout']}/15 | "
                  f"{st['picked_pass_strict']}/{st['cells_with_pass_strict']} | {st['picked_pass_col005']}/{st['cells_with_pass_col005']} |")
    md.append("")
    if a.extra_md and Path(a.extra_md).is_file():
        md.append(Path(a.extra_md).read_text(encoding="utf-8").rstrip())
        md.append("")
    Path(a.md_out).write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {a.md_out}")




# ---------------------------------------------------------------- FYM-M7d: v03 (attribute arms, own texture)
V03_ARMS = (
    ("attr_a1_slide", "A1 keep-UV: clean.t210 + decimate.qem, seam_mode slide (defaults, stall guard on)"),
    ("attr_a2_nw003", "A2 = A1 + normal_weight 0.03"),
    ("attr_a3_ncost", "A3 = A1 + normal_creases cost"),
    ("lod_auto", "L make_lods.py --route auto (keep-UV or bake per lod_tree.json)"),
)
V03_INFO = (("lod_auto_bakecand", "INFO ONLY, not in any oracle: the bake candidate make_lods built but did not deliver"),)


def _blockers(ev: dict[str, Any] | None) -> str:
    if not ev:
        return "-"
    return ",".join(ev.get("blockers_strict") or []) or "none"


def v03_main(a: argparse.Namespace) -> None:
    import sys
    sys.path.insert(0, str(FY_ROOT / "tools"))
    import m7_table_v01 as T1  # noqa: E402

    S = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    m6 = json.loads(Path(a.m6_summary).read_text(encoding="utf-8"))
    refs, _ = T1.collect_m6_refs(m6)
    root = Path(a.v03_root)
    slugs = [sl for sl, _ in V03_ARMS]
    info_slugs = [sl for sl, _ in V03_INFO]
    rows, by_key = T1.collect_m7_rows(root, slugs + info_slugs)
    for r in rows:
        r["eval_ref_vc"] = T1.eval_row_vs_ref(r, refs.get((r["short"], "ref_vc", r["lod"])),
                                              is_char=(r["short"] == "shambler"))
        meta = json.loads((root / "geo" / r["short"] / r["slug"] / f"L{r['lod']}" / "_meta.json").read_text())
        r["stop"] = meta.get("stop")
        r["route"] = meta.get("route")
    rows_by = {(r["short"], r["slug"], r["lod"]): r for r in rows}
    sums = {d["slug"]: d for d in S["arm_summaries"]}
    old_oracle = S["oracle_all"]

    def ev_map(slug: str) -> dict[tuple[str, int], dict[str, Any]]:
        return {(s, L): rows_by[(s, slug, L)]["eval_ref_vc"] for s in PROP_ORDER for L in (0, 1, 2)
                if (s, slug, L) in rows_by}

    arm_sums = {sl: T1.summarize_arm(sl, ev_map(sl)) for sl in slugs + info_slugs}
    oracle_attr: dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    oracle_v03: dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            c = [(rows_by[(s, sl, L)], rows_by[(s, sl, L)]["eval_ref_vc"]) for sl in slugs if (s, sl, L) in rows_by]
            oa = T1.pick_oracle_row(c)
            if oa:
                oracle_attr[(s, L)] = oa
            o = old_oracle.get(f"{s}_L{L}")
            c2 = c + ([(o["row"], o["eval"])] if o else [])
            ov = T1.pick_oracle_row(c2)
            if ov:
                oracle_v03[(s, L)] = ov
    o_attr_sum = T1.summarize_arm("oracle_attr", {k: v[1] for k, v in oracle_attr.items()})
    o_v03_sum = T1.summarize_arm("oracle_v03", {k: v[1] for k, v in oracle_v03.items()})

    md: list[str] = []
    md.append("# FYM-M7d re-bench v03: attribute-preserving arms (original UVs + textures, no game re-bake) and the "
              "LOD chain command (game 5 props, M6 gate)")
    md.append("")
    md.append(f"Generated by `tools/m7_table_v02.py --v03-root` from `out/m7_v03/` (this lane) and the v02 summary "
              f"`out/m7_v01/bench_summary_m7_v01.json` (M6, oracle, router rows unchanged). Binary `{a.bin_label}`. "
              "v01 / v02 stay as written.")
    md.append("")
    md.append("- Input of every arm: the project's textured `bakeref_v01.glb` per prop (bench frame; POSITION / NORMAL / "
              "TEXCOORD_0, 1 material, 3 images; about 2 M triangles), not the POSITION-only `clean_v01.glb` of v01 / v02.")
    for sl, d in V03_ARMS + V03_INFO:
        md.append(f"- `{sl}`: {d}.")
    md.append("- Geometry: the project's `score_sharp_v01.py` (via `tools/m7_run_v01.py score --skip-a2 --all-items`) on the "
              "position-welded mesh, exactly as v01 / v02.")
    md.append("- Colour: the project's `bl_render_atlas.py` renders the output GLB with its OWN material + UVs (no xatlas, no "
              "game bake): `tools/m7_attr_arm_v03.py measure`. Validity check: the same path on the project's pre-baked "
              "`VC_L0..2.glb` reproduces the stored M6 `ref_vc_prebaked` colour (hand-back / section 4).")
    md.append("- Gate as v01 / v02: tris <= 1.02x budget, S1 IoU >= ref - 0.01, raking MAD <= ref + 0.001, crease F1 >= "
              "ref, colour MAD <= ref (strict; +0.005 shown), shambler joint loops (no arm has them). Over-budget cells "
              "FAIL; their metrics are shown as info.")
    md.append("")
    md.append("## 1. Summary")
    md.append("")
    md.append("| arm | props pass of 5 (strict / +.005) | prop-LODs pass of 15 (strict / +.005) | at budget of 15 | "
              "worst blocking metric (strict) | raking margin best / median / worst (x0.001, at-budget cells) |")
    md.append("|---|---:|---:|---:|---|---|")
    order = [("M6 best (history)", S["m6_best_summary"]), ("oracle_all v02 (post-hoc ceiling)", sums.get("oracle_all")),
             ("route_k3_main v02 (router, current main)", sums.get("route_k3_main"))]
    order += [(f"`{sl}`", arm_sums[sl]) for sl in slugs + info_slugs]
    order += [("oracle of the 4 v03 arms", o_attr_sum), ("**oracle_v03 (v02 oracle + v03 arms)**", o_v03_sum)]
    for label, d in order:
        if not d:
            md.append(f"| {label} | - | - | - | - | - |")
            continue
        md.append(f"| {label} | {d['props_strict']} / {d['props_col005']} | {d['lods_strict']} / {d['lods_col005']} | "
                  f"{d.get('lods_budget', '-')} | {d['worst_blocker_strict']} | {fmt_mult(d['best_rake_mult'])} / "
                  f"{fmt_mult(d['median_rake_mult'])} / {fmt_mult(d['worst_rake_mult'])} |")
    md.append("")
    md.append("## 2. Per cell")
    md.append("")
    md.append("Each arm: `tris/budget` then B/I/R/F/C (P = pass, F = fail; strict) and the result. Info metrics of "
              "over-budget cells: IoU, raking MAD, F1, colour MAD.")
    md.append("")
    md.append("| prop | LOD | " + " | ".join(f"`{sl}`" for sl in slugs + info_slugs) + " | v02 oracle | **v03 oracle** |")
    md.append("|---|---:|" + "---|" * (len(slugs) + len(info_slugs) + 2))
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            cells = []
            for sl in slugs + info_slugs:
                r = rows_by.get((s, sl, L))
                if not r or not r.get("tris"):
                    cells.append(cell_word(r))
                    continue
                ev = r["eval_ref_vc"]
                info = ""
                if not r.get("at_budget"):
                    info = (f" (info: IoU {T1.fmt(r.get('s1_iou_mean'), 3)}, rake {T1.fmt(r.get('c_mad_flt'), 4)}, "
                            f"F1 {T1.fmt(r.get('b_f1'), 3)}, col {T1.fmt(r.get('colour_mad'), 4)})")
                route = f" [{r['route']}]" if r.get("route") else ""
                cells.append(f"{r['tris']}/{r['budget']}{route} {pfs(ev)} {cell_word(r)}{info}")
            o = old_oracle.get(f"{s}_L{L}")
            ow = f"`{o['slug']}` {cell_word(o['row'] | {'eval_ref_vc': o['eval']})}" if o else "none"
            ov = oracle_v03.get((s, L))
            ovw = f"`{ov[0]['slug']}` {cell_word(ov[0] | {'eval_ref_vc': ov[1]})}" if ov else "none"
            md.append(f"| {s} | L{L} | " + " | ".join(cells) + f" | {ow} | {ovw} |")
    md.append("")
    md.append("## 3. Blocking metrics per arm (strict, cells of 15; one cell can have several)")
    md.append("")
    keys = ("budget", "iou", "rake", "f1", "colour", "joint_loops", "missing_or_failed")
    md.append("| arm | " + " | ".join(keys) + " |")
    md.append("|---|" + "---:|" * len(keys))
    for label, d in [(f"`{sl}`", arm_sums[sl]) for sl in slugs + info_slugs] + [("oracle_v03", o_v03_sum),
                                                                   ("oracle_all v02", sums.get("oracle_all"))]:
        bc = (d or {}).get("blockers_strict") or {}
        md.append(f"| {label} | " + " | ".join(str(bc.get(k, 0)) for k in keys) + " |")
    md.append("")
    md.append("## 4. Runs (cell | arm | rc | seconds | faces / budget | stop reason or LOD route)")
    md.append("")
    md.append("| prop | LOD | arm | rc | s | faces / budget | stop / route |")
    md.append("|---|---:|---|---:|---:|---|---|")
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            for sl in slugs:
                r = rows_by.get((s, sl, L))
                if not r:
                    md.append(f"| {s} | L{L} | `{sl}` | - | - | not run | - |")
                    continue
                stop = str(r.get("stop") or "").replace("|", "/")
                if len(stop) > 140:
                    stop = stop[:140] + "..."
                md.append(f"| {s} | L{L} | `{sl}` | {r.get('rc')} | {r.get('wall_s')} | {r.get('tris')} / "
                          f"{r.get('budget')} | {stop} |")
    md.append("")
    if a.extra_md and Path(a.extra_md).is_file():
        md.append(Path(a.extra_md).read_text(encoding="utf-8").rstrip())
        md.append("")
    Path(a.md_out).write_text("\n".join(md), encoding="utf-8")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({
            "rows": rows, "arm_summaries": list(arm_sums.values()) + [o_attr_sum, o_v03_sum],
            "oracle_v03": {f"{s}_L{L}": {"slug": v[0]["slug"], "eval": v[1]} for (s, L), v in oracle_v03.items()},
        }, indent=1, default=str), encoding="utf-8")
    print(f"wrote {a.md_out}")


# ---------------------------------------------------------------- FYM-M7e: v04 (seam_mode free arms)
V04_ARMS = (
    ("attr_f1_free", "F1 keep-UV: clean.t210 + decimate.qem, attributes.seam_mode free (stall guard default on)"),
    ("attr_f2_free_nw003", "F2 = F1 + attributes.normal_weight 0.03"),
    ("attr_f3_free_nosg", "F3 = F1 + decimate.qem stall_guard false (run only where F1 stopped at error_bound)"),
)
V03_ORACLE_SLUGS = tuple(sl for sl, _ in V03_ARMS)  # the bake candidate stays info only


def watertight_ok(meta: dict[str, Any]) -> bool | None:
    """WATERTIGHT RULE (GOALS.md, 2026-12-13): no opened seam, no new boundary loop, and a closed input (0 welded
    boundary edges) gives a closed output. None = not measurable (no mesh)."""
    ar = meta.get("attr_report") or {}
    bin_, bout = meta.get("boundary_edges_in"), meta.get("boundary_edges_out")
    if bout is None:
        return None
    if (ar.get("opened_seams") or 0) != 0:
        return False
    li, lo = ar.get("boundary_loops_in"), ar.get("boundary_loops_out")
    if li is not None and lo is not None and lo > li:
        return False
    if bin_ == 0 and bout != 0:
        return False
    return True


def oracle_over(cells: dict[tuple[str, int], list[tuple[dict[str, Any], dict[str, Any]]]],
                pick) -> dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any]]]:
    """Per (prop, LOD) the best candidate by `pick` (m7_table_v01.pick_oracle_row); rows flagged watertight False
    never enter (hard guard)."""
    out = {}
    for k, cands in cells.items():
        o = pick([(r, e) for r, e in cands if r.get("watertight") is not False])
        if o:
            out[k] = o
    return out


def v04_main(a: argparse.Namespace) -> None:
    import sys
    sys.path.insert(0, str(FY_ROOT / "tools"))
    import m7_table_v01 as T1  # noqa: E402

    S = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    m6 = json.loads(Path(a.m6_summary).read_text(encoding="utf-8"))
    V3 = json.loads(Path(a.v03_json).read_text(encoding="utf-8"))
    refs, _ = T1.collect_m6_refs(m6)
    root = Path(a.v04_root)
    slugs = [sl for sl, _ in V04_ARMS]
    rows, _ = T1.collect_m7_rows(root, slugs)
    for r in rows:
        r["eval_ref_vc"] = T1.eval_row_vs_ref(r, refs.get((r["short"], "ref_vc", r["lod"])),
                                              is_char=(r["short"] == "shambler"))
        meta = json.loads((root / "geo" / r["short"] / r["slug"] / f"L{r['lod']}" / "_meta.json").read_text())
        ar = meta.get("attr_report") or {}
        r.update({"stop": meta.get("stop"), "stopped": meta.get("stopped"), "faces_out": meta.get("faces_out"),
                  "uv_flips_out": ar.get("uv_flips_out"), "opened_seams": ar.get("opened_seams"),
                  "boundary_edges_in": meta.get("boundary_edges_in"),
                  "boundary_edges_out": meta.get("boundary_edges_out"),
                  "boundary_loops_in": ar.get("boundary_loops_in"), "boundary_loops_out": ar.get("boundary_loops_out"),
                  "watertight": watertight_ok(meta)})
    rows_by = {(r["short"], r["slug"], r["lod"]): r for r in rows}
    v3_by = {(r["short"], r["slug"], r["lod"]): r for r in V3["rows"]}
    sums = {d["slug"]: d for d in S["arm_summaries"]}
    v3_sums = {d["slug"]: d for d in V3["arm_summaries"]}
    old_oracle = S["oracle_all"]

    def ev_map(slug: str) -> dict[tuple[str, int], dict[str, Any]]:
        return {(s, L): rows_by[(s, slug, L)]["eval_ref_vc"] for s in PROP_ORDER for L in (0, 1, 2)
                if (s, slug, L) in rows_by}

    # F3 runs only where F1 stopped at error_bound; elsewhere F3 = F1 (stall guard never fired: same run)
    def f3_eff(s: str, L: int) -> dict[str, Any] | None:
        return rows_by.get((s, "attr_f3_free_nosg", L)) or rows_by.get((s, "attr_f1_free", L))

    arm_sums = {sl: T1.summarize_arm(sl, ev_map(sl)) for sl in slugs[:2]}
    arm_sums["attr_f3_free_nosg"] = T1.summarize_arm(
        "attr_f3_free_nosg (F1 where not run)",
        {(s, L): f3_eff(s, L)["eval_ref_vc"] for s in PROP_ORDER for L in (0, 1, 2) if f3_eff(s, L)})
    cells_v04: dict[tuple[str, int], list] = {}
    cells_all: dict[tuple[str, int], list] = {}
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            c4 = [(rows_by[(s, sl, L)], rows_by[(s, sl, L)]["eval_ref_vc"]) for sl in slugs if (s, sl, L) in rows_by]
            cells_v04[(s, L)] = c4
            c3 = [(v3_by[(s, sl, L)], v3_by[(s, sl, L)]["eval_ref_vc"]) for sl in V03_ORACLE_SLUGS
                  if (s, sl, L) in v3_by]
            o = old_oracle.get(f"{s}_L{L}")
            cells_all[(s, L)] = c4 + c3 + ([(o["row"], o["eval"])] if o else [])
    oracle_f = oracle_over(cells_v04, T1.pick_oracle_row)
    oracle_v04 = oracle_over(cells_all, T1.pick_oracle_row)
    o_f_sum = T1.summarize_arm("oracle_free", {k: v[1] for k, v in oracle_f.items()})
    o_v04_sum = T1.summarize_arm("oracle_v04", {k: v[1] for k, v in oracle_v04.items()})

    md: list[str] = []
    md.append("# FYM-M7e re-bench v04: keep-UV decimation with `seam_mode: \"free\"` (lane X3b) on the game 5 props "
              "(original UVs + textures, no game re-bake; M6 gate)")
    md.append("")
    md.append(f"Generated by `tools/m7_table_v02.py --v04-root` from `out/m7_v04/` (this lane), the v03 summary "
              f"`out/m7_v03/bench_summary_m7_v03.json` and the v02 summary `out/m7_v01/bench_summary_m7_v01.json` "
              f"(M6, oracle, router rows unchanged; v03 arms not re-run). Binary `{a.bin_label}`.")
    md.append("")
    md.append("- Input: the project's textured `bakeref_v01.glb` per prop, as v03.")
    for sl, d in V04_ARMS:
        md.append(f"- `{sl}`: {d}.")
    md.append("- Scoring exactly as v03: geometry = the project's `score_sharp_v01.py` on the position-welded mesh; colour = "
              "the project's `bl_render_atlas.py` on the output's own material + UVs + texture. Validity check (barrel, the project's "
              "pre-baked `VC_L0..2.glb` the same way) reproduces the stored M6 `ref_vc_prebaked` colour bit-identically.")
    md.append("- Gate as v01..v03 (tris <= 1.02x budget, IoU >= ref - 0.01, raking <= ref + 0.001, F1 >= ref, colour "
              "<= ref strict / +.005, shambler joint loops). WATERTIGHT RULE: a cell with an opened seam, a new "
              "boundary loop, or a closed input that comes out open never enters an oracle (column `wt`).")
    md.append("")
    md.append("## 1. Summary")
    md.append("")
    md.append("| arm | props pass of 5 (strict / +.005) | prop-LODs pass of 15 (strict / +.005) | at budget of 15 | "
              "worst blocking metric (strict) | raking margin best / median / worst (x0.001, at-budget cells) |")
    md.append("|---|---:|---:|---:|---|---|")
    order = [("M6 best (history)", S["m6_best_summary"]), ("oracle_all v02", sums.get("oracle_all")),
             ("`attr_a1_slide` v03", v3_sums.get("attr_a1_slide")), ("oracle_v03 (v02 + v03 arms)", v3_sums.get("oracle_v03"))]
    order += [(f"`{sl}`", arm_sums[sl]) for sl in slugs]
    order += [("oracle of the v04 free arms", o_f_sum), ("**oracle_v04 (v02 + v03 + v04 arms)**", o_v04_sum)]
    for label, d in order:
        if not d:
            md.append(f"| {label} | - | - | - | - | - |")
            continue
        md.append(f"| {label} | {d['props_strict']} / {d['props_col005']} | {d['lods_strict']} / {d['lods_col005']} | "
                  f"{d.get('lods_budget', '-')} | {d['worst_blocker_strict']} | {fmt_mult(d['best_rake_mult'])} / "
                  f"{fmt_mult(d['median_rake_mult'])} / {fmt_mult(d['worst_rake_mult'])} |")
    md.append("")
    md.append("## 2. Runs: faces vs budget, stop, UV flips, opened seams, watertight")
    md.append("")
    md.append("| prop | LOD | arm | rc | s | peak RSS MB | faces / budget | at budget | stopped | UV flips | opened seams "
              "| boundary edges in / out | wt |")
    md.append("|---|---:|---|---:|---:|---:|---|---|---|---:|---:|---|---|")
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            for sl in slugs:
                r = rows_by.get((s, sl, L))
                if not r:
                    md.append(f"| {s} | L{L} | `{sl}` | - | - | - | not run | - | - | - | - | - | - |")
                    continue
                rss = round((r.get("peak_kb") or 0) / 1024)
                md.append(f"| {s} | L{L} | `{sl}` | {r.get('rc')} | {r.get('wall_s')} | {rss} | {r.get('tris')} / "
                          f"{r.get('budget')} | {'yes' if r.get('at_budget') else 'no'} | {r.get('stopped')} | "
                          f"{r.get('uv_flips_out')} | {r.get('opened_seams')} | {r.get('boundary_edges_in')} / "
                          f"{r.get('boundary_edges_out')} | {r.get('watertight')} |")
    md.append("")
    md.append("## 3. Per cell vs the project's VC lane (B/I/R/F/C: P = pass, F = fail; strict)")
    md.append("")
    md.append("| prop | LOD | " + " | ".join(f"`{sl}`" for sl in slugs) + " | v03 oracle | **v04 oracle** | v04 blockers |")
    md.append("|---|---:|" + "---|" * (len(slugs) + 3))
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            cells = []
            for sl in slugs:
                r = rows_by.get((s, sl, L))
                if not r or not r.get("tris"):
                    cells.append(cell_word(r))
                    continue
                info = (f" (IoU {T1.fmt(r.get('s1_iou_mean'), 3)}, rake {T1.fmt(r.get('c_mad_flt'), 4)}, "
                        f"F1 {T1.fmt(r.get('b_f1'), 3)}, col {T1.fmt(r.get('colour_mad'), 4)})")
                cells.append(f"{r['tris']}/{r['budget']} {pfs(r['eval_ref_vc'])} {cell_word(r)}{info}")
            o3 = (V3.get("oracle_v03") or {}).get(f"{s}_L{L}")
            o3w = (f"`{o3['slug']}` " + ("PASS" if o3["eval"].get("pass_gate_strict") else
                   "fail: " + ",".join(o3["eval"].get("blockers_strict") or []))) if o3 else "none"
            ov = oracle_v04.get((s, L))
            ovw = f"`{ov[0]['slug']}` {cell_word(ov[0] | {'eval_ref_vc': ov[1]})}" if ov else "none (no eligible mesh)"
            bl = _blockers(ov[1]) if ov else "budget (no at-budget mesh)"
            md.append(f"| {s} | L{L} | " + " | ".join(cells) + f" | {o3w} | {ovw} | {bl} |")
    md.append("")
    md.append("## 4. Blocking metrics (strict, cells of 15; one cell can have several)")
    md.append("")
    keys = ("budget", "iou", "rake", "f1", "colour", "joint_loops", "missing_or_failed", "missing")
    md.append("| arm | " + " | ".join(keys) + " |")
    md.append("|---|" + "---:|" * len(keys))
    for label, d in [(f"`{sl}`", arm_sums[sl]) for sl in slugs] + [
            ("oracle_free", o_f_sum), ("oracle_v04", o_v04_sum), ("oracle_v03", v3_sums.get("oracle_v03"))]:
        bc = (d or {}).get("blockers_strict") or {}
        md.append(f"| {label} | " + " | ".join(str(bc.get(k, 0)) for k in keys) + " |")
    md.append("")
    if a.extra_md and Path(a.extra_md).is_file():
        md.append(Path(a.extra_md).read_text(encoding="utf-8").rstrip())
        md.append("")
    Path(a.md_out).write_text("\n".join(md), encoding="utf-8")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({
            "rows": rows, "arm_summaries": list(arm_sums.values()) + [o_f_sum, o_v04_sum],
            "oracle_v04": {f"{s}_L{L}": {"slug": v[0]["slug"], "eval": v[1]} for (s, L), v in oracle_v04.items()},
        }, indent=1, default=str), encoding="utf-8")
    print(f"wrote {a.md_out}")


if __name__ == "__main__":
    main()
