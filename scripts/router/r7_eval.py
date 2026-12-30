#!/usr/bin/env python3
"""FYM-R7: measure `route.py --wt-preference` and `--keep-inner-parts` on the PRE-REGISTERED set of the FYM-R7 hand-back
(FYM-R6's 86 models + 24 held-out public models).

    python3 scripts/router/r7_eval.py select --bin CLI --out HELDOUT.json
    python3 scripts/router/r7_eval.py routes --bin CLI --fixtures DIR --work DIR --heldout HELDOUT.json
                                             --r6-signals SIG.json --out ROUTES.json [--only ID ...]
    python3 scripts/router/r7_eval.py table  --routes ROUTES.json [--json SUMMARY.json]

routes: per model ONE real route `--consolidate off --wt-preference absolute --keep-inner-parts on` (every candidate
stays on disk), `fymesher diagnose` of the input and (when the input has >= 1 inner part) of every guard-passing
candidate; when the layers rule fires on the input also the same route with `--consolidate auto` (FYM-R7 item 6).
table: every switch combination is REPLAYED from those route.json files with route.py's own `select_with_preferences`
(the WT preference and the inner-parts check only re-rank candidates that already exist; they never add one), and the
replay of (absolute, on) is checked against the real run. Today = (banded, off). Budget min(5000, faces // 4), --want
tris; W / T / L: dB = 20 log10(new / today) of the winner's mean_vis, tie band 0.2 dB (owner's rule), loss > 1 dB =
regression. One model at a time, resumable (a model already in OUT is skipped); every CLI call under
`timeout -s KILL 900 prlimit --as=12000000000`, every route under `timeout -s KILL 3600`.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import purpose as purpose_mod  # noqa: E402
import r6_eval  # noqa: E402
import route  # noqa: E402

BENCH = Path.home() / ".cache" / "fymesher-bench"
TIE_DB, LOSS_DB = 0.2, 1.0
MAX_FACES = 1_000_000
N_EACH = 12
SYNTH_CAP = 300  # bounded top-up scan
USED_FILES = ["FYM-DG2-diagnose-verdict-and-double-shell-signal.md", "FYM-R5-router-arm-for-generated-meshes.md",
              "FYM-R5m-onto-main.md", "FYM-R5v-validate.md", "FYM-R6-router-uses-the-layers-signal.md"]
CONFIGS = {  # name: (wt_preference, keep_inner_parts)
    "today": ("banded", "off"), "wt_absolute": ("absolute", "off"), "wt_wide": ("wide", "off"),
    "keep_inner": ("banded", "on"), "absolute+keep": ("absolute", "on"), "wide+keep": ("wide", "on"),
}
R7_REASONS = ({route.WT_PREFERENCE_REASON, route.KEEP_INNER_PARTS_REASON}
              | {route.WT_ALWAYS_REASON.format(mode=m) for m in route.WT_PREFERENCE_MODES})


def load(p: Path | None) -> dict:
    return json.loads(p.read_text()) if p and p.is_file() else {}


def save(p: Path, d: dict) -> None:
    p.write_text(json.dumps(d, indent=1, sort_keys=True, default=str) + "\n")


# ---------------------------------------------------------------- select the held-out 24 (pre-registered rule)
def used_text(handbacks: Path) -> str:
    t = "".join((handbacks / f).read_text() for f in USED_FILES if (handbacks / f).is_file())
    for f in ("scripts/router/data/r5_split.json", "scripts/diagnose/dg2_eval.py", "scripts/router/r6_eval.py",
              "scripts/router/r5_eval.py"):
        if (REPO / f).is_file():
            t += (REPO / f).read_text()
    arts = []
    for pre in ("FYM-R5*", "FYM-DG2*", "FYM-R6*"):
        arts += sorted(glob.glob(str(handbacks / "artefacts" / pre / "*")))
    for p in arts:
        try:
            t += Path(p).read_text()
        except (OSError, UnicodeDecodeError):
            pass
    return t


def info_row(bin_: str, mesh: Path) -> dict:
    rc, out, err, wall = r6_eval.cli(bin_, "info", str(mesh))
    if rc != 0:
        return {"info_rc": rc, "error": err.strip()[-200:]}
    t = json.loads(out)["topology"]
    return {"info_rc": 0, "faces": int(t["faces"]), "components": int(t["components"])}


def phase_select(a) -> int:
    used = used_text(a.handbacks)
    models = json.loads((REPO / "scripts" / "bench" / "models.json").read_text())["models"]
    pool = sorted(m["id"] for m in models if m.get("licence_class") == "open" and m["id"] not in used)
    res: dict = {"pool": [], "rows": {}, "single": [], "multi": [], "synthetic_topup": []}
    for mid in pool:
        mesh = r6_eval.dg2_resolve(mid, a.bench, a.bench)
        if mesh is None:
            continue
        res["pool"].append(mid)
        row = {"path": str(mesh), **info_row(a.bin, mesh)}
        res["rows"][mid] = row
    for mid in res["pool"]:
        r = res["rows"][mid]
        if r.get("info_rc") != 0 or r["faces"] > MAX_FACES:
            continue
        if r["components"] == 1 and len(res["single"]) < N_EACH:
            res["single"].append(mid)
        elif r["components"] >= 2 and len(res["multi"]) < N_EACH:
            d = r6_eval.diagnose_signals(a.bin, Path(r["path"]))
            r["inner_parts"] = d.get("inner_parts")
            if isinstance(d.get("inner_parts"), int) and d["inner_parts"] >= 1:
                res["multi"].append(mid)
        print(mid, r, file=sys.stderr)
    if len(res["multi"]) < N_EACH:
        man = json.loads((a.bench / "synthetic" / "manifest.json").read_text())
        ids = sorted(it["id"] for it in man["items"] if it["id"].endswith("__clean") and it["id"] not in used)
        for mid in ids[:SYNTH_CAP]:
            if len(res["multi"]) >= N_EACH:
                break
            mesh = a.bench / "synthetic" / "meshes" / f"{mid}.glb"
            r = {"path": str(mesh), **info_row(a.bin, mesh)}
            if r.get("info_rc") != 0 or r["components"] < 2 or r["faces"] > MAX_FACES:
                continue
            d = r6_eval.diagnose_signals(a.bin, mesh)
            r["inner_parts"] = d.get("inner_parts")
            res["rows"][mid] = r
            if isinstance(d.get("inner_parts"), int) and d["inner_parts"] >= 1:
                res["multi"].append(mid)
                res["synthetic_topup"].append(mid)
    save(a.out, res)
    print(json.dumps({k: res[k] for k in ("single", "multi", "synthetic_topup")}, indent=1))
    return 0


# ---------------------------------------------------------------- routes
def all_models(heldout: dict) -> list[tuple[str, str]]:
    out = list(r6_eval.models())
    out += [(m, "HELD_SINGLE") for m in heldout.get("single", [])]
    out += [(m, "HELD_MULTI") for m in heldout.get("multi", [])]
    return out


def resolve(mid: str, a, heldout: dict) -> Path | None:
    hr = (heldout.get("rows") or {}).get(mid)
    if hr:
        return Path(hr["path"])
    return r6_eval.resolve(mid, a.bench, a.fixtures)


def run_route(a, mesh: Path, budget: int, out: Path, *extra: str) -> dict:
    t0 = time.monotonic()
    cmd = ["timeout", "-s", "KILL", "3600", sys.executable, str(HERE / "route.py"), "--in", str(mesh), "--budget",
           str(budget), "--out", str(out), "--want", "tris", "--fymesher", a.bin, *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    row = {"rc": p.returncode, "wall_s": round(time.monotonic() - t0, 3), "args": list(extra),
           "route_json": str(out / "route.json")}
    if not (out / "route.json").is_file():
        row["error"] = p.stderr.strip()[-400:]
    return row


def diag_candidates(a, doc: dict) -> dict:
    """inner_parts of every candidate whose only guard reasons are FYM-R7's (the ones a replay may select)."""
    res = {}
    for r in doc.get("candidates") or []:
        cp = r.get("candidate_path")
        if not cp or any(g not in R7_REASONS for g in r.get("guard_reasons") or []):
            continue
        d = r6_eval.diagnose_signals(a.bin, Path(cp))
        res[cp] = {"inner_parts": d.get("inner_parts"), "seconds": d.get("seconds"), "rc": d.get("rc")}
    return res


def phase_routes(a) -> int:
    heldout = load(a.heldout)
    sig6 = load(a.r6_signals)
    res = load(a.out)
    for mid, group in all_models(heldout):
        if (a.only and mid not in a.only) or mid in res:
            continue
        mesh = resolve(mid, a, heldout)
        faces = (sig6.get(mid) or {}).get("faces") or ((heldout.get("rows") or {}).get(mid) or {}).get("faces")
        if mesh is None or not mesh.is_file():
            res[mid] = {"id": mid, "group": group, "error": "mesh not found"}
            save(a.out, res)
            continue
        if not faces:
            faces = info_row(a.bin, mesh).get("faces")
        budget = max(4, min(5000, int(faces) // 4))
        cell: dict = {"id": mid, "group": group, "budget": budget, "faces": faces, "path": str(mesh)}
        din = r6_eval.diagnose_signals(a.bin, mesh)
        cell["input"] = din
        fired, _ = route.consolidation_fires(din, route.LAYERS_RULES)
        cell["layers_fired"] = fired
        base = ["--wt-preference", "absolute", "--keep-inner-parts", "on"]
        for mode in (("off", "auto") if fired else ("off",)):
            out = a.work / "routes" / f"{mid}_{mode}"
            rr = run_route(a, mesh, budget, out, "--consolidate", mode, *base)
            doc = load(Path(rr["route_json"]))
            if isinstance(din.get("inner_parts"), int) and din["inner_parts"] >= 1 and doc:
                rr["cand_inner"] = diag_candidates(a, doc)
            cell[mode] = rr
        res[mid] = cell
        print(mid, group, "fired" if fired else "-", "inner", din.get("inner_parts"),
              {m: (cell[m].get("rc"), cell[m].get("wall_s")) for m in ("off", "auto") if m in cell}, file=sys.stderr)
        save(a.out, res)
    return 0


# ---------------------------------------------------------------- replay + tables
def replay(doc: dict, cand_inner: dict, in_inner, wt_mode: str, keep: str) -> dict:
    rows = copy.deepcopy(doc["candidates"])
    for r in rows:
        r["guard_reasons"] = [g for g in r.get("guard_reasons") or [] if g not in R7_REASONS]
        if r.get("interior_dropped_by_design") or route.INNER_PARTS_LOST_REASON not in r["guard_reasons"]:
            r.pop("inner_parts_lost", None)
        r.pop("interior_dropped_by_design", None)
    cons = doc.get("consolidate") or {}
    cons_wt = bool(cons.get("fired")) and not cons.get("skipped")
    in_be = route.input_boundary_edges(doc.get("properties") or {}, doc.get("input_self_score") or {})
    wt_active, skipped_open = route.wt_preference_state(wt_mode, cons_active=cons_wt, input_boundary_edges=in_be)
    pplan = purpose_mod.plan(None)
    budget = int(doc["budget"])

    def lost(i: int):
        n_out = (cand_inner.get(rows[i].get("candidate_path")) or {}).get("inner_parts")
        return route.inner_parts_lost({"inner_parts": in_inner}, {"inner_parts": n_out}), {"output_inner_parts": n_out}

    passing_wt = any(not r["guard_reasons"] and route.is_watertight(r) for r in rows if r.get("metrics"))
    w, _, wt_rec, ip = route.select_with_preferences(
        rows, select_fn=lambda rs: purpose_mod.select(rs, pplan, budget, m2=False), wt_mode=wt_mode,
        wt_active=wt_active, keep_inner=keep == "on", inner_lost_fn=lost, by_design=False,
        skipped_open_input=skipped_open, input_be=in_be)
    out = {"winner": None, "status": "no_candidate_passed", "passing_watertight_existed": passing_wt,
           "wt_verdict": (wt_rec or {}).get("verdict") or ("watertight_preferred" if (wt_rec or {}).get("demoted_rows")
                                                         else ("watertight_skipped" if (wt_rec or {}).get("skipped_loss_db")
                                                               else None)),
           "wt_loss_db": (wt_rec or {}).get("loss_db", (wt_rec or {}).get("skipped_loss_db")),
           "checked": len(ip["checked"])}
    if w is not None:
        m = rows[w]["metrics"]
        cp = rows[w].get("candidate_path")
        out.update(status="ok", winner=rows[w]["arm"], row=w, mean_vis=m.get("mean_vis"),
                   watertight=route.is_watertight(rows[w]), tris_out=m.get("tris_out"),
                   components_out=m.get("components_out"),
                   budget_met=m.get("tris_out") is not None and m["tris_out"] <= route.BUDGET_TOL * budget,
                   candidate_path=cp, out_inner=(cand_inner.get(cp) or {}).get("inner_parts"))
        out["inner_lost"] = (route.inner_parts_lost({"inner_parts": in_inner}, {"inner_parts": out["out_inner"]})
                             if isinstance(in_inner, int) and in_inner >= 1 else False)
    return out


def wtl(today: dict, new: dict) -> tuple[str, float | None]:
    a, b = new.get("mean_vis"), today.get("mean_vis")
    if a is None or b is None:
        return ("T" if a is None and b is None else ("L" if a is None else "W")), None
    if a <= 0 or b <= 0:
        return ("T" if a == b else ("W" if a < b else "L")), None
    db = 20 * math.log10(a / b)
    return ("W" if db < -TIE_DB else ("L" if db > TIE_DB else "T")), round(db, 4)


def evaluate(routes: dict) -> dict:
    cells = {}
    for mid, c in routes.items():
        if "off" not in c:
            continue
        in_inner = (c.get("input") or {}).get("inner_parts")
        cell = {"id": mid, "group": c["group"], "budget": c["budget"], "in_inner": in_inner,
                "input_watertight": None, "layers_fired": c.get("layers_fired")}
        for mode in ("off", "auto"):
            if mode not in c:
                continue
            doc = load(Path(c[mode]["route_json"]))
            if not doc:
                cell[mode] = {"error": c[mode].get("error")}
                continue
            cell["input_watertight"] = doc["input_self_score"].get("watertight")
            ci = c[mode].get("cand_inner") or {}
            res = {k: replay(doc, ci, in_inner, *v) for k, v in CONFIGS.items()}
            real_w = (doc.get("winner") or {}).get("arm")
            res["_real_absolute_keep"] = {"winner": real_w, "status": doc["status"],
                                          "replay_agrees": real_w == res["absolute+keep"]["winner"],
                                          "keep_seconds": (doc.get("keep_inner_parts") or {}).get("seconds"),
                                          "keep_checked": len((doc.get("keep_inner_parts") or {}).get("checked") or []),
                                          "route_seconds": doc.get("seconds_total"),
                                          "diag_all_seconds": round(sum((v.get("seconds") or 0) for v in ci.values()), 3)}
            cell[mode] = res
        cells[mid] = cell
    return cells


def summary(cells: dict, mode: str = "off", groups: set | None = None) -> dict:
    out = {}
    sel = [c for c in cells.values() if mode in c and "today" in c[mode] and (groups is None or c["group"] in groups)]
    for cfg in CONFIGS:
        if cfg == "today":
            continue
        s = {"n": len(sel), "changed": 0, "W": 0, "T": 0, "L": 0, "loss_gt_1db": [], "budget_missed": [],
             "pass_to_none": [], "none_today": 0, "none_new": 0, "less_wt_today": 0, "less_wt_new": 0,
             "inner_lost_today": 0, "inner_lost_new": 0, "changed_ids": []}
        for c in sel:
            t, n = c[mode]["today"], c[mode][cfg]
            s["none_today"] += t["status"] != "ok"
            s["none_new"] += n["status"] != "ok"
            s["less_wt_today"] += bool(t["status"] == "ok" and not t["watertight"] and t["passing_watertight_existed"])
            s["less_wt_new"] += bool(n["status"] == "ok" and not n["watertight"] and n["passing_watertight_existed"])
            s["inner_lost_today"] += bool(t.get("inner_lost"))
            s["inner_lost_new"] += bool(n.get("inner_lost"))
            if t.get("winner") == n.get("winner") and t["status"] == n["status"]:
                s["T"] += 1
                continue
            s["changed"] += 1
            v, db = wtl(t, n)
            s[v] += 1
            s["changed_ids"].append((c["id"], t.get("winner"), n.get("winner"), db, v))
            if db is not None and db > LOSS_DB:
                s["loss_gt_1db"].append((c["id"], db))
            if t["status"] == "ok" and n["status"] == "ok" and t.get("budget_met") and not n.get("budget_met"):
                s["budget_missed"].append(c["id"])
            if t["status"] == "ok" and n["status"] != "ok":
                s["pass_to_none"].append(c["id"])
        out[cfg] = s
    return out


def phase_table(a) -> int:
    routes = load(a.routes)
    cells = evaluate(routes)
    held = {"HELD_SINGLE", "HELD_MULTI"}
    r6g = set(r6_eval.GROUPS)
    summ = {"all": summary(cells), "r6_86": summary(cells, groups=r6g), "held_24": summary(cells, groups=held)}
    agree = [m for m, c in cells.items() if "off" in c and "_real_absolute_keep" in c["off"]]
    dis = [m for m in agree if not cells[m]["off"]["_real_absolute_keep"]["replay_agrees"]]
    summ["replay_check"] = {"n": len(agree), "disagree": dis}
    # item 6: --consolidate auto vs off per WT mode, on the models where the layers rule fired
    cons6 = {}
    for cfg in ("today", "wt_absolute", "wt_wide", "absolute+keep"):
        s = {"n": 0, "W": 0, "T": 0, "L": 0, "loss_gt_1db": [], "less_wt_auto_vs_off": [], "identical": 0, "ids": []}
        for c in cells.values():
            if "auto" not in c or "off" not in c or c["group"] not in r6g:
                continue
            o, u = c["off"][cfg], c["auto"][cfg]
            s["n"] += 1
            v, db = wtl(o, u)
            s[v] += 1
            s["identical"] += o.get("winner") == u.get("winner")
            s["ids"].append((c["id"], o.get("winner"), u.get("winner"), db, v, o.get("watertight"), u.get("watertight")))
            if db is not None and db > LOSS_DB:
                s["loss_gt_1db"].append(c["id"])
            if o.get("watertight") and u.get("status") == "ok" and not u.get("watertight"):
                s["less_wt_auto_vs_off"].append(c["id"])
        cons6[cfg] = s
    summ["consolidate_auto_vs_off"] = cons6
    secs = [(m, c["off"]["_real_absolute_keep"]) for m, c in cells.items() if "off" in c and "_real_absolute_keep" in c["off"]]
    ks = sorted(x["keep_seconds"] or 0.0 for _, x in secs)
    summ["seconds"] = {"keep_seconds_median": ks[len(ks) // 2] if ks else None, "keep_seconds_max": max(ks) if ks else None,
                       "keep_seconds_total": round(sum(ks), 2),
                       "route_seconds_total": round(sum(x["route_seconds"] or 0 for _, x in secs), 1),
                       "checked_hist": {str(k): sum(1 for _, x in secs if x["keep_checked"] == k)
                                        for k in sorted({x["keep_checked"] for _, x in secs})},
                       "eager_diag_all_seconds_total": round(sum(x["diag_all_seconds"] for _, x in secs), 2)}
    if a.json:
        save(a.json, {"summary": summ, "cells": cells})
    print(json.dumps(summ, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("select", "routes", "table"))
    ap.add_argument("--bin")
    ap.add_argument("--bench", type=Path, default=BENCH)
    ap.add_argument("--handbacks", type=Path, default=REPO / "orch" / "handbacks")
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--heldout", type=Path)
    ap.add_argument("--r6-signals", type=Path)
    ap.add_argument("--routes", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    return {"select": phase_select, "routes": phase_routes, "table": phase_table}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
