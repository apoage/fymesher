"""FYM-RT6: how often each purpose rule card agrees with the owner's pair labels.

Input: the owner's export of the TQ5 label page (`out/topo_pairs_v01/labels.json`, schema `fymesher.topo_pair_labels/1`:
`{schema, dataset, labels: [{pair_id, choice: "A" | "B" | "=", tag?}], purpose?}`) and the pair manifest
(`out/topo_pairs_v01/pairs_manifest.json`: per pair `side_A` / `side_B` with mean_vis, haus_vis, n_faces, quad_share,
plus `scores_A` / `scores_B`). The owner labels for ONE purpose (FYM-OQ-15: 'game environment, low poly'); the
purpose is taken from the labels file when it names one, else from --purpose.

Per rule card measurable on a pair: the rule prefers the side with the better value; values within the tie band
(relative: |a - b| <= tie x max(|a|, |b|), default 3 % as the router's W/T/L band) are a rule tie. A pair is DECIDABLE
for a rule when the rule is not tied and the owner did not answer "="; agreement = the owner chose the side the rule
prefers. Reported per rule: decidable pairs, agreements, rate with a Wilson 95 % interval, rule ties, owner "=" on
pairs the rule decides. Mirrored repeat pairs are left out (they test the owner's consistency, reported separately).
The order printed (by the Wilson lower bound) is a proposal for the low_poly select-key order, set by the owner's labels,
never a fitted model.

Extra measures (e.g. M2 free share, silhouette IoU min of each side) can be supplied with --pair-measures:
`{pair_id: {"A": {measure: value}, "B": {...}}}`; rules whose values are missing on a pair skip that pair.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

LABELS_SCHEMA = "fymesher.topo_pair_labels/1"
DEFAULT_TIE = 0.03
Z95 = 1.959963984540054


def _tris(side: Mapping[str, Any]) -> float | None:
    """Render triangles of a side: n_faces with each quad counted twice (quad_share of the faces are quads)."""
    n, q = side.get("n_faces"), side.get("quad_share")
    if n is None or q is None:
        return None
    return float(n) * (1.0 + float(q))


# (rule id, card id, purposes it belongs to, direction, value getter(side, scores, extra), text)
Getter = Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], Any]
RULES: tuple[tuple[str, str, tuple[str, ...], str, Getter, str], ...] = (
    ("sil_iou_min", "LP_SILHOUETTE_PER_TRIANGLE", ("low_poly",), "max", lambda s, sc, x: x.get("sil_iou_min"),
     "worst-view silhouette IoU (needs --pair-measures)"),
    ("contour_px", "LP_ENOUGH_SIDES", ("low_poly",), "min", lambda s, sc, x: x.get("contour_px"),
     "worst-view contour deviation at the screen size (needs --pair-measures)"),
    ("m2_free_share", "LP_SILHOUETTE_PER_TRIANGLE", ("low_poly",), "min", lambda s, sc, x: x.get("m2_free_share"),
     "share of triangles that buy no silhouette, M2 (needs --pair-measures)"),
    ("render_tris", "LP_BUDGET_IN_TRIANGLES", ("low_poly",), "min", lambda s, sc, x: _tris(s),
     "render triangles (n_faces x (1 + quad_share)); fewer = better at the same read"),
    ("mean_vis", "LP_INTERPRET_NOT_REPRESENT / SP_ERROR_FIRST", ("low_poly", "static_prop"), "min",
     lambda s, sc, x: s.get("mean_vis"), "visible mean surface distance (low_poly: tie-break only)"),
    ("haus_vis", "SP_ERROR_FIRST", ("static_prop",), "min", lambda s, sc, x: s.get("haus_vis"),
     "visible Hausdorff distance"),
    # control: low_poly says triangles are fine everywhere; a quad-share rule should NOT agree with low_poly labels
    ("nonquad_share", "control (no low_poly card: 'triangles everywhere')", ("low_poly", "static_prop"), "min",
     lambda s, sc, x: sc.get("R3_nonquad_share"), "share of non-quad faces (control)"),
)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def read_labels(doc: Any) -> tuple[dict[str, dict[str, Any]], str | None]:
    if isinstance(doc, Mapping) and "labels" in doc:
        if doc.get("schema") not in (None, LABELS_SCHEMA):
            raise ValueError(f"labels schema {doc.get('schema')!r} != {LABELS_SCHEMA}")
        items, purpose = doc["labels"], doc.get("purpose")
    elif isinstance(doc, list):
        items, purpose = doc, None
    else:
        raise ValueError("labels file: expected {labels: [...]} or a list")
    out: dict[str, dict[str, Any]] = {}
    for r in items:
        ch = str(r["choice"]).strip().upper()
        if ch not in ("A", "B", "="):
            raise ValueError(f"pair {r.get('pair_id')}: choice {ch!r} not in A / B / =")
        out[str(r["pair_id"])] = {"choice": ch, "tag": r.get("tag")}
    return out, purpose


def agreement(labels: Mapping[str, Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]], purpose: str, *,
              tie: float = DEFAULT_TIE, extra: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None
              ) -> dict[str, Any]:
    extra = extra or {}
    prim = [p for p in pairs if not p.get("is_repeat")]
    res = []
    for rid, card, purposes, direction, get, text in RULES:
        if purpose not in purposes:
            continue
        n = k = ties = owner_eq = measured = 0
        for p in prim:
            lab = labels.get(p["pair_id"])
            if lab is None:
                continue
            ex = extra.get(p["pair_id"], {})
            a = get(p["side_A"], p.get("scores_A") or {}, ex.get("A") or {})
            b = get(p["side_B"], p.get("scores_B") or {}, ex.get("B") or {})
            if a is None or b is None or not (math.isfinite(float(a)) and math.isfinite(float(b))):
                continue
            a, b = float(a), float(b)
            measured += 1
            if abs(a - b) <= tie * max(abs(a), abs(b)):
                ties += 1
                continue
            pref = ("A" if a > b else "B") if direction == "max" else ("A" if a < b else "B")
            if lab["choice"] == "=":
                owner_eq += 1
                continue
            n += 1
            k += lab["choice"] == pref
        lo, hi = wilson(k, n)
        res.append({"rule": rid, "card": card, "direction": direction, "text": text, "labelled_measured": measured,
                    "rule_ties": ties, "owner_equal_on_decided": owner_eq, "decidable": n, "agree": k,
                    "rate": (k / n) if n else None, "wilson95": [lo, hi]})
    res.sort(key=lambda r: (-(r["wilson95"][0] if r["wilson95"][0] is not None else -1), r["rule"]))
    rep = [p for p in pairs if p.get("is_repeat") and p.get("mirror_of")]
    flip = {"A": "B", "B": "A", "=": "="}
    cons = [(labels[p["mirror_of"]]["choice"], labels[p["pair_id"]]["choice"]) for p in rep
            if p["pair_id"] in labels and p["mirror_of"] in labels]
    return {"purpose": purpose, "tie": tie, "pairs_primary": len(prim),
            "labelled_primary": sum(1 for p in prim if p["pair_id"] in labels),
            "owner_choices": {c: sum(1 for p in prim if labels.get(p["pair_id"], {}).get("choice") == c)
                              for c in ("A", "B", "=")},
            "repeats_consistent": f"{sum(1 for o, r in cons if flip[o] == r)} / {len(cons)}",
            "rules": res}


def report_md(r: Mapping[str, Any]) -> str:
    out = [f"Purpose `{r['purpose']}`: {r['labelled_primary']} of {r['pairs_primary']} primary pairs labelled "
           f"(owner A / B / =: {r['owner_choices']['A']} / {r['owner_choices']['B']} / {r['owner_choices']['=']}); "
           f"mirrored repeats consistent {r['repeats_consistent']}; rule tie band {r['tie']:.0%} relative.", "",
           "| order | rule | card | measured | rule ties | owner '=' | decidable | agree | rate | Wilson 95 % |",
           "|---:|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for i, x in enumerate(r["rules"], 1):
        lo, hi = x["wilson95"]
        out.append(f"| {i} | {x['rule']} | {x['card']} | {x['labelled_measured']} | {x['rule_ties']} | "
                   f"{x['owner_equal_on_decided']} | {x['decidable']} | {x['agree']} | "
                   f"{'-' if x['rate'] is None else f'{x['rate']:.2f}'} | "
                   f"{'-' if lo is None else f'{lo:.2f} - {hi:.2f}'} |")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path, help="labels.json exported from the label page")
    ap.add_argument("--manifest", type=Path, required=True, help="pairs_manifest.json of the same dataset")
    ap.add_argument("--purpose", default="low_poly", help="used when the labels file names no purpose")
    ap.add_argument("--tie", type=float, default=DEFAULT_TIE)
    ap.add_argument("--pair-measures", type=Path, help="{pair_id: {A: {...}, B: {...}}} extra per-side measures")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    if not a.labels.is_file():
        print(f"purpose_labels: no labels file at {a.labels} (the owner has not exported labels yet)", file=sys.stderr)
        return 3
    labels, purpose = read_labels(json.loads(a.labels.read_text()))
    man = json.loads(a.manifest.read_text())
    extra = json.loads(a.pair_measures.read_text()) if a.pair_measures else None
    r = agreement(labels, man["pairs"], purpose or a.purpose, tie=a.tie, extra=extra)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    print(report_md(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
