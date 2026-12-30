<!-- status-fragment: id=FYM-X2; date=2026-12-10; title=FYM-X2 native collapse controls in the QEM decimator (2026-12-10, validated + patched in FYM-X2v) -->
## FYM-X2 native collapse controls in the QEM decimator (2026-12-10, validated + patched in FYM-X2v)

The decimator takes three native controls from one JSON side file (`fymesher decimate --controls c.json`) or the
`controls` parameter of `decimate.qem` / `decimate.qem_vis` / `decimate.qem_multipart` (`crates/fymesher-core/src/decimate_controls.rs`;
schema, vertex numbering and errors in docs/API.md "FYM-X2"): `locked_vertices` (never moved, never removed),
`edge_cost` (per-edge multipliers on the collapse cost, `"inf"` = never collapse; followed through collapses) and
`protected_curves` (curve vertices never move and are removed only along their curve while every original curve
vertex stays within `curve_tol x bbox diagonal` of the coarse polyline; end points, corners and crossings locked).
Per-face weights are unchanged. With no controls every output is byte-identical (no golden changed). When locks make
the budget unreachable the run exits 0 with the best feasible result, as a stalled QEM always did, and reports why
(`controls.budget_reached`, `lower_bound_faces`, `message`). FYM-X2v fixes review R1 `d-1` (CLI `--weights` and
`--controls` both use input-file 0-based vertex order mapped internally through `load_exact_with_vertex_map`), `d-2`
(stall-recovery passes 3/4 enforce `edge_blocked_by_lock`), and `b-10` (multipart budget-trim pass re-extracts from the
original component to preserve `face_weights`, `crease_edges`, and `controls`), plus `scripts/spikes/protect/protect_arm_v2.py`
measured across X1's 45-cell benchmark (`out/protect_v03/`, re-measured at equal parameters `crease_deg=60, crease_weight=0.5, turn=60` in FYM-T37v, review R5: `v2` vs `plain_qem` `7W/25T/13L` all / `2W/25T/12L` equal-count N=39 on `mean_vis`, `v2` vs `v1_weights` `25W/16T/4L`, `v2` vs stored Blender Collapse `30W/7T/8L`, 21/45 exact `1.00x` passthrough; `docs/research/PROTECTED_DECIMATION_v01.md` §8). Known limit: a multiplier cannot raise a zero QEM cost (flat regions); only `"inf"` protects an edge there (and FYM-T37/T37v guarantees `inf_edges_out == inf_edges_in` across merges and drops, object-only `controls` with `controls:`-prefixed errors, unified OBJ/GLB unreferenced-vertex refusal, and lock-attributed stall messages).
