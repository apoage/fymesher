<!-- status-fragment: id=M3B-R1; date=2026-12-03; title=M3B-R1 Rework-1, route B as one general pipeline (V-FYMESHER-M3B MUSTs M1-M4), BEFORE REVIEW -->
## M3B-R1 Rework-1, route B as one general pipeline (V-FYMESHER-M3B MUSTs M1-M4), BEFORE REVIEW

Run 2026-12-03 (brief FYMESHER-M3B-rework-1, branch `m3b` rebased on main `bbd9e49`; code commit `d864a7c`); gate
`out/m3b_gate_v05/` run 2026-12-03T05:33 to 06:48+01:00 by `date -Is` in the heavy job log under `tests/_out/jobs/` (game_props), binary of `d78f0d0`; gate v03 / v04 were stopped mid-run (v03: slow selection; v04: a trace crawl on the crate, > 1.5 h) and are kept. Held-out picks were written into `PROGRESS.md` (commit `8ffe788`) before any
held-out run: cooler, shotgun (brief) + **cult_altar** and **food_cart** (game props with VC refs, bench frames and an S1
scorer cache; never tuned on). DEV (tuned on): cube, barrel, crate.

**Verdict, mine, before review:** **M1 FAILS.** The pipeline is general (no classifiers, axes or per-shape counts; the test enforces it), but route B
on its own does not reach route A on any real prop: it produced meshes for barrel, crate (DEV) and cooler (HELD-OUT), all
100 % quads and all worse than route A on Hausdorff and IoU at every LOD, and its layout failed on every LOD of the
shotgun, cult_altar and food_cart (HELD-OUT). The guarded arm therefore took route A's LOD on **18 / 18** prop-LODs
(reported per LOD); "at or above route A" holds on those rows only as equality through the fallback, not as a route-B
result. The v1 dev wins (barrel / crate Hausdorff) are **not** kept. Cube (DEV): route B kept on LOD0 (4.0 vs 4.7 mm) and
LOD2 (9.9 vs 42.3 mm), LOD1 fell back (the isotropic quantisation gives 48 triangles for a 96 budget). M2, M3, M4 are done
as asked.

### M3B-R1.1 What changed (per MUST)
- **M1 general pipeline.** The special-cased v1 (one global cylinder axis from the first two caps, a box/VSA classifier,
  "21 quads per cap", its own solidify) is moved, not compiled, to `crates/fymesher-quadwild/attic_v01/`. New modules:
  `dynmesh` (mutable mesh with cuts + face field), `trace` (separatrices from singularities and feature corners / ends,
  grown simultaneously, inserted into the mesh by edge splits), `layout` (regions cut open per wedge, validity in field
  quarter turns, repair, sliver retraction / absorption, QuadWild-style trace selection, per-chart safety), `quantize`
  (Bi-MDF on patch sides, zero arcs, midpoint pattern for 3/5/6 sides, spacing bisection to the budget), `grid` (Tutte
  map per patch onto a rectangle / regular n-gon, grid points lifted), `driver` (per-LOD + guard). Field: the core's
  `field::cross_field` (M2) re-solved on the working copy at curvature weight 0 (`field_w_curv`; the core default 0.1 gave
  152 singularities on an icosphere, 0 gave 12). `tests/no_special_cases.rs` scans `src/` for prop names, cylinder / cap /
  axis / VSA / box-classifier words and fails on any; it also pins the module list.
- **Per-chart safety (as the brief asks), counted and reported:** a region still invalid after repair and selection is cut
  to a disk (non-feature slits removed, feature slits extended to the boundary, extra loops joined by shortest paths) and
  gets 4 forced corners (strongest turns in field units, then spread by arc length); it then quantises like any patch.
  `forced_patches` / `forced_area_share` per LOD in `rb/route_b_report.json`. A region that cannot be made a disk fails
  the LOD -> route A's LOD (whole-LOD fallback, reported).
- **Multi-scale layout:** when even the coarsest quantisation of a layout needs more quads than the budget, the layout is
  rebuilt at 2x, 4x, 8x the quad edge (features shorter than that, gaps, spurs, slivers, singularity pairs drop out).
  The quantisation always uses the requested spacing.
- **M2 per-LOD:** `driver::remesh_lods` runs the core chain with one budget per LOD (its own working copy, its own
  layout and Bi-MDF), so no LOD is a ring collapse of a finer LOD. The core's in-LOD `lod::reduce` still runs when the
  quantisation could not fit the budget (reported as `quant_fits_budget: false`). Guard: each LOD is compared with
  route A's LOD of the same run (`fymesher dist`-style dense distance to the HIGH: Hausdorff and the two-way mean, 2 %
  slack); route B is kept only where it is not worse on both, else route A's LOD, with the numbers and the reason.
  `--rb-params '{"guard":"off"}'` gives route B on its own (arm `rbraw` in the gate).
- **M3 gate table v03** (`tools/m3_gate_table_v03.py`, v01/v02 kept): arms rb / rbraw / ra / the project’s VC (VC005 for the
  shotgun LOD0/1); columns: tris / budget, quads, which route each rb LOD came from, the project’s integrity gate, Hausdorff and
  means, the project’s scorer S1 IoU, **sharp-edge recall (`b_recall`), normal error (`a1_flt_mean_deg`), SSIM (`c_ssim_flt`)**;
  verdicts worded "IoU passes ref - 0.01" (not "beats") plus the brief's target "at or above route A" (Hausdorff <=,
  IoU >=).
- **M4:** rebased on main `bbd9e49`; conflicts resolved keeping both sides: `THIRD_PARTY.md` (main's verbatim Instant
  Meshes / QuadriFlow blocks + the route-B section, its rows updated to the new files, the libQEx header nit noted),
  `tools/m3_sheets_v01.sh` (main's `M3_SHEET_TITLE` + m3b's `SHEET_PX` / `M3_SHEET_LABEL`), this file.

### M3B-R1.2 Dev iteration (barrel + crate LOD0 on main's cached gate work copies; `out/m3br1_v01/dbg/`, v01..v23)
What each step measured (my reading of the dumps, `tools/rb_dump_view_v01.py`; not isolated ablations):
- icosphere: the core field (w_curv 0.1) has 152 singularities; tiny cusp slivers between near-tangent traces made
  invalid patches. w_curv 0 -> 12 singularities (2 poles of -1 each ringed by 5 x +1 at 0.47 quad edges); close +/- pairs
  cancel -> the sphere test passes.
- barrel: crease zigzag on the chime counted as alternating 1/3-quarter corners and emitted traces at every zigzag ->
  the chord test (0.3 quad edge) for degree-2 regular vertices; chime gaps / spurs -> gap closing (0.6) and spur pruning
  (0.5); an annulus cut once was counted as non-disk (vertex-based Euler) -> per-wedge Euler and Tutte map.
- the layout still needs far more quads than the project’s budgets: barrel LOD0 >= 1,538 quads at arcs >= 1 (271 arcs) for a
  254-quad budget; zero arcs -> 1,220; selection into forceable regions -> 763-870; multi-scale (x8): crate fits (but
  97-100 % of its area in forced patches), barrel still 461-1,503. In the gate (fresh working copies per LOD) no barrel LOD and only crate LOD0 fitted its budget; the rest were reduced in-LOD by the core (`quant_fits_budget: false`).
- `field.proxy_smooth` 5 / 20 raised the singularity count (barrel 10 -> 54 / 158): not used.

### M3B-R1.3 The gate (`out/m3b_gate_v05/run/gate_table_v03.md`), as measured
Arms: `rb` = route B guarded, `rbraw` = route B's own LODs (same run, before the guard), `ra` = route A, the project’s VC
(VC005 on the shotgun LOD0/1). Full rows (tris, quads, game gate, Hausdorff, means, S1 IoU, sharp recall, normal error,
SSIM for every arm) in `out/m3b_gate_v05/run/gate_table_v03.md`; the cooler and cult_altar were re-scored with the system
python3 (the project’s env crashes on their masks, 379/382 x 384 vs 385, as in main's M3 run). A row with `None` = route B
produced no LOD (layout failed: shotgun 2-3 invalid patches, 0.2-0.7 % of the area; cult_altar a broken-layout arc / invalid
patches (see the correction in §M3B-R1.5); food_cart a non-manifold extraction / an invalid patch).

Route B on its own vs route A (Hausdorff mm / S1 IoU):

| set | prop | LOD0 rbraw / ra | LOD1 rbraw / ra | LOD2 rbraw / ra |
|---|---|---|---|---|
| DEV | barrel | 84.56 / 0.969 vs 41.41 / 0.9695 | 164.42 / 0.8622 vs 37.21 / 0.9685 | 45.95 / 0.9463 vs 41.93 / 0.9523 |
| DEV | crate | 389.2 / 0.8141 vs 100.67 / 0.9613 | 316.14 / 0.7703 vs 101.63 / 0.9597 | 98.37 / 0.9624 vs 96.82 / 0.9681 |
| HELD-OUT | cooler | 79.64 / 0.9665 vs 37.19 / 0.9802 | 146.44 / 0.9377 vs 36.76 / 0.9793 | 110.27 / 0.9623 vs 48.07 / 0.9717 |
| HELD-OUT | shotgun | layout failed vs 20.33 / 0.974 | failed vs 18.9 / 0.9703 | failed vs 24.04 / 0.9125 |
| HELD-OUT | cult_altar | failed vs 149.33 / 0.9474 | failed vs 185.74 / 0.8939 | failed vs 166.55 / 0.8988 |
| HELD-OUT | food_cart | failed vs 128.59 / 0.8894 | failed vs 127.34 / 0.8971 | failed vs 181.47 / 0.8518 |

Other scorer columns, route B on its own vs route A (LOD0 / 1 / 2, from `gate_table_v03.json`): sharp recall barrel
0.736 / 0.015 / 0.364 vs 0.581 / 0.640 / 0.617, crate 0.029 / 0.022 / 0.041 vs 0.027 / 0.018 / 0.051, cooler 0.066 / 0.047 /
0.024 vs 0.060 / 0.058 / 0.043 (higher on 4 of 9 rows, all small except barrel LOD0); normal error (deg) barrel 13.8 / 15.2 /
12.2 vs 9.1 / 8.7 / 10.6, crate 31.1 / 31.2 / 22.4 vs 20.4 / 19.7 / 19.8, cooler 15.4 / 17.0 / 15.6 vs 15.9 / 15.4 / 15.9
(worse on 7 of 9); SSIM minus route A's: barrel -0.036 / -0.024 / -0.004, crate -0.119 / -0.073 / -0.034, cooler +0.019 /
-0.014 / -0.008. the project’s integrity gate: rbraw barrel LOD0 fails d_backface; route A's cult_altar LOD2 fails it too.

Verdict table (`gate_table_v03.md`, second part):

| set | prop | LOD | arm | rb LOD from | quads >= 0.9 | game gate | budget | Hausdorff <= game ref | IoU passes ref - 0.01 | Hausdorff <= route A | IoU >= route A | (Haus mm, IoU) arm / game ref / route A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEV | barrel | 0 | rb | route-a-fallback (layout x1.0, forced 55 %, fits False) | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | (41.41, 0.9695) / (15.45, 0.9911) / (41.41, 0.9695) |
| DEV | barrel | 0 | rbraw | - | PASS | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | (84.56, 0.969) / (15.45, 0.9911) / (41.41, 0.9695) |
| DEV | barrel | 1 | rb | route-a-fallback (layout x4.0, forced 61 %, fits False) | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | (37.21, 0.9685) / (15.19, 0.9884) / (37.21, 0.9685) |
| DEV | barrel | 1 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (164.42, 0.8622) / (15.19, 0.9884) / (37.21, 0.9685) |
| DEV | barrel | 2 | rb | route-a-fallback (layout x1.0, forced 39 %, fits False) | FAIL | PASS | PASS | FAIL | PASS | PASS | PASS | (41.93, 0.9523) / (30.29, 0.9622) / (41.93, 0.9523) |
| DEV | barrel | 2 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (45.95, 0.9463) / (30.29, 0.9622) / (41.93, 0.9523) |
| DEV | crate | 0 | rb | route-a-fallback (layout x8.0, forced 97 %, fits True) | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | (100.67, 0.9613) / (97.81, 0.9853) / (100.67, 0.9613) |
| DEV | crate | 0 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (389.2, 0.8141) / (97.81, 0.9853) / (100.67, 0.9613) |
| DEV | crate | 1 | rb | route-a-fallback (layout x4.0, forced 67 %, fits False) | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | (101.63, 0.9597) / (98.41, 0.9814) / (101.63, 0.9597) |
| DEV | crate | 1 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (316.14, 0.7703) / (98.41, 0.9814) / (101.63, 0.9597) |
| DEV | crate | 2 | rb | route-a-fallback (layout x2.0, forced 59 %, fits False) | FAIL | PASS | PASS | FAIL | PASS | PASS | PASS | (96.82, 0.9681) / (94.22, 0.9773) / (96.82, 0.9681) |
| DEV | crate | 2 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (98.37, 0.9624) / (94.22, 0.9773) / (96.82, 0.9681) |
| HELD-OUT | cooler | 0 | rb | route-a-fallback (layout x4.0, forced 6 %, fits True) | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | (37.19, 0.9802) / (36.0, 0.992) / (37.19, 0.9802) |
| HELD-OUT | cooler | 0 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (79.64, 0.9665) / (36.0, 0.992) / (37.19, 0.9802) |
| HELD-OUT | cooler | 1 | rb | route-a-fallback (layout x4.0, forced 19 %, fits True) | FAIL | PASS | PASS | PASS | PASS | PASS | PASS | (36.76, 0.9793) / (59.61, 0.9889) / (36.76, 0.9793) |
| HELD-OUT | cooler | 1 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (146.44, 0.9377) / (59.61, 0.9889) / (36.76, 0.9793) |
| HELD-OUT | cooler | 2 | rb | route-a-fallback (layout x8.0, forced 64 %, fits False) | FAIL | PASS | PASS | FAIL | PASS | PASS | PASS | (48.07, 0.9717) / (43.03, 0.9783) / (48.07, 0.9717) |
| HELD-OUT | cooler | 2 | rbraw | - | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | (110.27, 0.9623) / (43.03, 0.9783) / (48.07, 0.9717) |
| HELD-OUT | shotgun | 0 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | PASS | PASS | PASS | FAIL | PASS | PASS | (20.33, 0.974) / (32.59, 0.9943) / (20.33, 0.974) |
| HELD-OUT | shotgun | 0 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (32.59, 0.9943) / (20.33, 0.974) |
| HELD-OUT | shotgun | 1 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | PASS | PASS | PASS | FAIL | PASS | PASS | (18.9, 0.9703) / (32.39, 0.9897) / (18.9, 0.9703) |
| HELD-OUT | shotgun | 1 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (32.39, 0.9897) / (18.9, 0.9703) |
| HELD-OUT | shotgun | 2 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | PASS | PASS | PASS | FAIL | PASS | PASS | (24.04, 0.9125) / (38.79, 0.9539) / (24.04, 0.9125) |
| HELD-OUT | shotgun | 2 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (38.79, 0.9539) / (24.04, 0.9125) |
| HELD-OUT | cult_altar | 0 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | (149.33, 0.9474) / (78.98, 0.972) / (149.33, 0.9474) |
| HELD-OUT | cult_altar | 0 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (78.98, 0.972) / (149.33, 0.9474) |
| HELD-OUT | cult_altar | 1 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | (185.74, 0.8939) / (96.56, 0.9638) / (185.74, 0.8939) |
| HELD-OUT | cult_altar | 1 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (96.56, 0.9638) / (185.74, 0.8939) |
| HELD-OUT | cult_altar | 2 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | FAIL | PASS | PASS | FAIL | PASS | PASS | (166.55, 0.8988) / (189.76, 0.9477) / (166.55, 0.8988) |
| HELD-OUT | cult_altar | 2 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (189.76, 0.9477) / (166.55, 0.8988) |
| HELD-OUT | food_cart | 0 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | FAIL | PASS | FAIL | FAIL | PASS | PASS | (128.59, 0.8894) / (53.35, 0.9488) / (128.59, 0.8894) |
| HELD-OUT | food_cart | 0 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (53.35, 0.9488) / (128.59, 0.8894) |
| HELD-OUT | food_cart | 1 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | FAIL | PASS | FAIL | FAIL | PASS | PASS | (127.34, 0.8971) / (73.31, 0.931) / (127.34, 0.8971) |
| HELD-OUT | food_cart | 1 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (73.31, 0.931) / (127.34, 0.8971) |
| HELD-OUT | food_cart | 2 | rb | route-a-fallback (layout x0.0, forced 0 %, fits False) | FAIL | FAIL | PASS | FAIL | PASS | PASS | PASS | (181.47, 0.8518) / (159.52, 0.8517) / (181.47, 0.8518) |
| HELD-OUT | food_cart | 2 | rbraw | - | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | (None, None) / (159.52, 0.8517) / (181.47, 0.8518) |


### M3B-R1.4 Sheets
`docs/m3b/{cube,barrel,crate,cooler,shotgun,cult_altar,food_cart}_quads_v03.jpg` (v01 / v02 kept): rb arm LOD0-2, 4
views, each row says which route the LOD came from (layout scale, forced share, budget fit) and its numbers.

### M3B-R1.5 Known gaps (honest)
- **The layout does not converge on real props at the project’s budgets.** Measured on the dev copies: hundreds of patches and
  T-junction chains (barrel LOD0 >= 683-1,538 quads at the coarsest quantisation for a 254-quad budget), 6-97 % of the area
  in forced patches, and the multi-scale fallback (x2-x8) only fits the crate. Causes I saw in the dumps (my reading):
  traces meeting nearly tangentially (cusps) on noisy fields, crease zigzag and broken feature lines on voxel-made HIGHs,
  singularity clusters below the mesh resolution. Next candidates (not built): collapse-aware extraction for larger zero
  regions, trace selection scored by the budget, a layout on a coarser proxy, per-chart route-A filling.
- ~~Open borders are not supported (an arc with one patch side fails the LOD: cult_altar).~~ **Corrected (review
  V-FYMESHER-M3B.2, applied in FYMESHER-M4 step 0):** the diagnosis was wrong. Every gate prop's working copy
  (`work_v01.glb`) has 0 boundary edges (S1c `close.rs` had closed cult_altar's 238 open edges before route B ran), so open
  borders played no part. The message "arc 140 lies on 1 patch sides" (cult_altar; also arc 29 on a food_cart proxy) comes
  from a broken-layout / slit-arc dedup bug: `layout.rs` (around line 1208) skips an arc whose previous side entry is the
  same arc (`side.arcs.last() != arc`), so an arc running along both sides of a slit is counted on one patch side only.
  Route B is parked; the bug is recorded, not fixed.
- `quantize` is isotropic: an exact cube grid cannot land between 6 n^2 steps (cube LOD1 48 for a 96 budget).
- Cost: ~6-10 min per prop arm (4 layout scales x 3 LODs, single-threaded); trace selection is O(traces^2).
- The selection cache (step 2) is designed to give the same result; it was not checked bit for bit against step 1.

### M3B-R1.6 Commands (job wrapper omitted)
```
out/m3b_gate_v05/run.sh   # heavy job, detached, 14G cap; frozen binary + script (v03, v04: stopped, kept)
python3 -I tools/m3_gate_table_v03.py out/m3b_gate_v05/run
python3 -I tools/m3b_sheet_v03.py out/m3b_gate_v05/run/<prop> docs/m3b/<prop>_quads_v03.jpg "<title>"
fymesher quad <clean.glb> -o <dir> --budgets a,b,c --backend route-b [--rb-params '{"guard":"off"}']
```
