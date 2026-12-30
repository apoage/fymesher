# FYM-S1b structure spike v02: inverse CSG / program search + curve terms + guide export

Continues STRUCTURE_SPIKE_v01.md (FYM-S1, experiment `S1`, merged here). It implements the two
owner addenda from 2026-12-05: (1) the structure is a PROGRAM of add / subtract terms selected by an MDL objective,
and (2) every feature curve or loop is a CURVE TERM (simplest parametric function within tolerance), and those curves
are the remeshing guides. Throwaway spike code (numpy + scipy), `scripts/spikes/structure/`; no product code changed.
Same honesty rules as v01: every rule changed after seeing results is listed under "Disclosures", with the strict
version kept as an ablation. All numbers below are from this run; the full generated tables are in the appendix.

## Verdict first

- **Program search works on the synthetic set and the space is tiny.** With lambda = 0.01 and beam 8, the search
  recovers the generating program (exact term count, and every GT term matched with IoU >= 0.5) in
  **10/11, 10/11, 10/11, 9/11, 9/11** exact-program objects at rounding 0-4 (48/55). With lambda = 0.03 it is
  10, 11, 11, 9, 9 (50/55). Both **subtract** cases are found: the enclosed spherical cavity 5/5 (`+box -sphere`) and the
  blind pocket 4/5 (`+box -extrusion`; at r3 the detectors give no rim/floor loop pair). Hypotheses after dedupe:
  median 22 (max 72) per object. Program evaluations: at most 4,706 per search (beam 8), 67 ms. The
  exhaustive search over all ordered programs of up to 3 terms (up to 754 k evaluations) finds the **same optimum as
  beam 8 on 15/15** objects at r2. The cost is in making the hypotheses (median 3.6 s per object, max 26 s), not in the
  search.
- **(a) What volume fit can and cannot recover.** Hidden extents of ADD terms are not identifiable from the volume.
  For every term, an axial end can move over an interval without changing the fit. That interval is 0-40 h for the
  box_boss cylinder (GT hidden part 22 h) and 0-38 to 0-40 h for the two_boxes step (GT 14.7 h). The GT lies inside
  the interval in every case where it was testable. The search therefore returns the visible extent, and any
  convention (visible, through to the parent's far face, ...) is equally valid. The occluded-cylinder D profile is
  recovered as `box + full cylinder` when the region detector yields the cylinder primitive (r0, r3, r4 partially).
  When only the D-profile extrusion is available (r1, r2), it is recovered as `box + D extrusion`: the same volume, not
  the full cylinder. **Subtract** terms that S1 could not express (a cavity, a pocket) ARE recovered via the volume.
  The filleted box is described as one approximate term (residual 4-6 % to voxels) at r0-r2. At r3 there is no
  hypothesis (the same detector failure as S1's 0/3).
- **(b) Stones.** lambda stops at 0-2 terms (raw search), and every such term fails the surface-fidelity test (P90
  16-34 h from the mesh). The accepted program is therefore **empty on both stones at every rounding: 100 % of the
  volume goes to voxels**, which is what the owner proposed. With fidelity disabled, a stone gets 1-2 bad terms
  (IoU 0.37 with the object at r0), so the fidelity gate, not lambda alone, prevents structure on amorphous shapes.
- **(c) Search space.** The space is closed and small: (#hypotheses x 2 ops)^k with k <= 3 in practice. Greedy (beam 1)
  is worse than beam 8 in 20/375 searches and beam 3 in 9/375. Beam 8 matched the exhaustive k <= 3 optimum
  everywhere it was checked.
- **(d) Robustness.** Noise 0.05 / 0.1 / 0.2 % at r2: exact programs 10/11 at each level. Rounding 0-4: 10, 10, 10, 9,
  9. The r3/r4 failures are detector failures (no hypotheses: L at r3, hex at r4, pocket loops at r3, slab at r4), not
  search failures.
- **(e) False positives.** **The taper FP of S1 persists under the volume objective.** At lambda >= 0.01 the 3.4 deg
  tapered hex is accepted as one extrusion at r0-r2: fidelity P90 is 1.5-1.6 h, which passes the 2.5 h gate. At
  lambda <= 0.003 it becomes `extrusion - 3..7 half-space cuts`, which is an exact CSG of a frustum, so the program is
  a valid description there, only more expensive. A post-hoc **draft diagnostic** catches the taper cleanly. It regresses the
  signed mesh offset of the term's lateral surface on the axial coordinate. Accepted taper terms measure |draft|
  2.99, 3.09 and 3.02 h. All 34 accepted non-tapered extrusion / cylinder terms measure median 0.07 h, P95 0.91 h,
  max 1.83 h, so 0 are > 2 h. Objects with no structure (stone, stone2): 0 accepted terms everywhere.
- **Curve terms.** At r0-r2, the MDL choice equals the GT description for 97-98 % of matched feature curves
  (392/403, 414/429, 343/350) and for 81-85 % of matched loops (72/87, 74/91, 77/91). The main loop error is a
  rectangle as 5 lines (45 of 336 lines:4 loops): a junction or rounded corner kept as a short extra segment.
  Spline / polyline fallbacks: <= 4 of ~500 curves per rounding. On the repo's **real** 20-26 k-tri working copies
  (barrel, crate, shotgun; read-only from `out/`), the fitted curves are 85-100 % lines plus arcs and circles,
  with 0 spline fallbacks. The curve terms need 108-1,543 parameters vs 498-8,886 for the raw polylines (4-7x
  fewer), at median P95 0.11-0.52 h.
- **Guides from the same program.** All 75 synthetic and 5 real guide files pass `fymesher validate-guides` (exit 0).
  `from_term` consistency: 61-67 % of exported loops at r0-r3 ARE a found term's profile, cap or box face (33 % at r4).
  90-91 % lie on an accepted term's surface (82 % at r4). The rest are internal-shell loops (double shell), loops on
  rejected terms, or junction fragments. `fymesher quad --guides` consumes the file (blind_pocket r2, budgets
  4000/1500, exit 0, 47 s), but the guide set is too dense for the budget. The lock-share rule releases 10/12 then
  12/12 exact loops. The 2 kept loops are not found in LOD0, and 16/42 (LOD0) and 11/42 (LOD1) feature strokes
  exist. **The export needs priorities / `keep_at_lod`** (open question below).

**GO** for a first Rust deliverable, analysis only (details in "Smallest first Rust deliverable"). **NO-GO** for hidden
extents (proved non-identifiable, not just missed). The taper needs a draft term or the draft gate before any
extrusion is reported as exact.

## Method (what the S1b scripts do)

**Program.** An ordered list of terms `(solid, op)`, `op in {add, sub}`, evaluated left to right on an occupancy
grid (`add: P |= S`, `sub: P &= ~S`). Solid types: box, cylinder, sphere, cone (the S1 primitive solids) and
profile-extrusion (any closed planar loop swept along a direction by a depth).

**Objective.** `J = (1 - IoU(P, T)) + lambda * k`, where `k` is the number of terms. `T` is the input mesh's OWN
volume. It is computed blind as the winding number at every cell centre, from signed crossings of +z rays, so the
nested double shell counts once and the inward-facing cavity shell is empty. The generating SDF is used only for
scoring.

**Grid.** Cell = 2 h over the mesh bounding box + 3 cells, where h = median mesh edge = the voxel of the
voxel-remeshed input (0.0137-0.0150 on this set). That gives 90 k-308 k cells (about 70 x 65 x 50). Why 2 h:
- The smallest term that matters here (the blind pocket, ~3.5 % of the volume) is ~10 k cells, and a 0.5 % term is
  still ~1.5 k cells.
- The input is only known to ~1 h (rounding + noise), so a 1 h grid mostly resolves noise.
- One program evaluation on packed bits takes a few microseconds.

The 1 h grid ablation (`abl_cell1`, r2) gives the same 10/11 with a median J of 0.0413 vs 0.0424, at 5x the time
(19.7 s vs 4.1 s per object).

**Hypotheses.** They are generated by the S1 detectors and never fitted to the volume, except for one disclosed
1-parameter offset.
- `solid:*`: the S1 solids (box assembly from plane pairs, region cylinders / spheres / cones).
- `pair:i-j`: loop i extruded along +-n_i to a parallel loop j whose projected outline matches (H80 <= 0.25 diam),
  on EITHER side. S1 only cast into the solid; a pocket or cavity extrusion runs through air.
- `thru:i+/-`: loop i extruded to the exit of the bounding box (through cuts, notches, half-space cuts).
- `open:i`: the S1 open sweeps.

Duplicates (occupancy IoU >= 0.98) are dropped.

**Selection.** Beam search over (hypothesis, op) with widths 1 (= greedy), 3 and 8. It stops when the best child
does not lower J, then a pruning pass drops any term whose removal lowers J. The search is deterministic: no random
numbers, and ties are broken by the program tuple. lambda in {0.001, 0.003, 0.01, 0.03, 0.1}; the default 0.01 was
fixed before the first run.

**Per-term checks.**
1. Fidelity: the part of a term's boundary that is exposed in the final program (material on one side, air on the
   other, probed at +-1.5 h) is compared with the mesh. P90 distance <= 2.5 h counts as "exact" (threshold fixed
   before the first run). The **accepted program** drops failing terms; their volume goes to the voxel residual.
2. Hidden extent: each axial end of each term is moved cell by cell while at most 10 % of the cells it gains or loses
   make the fit worse. The resulting interval is the range of extents the volume cannot tell apart.
3. Draft: a post-hoc diagnostic, see the disclosures.

**Curve terms.** Every S1 region-pair curve (open or closed) and every planar loop is fitted with each of these
models (free parameters in brackets):
- line (6), circular arc (7), circle (6), ellipse (8, Fitzgibbon);
- a composite chain of line / arc pieces (closed 3k + #arcs, open 3(k+1) + #arcs; fewest pieces by greedy furthest
  reach over 16 start points, with and without arcs);
- a cubic B-spline with m control points (3m); a polyline (3n) as the fallback.

MDL rule: the model with the fewest parameters whose P95 residual is <= 1.5 h (fixed before the first run). Truth for
curves is the GT crease segments a curve runs along (>= 15 % of its points within 4 h). Truth for loops is the
matched GT loop's kind: rect / trapezoid / pocket rim and floor = 4 lines, hex / L = 6 lines, circle, D = 1 line +
1 arc.

**Guides.**
- `strokes[kind=feature]` = the fitted curves, sampled at 2 h. `loops` = the fitted planar loops.
- A loop gets `keep=exact` iff it belongs to an ACCEPTED program term (`from_term` or `on_term`) and its curve term
  is not a spline or polyline; otherwise it is `soft`. All entries are `source: auto`, version 1.
- `from_term` = the term one of whose outlines (extrusion caps, box faces, cylinder caps) the loop follows: parallel
  plane, H80 <= max(3 h, 0.06 diam). `on_term` = the loop lies on a term's boundary, P80 <= 2.5 h (e.g. a prism's
  side face).
- The guide schema rejects unknown keys, so `from_term` / `on_term` live in the structure JSON
  (`$TMPDIR/structure/curves_main/<stem>_curves.json`), keyed by the same loop id.

## Test set

The 12 S1 objects plus 3 new ones, each at rounding 0-4 voxels with 0.2 % noise (75 meshes, 60-230 k tris). The new
objects are `cavity_sphere` (box with an enclosed spherical cavity: `+box -sphere`), `blind_pocket` (box with a
0.4-deep rectangular pocket: `+box -box`) and `stone2` (a second amorphous stone). Ground-truth programs are listed in
the per-object tables (`*` = the shape is not representable in the term vocabulary: stones, taper, fillet). Noise
ablations use 0.05 % and 0.1 % at r2.

## Program search results (lambda 0.01, beam 8; rounding 2, 0.2 % noise)

`J GT` = the objective of the generating program on the same grid. It is the bar to beat. Because the input is
rounded and noisy, `J found` can be lower than `J GT`. "worst extent err" is measured on the visible effect of each
term (the part no other GT add term explains).

| object | GT program | found | k found/GT | exact match | worst term IoU (visible) | worst extent err (h) | worst axis err (deg) | J found | J GT | residual to voxels | accepted | time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | +box | +box | 1/1 | yes | 0.99 | 0.2 | 0.01 | 0.0259 | 0.0255 | 0.016 | all | 6.3 |
| cylinder | +cyl | +cyl | 1/1 | yes | 0.97 | 3.1 | 0.03 | 0.0426 | 0.0216 | 0.033 | all | 1.2 |
| box_boss | +box +cyl | +box +ext | 2/2 | yes | 0.98 | 0.6 | 0.01 | 0.0401 | 0.0410 | 0.020 | all | 10.6 |
| two_boxes | +box +box | +box +ext | 2/2 | yes | 0.98 | 0.3 | 0.07 | 0.0424 | 0.0395 | 0.023 | all | 12.7 |
| hex_prism | +ext | +ext | 1/1 | yes | 0.99 | 0.6 | 0.02 | 0.0355 | 0.0294 | 0.026 | all | 4.1 |
| sphere | +sph | +sph | 1/1 | yes | 1.00 | 0.0 | - | 0.0166 | 0.0176 | 0.007 | all | 0.4 |
| stone | (none) * | (none) | 0/0 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.2 |
| l_extrusion | +ext | +box +box | 2/1 | NO (valid decomposition) | 0.63 | 47.3 | 0.01 | 0.0505 | 0.0429 | 0.031 | all | 3.8 |
| double_shell | +box | +box | 1/1 | yes | 1.00 | 0.2 | 0.00 | 0.0223 | 0.0222 | 0.012 | all | 22.6 |
| taper_hex | (none) * | +ext | 1/0 | **FP** (draft -3.0 h) | - | - | - | 0.0749 | - | 0.067 | all | 4.0 |
| fillet_box | +box * | +ext | 1/1 | (approx.) | 0.97 | 1.0 | 0.03 | 0.0662 | 0.0680 | 0.058 | all | 4.7 |
| occluded_cyl | +box +cyl | +box +ext(D) | 2/2 | yes (visible D) | 0.98 | 0.4 | 1.52 | 0.0461 | 0.0422 | 0.027 | all | 8.1 |
| cavity_sphere | +box -sph | +box -sph | 2/2 | yes | 0.97 | 2.2 | 0.02 | 0.0415 | 0.0429 | 0.022 | all | 3.5 |
| blind_pocket | +box -box | +box -ext | 2/2 | yes | 0.93 | 0.3 | 0.09 | 0.0407 | 0.0396 | 0.021 | all | 12.8 |
| stone2 | (none) * | (none) | 0/0 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.1 |

Time = program search incl. hypothesis rasterisation, fidelity and hidden-extent probes. The S1 detectors on top take
a median of 14.7 s (max 75 s) per mesh.

**Per rounding (found program; ok = exact count and all GT terms matched)**

| object | GT | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|---|
| box | +box | +box ok | +box ok | +box ok | +box ok | +box ok |
| cylinder | +cyl | +ext ok | +ext ok | +cyl ok | +ext ok | +ext ok |
| box_boss | +box +cyl | +box +cyl ok | +box +ext ok | +box +ext ok | +box +cyl ok | +box +ext ok |
| two_boxes | +box +box | +box +ext ok | +box +ext ok | +box +ext ok | +box +ext ok | +ext +ext ok |
| hex_prism | +ext | ok | ok | ok | ok | (none) X: no hypotheses |
| sphere | +sph | ok | ok | ok | ok | ok |
| stone | (none) * | 2 terms, 0 accepted | none | none | 1, 0 accepted | 2, 0 accepted |
| l_extrusion | +ext | +box +box X | +box +box X | +box +box X | (none) X: no hypotheses | +ext ok |
| double_shell | +box | ok | ok | ok | ok | ok |
| taper_hex | (none) * | +ext (FP) | +ext (FP) | +ext (FP) | none | 2 terms, 0 accepted |
| fillet_box | +box * | +ext | +ext | +ext | none | +ext +ext |
| occluded_cyl | +box +cyl | +box +cyl ok | +box +ext ok | +box +ext ok | +box +cyl ok | +cyl X (slab missing; cyl rejected) |
| cavity_sphere | +box -sph | ok | ok | ok | ok | +ext -sph ok |
| blind_pocket | +box -box | +box -ext ok | ok | ok | +box X: no pocket pair | +box -cyl ok |
| stone2 | (none) * | none | 2, 0 accepted | none | 1, 0 accepted | 1, 0 accepted |
| **exact programs recovered** | | 10/11 | 10/11 | 10/11 | 9/11 | 9/11 |

**The L extrusion** is found as 2 overlapping boxes at r0-r2 (a valid decomposition, IoU 0.987 with the input). The
true 1-term program reaches only IoU 0.951-0.964 with the loop-derived profile, even after refinement, because
loop-derived profiles are ~0.6 h less accurate than plane-fitted boxes (H95 1.0-1.5 h vs the GT outline). The 2-box
program buys more than lambda = 0.01. At lambda = 0.03 the 1-term L extrusion wins (11/11 at r1 and r2). A profile
built from the side-face PLANES instead of the loop points would remove the gap (not built here).

## Lambda guidance

| lambda | exact count r0 / r1 / r2 / r3 / r4 | stone k (raw, r0-r4) | taper k (r0-r4) |
|---|---|---|---|
| 0.001 | 9 / 7 / 9 / 5 / 3 | 2 0 0 1 2 | 8 7 5 0 3 |
| 0.003 | 10 / 8 / 10 / 8 / 8 | 2 0 0 1 2 | 8 5 4 0 2 |
| **0.01** | 10 / 10 / 10 / 9 / 9 | 2 0 0 1 2 | 1 1 1 0 2 |
| **0.03** | 10 / 11 / 11 / 9 / 9 | 2 0 0 1 1 | 1 1 1 0 2 |
| 0.1 | 9 / 9 / 9 / 7 / 6 | 1 0 0 1 0 | 1 1 1 0 1 |

- lambda is "the IoU a term must buy". With a volume-IoU objective, rounding alone costs the TRUE program 2-9 % IoU
  (J GT above), so lambda < 0.01 starts fitting rounding and draft with extra cuts. lambda >= 0.1 drops real
  pockets and cavities (3.5-7 % of the volume).
- **Use lambda in [0.01, 0.03]**; 0.03 was the best on this set (50/55). Tie it to the smallest feature you want as a
  term: lambda ~= 0.5 x (smallest wanted term volume / object volume). The stone's term count is NOT controlled by
  lambda (0-2 terms at every lambda). It is controlled by the fidelity gate.
- lambda was swept on the same set it is scored on. 0.01 was fixed a priori; 0.03 is a post-hoc observation.

## Search cost for a finite candidate set

| | value |
|---|---|
| hypotheses after dedupe, median / max per object | r0 19/51, r1 22/59, r2 22/58, r3 14/53, r4 15/72 |
| of which (r2, typical) | solids 0-5, pair 0-29, thru 0-26, open 0-4 |
| program evaluations per search, beam 1 / 3 / 8 (median, max) | 64 / 148 / 358; max 872 / 1,806 / 4,706 |
| search time, beam 8 | median 4.4 ms, max 67 ms |
| beam 1 / 3 worse than beam 8 | 20 / 375 and 9 / 375 searches |
| exhaustive k <= 3 (all ordered programs, first op add) | up to 753,942 evaluations, max 14.7 s; **= beam-8 optimum on 15/15 objects (r2)** |
| hypothesis rasterisation (the real cost) | median 3.6 s, max 26 s per object (numpy) |

The owner's expectation holds. Once the detectors have run, the program space is a closed, discrete space of
(#hyp x 2)^k programs with k <= 3 in practice, and a width-8 beam reaches the exhaustive optimum. The open problem is
upstream: the hypotheses. Every r3/r4 failure in the tables is a missing hypothesis.

## Hidden extents (the cases S1 could not recover)

| object | r | found term | GT hidden (h) | volume-indifferent interval (h) | GT inside |
|---|---|---|---|---|---|
| box_boss | 0-4 | cyl or ext (boss) | 22.0 | 0 .. 40-42 | yes, all 5 |
| two_boxes | 1, 2, 3 | ext (small box, vertical axis) | 14.7 | 0 .. 38-40 | yes |
| two_boxes | 0, 4 | ext (small box, horizontal axis) | 14.7 | not probed: the hidden side is in the profile plane | n/a |
| occluded_cyl | 0, 3, 4 | cyl primitive | 18.2 (sunk depth) | full cylinder recovered by the primitive's analytic shape (IoU 0.97 / 0.90 / 0.85 with the full GT cylinder) | yes |
| occluded_cyl | 1, 2 | D-profile extrusion | 18.2 | visible part only (IoU 0.69-0.71 with the full cylinder) | volume cannot see it |

Conclusion: hidden ADD extents are a **choice, not a measurement**. A Rust version should report the interval (or a
convention such as "extend to the parent's far face", flagged as a convention). It must never report a single depth.
A hidden part is only "recovered" when an analytic primitive's own shape implies it (the occluded cylinder's radius
and axis come from the visible arc).

## Noise and rounding robustness

| noise (% of diag), r2 | exact programs | median J | median residual to voxels |
|---|---|---|---|
| 0.05 | 10/11 | 0.0393 | 0.021 |
| 0.10 | 10/11 | 0.0369 | 0.022 |
| 0.20 | 10/11 | 0.0424 | 0.026 |

Rounding 0-4 at 0.2 % noise: 10, 10, 10, 9, 9 / 11. The median residual to voxels is 1.4 %, 1.7 %, 2.6 %, 3.8 % and
5.8 %: the rounding volume itself.

## False positives / no structure

| object | r | lambda 0.01 program | fidelity P90 (h) | draft (h) | accepted | residual to voxels |
|---|---|---|---|---|---|---|
| taper_hex | 0 / 1 / 2 | +ext | 1.5 / 1.6 / 1.6 | -3.0 / -3.1 / -3.0 | yes (FP) | 0.057-0.067 |
| taper_hex | 4 | +ext +ext | 12.0, 23.0 | - | none | 1.000 |
| stone | 0-4 | 0-2 terms | 17-34 | - | none | 1.000 |
| stone2 | 0-4 | 0-2 terms | 16-20 | - | none | 1.000 |
| hex_prism (control) | 0-3 | +ext | 0.7-1.1 | 0.0 | yes | 0.023-0.031 |
| fillet_box | 0-2 | +ext | 1.9-2.0 | 0.0-0.1 | yes (approx.) | 0.044-0.058 |

A draft gate of |draft| <= 2 h (post hoc, on accepted terms) would reject all 3 accepted taper terms and 0 of the 34
accepted non-tapered extrusion / cylinder terms. Proper fix: a draft (scale) term in the vocabulary, or the gate.

## Curve terms

**Parameter count vs residual (all roundings; the MDL choice)**

| curves | model | n | median params | median P95 residual (h) | max P95 (h) |
|---|---|---|---|---|---|
| feature curves | line | 1,887 | 6 | 0.48 | 1.50 |
| | arc | 93 | 7 | 0.78 | 1.48 |
| | lines + arcs chain | 83 | 13 | 1.40 | 1.50 |
| | lines chain | 66 | 9 | 1.28 | 1.49 |
| | circle | 29 | 6 | 0.44 | 0.85 |
| planar loops | lines chain | 388 | 12 | 1.01 | 1.50 |
| | lines + arcs chain | 47 | 11 | 1.31 | 1.48 |
| | circle | 21 | 6 | 0.16 | 0.79 |
| | spline | 12 | 45 | 1.33 | 1.49 |
| | ellipse | 4 | 8 | 0.64 | 0.76 |

**MDL choice vs truth** (only curves / loops that match a GT crease / loop)

| r | loops strict | curves strict | spline / polyline fallbacks |
|---|---|---|---|
| 0 | 72/87 (83 %) | 392/403 (97 %) | 4/544 |
| 1 | 74/91 (81 %) | 414/429 (97 %) | 3/581 |
| 2 | 77/91 (85 %) | 343/350 (98 %) | 3/497 |
| 3 | 55/67 (82 %) | 259/268 (97 %) | 2/416 |
| 4 | 40/57 (70 %) | 198/215 (92 %) | 0/592 |

Loop confusion (all roundings): lines:4 -> lines:4 275, lines:4 -> lines:5 45, lines:6 -> lines:6 22, circle -> circle
21, lines:4 -> lines+arcs 18, lines:4 -> spline 11. The D profile of the occluded cylinder (1 line + 1 arc) is fitted
as `lines:1+arcs:1`, but no detected D loop passed the GT loop matcher, so it is not counted.

**Real feature dumps** (read-only from the repo's `out/`, <= 26 k tris; no ground truth):

| mesh (faces) | edges | chains / fitted (>= 6 pts, >= 6 h) | MDL choices | params fitted vs raw polyline | median P95 (h) | validate |
|---|---|---|---|---|---|---|
| barrel work20k, stored dihedral dump (19,900) | 1,093 | 156 / 52 | 44 line, 7 arc, 1 circle | 319 vs 2,259 | 0.38 | 0 |
| barrel work20k, `features --mode voting` | 2,406 | 1,372 / 18 | 18 line | 108 vs 498 | 0.23 | 0 |
| crate work20k nofair, stored dump (19,999) | 5,371 | 1,078 / 243 | 206 line, 18 arc, 17 lines chain, 1 circle, 1 line+arc | 1,543 vs 8,886 | 0.52 | 0 |
| crate work20k nofair, voting | 12,675 | 8,780 / 74 | 73 line, 1 circle | 444 vs 1,575 | 0.11 | 0 |
| shotgun work_v01 (25,600), voting | 7,752 | 4,767 / 59 | 52 line, 5 circle, 2 arc | 356 vs 1,560 | 0.41 | 0 |

On real meshes, the raw CLI edge chains are mostly fragments (65-99 % shorter than 6 h), the same S1 finding ("chaining
raw edges fails"). The curve terms of what survives are simple (lines, arcs, circles). The voting dumps were made
here; 1.1-1.5 % of their edges do not index the trimesh-loaded glb (vertex order differs for those meshes), so they
are slightly lossy.

## from_term consistency (guides from the same program as the volume terms)

| | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| loops that ARE an accepted term's profile / cap / box face (`from_term`) | 57/94 (61 %) | 61/99 (62 %) | 61/100 (61 %) | 48/75 (64 %) | 34/104 (33 %) |
| loops on an accepted term's surface (`from_term` or `on_term`) | 86/94 (91 %) | 90/99 (91 %) | 90/100 (90 %) | 68/75 (91 %) | 85/104 (82 %) |

Unlinked loops are inner-shell loops of the double shell (volumetrically redundant, 5-10 per mesh), loops on rejected
stone / taper terms, and junction fragments. Per object: see the appendix.

## Updated decision table (rounding 0-2 unless stated)

The S1 columns are from v01. The new columns are "program search" (lambda 0.01, beam 8, accepted program) and
"curve terms" (MDL choice vs truth).

| class | S1 casting | S1 residual IoU | **program search** | **curve terms** | why |
|---|---|---|---|---|---|
| box | yes 3/3 | 0.99 | yes, 1 term, r0-r4 | loops 4 lines, curves lines | |
| cylinder | yes 1/1 | 0.97 | yes (cyl or ext), r0-r4 | circles 6 params, P95 0.16 h | |
| box + boss | visible yes; hidden NO (22 vox) | 0.98 | yes, 2 terms r0-r4; hidden extent **provably non-identifiable** (interval 0-40 h contains 22) | lines + circles | volume of a union hides the buried part |
| two boxes, hidden step | visible 6/6; hidden NO (14.7) | 0.98 | yes, 2 terms r0-r4; hidden: interval 0-40 h contains 14.7 | lines | same |
| hex prism | yes (fails r4) | 0.93 | yes r0-r3; r4 no hypotheses | 6 lines | detector fails at r4 |
| sphere | n/a | 1.00 | yes | n/a | |
| stone(s) | no | all voxels | **0 accepted terms, 100 % voxels** (fidelity gate) | n/a | amorphous |
| L extrusion | yes 1/1 | 0.99 | **2 boxes** at lambda 0.01 (valid decomposition); 1 extrusion at lambda 0.03; r3 no hypotheses | 6 lines | loop profiles ~0.6 h less accurate than plane boxes |
| double shell | yes 6/6 | 1.00 | yes, 1 term (the inner shell is redundant in volume) | inner loops unlinked (correct) | |
| tapered hex | **FP** | 0.93 | **FP persists** at lambda >= 0.01 (fidelity 1.6 h passes); draft diagnostic -3 h catches it; lambda <= 0.003 gives a frustum CSG with 2-8 terms | lines | no draft term |
| filleted box | 3/3 r0/r2, 0/3 r3 | 0.94 | 1 approximate term r0-r2 (4-6 % to voxels); r3 no hypotheses | rects; fillet-band loops partly | no fillet term |
| occluded cylinder | slab 3/3, D missed | 0.98 | yes: box + full cyl (r0, r3) or box + D extrusion (r1, r2); r4 slab missing | D = 1 line + 1 arc (fitted, not GT-matched) | |
| **enclosed cavity** (new) | not expressible | - | **yes, `+box -sphere`, 5/5** | - | subtract term |
| **blind pocket** (new) | not expressible | - | **yes, `+box -ext`, 4/5** (r3: no pocket loop pair) | rim/floor 4 lines | subtract term |

## Smallest first Rust deliverable

`fymesher structure <in> --json out.json [--guides g.json]`, **analysis only, no remeshing**:
1. The S1 front end (denoise, segmentation, planar loops with kind, primitive solids, casting candidates): the v01 GO
   list.
2. Hypotheses = solids + loop pairs on either side + through-extrusions + open sweeps, with the 1-parameter profile
   offset refinement.
3. Occupancy of the input by winding-number ray parity on a 2 h grid; packed-bit beam search (width 8, lambda 0.01
   default, exposed as a parameter) plus the pruning pass.
4. Per term: type, parameters, op, fidelity P90, draft, the hidden-extent interval and an `accepted` flag. Rejected
   terms and the residual are reported as voxel fraction.
5. Curve terms: MDL fit per curve / loop (line, arc, circle, ellipse, line/arc chain, spline fallback) and a guide
   file in the version 1 schema, with `from_term` / `on_term` in the structure JSON.

Acceptance: port this generator + GT programs to Rust tests and require >= 48/55 exact programs (lambda 0.01) and 0
accepted terms on the stones. Add a draft gate or draft term so the taper is not accepted as exact. All guide files
must pass `validate-guides`.

## What would still need research

- **Hypothesis generation at rounding >= 3** (every r3/r4 failure is a missing hypothesis). Also profiles from
  side-face planes instead of loop points (the L case).
- **A draft / scale term** (or a validated draft gate) and a **fillet term**. Both are vocabulary gaps that show up as
  FP or approximate terms.
- **Hidden-extent conventions**: which convention is useful for remeshing, given the volume cannot decide.
- **Guide density vs budget**: the exported guide set is too dense for a 4 k-tri budget (most exact loops are released
  by the lock-share rule; 0 kept loops exist at LOD0). The export needs `priority` / `keep_at_lod` from the term
  hierarchy (e.g. the largest term's profile first).
- **Real props**: the program search was only run on synthetic objects. On real 20-26 k working copies only the curve
  terms were run, because the S1 region pipeline was not run on them (a 2 M-tri prop needs the benchmark server).
- **Rust speed** of the hypothesis rasterisation (3.6 s median here in numpy).
- **Prior art**: the closest classical relative is the evolutionary CSG extraction from point clouds (Fayolle & Pasko
  2016; Friedrich et al. GECCO 2019, see STRUCTURE_PRIOR_ART.md C7/C8). InverseCSG is the exact-synthesis form on
  clean meshes. Point2Cyl's +/- extrusion handling was not verified.

## Disclosures (rules changed after seeing results; strict versions kept as ablations)

1. **Profile offset refinement** (after the first r0 look). Every extrusion hypothesis gets one parameter: a 2D
   outward offset of its profile in [-2 h, +4 h], step 0.5 h, chosen by occupancy agreement with the input. Ablation
   `abl_norefine`: 10, 8, 9, 6, 6 exact programs (39/55 vs 48/55).
2. **Curve-term profiles** (after the L case). The extrusion profiles are replaced by their MDL curve term, with line
   intersections as corners. Ablation `abl_nocurveprof`: **identical counts (48/55)** and a lower median J at r4
   (0.0672 vs 0.0767), so this change did not help the volume terms. It stays in the main run only because it was in
   the main run when the numbers were produced; the recommended Rust version does NOT need it. `abl_s1loops`
   (neither 1 nor 2): 40/55.
3. **Accepted program** (fidelity gate applied as a filter). The P90 <= 2.5 h threshold itself was fixed a priori; the
   decision to drop failing terms was made after seeing the stone (raw programs are reported in the tables too).
4. **Draft diagnostic**: added after the taper passed the fidelity gate. It is reported, not used for acceptance.
5. **Curve fitting**: curves shorter than 6 samples or 6 h are skipped (closed 4-point slivers). A lines-only
   composite candidate was added, and the greedy split/merge segmentation was replaced by a fewest-pieces greedy
   furthest-reach segmentation (an arc was swallowing a corner: hex as `lines:4+arcs:2`). All three changes came after
   looking at box_boss / hex r0.
6. **Linking**: `on_term` was added next to `from_term` after seeing that prism side faces are not profiles. Links
   are restricted to accepted terms.
7. The detector settings are the S1 ones (chosen on this test set). The 3 new objects were added before any program
   search was run.

## Reproduce

All outputs go to `$TMPDIR/structure/`. Sequential, each run under `timeout ... prlimit --as=8000000000`.

```
python scripts/spikes/structure/run_all.py --rounding K --only OBJ --noise N --tag s1b                # S1 detectors, per (obj, K, N)
python scripts/spikes/structure/run_s1b.py --rounding 0,1,2,3,4 --exhaustive-r 2 --tag main          # search + curves + guides + validate
python scripts/spikes/structure/run_s1b.py --rounding 0,1,2,3,4 --reuse-prog --tag main              # curve/guide pass (accepted-term links)
python scripts/spikes/structure/run_s1b.py --rounding 2 --noise 0.0005 --tag n0.0005                 # and 0.001
python scripts/spikes/structure/run_s1b.py --rounding 0,1,2,3,4 --no-refine --no-curves --no-hidden --tag abl_norefine
python scripts/spikes/structure/run_s1b.py --rounding 0,1,2,3,4 --no-curve-profiles --no-curves --no-hidden --tag abl_nocurveprof
python scripts/spikes/structure/run_s1b.py --rounding 0,1,2,3,4 --no-refine --no-curve-profiles --no-curves --no-hidden --tag abl_s1loops
python scripts/spikes/structure/run_s1b.py --rounding 2 --cell-vox 1 --no-curves --no-hidden --tag abl_cell1
python scripts/spikes/structure/real_curves.py <out/...glb> [--dump features.json | --mode voting] --tag NAME
python scripts/spikes/structure/report_s1b.py --main main --noise n0.0005,n0.001 --abl abl_norefine,abl_nocurveprof,abl_s1loops,abl_cell1
fymesher quad blind_pocket_r2.obj -o quad_bp --budgets 4000,1500 --guides guides_main/blind_pocket_r2_guides.json
```

Determinism: `program_search.py box_boss_r2.obj` twice gives identical JSON apart from the `times` fields.
`curve_terms.py` twice gives identical curves and guide files.

## Appendix: generated tables (`report_s1b.py`, verbatim)

## Program search results (lambda 0.01, beam 8), rounding 2, 0.2 % noise

| object | GT program | found (lambda 0.01, beam 8) | k found/GT | exact match | worst term IoU (visible) | worst extent err (h) | worst axis err (deg) | J found | J GT | residual to voxels | accepted (fidelity) | time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | +box | +box | 1/1 | yes | 0.99 | 0.2 | 0.01 | 0.0259 | 0.0255 | 0.016 | all (resid 0.016) | 6.3 |
| cylinder | +cyl | +cyl | 1/1 | yes | 0.97 | 3.1 | 0.03 | 0.0426 | 0.0216 | 0.033 | all (resid 0.033) | 1.2 |
| box_boss | +box +cyl | +box +ext | 2/2 | yes | 0.98 | 0.6 | 0.01 | 0.0401 | 0.0410 | 0.020 | all (resid 0.020) | 10.6 |
| two_boxes | +box +box | +box +ext | 2/2 | yes | 0.98 | 0.3 | 0.07 | 0.0424 | 0.0395 | 0.023 | all (resid 0.023) | 12.7 |
| hex_prism | +ext | +ext | 1/1 | yes | 0.99 | 0.6 | 0.02 | 0.0355 | 0.0294 | 0.026 | all (resid 0.026) | 4.1 |
| sphere | +sph | +sph | 1/1 | yes | 1.00 | 0.0 | - | 0.0166 | 0.0176 | 0.007 | all (resid 0.007) | 0.4 |
| stone | (none) * | (none) | 0/0 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.2 |
| l_extrusion | +ext | +box +box | 2/1 | NO | 0.63 | 47.3 | 0.01 | 0.0505 | 0.0429 | 0.031 | all (resid 0.031) | 3.8 |
| double_shell | +box | +box | 1/1 | yes | 1.00 | 0.2 | 0.00 | 0.0223 | 0.0222 | 0.012 | all (resid 0.012) | 22.6 |
| taper_hex | (none) * | +ext | 1/0 | - | - | - | - | 0.0749 | - | 0.067 | all (resid 0.067) | 4.0 |
| fillet_box | +box * | +ext | 1/1 | - | 0.97 | 1.0 | 0.03 | 0.0662 | 0.0680 | 0.058 | all (resid 0.058) | 4.7 |
| occluded_cyl | +box +cyl | +box +ext | 2/2 | yes | 0.98 | 0.4 | 1.52 | 0.0461 | 0.0422 | 0.027 | all (resid 0.027) | 8.1 |
| cavity_sphere | +box -sph | +box -sph | 2/2 | yes | 0.97 | 2.2 | 0.02 | 0.0415 | 0.0429 | 0.022 | all (resid 0.022) | 3.5 |
| blind_pocket | +box -box | +box -ext | 2/2 | yes | 0.93 | 0.3 | 0.09 | 0.0407 | 0.0396 | 0.021 | all (resid 0.021) | 12.8 |
| stone2 | (none) * | (none) | 0/0 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.1 |

### rounding 0

| object | GT program | found (lambda 0.01, beam 8) | k found/GT | exact match | worst term IoU (visible) | worst extent err (h) | worst axis err (deg) | J found | J GT | residual to voxels | accepted (fidelity) | time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | +box | +box | 1/1 | yes | 1.00 | 0.0 | 0.00 | 0.0194 | 0.0194 | 0.009 | all (resid 0.009) | 6.1 |
| cylinder | +cyl | +ext | 1/1 | yes | 1.00 | 0.3 | 0.02 | 0.0262 | 0.0184 | 0.016 | all (resid 0.016) | 1.3 |
| box_boss | +box +cyl | +box +cyl | 2/2 | yes | 0.98 | 0.7 | 0.12 | 0.0332 | 0.0319 | 0.013 | all (resid 0.013) | 7.8 |
| two_boxes | +box +box | +box +ext | 2/2 | yes | 0.98 | 0.2 | 0.14 | 0.0344 | 0.0320 | 0.014 | all (resid 0.014) | 11.9 |
| hex_prism | +ext | +ext | 1/1 | yes | 0.99 | 0.5 | 0.02 | 0.0328 | 0.0208 | 0.023 | all (resid 0.023) | 5.0 |
| sphere | +sph | +sph | 1/1 | yes | 1.00 | 0.0 | - | 0.0165 | 0.0163 | 0.006 | all (resid 0.006) | 0.7 |
| stone | (none) * | +sph +ext | 2/0 | - | - | - | - | 0.6230 | - | 0.617 | [] (resid 1.000) | 4.2 |
| l_extrusion | +ext | +box +box | 2/1 | NO | 0.64 | 47.2 | 0.01 | 0.0329 | 0.0296 | 0.013 | all (resid 0.013) | 4.0 |
| double_shell | +box | +box | 1/1 | yes | 1.00 | 0.0 | 0.00 | 0.0191 | 0.0190 | 0.009 | all (resid 0.009) | 22.8 |
| taper_hex | (none) * | +ext | 1/0 | - | - | - | - | 0.0654 | - | 0.057 | all (resid 0.057) | 4.0 |
| fillet_box | +box * | +ext | 1/1 | - | 0.98 | 1.3 | 0.04 | 0.0642 | 0.0641 | 0.056 | all (resid 0.056) | 3.6 |
| occluded_cyl | +box +cyl | +box +cyl | 2/2 | yes | 0.98 | 0.9 | 0.31 | 0.0360 | 0.0327 | 0.016 | all (resid 0.016) | 8.4 |
| cavity_sphere | +box -sph | +box -sph | 2/2 | yes | 1.00 | 0.0 | 0.00 | 0.0326 | 0.0325 | 0.013 | all (resid 0.013) | 3.5 |
| blind_pocket | +box -box | +box -ext | 2/2 | yes | 0.98 | 0.1 | 0.26 | 0.0337 | 0.0325 | 0.014 | all (resid 0.014) | 9.3 |
| stone2 | (none) * | (none) | 0/0 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.1 |

### rounding 1

| object | GT program | found (lambda 0.01, beam 8) | k found/GT | exact match | worst term IoU (visible) | worst extent err (h) | worst axis err (deg) | J found | J GT | residual to voxels | accepted (fidelity) | time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | +box | +box | 1/1 | yes | 1.00 | 0.1 | 0.00 | 0.0218 | 0.0218 | 0.012 | all (resid 0.012) | 6.2 |
| cylinder | +cyl | +ext | 1/1 | yes | 0.98 | 0.7 | 0.02 | 0.0316 | 0.0181 | 0.022 | all (resid 0.022) | 1.3 |
| box_boss | +box +cyl | +box +ext | 2/2 | yes | 0.97 | 0.7 | 0.00 | 0.0349 | 0.0335 | 0.015 | all (resid 0.015) | 9.9 |
| two_boxes | +box +box | +box +ext | 2/2 | yes | 0.98 | 0.1 | 0.02 | 0.0359 | 0.0329 | 0.016 | all (resid 0.016) | 11.2 |
| hex_prism | +ext | +ext | 1/1 | yes | 0.98 | 0.8 | 0.01 | 0.0337 | 0.0223 | 0.024 | all (resid 0.024) | 4.0 |
| sphere | +sph | +sph | 1/1 | yes | 1.00 | 0.0 | - | 0.0170 | 0.0168 | 0.007 | all (resid 0.007) | 0.3 |
| stone | (none) * | (none) | 0/0 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.2 |
| l_extrusion | +ext | +box +box | 2/1 | NO | 0.64 | 47.3 | 0.00 | 0.0393 | 0.0378 | 0.020 | all (resid 0.020) | 3.9 |
| double_shell | +box | +box | 1/1 | yes | 1.00 | 0.1 | 0.00 | 0.0196 | 0.0197 | 0.010 | all (resid 0.010) | 22.7 |
| taper_hex | (none) * | +ext | 1/0 | - | - | - | - | 0.0653 | - | 0.057 | all (resid 0.057) | 3.9 |
| fillet_box | +box * | +ext | 1/1 | - | 0.99 | 1.0 | 0.03 | 0.0528 | 0.0644 | 0.044 | all (resid 0.044) | 3.9 |
| occluded_cyl | +box +cyl | +box +ext | 2/2 | yes | 0.99 | 0.3 | 0.51 | 0.0367 | 0.0351 | 0.017 | all (resid 0.017) | 8.4 |
| cavity_sphere | +box -sph | +box -sph | 2/2 | yes | 0.99 | 0.1 | 0.01 | 0.0370 | 0.0368 | 0.017 | all (resid 0.017) | 3.6 |
| blind_pocket | +box -box | +box -ext | 2/2 | yes | 0.97 | 0.1 | 0.02 | 0.0343 | 0.0329 | 0.014 | all (resid 0.014) | 11.4 |
| stone2 | (none) * | +cyl +ext | 2/0 | - | - | - | - | 0.6359 | - | 0.669 | [] (resid 1.000) | 1.6 |

### rounding 3

| object | GT program | found (lambda 0.01, beam 8) | k found/GT | exact match | worst term IoU (visible) | worst extent err (h) | worst axis err (deg) | J found | J GT | residual to voxels | accepted (fidelity) | time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | +box | +box | 1/1 | yes | 0.98 | 0.4 | 0.01 | 0.0346 | 0.0355 | 0.025 | all (resid 0.025) | 5.8 |
| cylinder | +cyl | +ext | 1/1 | yes | 0.96 | 2.1 | 0.04 | 0.0454 | 0.0292 | 0.036 | all (resid 0.036) | 1.3 |
| box_boss | +box +cyl | +box +cyl | 2/2 | yes | 0.88 | 3.8 | 0.12 | 0.0579 | 0.0506 | 0.038 | [0] (resid 0.134) | 12.2 |
| two_boxes | +box +box | +box +ext | 2/2 | yes | 0.98 | 0.5 | 0.09 | 0.0519 | 0.0514 | 0.032 | all (resid 0.032) | 12.5 |
| hex_prism | +ext | +ext | 1/1 | yes | 0.99 | 0.6 | 0.00 | 0.0407 | 0.0356 | 0.031 | all (resid 0.031) | 4.6 |
| sphere | +sph | +sph | 1/1 | yes | 0.99 | 0.0 | - | 0.0168 | 0.0212 | 0.007 | all (resid 0.007) | 0.4 |
| stone | (none) * | +sph | 1/0 | - | - | - | - | 0.6176 | - | 0.614 | [] (resid 1.000) | 0.6 |
| l_extrusion | +ext | (none) | 0/1 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.2 |
| double_shell | +box | +box | 1/1 | yes | 0.99 | 0.3 | 0.01 | 0.0269 | 0.0265 | 0.017 | all (resid 0.017) | 23.9 |
| taper_hex | (none) * | (none) | 0/0 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.2 |
| fillet_box | +box * | (none) | 0/1 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.2 |
| occluded_cyl | +box +cyl | +box +cyl | 2/2 | yes | 0.93 | 4.4 | 0.23 | 0.0664 | 0.0569 | 0.047 | all (resid 0.047) | 8.8 |
| cavity_sphere | +box -sph | +box -sph | 2/2 | yes | 0.93 | 2.1 | 0.00 | 0.0499 | 0.0512 | 0.030 | all (resid 0.030) | 3.9 |
| blind_pocket | +box -box | +box | 1/2 | NO | 0.98 | 0.5 | 0.05 | 0.0935 | 0.0497 | 0.090 | all (resid 0.090) | 8.2 |
| stone2 | (none) * | +sph | 1/0 | - | - | - | - | 0.6558 | - | 0.653 | [] (resid 1.000) | 0.4 |

### rounding 4

| object | GT program | found (lambda 0.01, beam 8) | k found/GT | exact match | worst term IoU (visible) | worst extent err (h) | worst axis err (deg) | J found | J GT | residual to voxels | accepted (fidelity) | time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | +box | +box | 1/1 | yes | 0.97 | 0.8 | 0.03 | 0.0481 | 0.0462 | 0.039 | all (resid 0.039) | 5.9 |
| cylinder | +cyl | +ext | 1/1 | yes | 0.95 | 2.9 | 0.07 | 0.0512 | 0.0402 | 0.042 | all (resid 0.042) | 1.5 |
| box_boss | +box +cyl | +box +ext | 2/2 | yes | 0.93 | 1.1 | 0.19 | 0.0650 | 0.0659 | 0.046 | all (resid 0.046) | 18.0 |
| two_boxes | +box +box | +ext +ext | 2/2 | yes | 0.95 | 0.3 | 2.69 | 0.0767 | 0.0668 | 0.058 | all (resid 0.058) | 19.0 |
| hex_prism | +ext | (none) | 0/1 | - | - | - | - | 1.0000 | - | 1.000 | - | 0.2 |
| sphere | +sph | +sph | 1/1 | yes | 0.98 | 0.0 | - | 0.0170 | 0.0281 | 0.007 | all (resid 0.007) | 0.4 |
| stone | (none) * | +ext +ext | 2/0 | - | - | - | - | 0.9112 | - | 0.924 | [] (resid 1.000) | 2.5 |
| l_extrusion | +ext | +ext | 1/1 | yes | 0.92 | 1.5 | 0.22 | 0.0854 | 0.0922 | 0.078 | all (resid 0.078) | 4.2 |
| double_shell | +box | +box | 1/1 | yes | 0.99 | 0.4 | 0.03 | 0.0334 | 0.0337 | 0.024 | all (resid 0.024) | 27.6 |
| taper_hex | (none) * | +ext +ext | 2/0 | - | - | - | - | 0.4109 | - | 0.484 | [] (resid 1.000) | 1.5 |
| fillet_box | +box * | +ext +ext | 2/1 | - | 0.92 | 8.1 | 0.02 | 0.0769 | 0.0879 | 0.059 | all (resid 0.059) | 5.9 |
| occluded_cyl | +box +cyl | +cyl | 1/2 | NO | 0.98 | 0.5 | 0.27 | 0.5870 | 0.0764 | 0.602 | [] (resid 1.000) | 0.6 |
| cavity_sphere | +box -sph | +ext -sph | 2/2 | yes | 0.88 | 2.1 | 0.03 | 0.0570 | 0.0646 | 0.038 | all (resid 0.038) | 3.9 |
| blind_pocket | +box -box | +box -cyl | 2/2 | yes | 0.81 | 3.8 | 1.49 | 0.0691 | 0.0643 | 0.051 | all (resid 0.051) | 11.2 |
| stone2 | (none) * | +sph | 1/0 | - | - | - | - | 0.7063 | - | 0.701 | [] (resid 1.000) | 0.3 |

## Found program per rounding (ok = exact count and every GT term matched)

| object | GT | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|---|
| box | +box | +box ok | +box ok | +box ok | +box ok | +box ok |
| cylinder | +cyl | +ext ok | +ext ok | +cyl ok | +ext ok | +ext ok |
| box_boss | +box +cyl | +box +cyl ok | +box +ext ok | +box +ext ok | +box +cyl ok | +box +ext ok |
| two_boxes | +box +box | +box +ext ok | +box +ext ok | +box +ext ok | +box +ext ok | +ext +ext ok |
| hex_prism | +ext | +ext ok | +ext ok | +ext ok | +ext ok | (none) X |
| sphere | +sph | +sph ok | +sph ok | +sph ok | +sph ok | +sph ok |
| stone | (none) * | +sph +ext | (none) | (none) | +sph | +ext +ext |
| l_extrusion | +ext | +box +box X | +box +box X | +box +box X | (none) X | +ext ok |
| double_shell | +box | +box ok | +box ok | +box ok | +box ok | +box ok |
| taper_hex | (none) * | +ext | +ext | +ext | (none) | +ext +ext |
| fillet_box | +box * | +ext | +ext | +ext | (none) | +ext +ext |
| occluded_cyl | +box +cyl | +box +cyl ok | +box +ext ok | +box +ext ok | +box +cyl ok | +cyl X |
| cavity_sphere | +box -sph | +box -sph ok | +box -sph ok | +box -sph ok | +box -sph ok | +ext -sph ok |
| blind_pocket | +box -box | +box -ext ok | +box -ext ok | +box -ext ok | +box X | +box -cyl ok |
| stone2 | (none) * | (none) | +cyl +ext | (none) | +sph | +sph |
| **exact programs recovered** | | 10/11 | 10/11 | 10/11 | 9/11 | 9/11 |

## Lambda sweep (beam 8)

| lambda | r0 exact-count / exact-program | r1 exact-count / exact-program | r2 exact-count / exact-program | r3 exact-count / exact-program | r4 exact-count / exact-program | stone k (r0-r4) | stone2 k | taper k |
|---|---|---|---|---|---|---|---|---|
| 0.001 | 9/11 | 7/11 | 9/11 | 5/11 | 3/11 | [2, 0, 0, 1, 2] | [0, 2, 0, 1, 1] | [8, 7, 5, 0, 3] |
| 0.003 | 10/11 | 8/11 | 10/11 | 8/11 | 8/11 | [2, 0, 0, 1, 2] | [0, 2, 0, 1, 1] | [8, 5, 4, 0, 2] |
| 0.01 | 10/11 | 10/11 | 10/11 | 9/11 | 9/11 | [2, 0, 0, 1, 2] | [0, 2, 0, 1, 1] | [1, 1, 1, 0, 2] |
| 0.03 | 10/11 | 11/11 | 11/11 | 9/11 | 9/11 | [2, 0, 0, 1, 1] | [0, 2, 0, 1, 1] | [1, 1, 1, 0, 2] |
| 0.1 | 9/11 | 9/11 | 9/11 | 7/11 | 6/11 | [1, 0, 0, 1, 0] | [0, 1, 0, 1, 1] | [1, 1, 1, 0, 1] |

| object (r2) | GT k | k @ 0.001 | k @ 0.003 | k @ 0.01 | k @ 0.03 | k @ 0.1 |
|---|---|---|---|---|---|---|
| box | 1 | 1 (+box) | 1 (+box) | 1 (+box) | 1 (+box) | 1 (+box) |
| cylinder | 1 | 1 (+cyl) | 1 (+cyl) | 1 (+cyl) | 1 (+cyl) | 1 (+cyl) |
| box_boss | 2 | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) |
| two_boxes | 2 | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) |
| hex_prism | 1 | 3 (+ext -ext -ext) | 1 (+ext) | 1 (+ext) | 1 (+ext) | 1 (+ext) |
| sphere | 1 | 1 (+sph) | 1 (+sph) | 1 (+sph) | 1 (+sph) | 1 (+sph) |
| stone | 0 | 0 ((none)) | 0 ((none)) | 0 ((none)) | 0 ((none)) | 0 ((none)) |
| l_extrusion | 1 | 2 (+box +box) | 2 (+box +box) | 2 (+box +box) | 1 (+ext) | 1 (+ext) |
| double_shell | 1 | 1 (+box) | 1 (+box) | 1 (+box) | 1 (+box) | 1 (+box) |
| taper_hex | 0 | 5 (+ext -ext -ext -ext -ext) | 4 (+ext -ext -ext -ext) | 1 (+ext) | 1 (+ext) | 1 (+ext) |
| fillet_box | 1 | 3 (+ext +ext -ext) | 1 (+ext) | 1 (+ext) | 1 (+ext) | 1 (+ext) |
| occluded_cyl | 2 | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) | 2 (+box +ext) |
| cavity_sphere | 2 | 2 (+box -sph) | 2 (+box -sph) | 2 (+box -sph) | 2 (+box -sph) | 1 (+box) |
| blind_pocket | 2 | 2 (+box -ext) | 2 (+box -ext) | 2 (+box -ext) | 2 (+box -ext) | 1 (+box) |
| stone2 | 0 | 0 ((none)) | 0 ((none)) | 0 ((none)) | 0 ((none)) | 0 ((none)) |

## Beam width

| beam | searches | J worse than beam 8 | median evals | max evals | median ms | max ms |
|---|---|---|---|---|---|---|
| 1 | 375 | 20 | 64 | 872 | 0.7 | 28 |
| 3 | 375 | 9 | 148 | 1806 | 1.8 | 26 |
| 8 | 375 | 0 | 358 | 4706 | 4.4 | 67 |

## Search cost / hypothesis space

| object | r | hypotheses raw / after dedupe | solids / pair / thru / open | exhaustive k<=3 evals | exhaustive J | beam-8 J | beam = global optimum (k<=3) |
|---|---|---|---|---|---|---|---|
| box | 2 | 19 / 16 | 1 / 3 / 12 / 0 | 14448 | 0.0259 | 0.0259 | yes |
| cylinder | 2 | 7 / 6 | 1 / 1 / 4 / 0 | 618 | 0.0426 | 0.0426 | yes |
| box_boss | 2 | 26 / 24 | 2 / 6 / 16 / 0 | 50856 | 0.0401 | 0.0401 | yes |
| two_boxes | 2 | 40 / 39 | 1 / 11 / 26 / 1 | 225381 | 0.0424 | 0.0424 | yes |
| hex_prism | 2 | 22 / 22 | 0 / 8 / 14 / 0 | 38874 | 0.0355 | 0.0355 | yes |
| sphere | 2 | 1 / 1 | 1 / 0 / 0 / 0 | 3 | 0.0166 | 0.0166 | yes |
| stone | 2 | 0 / 0 | 0 / 0 / 0 / 0 | 0 | 1.0000 | 1.0000 | yes |
| l_extrusion | 2 | 23 / 23 | 2 / 3 / 14 / 4 | 44597 | 0.0505 | 0.0505 | yes |
| double_shell | 2 | 63 / 58 | 5 / 29 / 24 / 0 | 753942 | 0.0223 | 0.0223 | yes |
| taper_hex | 2 | 23 / 23 | 0 / 8 / 15 / 0 | 44597 | 0.0749 | 0.0749 | yes |
| fillet_box | 2 | 23 / 22 | 1 / 7 / 14 / 0 | 38874 | 0.0662 | 0.0662 | yes |
| occluded_cyl | 2 | 30 / 27 | 2 / 7 / 18 / 0 | 73089 | 0.0461 | 0.0461 | yes |
| cavity_sphere | 2 | 18 / 15 | 2 / 5 / 8 / 0 | 11805 | 0.0415 | 0.0415 | yes |
| blind_pocket | 2 | 37 / 34 | 1 / 9 / 24 / 0 | 148206 | 0.0407 | 0.0407 | yes |
| stone2 | 2 | 0 / 0 | 0 / 0 / 0 / 0 | 0 | 1.0000 | 1.0000 | yes |

## Hidden extents

| object | r | term | GT hidden extent (h) | found extent err (h, full solid) | volume-indifferent interval (h, grow) | GT inside interval |
|---|---|---|---|---|---|---|
| box_boss | 0 | cyl (solid:cyl1) | 22.0 | 22.5 | 0 .. 40 | yes |
| two_boxes | 0 | extrusion (pair:11-10) | 14.7 | 14.1 | 0 .. 0 | n/a: hidden side lies in the profile (term axis is horizontal); only axial ends are probed |
| occluded_cyl | 0 | cyl (solid:cyl1) | 18.2 | 0.9 | 0 .. 0 | full cylinder recovered by the primitive (IoU 0.97 with the full GT cylinder) |
| box_boss | 1 | extrusion (pair:6-7) | 22.0 | 22.5 | 0 .. 40 | yes |
| two_boxes | 1 | extrusion (pair:6-9) | 14.7 | 14.6 | 0 .. 38 | yes |
| occluded_cyl | 1 | extrusion (pair:7-8) | 18.2 | 17.0 | 0 .. 0 | visible D-profile extrusion only (IoU 0.69 with the full GT cylinder): volume cannot see the sunk part |
| box_boss | 2 | extrusion (pair:6-7) | 22.0 | 22.0 | 0 .. 40 | yes |
| two_boxes | 2 | extrusion (pair:6-9) | 14.7 | 14.6 | 0 .. 40 | yes |
| occluded_cyl | 2 | extrusion (pair:7-8) | 18.2 | 13.8 | 0 .. 0 | visible D-profile extrusion only (IoU 0.71 with the full GT cylinder): volume cannot see the sunk part |
| box_boss | 3 | cyl (solid:cyl1) | 22.0 | 25.6 | 0 .. 42 | yes |
| two_boxes | 3 | extrusion (pair:6-9) | 14.7 | 14.7 | 0 .. 40 | yes |
| occluded_cyl | 3 | cyl (solid:cyl1) | 18.2 | 4.3 | 0 .. 2 | full cylinder recovered by the primitive (IoU 0.90 with the full GT cylinder) |
| box_boss | 4 | extrusion (pair:14-10) | 22.0 | 22.5 | 0 .. 40 | yes |
| two_boxes | 4 | extrusion (pair:11-13) | 14.7 | 8.1 | 0 .. 0 | n/a: hidden side lies in the profile (term axis is horizontal); only axial ends are probed |
| occluded_cyl | 4 | cyl (solid:cyl0) | 18.2 | 12.0 | 0 .. 0 | full cylinder recovered by the primitive (IoU 0.85 with the full GT cylinder) |

## Noise

| noise (% of diag) | r | exact programs | count match | median J | median residual |
|---|---|---|---|---|---|
| 0.05 | 2 | 10/11 | 10/11 | 0.0393 | 0.021 |
| 0.10 | 2 | 10/11 | 10/11 | 0.0369 | 0.022 |
| 0.20 | 2 | 10/11 | 10/11 | 0.0424 | 0.026 |

## False positives / no structure

| object | r | lambda 0.01 program | per-term fidelity P90 (h) | draft (h) | accepted terms | residual to voxels (accepted) |
|---|---|---|---|---|---|---|
| hex_prism | 0 | +ext | 0.7 | 0.0 | [0] | 0.023 |
| stone | 0 | +sph +ext | 17.2, 33.8 | -, -8.6 | [] | 1.000 |
| taper_hex | 0 | +ext | 1.5 | -3.0 | [0] | 0.057 |
| fillet_box | 0 | +ext | 2.0 | 0.0 | [0] | 0.056 |
| stone2 | 0 | (none) | - | - | [] | 1.000 |
| hex_prism | 1 | +ext | 0.8 | -0.0 | [0] | 0.024 |
| stone | 1 | (none) | - | - | [] | 1.000 |
| taper_hex | 1 | +ext | 1.6 | -3.1 | [0] | 0.057 |
| fillet_box | 1 | +ext | 1.9 | 0.1 | [0] | 0.044 |
| stone2 | 1 | +cyl +ext | 16.0, 20.3 | 17.7, -8.5 | [] | 1.000 |
| hex_prism | 2 | +ext | 0.9 | 0.0 | [0] | 0.026 |
| stone | 2 | (none) | - | - | [] | 1.000 |
| taper_hex | 2 | +ext | 1.6 | -3.0 | [0] | 0.067 |
| fillet_box | 2 | +ext | 2.0 | 0.0 | [0] | 0.058 |
| stone2 | 2 | (none) | - | - | [] | 1.000 |
| hex_prism | 3 | +ext | 1.1 | 0.0 | [0] | 0.031 |
| stone | 3 | +sph | 18.8 | - | [] | 1.000 |
| taper_hex | 3 | (none) | - | - | [] | 1.000 |
| fillet_box | 3 | (none) | - | - | [] | 1.000 |
| stone2 | 3 | +sph | 17.0 | - | [] | 1.000 |
| hex_prism | 4 | (none) | - | - | [] | 1.000 |
| stone | 4 | +ext +ext | 29.6, 28.4 | -13.1, -6.7 | [] | 1.000 |
| taper_hex | 4 | +ext +ext | 12.0, 23.0 | -4.3, -2.6 | [] | 1.000 |
| fillet_box | 4 | +ext +ext | 1.6, 2.1 | -0.0, 0.6 | [0, 1] | 0.059 |
| stone2 | 4 | +sph | 17.6 | - | [] | 1.000 |

Draft diagnostic: ACCEPTED non-tapered extrusion/cylinder terms: n=34, |draft| median 0.07 h, P95 0.91 h, max 1.83 h, > 2 h: 0; accepted taper terms: n=3, |draft| = 2.99, 3.09, 3.02 h

## Curve terms

**feature curves (open + closed): MDL choice, parameter count vs residual (all roundings)**

| chosen model | n | median params | median P95 residual (h) | max P95 (h) |
|---|---|---|---|---|
| line | 1887 | 6 | 0.48 | 1.50 |
| arc | 93 | 7 | 0.78 | 1.48 |
| lines+arcs | 83 | 13 | 1.40 | 1.50 |
| lines | 66 | 9 | 1.28 | 1.49 |
| circle | 29 | 6 | 0.44 | 0.85 |

**planar loops: MDL choice, parameter count vs residual (all roundings)**

| chosen model | n | median params | median P95 residual (h) | max P95 (h) |
|---|---|---|---|---|
| lines | 388 | 12 | 1.01 | 1.50 |
| lines+arcs | 47 | 11 | 1.31 | 1.48 |
| circle | 21 | 6 | 0.16 | 0.79 |
| spline | 12 | 45 | 1.33 | 1.49 |
| ellipse | 4 | 8 | 0.64 | 0.76 |

**MDL choice vs ground truth, by rounding** (strict = exact description; relaxed = same number of lines, arcs or circle/arc family; only curves / loops that match a GT crease / GT loop)

| r | loops matched | loops strict | loops relaxed | curves matched | curves strict | curves relaxed | spline/polyline fallbacks |
|---|---|---|---|---|---|---|---|
| 0 | 87 | 72 | 72 | 403 | 392 | 393 | 4/544 |
| 1 | 91 | 74 | 74 | 429 | 414 | 414 | 3/581 |
| 2 | 91 | 77 | 77 | 350 | 343 | 343 | 3/497 |
| 3 | 67 | 55 | 55 | 268 | 259 | 259 | 2/416 |
| 4 | 57 | 40 | 40 | 215 | 198 | 198 | 0/592 |

**loop confusion (GT expectation -> MDL choice, all roundings, top 15)**: lines:4 -> lines:4: 275; lines:4 -> lines:5: 45; lines:6 -> lines:6: 22; circle -> circle: 21; lines:4 -> lines:3+arcs:1: 8; lines:4 -> lines:2+arcs:2: 6; lines:4 -> spline:15: 4; lines:4 -> lines:1+arcs:2: 3; lines:4 -> spline:17: 2; lines:4 -> spline:14: 2; lines:4 -> spline:19: 1; lines:4 -> spline:18: 1; lines:4 -> spline:13: 1; lines:4 -> lines:5+arcs:1: 1; lines:4 -> lines:0+arcs:2: 1

## from_term consistency (cells: loops that ARE a found term's profile / cap / box-face outline (from_term) / that lie on a found term's surface (from_term or on_term) / all exported loops)

| object | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| box | 6 / 6 / 6 | 6 / 6 / 6 | 6 / 6 / 6 | 6 / 7 / 7 | 6 / 6 / 6 |
| cylinder | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 2 |
| box_boss | 6 / 6 / 6 | 8 / 8 / 8 | 8 / 8 / 8 | 6 / 9 / 10 | 5 / 16 / 17 |
| two_boxes | 8 / 12 / 12 | 8 / 12 / 12 | 8 / 13 / 13 | 8 / 13 / 13 | 1 / 20 / 24 |
| hex_prism | 2 / 8 / 8 | 2 / 8 / 8 | 2 / 8 / 8 | 2 / 8 / 8 | 0 / 0 / 0 |
| sphere | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| stone | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 2 |
| l_extrusion | 4 / 6 / 8 | 4 / 6 / 8 | 4 / 6 / 8 | 0 / 0 / 0 | 2 / 8 / 8 |
| double_shell | 6 / 6 / 11 | 6 / 6 / 12 | 6 / 6 / 12 | 6 / 6 / 12 | 6 / 9 / 19 |
| taper_hex | 2 / 8 / 8 | 2 / 8 / 8 | 2 / 8 / 8 | 0 / 0 / 0 | 0 / 0 / 2 |
| fillet_box | 2 / 6 / 6 | 1 / 7 / 7 | 2 / 6 / 8 | 0 / 0 / 0 | 4 / 9 / 9 |
| occluded_cyl | 6 / 9 / 9 | 8 / 9 / 9 | 7 / 9 / 9 | 6 / 9 / 9 | 0 / 0 / 0 |
| cavity_sphere | 6 / 6 / 6 | 6 / 6 / 6 | 6 / 6 / 6 | 6 / 6 / 6 | 2 / 6 / 6 |
| blind_pocket | 7 / 11 / 11 | 8 / 12 / 12 | 8 / 12 / 12 | 6 / 8 / 8 | 6 / 9 / 9 |
| stone2 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| **all** | 57 / 86 / 94 (61% / 91%) | 61 / 90 / 99 (62% / 91%) | 61 / 90 / 100 (61% / 90%) | 48 / 68 / 75 (64% / 91%) | 34 / 85 / 104 (33% / 82%) |

## Ablations

| variant | r | exact programs | count match (exact objects) | median J | median residual | median time s |
|---|---|---|---|---|---|---|
| main | 0 | 10/11 | 10/11 | 0.0332 | 0.014 | 4.2 |
| main | 1 | 10/11 | 10/11 | 0.0359 | 0.017 | 3.9 |
| main | 2 | 10/11 | 10/11 | 0.0424 | 0.026 | 4.1 |
| main | 3 | 9/11 | 9/11 | 0.0579 | 0.038 | 3.9 |
| main | 4 | 9/11 | 9/11 | 0.0767 | 0.058 | 3.9 |
| abl_norefine | 0 | 10/11 | 10/11 | 0.0343 | 0.015 | 2.0 |
| abl_norefine | 1 | 8/11 | 8/11 | 0.0379 | 0.018 | 1.9 |
| abl_norefine | 2 | 9/11 | 9/11 | 0.0490 | 0.031 | 2.0 |
| abl_norefine | 3 | 6/11 | 6/11 | 0.0677 | 0.047 | 1.5 |
| abl_norefine | 4 | 6/11 | 6/11 | 0.0925 | 0.070 | 1.7 |
| abl_nocurveprof | 0 | 10/11 | 10/11 | 0.0332 | 0.014 | 2.3 |
| abl_nocurveprof | 1 | 10/11 | 10/11 | 0.0353 | 0.018 | 2.6 |
| abl_nocurveprof | 2 | 10/11 | 10/11 | 0.0415 | 0.023 | 3.0 |
| abl_nocurveprof | 3 | 9/11 | 9/11 | 0.0579 | 0.038 | 2.3 |
| abl_nocurveprof | 4 | 9/11 | 9/11 | 0.0672 | 0.048 | 2.2 |
| abl_s1loops | 0 | 10/11 | 10/11 | 0.0338 | 0.016 | 0.7 |
| abl_s1loops | 1 | 9/11 | 9/11 | 0.0391 | 0.019 | 0.8 |
| abl_s1loops | 2 | 9/11 | 9/11 | 0.0490 | 0.031 | 0.7 |
| abl_s1loops | 3 | 6/11 | 6/11 | 0.0686 | 0.047 | 0.6 |
| abl_s1loops | 4 | 6/11 | 6/11 | 0.0925 | 0.069 | 0.6 |
| abl_cell1 | 2 | 10/11 | 10/11 | 0.0413 | 0.027 | 19.7 |

## Guide validation

validate-guides exit codes: {0: 75} over 75 files
