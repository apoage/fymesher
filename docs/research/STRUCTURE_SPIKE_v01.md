# FYM-S1 structure spike v01: feature curves -> loops -> primitives -> profile casting -> residual

Date 2026-12-05. experiment `S1`. Throwaway prototype: `scripts/spikes/structure/` (python +
numpy + scipy; no `crates/` edits). Prior art: `docs/research/STRUCTURE_PRIOR_ART.md`. All numbers below come from
`run_all.py` / `report.py` on the seeded test set; the full generated tables are in the appendix.

## Verdict first

**GO, narrowly**, for a Rust lane whose first deliverable is `fymesher structure <mesh> --json`: regions + planar
boundary loops (cap / junction) + region primitives + boxes + extrusion candidates with depth and scores, no
remeshing. Why GO: on voxel-rounded (0-2 voxels), 0.2 %-noise synthetic props the profile-casting search found
**26-28 of 29** ground-truth extrusions with **1 false positive** (the tapered hex, by construction), depth error
median **0.14 voxel** (p90 1.2), volume explained IoU **0.89-0.93** (mean over 12 objects; 0.97-1.00 on the
prismatic ones). Why narrowly:

1. **The owner's literal steps 1-2 (feature edges -> chain into curves -> loops on the curve graph) do not work on
   these inputs.** The CLI's voting detector at 0.2 % noise marks a 2D *band*, not a curve: on the box it returns
   5,984 edges in 2,329 chains (12 true creases; only 4 chains >= 10 voxels), raw precision 0.52 even *after*
   denoising, 0.11-0.29 without. What works is a region pipeline: crease-preserving denoise -> feature band as a
   wall -> morphological closing -> flood fill -> primitive-driven merge / RANSAC split / VSA-style boundary snap ->
   region boundaries *are* the loops and region-pair boundaries *are* the curves. That is VSA + Efficient RANSAC
   (prior art R1, P1), with the feature detector demoted to a seed.
2. **Without the denoise pre-step everything collapses** (0/29 extrusions, one region per object). The denoise
   (bilateral normal filter + vertex update, ~3-4 s per 100 k tris in numpy) is a new required stage.
3. **Hidden geometry is not recovered.** Profile casting finds the *visible* extent of merged parts (boss top ->
   junction circle; small box top -> junction rectangle) with sub-voxel depth error, but the buried part is not in
   a watertight union: depth error against the full (hidden) extent is 22 voxels (boss) and 14.7 voxels (stacked
   box). Only *separate* hidden shells (double-shell cube) are found, and those are found by their own loops (they
   classify as `junction`: inside on both sides), not by casting.
4. **Rounding 3-4 voxels degrades fast**: 24/29 at 3 voxels, 17/29 at 4 voxels (game inputs are 1-3).
5. **Taper is misread as extrusion** (3.4 deg draft hex, FP at every tolerance >= 0.03 and in the strict rule): the
   loop-pair test needs a scale term (fit similarity, flag scale != 1 as draft/taper). Not built.
6. **Amorphous shapes (stone): triangular, square, circular and hexagonal bases gave no usable result.** No
   loops (correct), no primitive solid survives the coverage gate, residual 100 % -> voxels (the honest outcome).
   Regular-polygon templates on PCA slices also misclassify plain boxes (a 1.6 x 1.0 rectangle fits a *hexagon*
   best) and call the taper "extrusion-like". Templates need aspect/affine freedom, at which point they are just
   polygon fitting. NO-GO for the template idea.
7. Patent: Dassault US 11,100,710 ("Extracting a feature tree from a mesh", active per Google Patents) describes
   mesh -> geometric/adjacency graph -> planar sketches extruded/revolved -> Boolean combination. A claims read is
   an owner/legal decision before the casting step ships (see prior-art file, K6).

The candidate set is small and bounded enough for deterministic search **in the casting step**
(<= 24 planar loops per object, <= 36 directed candidate pairs over all 60 meshes, casting 0-8 s in numpy) but **not in the upstream step**: the
hard, tolerance-laden part is segmentation of a noisy rounded surface, which needed RANSAC (randomised, seeded) and
four interacting thresholds.

## Method (what the scripts do)

| step | script / function | what it does | key parameters |
|---|---|---|---|
| 1 test set | `gen_testset.py` | 12 SDF objects (9 from the brief + 3 failure cases), seeded rotation (yaw 10-35 deg, tilt 0-8 deg), 161^3 grid over [-1.1, 1.1]^3 (voxel h = 0.01375), Gaussian blur sigma = rounding voxels (0..4), surface nets, 0.2 % of bbox-diagonal Gaussian vertex noise; GT = generating parameters (loops, creases, primitives with visible and full extent, extrusions with visible and full depth, solids). 60-231 k tris (double shell 216-231 k) | rounding 0-4, noise 0.002 |
| 2 curves | `pipeline.feature_curves`, `region_loops` | `fymesher features --mode voting --params '{"rings":4}' --weld -1 --dump` on the denoised mesh (release CLI, found like the MCP tests: `$FYMESHER_BIN`, `target/release`, shared target dir, PATH). Raw chains = edges chained at junctions; band-thinned curves = boundaries between adjacent regions | bilateral denoise radius 2.5 h, sigma_r 0.35, 6 normal + 12 vertex iterations |
| 3 loops | `region_loops`, `graph_loops`, `planar_loops` | (a) region-boundary loops from directed half-edges (outer boundary and holes stay separate); (b) shortest cycle through each curve of the junction graph (Dijkstra, junctions merged within 3 h); loops smoothed (moving average), projected onto the region plane when the region is planar; planar if p90 residual <= 0.03 diam; thin loops (sv2/sv1 < 0.06) dropped; dedupe by H80 | k_rings 3, min region 0.2 % area |
| 3' segmentation | `segment_closed`, `merge_regions`, `split_unexplained`, `refine_boundaries` | feature band dilated 3 rings = wall; flood fill; small comps + wall re-attached by BFS; merge adjacent regions whose union one primitive explains (union type = larger part's own type, each part >= 85 % inliers at 2 h); RANSAC-split regions no primitive explains; Lloyd-style snap of every face to the best adjacent region model (distance + 4 h x normal term) | tau = 1 h; cylinder/sphere r >= 5 h (smaller = a rounded crease band) |
| 4 primitives | `fit_all`, `choose`, `ransac`, `assemble_boxes` | per region least squares plane / sphere (closest point to normal lines) / cylinder (axis = min eigenvector of normal covariance) / cone, simplest model with >= 85 % inliers; Efficient-RANSAC-lite fallback (minimal sets with normals, largest connected inlier set, plane wins ties within 15 %); boxes from 3 mutually orthogonal antiparallel plane pairs, face-sample support mean >= 0.8, min >= 0.6, NMS; a sphere/cylinder patch only becomes a solid if it covers >= 30 % / 40 % of the primitive's surface | |
| 5 casting | `casting`, `decide_extrusions` | each planar loop: interior point (pole of inaccessibility), generalized winding number at +-3 h along the normal -> `cap` (one side inside: cast inward), `junction` (both sides inside: cast both ways), `rim` (none); candidate far loops on parallel planes (8 deg), depth >= 4 h; 2D shape distance H80 of the far loop projected onto the source plane; sweep check: mesh slices at 8 intermediate depths, 70th-percentile distance from the cast profile to the slice. Decision: H80 <= tol x diam + 2 h and >= 75 % of slices within tol x diam + 3 h; reverse pairs deduped. Loops without a partner get an open sweep (march until the profile vanishes) | tol swept 0.01-0.12 |
| 5b templates | `template_profiles` | PCA axes; 7 slices per axis; fit circle / triangle / square / hexagon (rotation search, median-apothem scale); dominant template, residual, scale CV along the axis | |
| 6 residual | `evaluate.eval_residual` | object solid = exact generating SDF < 0 on 64^3; explained = union of detected solids (boxes, cylinders, spheres, cones, extrusion prisms) | |

Evaluation rules (`evaluate.py` docstring): curve samples correct within 4 h of a GT crease; a GT loop is recalled
if a detected planar loop with |n . n_gt| > 0.97 has H80 <= max(0.06 diam, 4 h); primitives / extrusions are TP at
solid IoU >= 0.7 with the GT *visible* solid (extrusions also need the axis within 8 deg), `valid` if not TP but
>= 95 % inside the object (a correct decomposition the GT list does not name, e.g. the L as two boxes), else FP;
on the taper any extrusion along the taper axis is FP.

**Rules changed after the first look (disclosed):** (1) loop matching and the casting shape distance moved from
H95 to H80 because the input's rounded corners sit 7-10 voxels from the sharp GT corners while the median offset is
~2 voxels; strict H95 loop recall is also reported (r2: identical to H80 on every object). (2) The casting decision got an absolute slack (2 h pair, 3 h slices) and the 70th sweep percentile,
because (a) a 0.6-wide boss profile failed a purely relative 5 % tolerance at 2.4 voxels and (b) a side profile
whose bottom edge lies on a merge junction is legitimately absent from slices on ~25 % of its perimeter. The
original strict rule (no slack, p80) is kept as an ablation: r0-r2 24-26/29 found, same 1 FP, r3 19-21, r4 17.

## Results

### Per object, rounding 2 voxels, noise 0.2 %, tol 0.05 (from the appendix)

| object | curves det/GT, P / R | loop R | primitives (TP/valid/FP) | extrusions found/GT (FP) | depth err (vox) | IoU explained | s |
|---|---|---|---|---|---|---|---|
| box | 23/12, 1.00 / 1.00 | 1.00 | box (1/0/0) | 3/3 (0) | 0.2, 0.2, 1.3 | 0.99 | 10.8 |
| cylinder | 2/2, 1.00 / 1.00 | 1.00 | cyl (1/0/0) | 1/1 (0) | 2.5 | 0.97 | 6.8 |
| box + boss | 36/14, 1.00 / 1.00 | 1.00 (junction 1/1) | box, cyl (2/0/0) | 4/4 (0) | <= 1.1; boss vs hidden full depth 22 | 0.98 | 15.5 |
| two boxes, hidden step | 51/24, 0.99 / 1.00 | 1.00 (junction 1/1) | box (1/0/0): small box missed (no bottom face) | 6/6 (0) | <= 1.3; small box vs hidden full depth 14.7 | 0.98 | 20.6 |
| hex prism | 19/18, 1.00 / 1.00 | 1.00 | none (correct: not a box/cyl) | 1/1 (0) | 0.2 | 0.93 | 13.0 |
| sphere | - | - | sphere (1/0/0) | - | - | 1.00 | 7.4 |
| stone | 8 spurious curves | - | none (patches fail the coverage gate) | - | - | 0.00 (all residual) | 12.8 |
| extruded L | 19/18, 1.00 / 1.00 | 1.00 | 2 boxes (0/2/0) = valid decomposition | 1/1 (0) | 0.4 | 0.99 | 5.9 |
| double-shell cube | 65/24, 1.00 / 0.99 | 1.00 (inner loops classed `junction`) | 2 boxes TP + 3 valid | 6/6 (0), inner box included | <= 1.3 | 1.00 | 115.8 |
| taper hex (fail case) | 21/18, 1.00 / 1.00 | 1.00 | none | 0/0 (**1 FP**: draft read as prism) | - | 0.93 | 11.3 |
| fillet box (fail case) | 20 curves at fillet-band edges (GT 0 creases) | 0.33 | box via RANSAC (1/0/0) | 3/3 (0) | 1.2, 4.6, 4.3 (fillet) | 0.94 | 14.7 |
| occluded cylinder (fail case) | 40/18, 0.88 / 1.00 | 0.78 | slab box TP, cyl side `valid` | 3/4: slab 3/3, D-profile cylinder missed | <= 0.4 | 0.98 | 10.3 |

### Rounding sweep (mean over the 12 objects; extrusions summed, 29 GT)

| rounding (vox) | curve P / R | raw-CLI P | loop R / P | prim R | extrusions found / GT | extr. FP | IoU prims / +extr |
|---|---|---|---|---|---|---|---|
| 0 | 0.99 / 1.00 | 0.71 | 0.88 / 0.83 | 0.78 | 26 / 29 | 1 | 0.75 / 0.93 |
| 1 | 0.99 / 1.00 | 0.69 | 0.91 / 0.91 | 0.78 | 27 / 29 | 1 | 0.72 / 0.90 |
| 2 | 0.98 / 1.00 | 0.60 | 0.91 / 0.90 | 0.78 | 28 / 29 | 1 | 0.72 / 0.89 |
| 3 | 0.84 / 0.84 | 0.37 | 0.68 / 0.91 | 0.67 | 24 / 29 | 0 | 0.59 / 0.68 |
| 4 | 0.63 / 0.67 | 0.14 | 0.55 / 0.49 | 0.61 | 17 / 29 | 0 | 0.58 / 0.65 |

Per-object failures at 3-4 voxels (appendix): L-extrusion and taper lose all loops at r3, hex prism / taper / occluded
lose them at r4, stacked boxes drop to 2/6 at r4. IoU means include the stone (0 explained by design).

### Tolerance sensitivity of the casting match (found/GT, valid, FP)

| tol (H80/diam) | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| 0.01 | 26/29, 0, 0 | 27/29, 0, 0 | 27/29, 0, 0 | 21/29, 0, 0 | 14/29, 0, 0 |
| 0.02 | 26/29, 1, 0 | 27/29, 0, 0 | 28/29, 0, 0 | 22/29, 0, 0 | 15/29, 0, 0 |
| 0.03 | 26/29, 1, 1 | 27/29, 1, 1 | 28/29, 0, 1 | 23/29, 0, 0 | 17/29, 0, 0 |
| 0.05 | 26/29, 1, 1 | 27/29, 1, 1 | 28/29, 0, 1 | 24/29, 0, 0 | 17/29, 0, 0 |
| 0.08 | 26/29, 1, 1 | 27/29, 1, 1 | 28/29, 1, 1 | 24/29, 0, 0 | 19/29, 0, 0 |
| 0.12 | 26/29, 1, 1 | 27/29, 2, 1 | 28/29, 1, 1 | 24/29, 0, 0 | 20/29, 1, 0 |

The match is insensitive to tol between 0.02 and 0.12 at r0-r2: once the loops exist, true pairs score H80 < 2 %
of the diameter. The only FP is the taper, which slips in at 0.03 (draft offset ~0.06 over 1.2 diam, absorbed by
the 2-voxel slack). Recall is limited by loop extraction, not by the matching tolerance.

### Noise and denoise ablations (rounding 2)

| condition | raw-CLI P | curve P / R | loop R | extrusions found / GT | FP | IoU +extr |
|---|---|---|---|---|---|---|
| 0.2 % noise, no denoise | 0.22 | 0.04 / 0.01 | 0.00 | 0 / 29 | 0 | 0.08 |
| 0.2 % noise, denoise (main) | 0.60 | 0.98 / 1.00 | 0.91 | 28 / 29 | 1 | 0.89 |
| 0.1 % noise, denoise | 0.99 | 0.99 / 0.94 | 0.86 | 26 / 29 | 1 | 0.89 |
| 0.05 % noise, denoise | 0.99 | 0.99 / 0.94 | 0.86 | 26 / 29 | 1 | 0.89 |

(The two low-noise rows are separate runs with different meshes and raw edge counts that land on the same
aggregates. At lower noise the denoise + `rings: 4` combination under-detects one cylinder cap circle, which leaks
cap into side; the detector settings were chosen on 0.2 % noise.)

### Runtime (numpy prototype, one core, not optimised)

60-110 k tris: median 14 s end to end (denoise 3-5 s, CLI features 0.3-0.5 s, segmentation + loops 1-3 s,
primitives < 2 s, casting 0.05-1 s). Largest mesh, double shell 230,896 tris: 73 s = denoise 38 s, CLI 0.9 s,
loops/segmentation 23 s, primitives 1.4 s, casting 7.9 s, templates 0.9 s (the r2 run took 116 s, 85 s of it
denoise, under parallel load). Casting itself is cheap; denoise and segmentation dominate. A 2 M-tri timing was not
run (local limit 300 k tris); if wanted, run `pipeline.py` on a generated 2 M mesh on the benchmark server (owner call).

## Decision table (rounding 0-2 unless stated; "why" = measured cause)

| object class | 2 curves | 3 loops | 4 primitives | 5 casting | 6 residual | why |
|---|---|---|---|---|---|---|
| box | yes (region-pair curves; raw CLI chains no) | yes | yes | yes 3/3 | yes 0.99 | |
| cylinder | yes | yes | yes | yes 1/1, depth err 2.5 vox | yes 0.97 | caps inset by rounding |
| box + cylindrical boss | yes | yes, junction loop found | yes | yes (visible), **no** (hidden 0.3 of the boss) | yes 0.98 | buried part not in the union |
| two boxes, hidden step | yes | yes | partly: small box has no bottom face, so no box | yes 6/6 visible; **no** hidden depth (14.7 vox) | yes 0.98 vs visible | same |
| hex prism | yes | yes | n/a (correctly none) | yes 1/1 (fails at r4) | yes 0.93 | |
| sphere | n/a | n/a | yes | n/a | yes 1.00 | |
| stone | no (8 spurious curves) | no loops (correct) | no (patches only) | no | **no: 100 % to voxels** | amorphous; templates no fit either |
| extruded L | yes | yes (fails at r3) | partly (2 boxes, valid) | yes 1/1 | yes 0.99 | |
| double-shell cube | yes | yes, inner loops = `junction` | yes, inner box found | yes 6/6 | yes 1.00 | inner shell is a separate component |
| tapered hex (fail) | yes | yes | n/a | **no: false extrusion** | 0.93 | no scale term in the pair test |
| filleted box (fail) | partly (fillet-band edges) | partly (flat-face loops, recall 0.33 vs GT) | yes via RANSAC | yes 3/3 at r0/r2, depth err 4.3-4.6 vox; 0/3 at r3 | 0.94 | works only because RANSAC finds the 6 planes |
| partly occluded profile (fail) | yes | partly 0.78 | partly | partly: slab 3/3, D-shaped cylinder end profile missed | 0.98 | the truncated profile's region does not close into a planar loop pair |

**GO** (narrow): smallest first deliverable = `fymesher structure <in> [--json out]`, analysis only:
1. crease-preserving denoise (bilateral normal filter + vertex update) as a pre-step, or a voting detector that is
   robust at 0.2 % noise (measure which is cheaper in Rust);
2. segmentation = feature wall + closing + flood fill + primitive merge / RANSAC split / boundary snap;
3. per region: primitive type + params + inlier fraction; boxes;
4. planar boundary loops with kind `cap | junction | rim`, plane, diameter, planarity;
5. extrusion candidates: (source loop, far loop, direction, depth, H80/diam, sweep fraction) + open sweeps;
6. explained-volume estimate is NOT in v1 (needs the GT solid; replace by winding-number sampling later).
Acceptance for that lane: port this test set (generator + GT) to Rust tests; r2 numbers >= 28/29 extrusions, <= 1
FP (taper), loop recall >= 0.9; add the taper scale check as the first improvement. Explicitly out of scope: hidden
geometry recovery (not possible from a watertight union), template profiles for amorphous shapes (NO-GO), and any
remeshing driven by the structure (separate decision after v1 is measured on real props).

**What this spike did not show:** behaviour on real AI props (only synthetic SDF objects; real props have bevels,
text, thin parts, non-planar caps, many more loops); 2 M+ tri runtime; Rust speed; whether `rings: 4` + bilateral
denoise generalises (detector settings chosen on this set); interaction with the existing route A/B quad pipeline.

## Reproduce

```
export TMPDIR=<scratch>; PY=.venv/bin/python   # numpy 2.5.5, scipy 1.18.1 (requirements-dev)
$PY scripts/spikes/structure/run_all.py --rounding 0,1,2,3,4 --tag main
$PY scripts/spikes/structure/run_all.py --rounding 2 --no-gen --no-denoise --tag ablation_no_denoise
$PY scripts/spikes/structure/run_all.py --rounding 2 --noise 0.0005 --tag ablation_noise_0.05pct
$PY scripts/spikes/structure/run_all.py --rounding 2 --noise 0.001 --tag ablation_noise_0.1pct
$PY scripts/spikes/structure/report.py          # -> $TMPDIR/structure/tables.md (the appendix below)
```
Single steps: `gen_testset.py`, `pipeline.py <mesh.obj>`, `evaluate.py <result.json>`, `reeval.py --tag main`.
Everything is seeded (generator per-object FNV hash seeds, RANSAC seed 1234). Release CLI: `fymesher 0.0.1` built
from this branch's base (`cargo build --locked --release -p fymesher-cli`, shared target dir).

## Appendix: generated tables (`report.py`, verbatim)

### per object, rounding 2 voxels

| object | curves det/GT | curve P / R | raw-CLI P / R | regions | planar loops | loop R (region / graph / all) | loop P | junction loops | prims det (TP/valid/FP) | prim R | extr. found/GT (TP/valid/FP) @tol .05 | depth err vox | open sweeps (TP) | IoU prims / +extr | coverage | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | 23/12 | 1.00 / 1.00 | 0.52 / 1.00 | 6 | 6 | 1.00 / 0.67 / 1.00 | 1.00 | 0/0 | box (1/0/0) | 1.00 | 3/3 (3/0/0) | 0.2 | 0 (0) | 0.99 / 0.99 | 0.99 | 10.8 |
| cylinder | 2/2 | 1.00 / 1.00 | 0.56 / 1.00 | 3 | 2 | 1.00 / 1.00 / 1.00 | 1.00 | 0/0 | cyl (1/0/0) | 1.00 | 1/1 (1/0/0) | 2.5 | 0 (0) | 0.97 / 0.97 | 0.97 | 6.8 |
| box_boss | 36/14 | 1.00 / 1.00 | 0.50 / 1.00 | 9 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 1/1 | box, cyl (2/0/0) | 1.00 | 4/4 (4/0/0) | 0.2 | 0 (0) | 0.98 / 0.98 | 0.99 | 15.5 |
| two_boxes | 51/24 | 0.99 / 1.00 | 0.61 / 1.00 | 12 | 13 | 1.00 / 0.75 / 1.00 | 0.92 | 1.0/1 | box (1/0/0) | 0.50 | 6/6 (6/0/0) | 0.3 | 1 (0) | 0.79 / 0.98 | 0.99 | 20.6 |
| hex_prism | 19/18 | 1.00 / 1.00 | 0.74 / 0.68 | 8 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 0/0 | - (0/0/0) | - | 1/1 (1/0/0) | 0.2 | 0 (0) | 0.00 / 0.93 | 0.93 | 13.0 |
| sphere | 0/0 | - / - | - / - | 1 | 0 | - / - / - | - | 0/0 | sphere (1/0/0) | 1.00 | 0/0 (0/0/0) | - | 0 (0) | 1.00 / 1.00 | 1.00 | 7.4 |
| stone | 8/0 | - / - | - / - | 5 | 0 | - / - / - | - | 0/0 | - (0/0/0) | 0.00 | 0/0 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 12.8 |
| l_extrusion | 19/18 | 1.00 / 1.00 | 0.78 / 1.00 | 8 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 0/0 | box, box (0/2/0) | - | 1/1 (1/0/0) | 0.4 | 4 (0) | 0.99 / 0.99 | 0.99 | 5.9 |
| double_shell | 65/24 | 1.00 / 0.99 | 0.36 / 1.00 | 12 | 12 | 1.00 / 0.83 / 1.00 | 1.00 | 0/0 | box, box, box, box, box (2/3/0) | 1.00 | 6/6 (6/0/0) | 0.2 | 0 (0) | 1.00 / 1.00 | 1.00 | 115.8 |
| taper_hex | 21/18 | 1.00 / 1.00 | 0.78 / 0.70 | 8 | 8 | 1.00 / 0.88 / 1.00 | 1.00 | 0/0 | - (0/0/0) | - | 0/0 (0/0/1) | - | 0 (0) | 0.00 / 0.93 | 0.97 | 11.3 |
| fillet_box | 20/0 | - / - | - / - | 7 | 8 | 0.33 / 0.00 / 0.33 | 0.25 | 0/0 | box (1/0/0) | 1.00 | 3/3 (3/0/0) | 4.3 | 0 (0) | 0.93 / 0.94 | 0.97 | 14.7 |
| occluded_cyl | 40/18 | 0.88 / 1.00 | 0.57 / 1.00 | 9 | 9 | 0.78 / 0.56 / 0.78 | 0.78 | 1.0/1 | box, cyl (1/1/0) | 0.50 | 3/4 (3/0/0) | 0.3 | 0 (0) | 0.98 / 0.98 | 0.98 | 10.3 |

### rounding sweep (mean over the 12 objects)

| rounding (voxels) | curve P | curve R | raw-CLI P | loop R | loop P | prim R | prim TP / FP | extrusions found / GT | extr. valid / FP | IoU prims | IoU prims+extr | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.99 | 1.00 | 0.71 | 0.88 | 0.83 | 0.78 | 10 / 0 | 26 / 29 | 1 / 1 | 0.75 | 0.93 | 0.94 |
| 1 | 0.99 | 1.00 | 0.69 | 0.91 | 0.91 | 0.78 | 10 / 0 | 27 / 29 | 1 / 1 | 0.72 | 0.90 | 0.91 |
| 2 | 0.98 | 1.00 | 0.60 | 0.91 | 0.90 | 0.78 | 10 / 0 | 28 / 29 | 0 / 1 | 0.72 | 0.89 | 0.90 |
| 3 | 0.84 | 0.84 | 0.37 | 0.68 | 0.91 | 0.67 | 9 / 0 | 24 / 29 | 0 / 0 | 0.59 | 0.68 | 0.68 |
| 4 | 0.63 | 0.67 | 0.14 | 0.55 | 0.49 | 0.61 | 8 / 1 | 17 / 29 | 0 / 0 | 0.58 | 0.65 | 0.66 |

### extrusion tolerance sweep

| tol (H80 / diam) | r0 found/GT, valid, FP | r1 found/GT, valid, FP | r2 found/GT, valid, FP | r3 found/GT, valid, FP | r4 found/GT, valid, FP |
|---|---|---|---|---|---|
| 0.01 | 26/29, 0, 0 | 27/29, 0, 0 | 27/29, 0, 0 | 21/29, 0, 0 | 14/29, 0, 0 |
| 0.02 | 26/29, 1, 0 | 27/29, 0, 0 | 28/29, 0, 0 | 22/29, 0, 0 | 15/29, 0, 0 |
| 0.03 | 26/29, 1, 1 | 27/29, 1, 1 | 28/29, 0, 1 | 23/29, 0, 0 | 17/29, 0, 0 |
| 0.05 | 26/29, 1, 1 | 27/29, 1, 1 | 28/29, 0, 1 | 24/29, 0, 0 | 17/29, 0, 0 |
| 0.08 | 26/29, 1, 1 | 27/29, 1, 1 | 28/29, 1, 1 | 24/29, 0, 0 | 19/29, 0, 0 |
| 0.12 | 26/29, 1, 1 | 27/29, 2, 1 | 28/29, 1, 1 | 24/29, 0, 0 | 20/29, 1, 0 |

### extrusions found per object (found/GT, valid, FP @ tol .05)

| object | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| box | 3/3, 0, 0 | 3/3, 0, 0 | 3/3, 0, 0 | 3/3, 0, 0 | 3/3, 0, 0 |
| cylinder | 1/1, 0, 0 | 1/1, 0, 0 | 1/1, 0, 0 | 1/1, 0, 0 | 1/1, 0, 0 |
| box_boss | 3/4, 0, 0 | 4/4, 0, 0 | 4/4, 0, 0 | 4/4, 0, 0 | 2/4, 0, 0 |
| two_boxes | 6/6, 0, 0 | 6/6, 0, 0 | 6/6, 0, 0 | 6/6, 0, 0 | 2/6, 0, 0 |
| hex_prism | 1/1, 0, 0 | 1/1, 0, 0 | 1/1, 0, 0 | 1/1, 0, 0 | 0/1, 0, 0 |
| sphere | 0/0, 0, 0 | 0/0, 0, 0 | 0/0, 0, 0 | 0/0, 0, 0 | 0/0, 0, 0 |
| stone | 0/0, 0, 0 | 0/0, 0, 0 | 0/0, 0, 0 | 0/0, 0, 0 | 0/0, 0, 0 |
| l_extrusion | 1/1, 0, 0 | 1/1, 0, 0 | 1/1, 0, 0 | 0/1, 0, 0 | 1/1, 0, 0 |
| double_shell | 5/6, 0, 0 | 6/6, 0, 0 | 6/6, 0, 0 | 6/6, 0, 0 | 6/6, 0, 0 |
| taper_hex | 0/0, 0, 1 | 0/0, 0, 1 | 0/0, 0, 1 | 0/0, 0, 0 | 0/0, 0, 0 |
| fillet_box | 3/3, 0, 0 | 2/3, 0, 0 | 3/3, 0, 0 | 0/3, 0, 0 | 2/3, 0, 0 |
| occluded_cyl | 3/4, 1, 0 | 3/4, 1, 0 | 3/4, 0, 0 | 3/4, 0, 0 | 0/4, 0, 0 |

### loop recall per object

| object | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| box | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| cylinder | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| box_boss | 0.75 | 1.00 | 1.00 | 1.00 | 0.88 |
| two_boxes | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| hex_prism | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| sphere | - | - | - | - | - |
| stone | - | - | - | - | - |
| l_extrusion | 1.00 | 1.00 | 1.00 | 0.00 | 0.88 |
| double_shell | 0.92 | 1.00 | 1.00 | 1.00 | 0.92 |
| taper_hex | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| fillet_box | 0.33 | 0.33 | 0.33 | 0.00 | 0.33 |
| occluded_cyl | 0.78 | 0.78 | 0.78 | 0.78 | 0.00 |

### IoU prims+extrusions per object

| object | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| box | 1.00 | 1.00 | 0.99 | 0.99 | 0.97 |
| cylinder | 1.00 | 0.99 | 0.97 | 0.97 | 0.95 |
| box_boss | 1.00 | 0.99 | 0.98 | 0.96 | 0.97 |
| two_boxes | 1.00 | 0.99 | 0.98 | 0.96 | 0.78 |
| hex_prism | 0.98 | 0.96 | 0.93 | 0.90 | 0.00 |
| sphere | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 |
| stone | 0.35 | 0.00 | 0.00 | 0.39 | 0.00 |
| l_extrusion | 1.00 | 0.99 | 0.99 | 0.00 | 0.94 |
| double_shell | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 |
| taper_hex | 0.91 | 0.93 | 0.93 | 0.00 | 0.00 |
| fillet_box | 0.93 | 0.94 | 0.94 | 0.00 | 0.84 |
| occluded_cyl | 1.00 | 1.00 | 0.98 | 0.95 | 0.41 |

### false-positive extrusions

| object | r | tol | FP extrusions (loop kinds) |
|---|---|---|---|
| taper_hex | 0 | 0.03 | 1 (cap) |
| taper_hex | 0 | 0.05 | 1 (cap) |
| taper_hex | 0 | 0.08 | 1 (cap) |
| taper_hex | 0 | 0.12 | 1 (cap) |
| taper_hex | 1 | 0.03 | 1 (cap) |
| taper_hex | 1 | 0.05 | 1 (cap) |
| taper_hex | 1 | 0.08 | 1 (cap) |
| taper_hex | 1 | 0.12 | 1 (cap) |
| taper_hex | 2 | 0.03 | 1 (cap) |
| taper_hex | 2 | 0.05 | 1 (cap) |
| taper_hex | 2 | 0.08 | 1 (cap) |
| taper_hex | 2 | 0.12 | 1 (cap) |

### template profiles (rounding 2)

| object | PCA axis 1 | axis 2 | axis 3 |
|---|---|---|---|
| box | hexagon (1.00) resid 0.084, scale CV 0.01 -> extrusion-like | square (1.00) resid 0.205, scale CV 0.00 -> extrusion-like | hexagon (1.00) resid 0.136, scale CV 0.00 -> extrusion-like |
| cylinder | circle (1.00) resid 0.007, scale CV 0.00 -> extrusion-like | hexagon (0.71) resid 0.144, scale CV 0.02 -> extrusion-like | hexagon (0.71) resid 0.135, scale CV 0.02 -> extrusion-like |
| box_boss | triangle (0.43) resid 0.194, scale CV 0.21 -> varying | square (0.57) resid 0.238, scale CV 0.10 -> varying | hexagon (0.57) resid 0.094, scale CV 0.38 -> varying |
| two_boxes | square (0.57) resid 0.197, scale CV 0.18 -> varying | triangle (0.57) resid 0.197, scale CV 0.12 -> varying | hexagon (0.71) resid 0.095, scale CV 0.26 -> varying |
| hex_prism | square (0.43) resid 0.110, scale CV 0.18 -> varying | square (0.57) resid 0.107, scale CV 0.22 -> varying | square (0.71) resid 0.052, scale CV 0.11 -> varying |
| sphere | circle (1.00) resid 0.010, scale CV 0.14 -> varying | circle (1.00) resid 0.016, scale CV 0.14 -> varying | circle (1.00) resid 0.014, scale CV 0.14 -> varying |
| stone | hexagon (1.00) resid 0.086, scale CV 0.13 -> varying | square (1.00) resid 0.121, scale CV 0.15 -> varying | circle (0.57) resid 0.071, scale CV 0.13 -> varying |
| l_extrusion | hexagon (0.57) resid 0.190, scale CV 0.06 -> varying | square (1.00) resid 0.283, scale CV 0.01 -> extrusion-like | hexagon (0.71) resid 0.208, scale CV 0.18 -> varying |
| double_shell | square (0.71) resid 0.163, scale CV 0.13 -> varying | square (0.71) resid 0.170, scale CV 0.14 -> varying | square (1.00) resid 0.142, scale CV 0.00 -> extrusion-like |
| taper_hex | hexagon (1.00) resid 0.007, scale CV 0.03 -> extrusion-like | square (0.71) resid 0.066, scale CV 0.10 -> varying | square (0.71) resid 0.054, scale CV 0.12 -> varying |
| fillet_box | hexagon (1.00) resid 0.076, scale CV 0.01 -> extrusion-like | square (0.86) resid 0.188, scale CV 0.03 -> extrusion-like | hexagon (1.00) resid 0.139, scale CV 0.01 -> extrusion-like |
| occluded_cyl | triangle (0.71) resid 0.125, scale CV 0.11 -> varying | square (0.71) resid 0.209, scale CV 0.07 -> varying | hexagon (0.86) resid 0.159, scale CV 0.23 -> varying |

### timing

largest mesh: double_shell r0, 230896 faces: load 0.43s, denoise 38.25s, features_cli 0.95s, curves 0.17s, loops 23.24s, primitives 1.43s, casting 7.93s, templates 0.88s, total 73.27s

### ablation `ablation_no_denoise`

| object | curves det/GT | curve P / R | raw-CLI P / R | regions | planar loops | loop R (region / graph / all) | loop P | junction loops | prims det (TP/valid/FP) | prim R | extr. found/GT (TP/valid/FP) @tol .05 | depth err vox | open sweeps (TP) | IoU prims / +extr | coverage | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | 0/12 | 0.00 / 0.00 | 0.18 / 1.00 | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0/0 | - (0/0/0) | 0.00 | 0/3 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 19.0 |
| cylinder | 0/2 | 0.00 / 0.00 | 0.11 / 1.00 | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0/0 | - (0/0/0) | 0.00 | 0/1 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 24.6 |
| box_boss | 0/14 | 0.00 / 0.00 | 0.20 / 1.00 | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0/1 | - (0/0/0) | 0.00 | 0/4 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 11.7 |
| two_boxes | 0/24 | 0.00 / 0.00 | 0.24 / 1.00 | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0.0/1 | - (0/0/0) | 0.00 | 0/6 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 17.2 |
| hex_prism | 1/18 | 0.15 / 0.05 | 0.27 / 1.00 | 2 | 0 | 0.00 / 0.00 / 0.00 | - | 0/0 | - (0/0/0) | - | 0/1 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 19.1 |
| sphere | 0/0 | - / - | - / - | 1 | 0 | - / - / - | - | 0/0 | sphere (1/0/0) | 1.00 | 0/0 (0/0/0) | - | 0 (0) | 1.00 / 1.00 | 1.00 | 4.9 |
| stone | 0/0 | - / - | - / - | 1 | 0 | - / - / - | - | 0/0 | - (0/0/0) | 0.00 | 0/0 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 20.6 |
| l_extrusion | 0/18 | 0.00 / 0.00 | 0.29 / 1.00 | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0/0 | - (0/0/0) | - | 0/1 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 19.0 |
| double_shell | 0/24 | 0.00 / 0.00 | 0.15 / 1.00 | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0/0 | - (0/0/0) | 0.00 | 0/6 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 32.5 |
| taper_hex | 1/18 | 0.16 / 0.05 | 0.28 / 1.00 | 2 | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0/0 | - (0/0/0) | - | 0/0 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 18.0 |
| fillet_box | 0/0 | - / - | - / - | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0/0 | - (0/0/0) | 0.00 | 0/3 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 17.1 |
| occluded_cyl | 0/18 | 0.00 / 0.00 | 0.22 / 1.00 | 1 | 0 | 0.00 / 0.00 / 0.00 | - | 0.0/1 | - (0/0/0) | 0.00 | 0/4 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 12.9 |

| rounding (voxels) | curve P | curve R | raw-CLI P | loop R | loop P | prim R | prim TP / FP | extrusions found / GT | extr. valid / FP | IoU prims | IoU prims+extr | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.04 | 0.01 | 0.22 | 0.00 | 0.00 | 0.11 | 1 / 0 | 0 / 29 | 0 / 0 | 0.08 | 0.08 | 0.08 |

### ablation `ablation_noise_0.05pct`

| object | curves det/GT | curve P / R | raw-CLI P / R | regions | planar loops | loop R (region / graph / all) | loop P | junction loops | prims det (TP/valid/FP) | prim R | extr. found/GT (TP/valid/FP) @tol .05 | depth err vox | open sweeps (TP) | IoU prims / +extr | coverage | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | 12/12 | 1.00 / 1.00 | 1.00 / 0.99 | 6 | 6 | 1.00 / 0.67 / 1.00 | 1.00 | 0/0 | box (1/0/0) | 1.00 | 3/3 (3/0/0) | 1.3 | 0 (0) | 0.99 / 0.99 | 0.99 | 13.3 |
| cylinder | 1/2 | 1.00 / 0.50 | 1.00 / 1.00 | 2 | 1 | 0.50 / 0.50 / 0.50 | 1.00 | 0/0 | cyl (1/0/0) | 1.00 | 0/1 (0/0/0) | - | 1 (1) | 0.98 / 0.98 | 0.98 | 8.4 |
| box_boss | 14/14 | 1.00 / 1.00 | 1.00 / 1.00 | 8 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 1/1 | box, cyl (2/0/0) | 1.00 | 4/4 (4/0/0) | 2.5 | 0 (0) | 0.98 / 0.98 | 0.99 | 18.2 |
| two_boxes | 24/24 | 1.00 / 1.00 | 1.00 / 0.99 | 11 | 12 | 1.00 / 0.75 / 1.00 | 1.00 | 1.0/1 | box (1/0/0) | 0.50 | 6/6 (6/0/0) | 1.2 | 0 (0) | 0.79 / 0.97 | 0.99 | 21.8 |
| hex_prism | 19/18 | 1.00 / 1.00 | 1.00 / 0.59 | 10 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 0/0 | - (0/0/0) | - | 1/1 (1/0/0) | 0.2 | 0 (0) | 0.00 / 0.93 | 0.93 | 26.0 |
| sphere | 0/0 | - / - | - / - | 1 | 0 | - / - / - | - | 0/0 | sphere (1/0/0) | 1.00 | 0/0 (0/0/0) | - | 0 (0) | 1.00 / 1.00 | 1.00 | 20.2 |
| stone | 16/0 | - / - | - / - | 6 | 2 | - / - / - | 0.00 | 0/0 | - (0/0/0) | 0.00 | 0/0 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 22.0 |
| l_extrusion | 18/18 | 1.00 / 1.00 | 1.00 / 0.98 | 8 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 0/0 | box, box (0/2/0) | - | 1/1 (1/0/0) | 0.4 | 4 (0) | 0.99 / 0.99 | 0.99 | 9.3 |
| double_shell | 24/24 | 1.00 / 1.00 | 1.00 / 1.00 | 12 | 12 | 1.00 / 0.83 / 1.00 | 1.00 | 0/0 | box, box, box, box, box (2/3/0) | 1.00 | 6/6 (6/0/0) | 1.3 | 0 (0) | 1.00 / 1.00 | 1.00 | 100.4 |
| taper_hex | 18/18 | 1.00 / 1.00 | 1.00 / 0.58 | 8 | 8 | 1.00 / 0.88 / 1.00 | 1.00 | 0/0 | - (0/0/0) | - | 0/0 (0/0/1) | - | 0 (0) | 0.00 / 0.92 | 0.96 | 14.3 |
| fillet_box | 18/0 | - / - | - / - | 8 | 9 | 0.33 / 0.00 / 0.33 | 0.22 | 0/0 | box (1/0/0) | 1.00 | 2/3 (2/0/0) | 2.7 | 0 (0) | 0.94 / 0.94 | 0.98 | 16.3 |
| occluded_cyl | 18/18 | 0.88 / 1.00 | 0.88 / 1.00 | 9 | 9 | 0.78 / 0.56 / 0.78 | 0.78 | 1.0/1 | box, cyl (1/1/0) | 0.50 | 3/4 (3/0/0) | 1.4 | 0 (0) | 0.98 / 0.98 | 0.98 | 7.6 |

| rounding (voxels) | curve P | curve R | raw-CLI P | loop R | loop P | prim R | prim TP / FP | extrusions found / GT | extr. valid / FP | IoU prims | IoU prims+extr | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.99 | 0.94 | 0.99 | 0.86 | 0.82 | 0.78 | 10 / 0 | 26 / 29 | 0 / 1 | 0.72 | 0.89 | 0.90 |

### ablation `ablation_noise_0.1pct`

| object | curves det/GT | curve P / R | raw-CLI P / R | regions | planar loops | loop R (region / graph / all) | loop P | junction loops | prims det (TP/valid/FP) | prim R | extr. found/GT (TP/valid/FP) @tol .05 | depth err vox | open sweeps (TP) | IoU prims / +extr | coverage | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | 12/12 | 1.00 / 1.00 | 1.00 / 1.00 | 6 | 6 | 1.00 / 0.67 / 1.00 | 1.00 | 0/0 | box (1/0/0) | 1.00 | 3/3 (3/0/0) | 0.2 | 0 (0) | 0.99 / 0.99 | 0.99 | 7.4 |
| cylinder | 1/2 | 1.00 / 0.50 | 1.00 / 0.98 | 2 | 1 | 0.50 / 0.50 / 0.50 | 1.00 | 0/0 | cyl (1/0/0) | 1.00 | 0/1 (0/0/0) | - | 1 (1) | 0.98 / 0.98 | 0.98 | 5.4 |
| box_boss | 15/14 | 1.00 / 1.00 | 0.99 / 1.00 | 8 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 1/1 | box, cyl (2/0/0) | 1.00 | 4/4 (4/0/0) | 0.2 | 0 (0) | 0.98 / 0.98 | 0.99 | 8.6 |
| two_boxes | 24/24 | 1.00 / 1.00 | 1.00 / 1.00 | 11 | 12 | 1.00 / 0.75 / 1.00 | 1.00 | 1.0/1 | box (1/0/0) | 0.50 | 6/6 (6/0/0) | 1.1 | 0 (0) | 0.79 / 0.97 | 0.99 | 10.0 |
| hex_prism | 18/18 | 1.00 / 1.00 | 1.00 / 0.59 | 8 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 0/0 | - (0/0/0) | - | 1/1 (1/0/0) | 0.2 | 0 (0) | 0.00 / 0.93 | 0.93 | 13.0 |
| sphere | 0/0 | - / - | - / - | 1 | 0 | - / - / - | - | 0/0 | sphere (1/0/0) | 1.00 | 0/0 (0/0/0) | - | 0 (0) | 1.00 / 1.00 | 1.00 | 6.4 |
| stone | 11/0 | - / - | - / - | 5 | 1 | - / - / - | 0.00 | 0/0 | - (0/0/0) | 0.00 | 0/0 (0/0/0) | - | 0 (0) | 0.00 / 0.00 | 0.00 | 13.0 |
| l_extrusion | 18/18 | 1.00 / 1.00 | 1.00 / 0.99 | 8 | 8 | 1.00 / 0.75 / 1.00 | 1.00 | 0/0 | box, box (0/2/0) | - | 1/1 (1/0/0) | 0.4 | 4 (0) | 0.99 / 0.99 | 0.99 | 6.3 |
| double_shell | 30/24 | 1.00 / 1.00 | 0.99 / 1.00 | 12 | 12 | 1.00 / 0.83 / 1.00 | 1.00 | 0/0 | box, box, box, box, box (2/3/0) | 1.00 | 6/6 (6/0/0) | 1.3 | 0 (0) | 1.00 / 1.00 | 1.00 | 79.1 |
| taper_hex | 18/18 | 1.00 / 1.00 | 1.00 / 0.58 | 8 | 8 | 1.00 / 0.88 / 1.00 | 1.00 | 0/0 | - (0/0/0) | - | 0/0 (0/0/1) | - | 0 (0) | 0.00 / 0.94 | 0.98 | 14.0 |
| fillet_box | 15/0 | - / - | - / - | 7 | 7 | 0.33 / 0.00 / 0.33 | 0.29 | 0/0 | box (1/0/0) | 1.00 | 2/3 (2/0/0) | 2.7 | 0 (0) | 0.93 / 0.93 | 0.97 | 17.3 |
| occluded_cyl | 19/18 | 0.88 / 1.00 | 0.89 / 1.00 | 9 | 9 | 0.78 / 0.56 / 0.78 | 0.78 | 1.0/1 | box, cyl (1/1/0) | 0.50 | 3/4 (3/0/0) | 1.4 | 0 (0) | 0.98 / 0.98 | 0.98 | 8.0 |

| rounding (voxels) | curve P | curve R | raw-CLI P | loop R | loop P | prim R | prim TP / FP | extrusions found / GT | extr. valid / FP | IoU prims | IoU prims+extr | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.99 | 0.94 | 0.99 | 0.86 | 0.82 | 0.78 | 10 / 0 | 26 / 29 | 0 / 1 | 0.72 | 0.89 | 0.90 |
