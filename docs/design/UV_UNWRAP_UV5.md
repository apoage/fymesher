# FYM-UV5: the unwrapper's guarantee on slivers and zero-area triangles

Status: experiment `UV5` (2026-12-16). Code: `crates/fymesher-core/src/uv/mod.rs`
(pack + check loop), `uv/check.rs` (`overlaps_exact_grid`). Tests: `uv/tests_uv5.rs`. Fixtures:
`crates/fymesher-core/tests/data/uv5_tj_s*.obj` from `scripts/uv/gen_tjunction.py`.

## The failures

- `fymesher uv` on the Kenney fire truck `.glb` (public) exits 2: "guarantee failed after repair rounds: 4 flipped,
  8 overlapping". With `--quad-loops`: 3 flipped, 6 overlapping, exit 2.
- The same mesh as `.obj`, or normalised to unit size, passes. Scaled by 1e-3 it fails; scaled by 1e3 it passes;
  translated by +0.125 it fails, by +8 it passes.

## Cause

1. **No absolute tolerance.** Scaled by 2^-20, 2^-4 or 2^8 the fire truck fails with the identical message, and the
   test `uv5_power_of_two_scale_gives_identical_uvs` shows bit-identical UVs and charts under 2^k scaling. Every
   tolerance in `uv/` is relative. The scale and position dependence is floating-point rounding: a non-power-of-two
   scale or a translation changes the last bits, and the chart decisions downstream change with them.
2. **What fails: slivers and zero-area triangles after the f32 snap.** The fire truck has 27 triangles of exactly
   zero 3D area (collinear fans from T-junction fixes) and 37 slivers. Inside a chart such a triangle has a UV area of
   about zero. The written UVs are snapped to the 2^-24 grid (`snap`), after the chart is rotated by its minimum-area
   rectangle, scaled and placed. The snap moves each corner by up to 2^-25, so a UV area near zero can come out
   negative (flipped), and the folded sliver then overlaps its neighbour.
3. **Why the repair did not converge.** The repair splits the offending charts and re-packs the whole atlas. The
   re-pack moves and re-scales every chart, so the snap of other slivers changes, and new flips appear elsewhere.
   After 6 rounds the unwrapper gave up (exit 2). Before the give-up, a single offending triangle could not be split
   at all, which also ended in exit 2.
4. **Two tolerances hid smaller failures.** The final check allowed areas down to -1e-12 and corner penetrations up
   to 1e-9 (atlas units). UV4's exact checker counts both. On main's default, of 60 synthetic fire-truck-class
   meshes (gen_tjunction.py seeds 1..60), 5 exit 2 and 16 of the other 55 have written areas of -k * 2^-48 (exact
   checker). Poly Haven drill-press 01 had a corner 8.7e-10 inside a neighbour.
5. **`.glb` vs `.obj`** of the same model: the OBJ loader numbers vertices by first use in the faces
   (`attrs/obj.rs`, per-run indexing); the `.glb` keeps the file's order. The welded vertex order then differs (same
   positions, same faces), so the solver's order-dependent choices differ. The fire truck `.glb` with its vertices
   renumbered by first use (positions, faces and f32 values unchanged) passes. So neither node transforms nor
   welding nor f32 precision explain it: it is the vertex order, through the same rounding sensitivity.
6. **Milk truck + `--quad-loops` ("2 overlapping")**: the written atlas has 0 flipped and 0 overlapping by the
   exact checker. The 2 in the report is the count of repair round 1, which is not reset when round 2 passes. Lane
   FYM-F1 changes the report to count the written atlas.

## Fix

- **Exact final check.** The written values are on the 2^-24 grid in [0, 1], so `check::signed` is exact: flipped
  is now `area < 0` (no tolerance). `check::overlaps_exact_grid` turns the values into integers (`x * 2^24`) and tests
  every pair of non-zero-UV-area triangles (normalised to CCW) by the exact `i128` 6-edge Separating Axis Theorem
  (necessary and sufficient for open interior intersection; FYM-UV5v replaced UV4's edge-crossing + corner + centroid
  test, which missed vertex-on-edge penetrations whose centroids stayed outside).
- **Guarantee fallback.** After the 6 split-and-re-pack rounds (or earlier, when only single triangles offend), each
  further round takes the offending faces out of their charts. Each becomes a single triangle laid out by
  `param::single`: one edge on the U axis, the apex at v >= 0. Single triangles are packed without the minimum-area
  rotation. The rest of each such chart is re-solved as its connected disks. After 8 fallback rounds a still-failing
  chart goes to single triangles whole. The bound is 24 fallback rounds (`0..=6 + 24` pack-and-check evaluations;
  FYM-UV5v fixed the `round == 6` off-by-one so the 6th normal split is packed and checked before fallback is entered
  and the 24th fallback extraction is packed and checked).
- **Why this ends.** The atlas map `to_atlas` is, per axis, a quarter turn of the chart (`turn`) followed by a
  scale > 0 and a shift, and `snap` is a monotone rounding. So two corners with equal v keep equal written v, and
  the apex keeps its side. The written signed area is then (base length) x (height) with both factors of one sign:
  >= 0 for any placement, scale and quarter turn (test `uv5_axis_single_triangles_never_flip_when_snapped`, 4000
  random slivers x 4 turns). Single triangles are separate islands with the packing margin, so they overlap nothing.
  Every failing fallback round therefore moves at least one face out of a multi-face chart, and there are finitely
  many faces.
- **Report.** `flipped`, `overlapping` and `out_of_bounds` report the written atlas (`0` on success, matching FYM-F1);
  `flipped_repaired`, `overlapping_repaired` and `out_of_bounds_repaired` sum repaired counts across failed rounds
  (omitted when 0); `degenerate_faces` counts 3D-degenerate faces (`area <= 1e-12 * bbox_diag^2`, omitted when 0);
  `guarantee_fallback_faces` and `guarantee_fallback_rounds` appear only when the fallback ran.

## Not done, and why

- **Internal normalisation (recentre + unit diagonal).** The brief proposed it for scale and translation
  invariance. It does not give invariance here: dividing by a non-power-of-two diagonal changes the last bits exactly
  as the user's own scaling does, so the chart decisions would still differ between a model and its scaled copy. It
  would also change every default output.
  - What holds instead: exact invariance under 2^k scales (tested).
  - The guarantee holds at every scale and position tested (x1e-3, x1e3, +1e4, x1e-3 - 1e4, x0.3 + 7 on the
    fixtures; x1e-3 ... +1e4 on the fire truck).
  - Precision lost when the input is stored as f32 far from the origin (a `.glb` translated by +1e4 welds
    different vertices: 545 -> 95 boundary edges) is lost before the unwrapper sees the mesh.
