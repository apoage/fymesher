<!-- status-fragment: id=FYM-UV5v; date=2026-12-16; title=FYM-UV5v validate FYM-UV5 exact UV guarantee check + bounded fallback: 3 defects fixed (6-edge SAT, fallback round bound, written-atlas report counts), 4/4 mutants killed, 300/300 unseen + 300/300 lane exact-check 0/0/0, fallback kept as default -->
## FYM-UV5v: second-model validation of FYM-UV5 (`fymesher uv` exact guarantee + fallback, 2026-12-16)

- **Default decision: `fallback: default` kept.** On 60 pre-registered unseen public models (`1,911,886` faces, RAW
  scale, 0 overlap with FYM-UV5's 60), `fymesher uv` default is **57 / 60 byte-identical** to `main`, rescues all
  **3 / 3** `main` exit-2 failures (`kenney-car-delivery-flat-glb`, `kenney-furn-bookcaseClosed`,
  `kenney-furn-bookcaseOpen`) to `0/0/0`, scores **3 W / 27 T / 0 L** on DEV and **0 W / 30 T / 0 L** on HELD-OUT
  (**0** held-out `> 1 dB` cell losses), and passes an independent rational/integer checker **300 / 300** across
  `{default, --developable, --quad-loops, --upright, --stack-symmetric}` (plus **300 / 300** on the lane's 60 x 5).
- **3 defects found and fixed (+ FYM-F1 report unification):**
  1. `uv/check.rs` (`overlaps_exact_grid`): UV4/UV5's edge-crossing + corner + centroid predicate missed vertex-on-edge
     interior penetrations (up to 37.5 % area overlap) and skipped flipped (`orient < 0`) triangles; replaced by the
     exact `i128` 6-edge Separating Axis Theorem over all `orient != 0` triangles normalised to CCW.
  2. `uv/mod.rs` (repair/fallback loop): `b85d002` entered `fallback` before packing/checking the 6th normal split and
     computed `round - r0 + 1` over `0..30`, emitting phantom `"guarantee_fallback_rounds": 1` with 0 fallback faces on
     3 lane runs, over-counting fallback rounds by +1, and never packing/checking the 24th fallback round; fixed to
     `0..=repair_rounds + fallback_rounds` with an exact `fb_rounds` counter.
  3. `uv/mod.rs` + `uv/stack.rs` (47 / 300 stale report disagreements on `b85d002` + FYM-F1 integration): unified
     FYM-UV5's exact `0.0` flip check + fallback with FYM-F1's written-atlas `(flipped, overlapping, out_of_bounds) =
     (0, 0, 0)` on `Ok`, `*_repaired`, and full-mesh `degenerate_faces` (`area <= 1e-12 * bbox_diag^2`).
- **Invariance, stacking, determinism, speed, mutants:** `12 x 8 = 96 / 96` invariance cells `0/0/0` (`12 / 12` `2^-5`
  scale bit-identical UVs); `2^-24` snap confirmed required for `.glb` `1.0f32 - v` exactness; `stack.tol = 1e-5` kept
  (`<= 0.038 px` at 4k, `< 0.19` LSB of 8-bit/BC5 normals across all 4 stacked props); `12 / 12` models byte-identical
  across `1 / 4 / 16` threads; paired speed on the 56 byte-identical models `1.0197x` median (`pack` total `+0.14 %`,
  `+4.3 ms` median); 4 / 4 mutants killed (`M1` obtuse fallback single axis alignment + `U1`–`U3`).
- Details: `docs/design/UV_UNWRAP_UV5.md`, `docs/API.md` "FYM-UV5 (+ FYM-UV5v)",
  `review FYM-UV5v`.
