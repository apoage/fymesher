<!-- status-fragment: id=M3B; date=2026-12-02; title=M3B Quads, route B (BEFORE REVIEW) -->
## M3B Quads, route B (BEFORE REVIEW)

Run 2026-12-02 (`date -Is` in `out/m3b_gate_v01.log`: 23:34:20 to 23:44:37+01:00, branch `m3b`). Owner decision
`FYM-Q1 -> option D` (`docs/LICENSE_DECISION.md`): new pure-Rust workspace crate `crates/fymesher-quadwild`
(`license = "GPL-3.0-or-later"`, zero C++ dependencies) implementing `fymesher_core::quad::QuadBackend` behind the
feature-gated `--backend route-b` CLI flag (`default = ["route-b"]`; `--no-default-features` omits `fymesher-quadwild`
completely and stays `MIT OR Apache-2.0`). **`crates/fymesher-core` has 0 lines changed** and stays `MIT OR Apache-2.0`.
Upstream provenance (exact papers, repos, commit hashes) and verbatim upstream licence files live in
`crates/fymesher-quadwild/{README.md,THIRD_PARTY.md,LICENSE,LICENSES/*}` and root `THIRD_PARTY.md`.

**Verdict, mine, before review: major improvement over route A (52 / 60 individual gate checks PASS across both modes
on `barrel` + `crate`), strict all-rows gate still FAILS on 3 chained cells.** Per criterion (identical in
`quad-dominant` and `--mode quad`):
- **>= 90 % quads (100 % in `--mode quad`, 0 `tri_fallback`): PASS on all 12/12 rows** (`1.000` quads, `0` triangles,
  `0` `tri_fallback` on every LOD of both `barrel` and `crate`, vs route A's fallbacks on `barrel` LOD2 and all `crate`
  LODs).
- **0 non-manifold / 0 flipped (the project’s integrity gate `prim.py gate`): PASS on all 12/12 rows** (`ok` on every LOD of
  both props; vs route A failing all `crate` LODs).
- **Budget <= 1.02x: PASS on all 12/12 rows** (`barrel` 500/508, 380/380, 116/124; `crate` 260/264, 188/188, 84/96;
  vs route A's `767/264` on `crate`).
- **Hausdorff <= VC: PASS on 10/12 rows (5/6 prop-LODs)** — `barrel` LOD0 (`14.18 <= 15.45 mm`) and LOD1
  (`13.94 <= 15.19 mm`), `crate` LOD0 (`87.84 <= 97.81 mm`), LOD1 (`83.57 <= 98.41 mm`), LOD2 (`81.34 <= 94.22 mm`).
  **FAIL only on chained `barrel` LOD2** (`36.91 vs 30.29 mm`; note direct `--budgets 124` passes at `24.25 mm`).
- **S1 IoU >= ref - 0.01: PASS on 6/12 rows (3/6 prop-LODs)** — `barrel` LOD0 (`0.9811 >= 0.9811`), `crate` LOD1
  (`0.9737 >= 0.9714`), `crate` LOD2 (`0.9673 >= 0.9673`). **FAIL on 3 chained rows**: `barrel` LOD1 (`0.9723` vs
  `0.9784`, `-0.0061`), `barrel` LOD2 (`0.9479` vs `0.9522`, `-0.0043`; direct `--budgets 124` passes at `0.9559`), and
  `crate` LOD0 (`0.9738` vs `0.9753`, `-0.0015` from raw `clean_v01.glb`; note `0.9757` when reusing M3A's working copy).

### M3B.1 What was built (`crates/fymesher-quadwild`)
- **`solidify.rs`**: narrow-band morphological handle closure (BVH distance + exterior flood fill + exact 3D EDT +
  surface-net extraction + normal-guided projection) triggered only when open boundaries or high genus (`crate` genus
  ~81) cannot fit the target budget; turns slatted crates into clean genus-0 manifolds while preserving raised corner
  posts and recessed panels.
- **`features_ext.rs`**: combines sharp dihedral creases with smooth principal-curvature ridge/valley extraction
  (Rusinkiewicz 2004 / Ohtake-Belyaev-Seidel 2004) so rolling hoops and chime rims become explicit layout boundaries.
- **`patch_layout.rs`**: QuadWild-style patch decomposition (`quadwild` `9d1f27ad`, `xfield_tracer_fork` `2913b676`) —
  feature/ridge partitioning, arc-length-aligned 4-quadrant meridian tracing across cylindrical annuli, circular disk-cap
  detection with auto-detected `cap_ring_ratio` and true `cap_radius`, and watertight chart/subside complex construction.
- **`bimdf.rs` & `mcf.rs`**: pure-Rust port of `quadwild-bimdf` (`e722c7e9`, `qr_flow.cpp`) and `libsatsuma` (`4e96979e`)
  — bi-directed flow graph with chart regularity & emergency edges, quadratic deviation costs, even-RHS parity guess,
  `BiMDF -> BiMCF -> MCF` double-cover reduction, pure-Rust successive-shortest-path MCF solver, local parity
  refinement, coupled square disk-cap circumferential snapping, and curvature-weighted greedy headroom fill.
- **`qex_extract.rs`**: pure-Rust QEx-style extraction (`libQEx` `517dcaa0` + `quadretopology` patterns) — clamped
  cotangent harmonic UV via `faer` sparse Cholesky (disk caps & box faces), exact cylindrical `(theta, z)` wall
  parameterisation with sub-bin radial hoop-valley breakpoints and axial hoop-ring leveling, height-gradient-adaptive
  subside spacing on stepped crate faces, 1-ring + `k x k` disk-cap pattern (4 valence-3 inner poles, 0 pinched rim
  corners), and `3..=6`-sided chart pattern filling.
- **CLI & scripts**: `--backend route-a|route-b` on `fymesher quad` and `fymesher remesh` (`crates/fymesher-cli`),
  `M3_BACKEND` hook in `tools/m3_gate_v01.sh`, `M3_SHEET_LABEL` + `SHEET_PX=${SHEET_PX:-350}` (`< 1950 px` tall) in
  `tools/m3_sheets_v01.sh`.

### M3B.2 Official M3 gate (`tools/m3_gate_v01.sh`, raw `clean_v01.glb`)
Run directory: `out/m3b_gate_v01/` (`gate_table_v01.md`). Wall clock & peak RSS (`/usr/bin/time -v`, from raw M1
`clean_v01.glb`, 12 GB job cap): `barrel` 40.0 s / 1.35 GB (`quad-dominant`), 39.8 s / 1.37 GB (`quad`); `crate`
95.0 s / 2.73 GB (`quad-dominant`), 91.5 s / 2.74 GB (`quad`).

| prop | LOD | arm | tris / budget | quads | game gate (c0, back-face) | Hausdorff mm | mean mm (HIGH->LOD / LOD->HIGH) | S1 IoU mean / min |
|---|---|---|---|---|---|---|---|---|
| barrel | 0 | fy_quad-dominant | 500 / 508 | 1.000 | ok, - | 14.18 | 1.398 / 1.163 | 0.9811 / 0.9698 |
| barrel | 1 | fy_quad-dominant | 380 / 380 | 1.000 | ok, - | 13.94 | 1.866 / 1.485 | 0.9723 / 0.9613 |
| barrel | 2 | fy_quad-dominant | 116 / 124 | 1.000 | ok, - | 36.91 | 3.159 / 2.081 | 0.9479 / 0.9407 |
| barrel | 0 | fy_quad | 500 / 508 | 1.000 | ok, - | 14.18 | 1.398 / 1.163 | 0.9811 / 0.9698 |
| barrel | 1 | fy_quad | 380 / 380 | 1.000 | ok, - | 13.94 | 1.866 / 1.485 | 0.9723 / 0.9613 |
| barrel | 2 | fy_quad | 116 / 124 | 1.000 | ok, - | 36.91 | 3.159 / 2.081 | 0.9479 / 0.9407 |
| barrel | 0 | ref_VC | 508 / 508 | - | ok, - | 15.45 | 1.383 / 1.287 | 0.9911 / 0.9857 |
| barrel | 1 | ref_VC | 380 / 380 | - | ok, - | 15.19 | 1.953 / 1.796 | 0.9884 / 0.9798 |
| barrel | 2 | ref_VC | 124 / 124 | - | ok, - | 30.29 | 3.767 / 3.254 | 0.9622 / 0.9488 |
| crate | 0 | fy_quad-dominant | 260 / 264 | 1.000 | ok, - | 87.84 | 10.118 / 6.307 | 0.9738 / 0.9688 |
| crate | 1 | fy_quad-dominant | 188 / 188 | 1.000 | ok, - | 83.57 | 10.155 / 6.326 | 0.9737 / 0.9669 |
| crate | 2 | fy_quad-dominant | 84 / 96 | 1.000 | ok, - | 81.34 | 11.2 / 7.507 | 0.9673 / 0.9623 |
| crate | 0 | fy_quad | 260 / 264 | 1.000 | ok, - | 87.84 | 10.118 / 6.307 | 0.9738 / 0.9688 |
| crate | 1 | fy_quad | 188 / 188 | 1.000 | ok, - | 83.57 | 10.155 / 6.326 | 0.9737 / 0.9669 |
| crate | 2 | fy_quad | 84 / 96 | 1.000 | ok, - | 81.34 | 11.2 / 7.507 | 0.9673 / 0.9623 |
| crate | 0 | ref_VC | 264 / 264 | - | ok, - | 97.81 | 8.747 / 3.645 | 0.9853 / 0.9829 |
| crate | 1 | ref_VC | 188 / 188 | - | ok, - | 98.41 | 9.666 / 4.986 | 0.9814 / 0.9764 |
| crate | 2 | ref_VC | 96 / 96 | - | ok, - | 94.22 | 11.889 / 7.898 | 0.9773 / 0.9721 |

| prop | LOD | arm (vs ref) | quads | game gate | Hausdorff <= ref (mm) | IoU >= ref - 0.01 | budget <= 1.02x |
|---|---|---|---|---|---|---|---|
| barrel | 0 | fy_quad-dominant (vs ref_VC) | PASS 1.0 | PASS | PASS 14.18 / 15.45 | PASS 0.9811 / 0.9911 | PASS |
| barrel | 0 | fy_quad (vs ref_VC) | PASS 1.0 | PASS | PASS 14.18 / 15.45 | PASS 0.9811 / 0.9911 | PASS |
| barrel | 1 | fy_quad-dominant (vs ref_VC) | PASS 1.0 | PASS | PASS 13.94 / 15.19 | FAIL 0.9723 / 0.9884 | PASS |
| barrel | 1 | fy_quad (vs ref_VC) | PASS 1.0 | PASS | PASS 13.94 / 15.19 | FAIL 0.9723 / 0.9884 | PASS |
| barrel | 2 | fy_quad-dominant (vs ref_VC) | PASS 1.0 | PASS | FAIL 36.91 / 30.29 | FAIL 0.9479 / 0.9622 | PASS |
| barrel | 2 | fy_quad (vs ref_VC) | PASS 1.0 | PASS | FAIL 36.91 / 30.29 | FAIL 0.9479 / 0.9622 | PASS |
| crate | 0 | fy_quad-dominant (vs ref_VC) | PASS 1.0 | PASS | PASS 87.84 / 97.81 | FAIL 0.9738 / 0.9853 | PASS |
| crate | 0 | fy_quad (vs ref_VC) | PASS 1.0 | PASS | PASS 87.84 / 97.81 | FAIL 0.9738 / 0.9853 | PASS |
| crate | 1 | fy_quad-dominant (vs ref_VC) | PASS 1.0 | PASS | PASS 83.57 / 98.41 | PASS 0.9737 / 0.9814 | PASS |
| crate | 1 | fy_quad (vs ref_VC) | PASS 1.0 | PASS | PASS 83.57 / 98.41 | PASS 0.9737 / 0.9814 | PASS |
| crate | 2 | fy_quad-dominant (vs ref_VC) | PASS 1.0 | PASS | PASS 81.34 / 94.22 | PASS 0.9673 / 0.9773 | PASS |
| crate | 2 | fy_quad (vs ref_VC) | PASS 1.0 | PASS | PASS 81.34 / 94.22 | PASS 0.9673 / 0.9773 | PASS |

Direct constructive LOD2 check (`out/m3b_gate_v01/barrel_direct_l2/`, `--budgets 124 --mode quad --backend route-b` from
raw `clean_v01.glb`, 39.7 s / 1.32 GB): **108 / 124 tris (54 quads, 0 tris, 100 % quads, 0 fallback), game gate `ok`
(`0` back-face px), Hausdorff `24.25 mm <= 30.29 mm` PASS, mean `3.600 / 2.966 mm`, S1 IoU `0.9559 / 0.9498 >= 0.9522`
PASS** (5/5 PASS; when run directly without chaining through `fymesher-core::quad::lod::reduce`, Route B hits the target
constructive 108-tri layout).

### M3B.3 Contact sheets, remaining gap analysis & tests
- **Contact sheets (visually verified):**
  - `docs/m3b/barrel_quads_v02.jpg` (`206 KB`, `1400 x 1894 px`): clean 100 % all-quad oil barrel with 8 valence-3
    inner cap poles only, dead-vertical meridians, crisp rolling hoops and recessed chimes on LOD0, clean LOD1/LOD2.
  - `docs/m3b/crate_quads_v02.jpg` (`228 KB`, `1400 x 1894 px`): clean 100 % all-quad closed manifold wooden crate with
    only the 8 valence-3 corners, preserved corner posts and recessed side panels across LOD0/LOD1/LOD2.
- **Root causes of the 3 chained misses (all downstream of `QuadBackend` in frozen `fymesher-core`):**
  1. `barrel` LOD1 IoU (`0.9723` vs `0.9784`): `fymesher-core::quad::lod::reduce` collapses the lower rolling hoop flank
     (`cost/q 2.23e-6`) before the recessed top-cap 1-ring (`2.54e-6`), flattening the lower hoop on LOD1. Preserving
     both hoops (or collapsing both cap 1-rings first) recovers ~`+0.008` IoU.
  2. `barrel` LOD2 Haus/IoU (`36.91 mm`, `0.9479` vs `30.29 mm`, `0.9522`): chaining `lod::reduce` from `N=20` down to
     `116` tris strips all intermediate wall rings and both cap 1-rings, so downstream `refit` shrinks the bare 1-band
     rims inward toward the recessed lid floor (`-20..40 mm` at the 4 valence-3 corners). Re-quantising LOD2 directly
     from the patch layout (as verified by `barrel_direct_l2`: `108` tris, `24.25 mm`, `0.9559`) passes 5/5.
  3. `crate` LOD0 IoU (`0.9738` vs `0.9753`, `-0.0015`): tiny sensitivity to `clean_v01.glb` QEM working-copy variance
     vs M3A's `work_v01.glb` (`0.9757`); LOD1 (`0.9737`) and LOD2 (`0.9673`) pass cleanly.
- **Tests & lints:** `cargo test --release` 73/73 PASS (`fymesher-core` 47 + 8 + 11, `fymesher-quadwild` 7 including
  `route_b_ribbed_cylinder_captures_hoops_all_quads` and `route_b_is_deterministic`), `cargo test --release -p fymesher-cli
  --no-default-features` PASS, `cargo clippy --all-targets -- -D warnings` (both default and `--no-default-features`)
  PASS, `cargo tree -p fymesher-cli --no-default-features` confirms `fymesher-quadwild` is omitted.
