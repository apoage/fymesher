# Quads vs Blender (`FYM-Q2` / `FYM-Q2v`, v01, 2026-12-13)

Our quad recipes (`docs/QUADS.md`) against what a Blender user gets instead: **QuadriFlow remesh** (`bl_qf_default` and
`bl_qf_sharp` with `use_preserve_sharp` + `use_preserve_boundary`) and **voxel remesh + Tris to Quads** (`bl_voxel`), on
10 public models x 3 budgets (10,000 / 2,500 / 750 quads), all arms scored by the same code. `fymesher` `699c6b2`
(validated on `FYM-Q2v` merged tip with `0.00 %` geometry delta across 63 re-runs), Blender `5.3.0`.
Raw rows: `docs/perf/study/quads_vs_blender_v01.csv` (198 scored runs). Full per-arm tables and contact sheets:
`out/quads_v02/` (`table.md`, `summary.json`, `rows.json`, 6 sheets) and `out/quads_v02/validate/` (validation JSONs +
4 worst-QUAD-loss sheets).

**Short answer (headline = pre-declared class recipe `ours_pick`, fixed before scoring across all 30 cells).**[^best]
On surface fidelity `ours_pick` beats every Blender arm in **89 of 90 arm-cells** (`30/0/0` vs QuadriFlow defaults,
`30/0/0` vs QuadriFlow sharp, `29/0/1` vs voxel; median `mean_vis` `2.57x` lower than QuadriFlow defaults, `2.02x` lower
than QuadriFlow sharp, `1.72x` lower than voxel), wins **`5/0/0`** vs both QuadriFlow arms on cells where both sides hit
the target face count within 5 %, and wins **`22/0/0`** vs QuadriFlow defaults (`18/0/1` vs sharp) when run at the lower
face count QuadriFlow actually reached (`ours_matched`). On quad regularity `ours_pick` **loses to QuadriFlow**
(`3/0/27` vs defaults, `5/0/25` vs sharp — the 3 wins vs defaults are the 3 `squirrel` cells QuadriFlow refused;
`10/3/17` vs voxel): QuadriFlow emits `100 %` quads with far fewer poles (`ours_pick` has a median `3.53x` QuadriFlow's
irregular interior vertex share, up to `15.8x`, and leaves `2.2–31.1 %` triangles). Opt-in `integer_solver: "flow"`
(`ours_flow`) reaches `>= 99 %` quads on `27/30` cells and improves QUAD vs QuadriFlow defaults to `5/8/17` (`17/7/6`
vs voxel), but loses 5 SHAPE cells (`25/0/5`) by tearing `gopro_clamp`. On time `ours_pick` loses almost everywhere
(`4/1/25` vs QuadriFlow defaults, `7/0/23` vs sharp, `0/0/30` vs voxel; median `14.0x` slower than QuadriFlow
operator-only, or `11.6x` including Blender import + prep + export; `162.3x` / `73.4x` slower than voxel). None of our
108 runs failed (`84/84` + `24/24` matched, all manifold, single-component on every single-component input except
`ours_default` `bunny@750`); QuadriFlow failed on `8 of 60` runs (`squirrel` x6 refused; 900 s timeout x2 with
`preserve_sharp`).

**After `FYM-Q3` / `FYM-Q3v` (2026-12-13, `docs/QUADS.md` §`FYM-Q3`, `out/quads_v03/validate/`):** All defaults and
`ours_pick` outputs are byte-identical (`19/20` default invocations `cmp`-identical; `hub` repeat non-determinism fixed
`18/18` by sorting `fs.edges` in `suppress_parallel_snaps`), while incremental fold counting in `quad::lod` cuts
`10,000`-quad `quad_default` LOD `reduce` time by **`1.51–1.81x`** (`1.29–1.47x` total wall time, `6/6` byte-identical).
On the opt-in flow path, `close_holes_fallback` (figure-8 pinch split, DP fill up to 64 edges, centre-vertex fan,
collinear T-slit zip) plus a closed-manifold greedy fallback (`flow.tear_fallback`) eliminate all closed-input tears and
non-manifold outputs (**`0 / 30`** torn or non-manifold; `gopro_clamp@750/2500/10000` `20–44 -> 0` boundary edges,
recovering `SHAPE` vs QuadriFlow to **`27 / 1 / 2`**). However, **the regularity verdict is unchanged**: even with opt-in
`pole_ops` (Tarini et al. 2010), an 11-rung `scale_ladder`, and `ladder_closest` (experimental
`recipes/gallery/quad_flow.json`, not recommended), irregular vertex share is `<=` QuadriFlow on only **`14 / 27`** cells
(pass line `18 / 27`), `10 / 21` closed cells remain `< 100 %` quads, `QUAD` vs QuadriFlow defaults is **`6 / 9 / 15`**,
and the 11-rung ladder is **`6.1–145.8x` slower** (median `23.8x`); greedy remains the default (`FYM-OQ-21`).

## Arms (as run)

| arm | what | budget given |
|---|---|---|
| `ours_pick` *(headline)* | pre-declared class recipe, fixed from `docs/QUADS.md` before any score: CAD -> `quad_hardsurface`, closed organic scan -> `quad_organic`, open shell -> `quad_scan_open`, multi-part -> `quad_default` (reuses `ours_default` rows on the 6 multi-part cells) | `--set budget.tris=2Q` |
| `ours_default` | `recipes/gallery/quad_default.json` on all 10 models | `--set budget.tris=2Q` |
| `ours_flow` | `ours_pick` + `--set quad.integer_solver="flow"` (`FYM-QF3` pure-Rust QuadriFlow-style solver) | `2Q` |
| `ours_matched` | `ours_pick` at the tri-equivalent count QuadriFlow reached, where QuadriFlow missed `2Q` by `> 5 %` (count of `bl_qf_default` if it missed, else `bl_qf_sharp`; 24 runs) | QF's count |
| `bl_qf_default` | `bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=Q, use_preserve_sharp=False, use_preserve_boundary=False, use_mesh_symmetry=False, seed=0)` | `Q` quads |
| `bl_qf_sharp` | same + `use_preserve_sharp=True, use_preserve_boundary=True` (`use_mesh_symmetry=False`) | `Q` |
| `bl_voxel` | `voxel_remesh` (adaptivity 0) at voxel size `sqrt(area/Q)`, refined up to 5 times on measured count, then `tris_convert_to_quads` | `Q` |
| Instant Meshes | NOT RUN: not installed; one download attempt (`instant-meshes-linux.zip`) returned HTTP 403 | - |

Blender prep for every Blender arm (`scripts/quads_bench/_blender_arm.py`): import, join all mesh objects, clear parent
keeping transform, apply transforms and modifiers, merge by distance `1e-6 x bbox diagonal`, recalculate face normals
outside; output exported as polygon OBJ in the input's frame (roundtrip check `bl_roundtrip` gives `mean_vis <= 6e-7` on
10/10 models). Our runs: `timeout -s KILL 900 prlimit --as=12000000000`, at most 2 concurrent (`10 GB` address-space cap
per single-cell Blender process in `FYM-Q2v`). Failures and 900 s timeouts are results and lose every family to an arm
that finished.

**QuadriFlow parameter check (`FYM-Q2v` fairness c).** `_blender_arm.py` explicitly passed `use_mesh_symmetry=False` on
all 60 QuadriFlow runs, whereas Blender 5.3.0's operator RNA default is `use_mesh_symmetry=True`; `use_mesh_curvature`
is not a property of `bpy.ops.object.quadriflow_remesh` in Blender 5.3.0 (`TypeError: keyword "use_mesh_curvature"
unrecognized`). Re-running 6 cells (`gopro_clamp`, `armadillo`, `helen_bust` x `2500, 750`) with `use_mesh_symmetry=True`
for both `sharp=False` and `sharp=True` (12 runs, `out/quads_v02/validate/fairness_c_quadriflow_settings.json`) produces
bit-identical metrics on `10/12` runs and **worsens** QuadriFlow's `mean_vis` on asymmetric `helen_bust` (`+7.2 %` at
2,500; `+65.0 %` and `+3.1 pp` irregular share at 750), so `use_mesh_symmetry=False` slightly favoured QuadriFlow and
`0/12` SHAPE or QUAD verdicts change.

## Models

The 6 of `docs/QUADS.md` plus 4 named before measuring: `stanford-bunny` (open scan, 223 boundary edges), `gso-squirrel`
(closed scan, genus 98), `fandisk` and `quadwild300-hub` (CAD). Classes: CAD / hard-surface = `gearbox`, `gopro_clamp`,
`fandisk`, `hub`; multi-part = `flight_helmet` (85 parts), `double_shell_gear` (hidden inner shell); organic scan =
`armadillo`, `squirrel`; open shell = `helen_bust`, `bunny`.

## Metrics, triangle accounting, and timing fairness

Same scorer for every arm: `scripts/gallery/quad_metrics.py` (crease `35 deg`) on the polygon OBJ plus
`fymesher bench-score <input> <output.obj> --samples 100000 --seed 1`.

- **Budget fairness:** `tri_equiv = 2 * n_quads + n_tris` (`+ sum(len(f) - 2)` for n-gons) within `5 %` of `2Q`, else
  flagged `*`. QuadriFlow missed by `> 5 %` on `41 of 52` finished runs (typically `0.83–0.92x`; `gearbox@750` `0.68x`);
  voxel on `2 of 30`; ours on `16 of 84` non-matched runs (`ours_pick` misses `> 5 %` on only `3 of 30` cells:
  `gearbox@750` `0.89x`, `double_shell_gear@750` `0.948x`, `fandisk@750` `0.945x`; `ours_flow` lands at `0.64–0.65x` on
  `gopro_clamp`).
- **How triangles are counted in `QUAD` (`FYM-Q2v` fairness f; `quad_metrics.py` + `qb.py:220-222`):** `QUAD` is the
  majority vote of three metrics:
  1. `quad_share = n_quads / n_faces` (`0.5 %` relative tie band; face-count share over `quads + tris + ngons`), so
     every leftover triangle directly lowers `quad_share` (`1.0` for pure-quad QuadriFlow/voxel vs `< 1.0` for greedy).
  2. `sj_mean` (`scaled_jacobian_mean`, `1.0 %` band), computed **exclusively over 4-vertex faces**
     (`quad_metrics.py:97, 282-357`); leftover triangles are excluded (neither scored as degenerate quads nor given a
     triangle Jacobian).
  3. `irr_share` (`irregular_interior_share`, `3.0 %` band), computed over **all used non-boundary vertices** across all
     incident faces (`quads + tris + ngons`, `quad_metrics.py:130-166, 253-279`), counting any interior vertex with edge
     `valence != 4` as irregular — so vertices bordering leftover triangles are penalized against the pure-quad
     valence-4 target (`placement.near_leftover_tri` tracks them separately).
  `SHAPE` is the majority of `mean_vis` (`3 %` band) and `sil_iou_min` (`0.002` band) on triangulated surfaces; `ROBUST`
  scores `ran + manifold + (single component where input is single-component)` (`0..3`).
- **Timing fairness (`FYM-Q2v` fairness e):** `TIME` (`10 %` band) compares our full CLI `run.json` wall time (load +
  clean + field + extract + refit + save) against Blender's operator-only `op_seconds`. Including Blender's full
  `seconds_total` (import + join/weld/normals prep + operator + OBJ export) adds a median **`0.47 s`** (`0.04–1.91 s`
  across 82 finished Blender runs, max `+1.91 s` on `armadillo@10000`). Adding Blender I/O + prep changes **`0 / 90`**
  `ours_pick` TIME verdicts (`4/1/25`, `7/0/23`, `0/0/30`), while reducing `ours_pick`'s median slowdown from
  `14.0x -> 11.6x` vs QuadriFlow defaults, `10.9x -> 9.3x` vs QuadriFlow sharp, and `162.3x -> 73.4x` vs voxel.

## Per-cell table (headline: pre-declared `ours_pick` vs Blender; `*` = budget missed by > 5 %)

| Model (class) | Q | pre-declared recipe | mean_vis pick / QF / QF-sharp / voxel | Quad% pick / QF / vox | Irr% pick / QF / vox | SJ pick / QF / vox | s pick / QF (tot) / vox | verdict vs QF (S/Q/R/T) |
|---|---:|---|---|---|---|---|---|---|
| gearbox (CAD / hard-surface) | 10000 | `quad_hardsurface` | 0.00072 / 0.00142* / 0.00124* / 0.00099 | 87.2 / 100.0 / 100.0 | 32.6 / 12.2 / 40.8 | 0.744 / 0.898 / 0.843 | 173 / 5.3 (5.9) / 0.4 | WLWL |
| gearbox (CAD / hard-surface) | 2500 | `quad_hardsurface` | 0.00259 / 0.00386* / 0.00323* / 0.00269* | 73.0 / 100.0 / 100.0 | 56.1 / 23.8 / 48.3 | 0.529 / 0.817 / 0.745 | 36 / 2.2 (2.7) / 1.2 | WLTL |
| gearbox (CAD / hard-surface) | 750 | `quad_hardsurface` | 0.00506* / 0.01801* / 0.00849* / 0.00505 | 68.9 / 100.0 / 100.0 | 60.0 / 37.9 / 50.4 | 0.506 / 0.618 / 0.782 | 56 / 1.8 (2.4) / 0.2 | WLTL |
| flight_helmet (multi-part) | 10000 | `quad_default` | 0.00090 / 0.00123* / TIMEOUT / 0.00058 | 94.8 / 100.0 / 100.0 | 20.1 / 7.2 / 36.2 | 0.822 / 0.939 / 0.860 | 135 / 11.1 (11.5) / 0.3 | WLTL |
| flight_helmet (multi-part) | 2500 | `quad_default` | 0.00105 / 0.00391* / 0.00361* / 0.00151 | 89.9 / 100.0 / 100.0 | 26.3 / 12.5 / 37.4 | 0.792 / 0.859 / 0.834 | 53 / 2.3 (2.9) / 0.3 | WLTL |
| flight_helmet (multi-part) | 750 | `quad_default` | 0.00249 / 0.00767* / 0.00803 / 0.00298 | 82.0 / 100.0 / 100.0 | 41.0 / 21.7 / 38.9 | 0.724 / 0.860 / 0.774 | 36 / 2.3 (2.8) / 0.2 | WLTL |
| armadillo (organic scan) | 10000 | `quad_organic` | 0.00028 / 0.00049* / 0.00053* / 0.00047 | 97.0 / 100.0 / 100.0 | 14.7 / 2.2 / 52.5 | 0.890 / 0.945 / 0.853 | 125 / 8.9 (10.8) / 0.9 | WLTL |
| armadillo (organic scan) | 2500 | `quad_organic` | 0.00071 / 0.00166* / 0.00170* / 0.00118 | 93.1 / 100.0 / 100.0 | 20.3 / 5.8 / 56.3 | 0.869 / 0.923 / 0.813 | 26 / 6.1 (7.8) / 1.0 | WLTL |
| armadillo (organic scan) | 750 | `quad_organic` | 0.00171 / 0.00377* / 0.00524* / 0.00301 | 88.7 / 100.0 / 100.0 | 30.4 / 13.6 / 61.4 | 0.770 / 0.874 / 0.676 | 22 / 6.5 (8.2) / 2.0 | WLTL |
| helen_bust (open shell) | 10000 | `quad_scan_open` | 0.00012 / 0.00023* / 0.00023* / 0.00122 | 96.4 / 100.0 / 100.0 | 11.6 / 0.7 / 42.1 | 0.915 / 0.966 / 0.773 | 107 / 7.1 (8.1) / 0.4 | WLTL |
| helen_bust (open shell) | 2500 | `quad_scan_open` | 0.00029 / 0.00060 / 0.00070* / 0.00217 | 91.2 / 100.0 / 100.0 | 17.3 / 2.0 / 39.6 | 0.883 / 0.949 / 0.822 | 20 / 2.3 (3.0) / 0.5 | WLTL |
| helen_bust (open shell) | 750 | `quad_scan_open` | 0.00072 / 0.00203* / 0.00259* / 0.00319 | 78.9 / 100.0 / 100.0 | 25.8 / 4.1 / 39.2 | 0.794 / 0.921 / 0.814 | 14 / 2.0 (2.8) / 0.6 | WLTL |
| gopro_clamp (CAD / hard-surface) | 10000 | `quad_hardsurface` | 0.00004 / 0.00065* / 0.00022 / 0.00015 | 97.0 / 100.0 / 100.0 | 10.2 / 1.5 / 9.6 | 0.931 / 0.950 / 0.963 | 49 / 90.1 (90.2) / 0.1 | WLTW |
| gopro_clamp (CAD / hard-surface) | 2500 | `quad_hardsurface` | 0.00023 / 0.00118* / 0.00085* / 0.00057 | 94.8 / 100.0 / 100.0 | 13.9 / 4.1 / 13.0 | 0.902 / 0.908 / 0.948 | 25 / 24.5 (24.6) / 0.2 | WLTT |
| gopro_clamp (CAD / hard-surface) | 750 | `quad_hardsurface` | 0.00099 / 0.00302* / 0.00191* / 0.00124 | 86.6 / 100.0 / 100.0 | 33.0 / 11.9 / 15.9 | 0.719 / 0.889 / 0.901 | 24 / 7.7 (7.8) / 0.3 | WLTL |
| double_shell_gear (multi-part) | 10000 | `quad_default` | 0.00056 / 0.00086* / TIMEOUT / 0.00062 | 96.8 / 100.0 / 100.0 | 15.4 / 1.8 / 27.1 | 0.882 / 0.960 / 0.925 | 194 / 6.2 (7.1) / 0.5 | WLTL |
| double_shell_gear (multi-part) | 2500 | `quad_default` | 0.00071 / 0.00141* / 0.00170* / 0.00092 | 93.8 / 100.0 / 100.0 | 22.3 / 6.0 / 26.8 | 0.887 / 0.963 / 0.919 | 34 / 2.4 (3.2) / 0.8 | WLTL |
| double_shell_gear (multi-part) | 750 | `quad_default` | 0.00094* / 0.00264* / 0.00312* / 0.00178 | 93.2 / 100.0 / 100.0 | 23.3 / 17.9 / 28.2 | 0.878 / 0.945 / 0.897 | 28 / 3.0 (4.0) / 0.5 | WLTL |
| fandisk (CAD / hard-surface) | 10000 | `quad_hardsurface` | 0.00002 / 0.00010 / 0.00008* / 0.00009 | 97.7 / 100.0 / 100.0 | 7.3 / 0.5 / 12.4 | 0.944 / 0.974 / 0.964 | 83 / 5.6 (5.7) / 0.1 | WLTL |
| fandisk (CAD / hard-surface) | 2500 | `quad_hardsurface` | 0.00008 / 0.00039* / 0.00024* / 0.00033 | 95.1 / 100.0 / 100.0 | 11.2 / 1.8 / 18.3 | 0.939 / 0.972 / 0.940 | 13 / 1.1 (1.2) / 0.1 | WLTL |
| fandisk (CAD / hard-surface) | 750 | `quad_hardsurface` | 0.00039* / 0.00130* / 0.00078 / 0.00124 | 92.4 / 100.0 / 100.0 | 20.3 / 5.7 / 21.2 | 0.887 / 0.961 / 0.929 | 9 / 0.2 (0.3) / 0.1 | WLTL |
| hub (CAD / hard-surface) | 10000 | `quad_hardsurface` | 0.00007 / 0.00018 / 0.00013 / 0.00021 | 97.5 / 100.0 / 100.0 | 9.3 / 2.4 / 19.8 | 0.935 / 0.978 / 0.936 | 84 / 7.3 (7.3) / 0.1 | WLTL |
| hub (CAD / hard-surface) | 2500 | `quad_hardsurface` | 0.00026 / 0.00061 / 0.00052 / 0.00078 | 93.2 / 100.0 / 100.0 | 22.8 / 8.3 / 24.0 | 0.876 / 0.957 / 0.922 | 21 / 1.1 (1.1) / 0.1 | WLTL |
| hub (CAD / hard-surface) | 750 | `quad_hardsurface` | 0.00290 / 0.00744* / 0.00416* / 0.00294* | 81.6 / 100.0 / 100.0 | 42.5 / 18.2 / 21.9 | 0.688 / 0.838 / 0.864 | 17 / 0.3 (0.3) / 0.1 | WLTL |
| bunny (open shell) | 10000 | `quad_scan_open` | 0.00015 / 0.00028* / 0.00030* / 0.00109 | 97.8 / 100.0 / 100.0 | 10.6 / 0.7 / 57.0 | 0.924 / 0.961 / 0.666 | 106 / 6.3 (6.6) / 0.2 | WLTL |
| bunny (open shell) | 2500 | `quad_scan_open` | 0.00047 / 0.00136* / 0.00086* / 0.00206 | 95.3 / 100.0 / 100.0 | 14.5 / 3.6 / 55.7 | 0.911 / 0.938 / 0.721 | 12 / 1.4 (1.8) / 0.7 | WLTL |
| bunny (open shell) | 750 | `quad_scan_open` | 0.00118 / 0.00229 / 0.00226 / 0.00248 | 95.3 / 100.0 / 100.0 | 17.8 / 9.4 / 53.4 | 0.879 / 0.933 / 0.802 | 11 / 1.0 (1.3) / 0.3 | WLTL |
| squirrel (organic scan) | 10000 | `quad_organic` | 0.00052 / FAIL / FAIL / 0.00059 | 94.7 / - / 100.0 | 20.2 / - / 53.1 | 0.847 / - / 0.835 | 139 / - / 0.2 | WWWW |
| squirrel (organic scan) | 2500 | `quad_organic` | 0.00120 / FAIL / FAIL / 0.00165 | 92.1 / - / 100.0 | 26.6 / - / 50.4 | 0.819 / - / 0.805 | 31 / - / 0.2 | WWWW |
| squirrel (organic scan) | 750 | `quad_organic` | 0.00251 / FAIL / FAIL / 0.00339 | 90.5 / - / 100.0 | 32.4 / - / 54.7 | 0.787 / - / 0.792 | 24 / - / 0.1 | WWWW |

## W / T / L

**Headline: pre-declared arm (`ours_pick`, all 30 cells) vs each Blender arm** (W/T/L)[^best]

| group | SHAPE | QUAD | ROBUST | TIME (op-only / incl. Blender I/O) |
|---|---|---|---|---|
| `bl_qf_default` | 30/0/0 | 3/0/27 | 4/26/0 | 4/1/25 (`14.0x` / `11.6x` median) |
| `bl_qf_sharp` | 30/0/0 | 5/0/25 | 7/23/0 | 7/0/23 (`10.9x` / `9.3x` median) |
| `bl_voxel` | 29/0/1 | 10/3/17 | 7/23/0 | 0/0/30 (`162.3x` / `73.4x` median) |

**Each of our pre-decided arms (all 30 cells) vs each Blender arm** (W/T/L)

| group | SHAPE | QUAD | ROBUST | TIME |
|---|---|---|---|---|
| `ours_pick` vs `bl_qf_default` | 30/0/0 | 3/0/27 | 4/26/0 | 4/1/25 |
| `ours_pick` vs `bl_qf_sharp` | 30/0/0 | 5/0/25 | 7/23/0 | 7/0/23 |
| `ours_pick` vs `bl_voxel` | 29/0/1 | 10/3/17 | 7/23/0 | 0/0/30 |
| `ours_default` vs `bl_qf_default` | 24/0/6 | 3/0/27 | 4/25/1 | 4/0/26 |
| `ours_default` vs `bl_qf_sharp` | 24/0/6 | 5/0/25 | 7/22/1 | 6/1/23 |
| `ours_default` vs `bl_voxel` | 23/4/3 | 5/5/20 | 7/22/1 | 0/0/30 |
| `ours_flow` vs `bl_qf_default` | 25/0/5 | 5/8/17 | 4/26/0 | 3/1/26 |
| `ours_flow` vs `bl_qf_sharp` | 26/0/4 | 9/4/17 | 7/23/0 | 5/2/23 |
| `ours_flow` vs `bl_voxel` | 22/1/7 | 17/7/6 | 7/23/0 | 0/0/30 |

*(Note: `FYM-Q2`'s initial `table.py` tallied `ours_pick` over only 24 cells because `run_bench.py` skipped duplicate
runs on the 6 multi-part cells where `CLASS_PICK["multipart"] == "quad_default"`; fixed in `FYM-Q2v`.)*

**Pre-declared arm (`ours_pick`), per class x Blender arm** (W/T/L)

| group | SHAPE | QUAD | ROBUST | TIME |
|---|---|---|---|---|
| CAD / hard-surface vs `bl_qf_default` | 12/0/0 | 0/0/12 | 1/11/0 | 1/1/10 |
| CAD / hard-surface vs `bl_qf_sharp` | 12/0/0 | 0/0/12 | 2/10/0 | 2/0/10 |
| CAD / hard-surface vs `bl_voxel` | 12/0/0 | 0/2/10 | 1/11/0 | 0/0/12 |
| multi-part vs `bl_qf_default` | 6/0/0 | 0/0/6 | 0/6/0 | 0/0/6 |
| multi-part vs `bl_qf_sharp` | 6/0/0 | 2/0/4 | 2/4/0 | 2/0/4 |
| multi-part vs `bl_voxel` | 5/0/1 | 0/0/6 | 0/6/0 | 0/0/6 |
| open shell vs `bl_qf_default` | 6/0/0 | 0/0/6 | 0/6/0 | 0/0/6 |
| open shell vs `bl_qf_sharp` | 6/0/0 | 0/0/6 | 0/6/0 | 0/0/6 |
| open shell vs `bl_voxel` | 6/0/0 | 5/0/1 | 3/3/0 | 0/0/6 |
| organic scan vs `bl_qf_default` | 6/0/0 | 3/0/3 | 3/3/0 | 3/0/3 |
| organic scan vs `bl_qf_sharp` | 6/0/0 | 3/0/3 | 3/3/0 | 3/0/3 |
| organic scan vs `bl_voxel` | 6/0/0 | 5/1/0 | 3/3/0 | 0/0/6 |

**Pre-declared arm (`ours_pick`), per budget x Blender arm** (W/T/L)

| group | SHAPE | QUAD | ROBUST | TIME |
|---|---|---|---|---|
| 10000 quads vs `bl_qf_default` | 10/0/0 | 1/0/9 | 2/8/0 | 2/0/8 |
| 2500 quads vs `bl_qf_default` | 10/0/0 | 1/0/9 | 1/9/0 | 1/1/8 |
| 750 quads vs `bl_qf_default` | 10/0/0 | 1/0/9 | 1/9/0 | 1/0/9 |
| 10000 quads vs `bl_qf_sharp` | 10/0/0 | 3/0/7 | 4/6/0 | 4/0/6 |
| 2500 quads vs `bl_qf_sharp` | 10/0/0 | 1/0/9 | 2/8/0 | 2/0/8 |
| 750 quads vs `bl_qf_sharp` | 10/0/0 | 1/0/9 | 1/9/0 | 1/0/9 |
| 10000 quads vs `bl_voxel` | 9/0/1 | 4/1/5 | 3/7/0 | 0/0/10 |
| 2500 quads vs `bl_voxel` | 10/0/0 | 4/1/5 | 3/7/0 | 0/0/10 |
| 750 quads vs `bl_voxel` | 10/0/0 | 2/1/7 | 1/9/0 | 0/0/10 |

**Budget-restricted SHAPE fairness (`FYM-Q2v` fairness b)** (W/T/L)

- **Cells where both sides finish within 5 % of target `2Q`:** `ours_pick` wins SHAPE **`5/0/0`** vs `bl_qf_default`
  (N=5: `helen_bust@2500`, `fandisk@10000`, `hub@10000`, `hub@2500`, `bunny@750`), **`5/0/0`** vs `bl_qf_sharp` (N=5:
  `flight_helmet@750`, `gopro_clamp@10000`, `hub@10000`, `hub@2500`, `bunny@750`; post-hoc best adds `fandisk@750` ->
  `6/0/0`), and **`24/0/1`** vs `bl_voxel` (N=25; loss = `flight_helmet@10000`, `0.00058` vs `0.00090`; post-hoc best
  `27/0/1`, N=28).
- **At QuadriFlow's reached count (`ours_matched` vs finished QuadriFlow cells that missed `2Q` by `> 5 %`):**

| group | SHAPE | QUAD | ROBUST | TIME |
|---|---|---|---|---|
| `bl_qf_default` (N=22) | 22/0/0 | 0/0/22 | 1/21/0 | 1/1/20 |
| `bl_qf_sharp` (N=19) | 18/0/1 | 1/0/18 | 2/17/0 | 1/0/18 |

*(Restricted further to cells where `ours_matched` itself landed within `5 %` of that specific QuadriFlow arm's
`tri_equiv`, SHAPE is `21/0/0` vs `bl_qf_default` [N=21] and `13/0/1` vs `bl_qf_sharp` [N=14; the single loss is
`gearbox@2500`, where `ours_matched` targeted `bl_qf_default`'s `4,202` vs `bl_qf_sharp`'s `4,356`].)*

[^best]: **Post-hoc best-arm footnote (`ours_best`, chosen per cell after scoring by on-budget first, then lowest
`mean_vis` among `ours_default` / `ours_pick` / `ours_flow`):** vs `bl_qf_default` SHAPE `30/0/0`, QUAD `5/2/23`,
ROBUST `4/26/0`, TIME `4/0/26` (median `mean_vis` ratio `2.74x`); vs `bl_qf_sharp` `30/0/0`, `7/3/20`, `7/23/0`,
`6/1/23` (`2.43x`); vs `bl_voxel` `29/0/1`, `11/5/14`, `7/23/0`, `0/0/30` (`1.92x`). Moving from post-hoc `ours_best` to
pre-declared `ours_pick` leaves SHAPE (`30/0/0`, `30/0/0`, `29/0/1`) and ROBUST unchanged and drops 2 finished QUAD wins
where `ours_flow` beat QuadriFlow defaults (`gearbox@750`, `bunny@2500`).

## Failures and the `gso-squirrel` diagnosis

| arm | failed / run | what |
|---|---|---|
| ours (`default` / `pick` / `flow` / `matched`) | 0 / 108 | all manifold; 1 component on every single-component input except `ours_default` `bunny@750` (2) |
| `bl_qf_default` | 3 / 30 | `squirrel` x3: operator `CANCELLED` with `"The mesh needs to be manifold and have face normals that point in a consistent direction"` |
| `bl_qf_sharp` | 5 / 30 | `squirrel` x3 (same); `TIMEOUT` 900 s on `flight_helmet@10000` and `double_shell_gear@10000` |
| `bl_voxel` | 0 / 30 | extra components on single-component inputs 7 times (`bunny@10000` 11, `squirrel@10000` 6, `helen_bust@10000` 4) |

**Why QuadriFlow refuses `gso-squirrel` (`FYM-Q2v` fairness d; `out/quads_v02/validate/fairness_d_squirrel.json`).**
`gso-squirrel` (`33,523` verts, `67,434` tris) is strictly closed 2-manifold with consistent outward orientation (`0`
non-manifold edges/vertices, `0` boundary edges, `0` inconsistent half-edges, `0` pinch vertices, `1` component, Euler
`-194`, genus `98`; Blender's own `bpy.ops.mesh.select_non_manifold()` selects `0` vertices/edges on all 5 flags). The
refusal is **neither** a prep artefact (`raw` without prep cancels identically in `0.8 ms` operator time) **nor** caused
by genus 98: disassembling Blender 5.3.0's `remesh_manifold_check` (`object_remesh.cc`, `0x3790a55`) shows a hardcoded
**world-unit** edge-length check `compare_v3v3(pos[v1], pos[v2], 1e-4f)` (`L_inf <= 1e-4` world units). Because
`gso-squirrel` is authored in meters (`bbox diag = 0.2173 m`), `173 of 101,151` valid scan edges have `L_inf <= 1e-4`
world units (`min = 1.41e-6 m`), tripping the pre-check before QuadriFlow runs. Standard artist repairs at native meter
scale also fail: Edit-Mode `Merge by Distance (1e-4 * diag = 2.17e-5 m)` + `Fill Holes` + `Recalc Normals` leaves sub-
`1e-4 m` edges and collapses micro-tunnels into `13` non-manifold edges (`CANCELLED`), and `Voxel Remesh` pre-passes at
`diag / 256` (`8.49e-4 m`) and `diag / 128` (`1.70e-3 m`, outer shell isolated) leave sub-`1e-4 m` dual-contouring edges
(`CANCELLED`). Scaling the raw mesh `100x` (meters -> cm, apply scale), running QuadriFlow at `Q=2500`, and scaling
`0.01x` back (`scale_100x_raw`, zero topological edits) succeeds in `2.4 s` (`2,267` pure quads, `mean_vis = 0.00168`,
`SJ = 0.901`, `irr = 10.9 %`); `ours_pick` still wins SHAPE on that cell (`mean_vis` `0.00120` vs `0.00168`) while
QuadriFlow wins QUAD and TIME.

Holes on closed inputs (boundary edges where the input has none; outside `ROBUST`): QuadriFlow 11 runs (`gearbox` all 6,
`hub` 3, `gopro_clamp` 1, `double_shell_gear` 1; up to 144 edges); `ours_flow` 4 runs (`gopro_clamp` all 3, 20–44 edges;
`gearbox@10000` 31); `ours_pick` 0 runs. QuadriFlow retains the hidden inner shell of `double_shell_gear` (`49 %` hidden
area) and 15–40 loose parts of `flight_helmet` (`16–24 %` hidden); `ours_pick` strips the inner shell (`0 %`).

## Plain answers (`ours_pick` headline)

- **Better than Blender (shape):** every class and every budget vs QuadriFlow (`30/0/0` defaults, `30/0/0` sharp) and
  `29/0/1` vs voxel (sole loss: `flight_helmet@10000`, voxel `mean_vis` `0.00058` vs `0.00090`). Median `mean_vis` ratio
  theirs/ours: `2.57x` (QF defaults), `2.02x` (QF sharp), `1.72x` (voxel). Holds on cells where both sides hit target
  within `5 %` (`5/0/0`, `5/0/0`, `24/0/1`) and at QuadriFlow's reached count (`22/0/0`, `18/0/1`).
- **Better than Blender (quad quality):** only against voxel on organic scans (`5/1/0`) and open shells (`5/0/1`).
  Against QuadriFlow defaults `ours_pick` wins `0/27` finished cells (its `3` wins in `3/0/27` are the `squirrel`
  refusals; opt-in `ours_flow` wins `2` and ties `8` of the `27` finished cells: `5/8/17`).
- **Worse:** QUAD vs QuadriFlow defaults on every finished cell (`0/0/12` CAD, `0/0/6` multi-part, `0/0/6` open shell,
  `3/0/3` organic) and vs voxel on CAD (`0/2/10`) and multi-part (`0/0/6`); TIME everywhere (`4/1/25` vs QF defaults —
  only faster on `gopro_clamp@10000`, `49 s` vs `90.1 s`, and the 3 `squirrel` refusals; `ours_pick` takes `9–194 s` and
  `86–554 MB` vs QuadriFlow `0.2–95 s` and `0.3–4.2 GB` whole Blender process, voxel `0.1–2.0 s`).
- **Fail outright:** `0 / 108` of ours; torn closed surfaces: `0 / 30` on `ours_pick`, `4 / 30` on opt-in `ours_flow`
  (`gopro_clamp` all 3 budgets + `gearbox@10000`), `11 / 52` on finished QuadriFlow.

## The 3 defects of ours that cost the most cells (ranked consistently over all 90 arm-cells; reproduced in `FYM-Q2v`)

1. **Time: 10–60x slower than QuadriFlow, 70–1000x slower than voxel (TIME family: `ours_pick` loses `78 of 90`
   arm-cells — `25/30` vs QF defaults, `23/30` vs QF sharp, `30/30` vs voxel; `ours_default` and `ours_flow` lose
   `79 of 90`).** Repro (`rc=0`, `161.8 s` re-run / `173 s` CSV): `fymesher run recipes/gallery/quad_hardsurface.json
   ~/.cache/fymesher-bench/raw/quadwild300-gearbox/gearbox.obj -o out --set budget.tris=20000` (`gearbox@10000`):
   `162–173 s` (`quad_default` `202 s`, `flow` `355 s`) vs QuadriFlow `5.3 s` (`5.9 s` total), voxel `0.4 s`. Cost comes
   from the 48k `remesh.tri` + cross-field + 3-rung scale ladder + 8-round Hoppe refit (`run.json` records total
   `seconds` only, not per-step timings).
2. **Greedy extraction is quad-dominant with many irregular poles (QUAD family: `ours_pick` loses `69 of 90` arm-cells —
   `27/30` vs QF defaults, `25/30` vs QF sharp, `17/30` vs voxel; `ours_default` loses `72 of 90`).** *(Note: vs
   `bl_qf_default` alone, QUAD `27/30` costs 2 more cells than TIME `25/30`.)* Repro (`rc=0`, exact match):
   `fymesher run recipes/gallery/quad_scan_open.json
   ~/.cache/fymesher-bench/raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb -o out --set budget.tris=20000`
   (`helen_bust@10000`): `9,777` quads + `370` tris (`96.4 %`), irregular interior vertices `11.6 %`, mean SJ `0.915`
   with `30` quads `SJ <= 0`; Blender QuadriFlow on the same input: `100 %` quads, `0.7 %` irregular, SJ `0.966`, in
   `7.1 s`. Across greedy runs, `2.2–31.1 %` of faces remain triangles and `ours_pick` has a median `3.53x` QuadriFlow's
   irregular share. Opt-in `integer_solver: "flow"` fixes `helen_bust@10000` (`100 %` quads, `2.0 %` irregular, SJ
   `0.945`, `0` `SJ <= 0`) and cuts QUAD losses to `40 of 90`, but remains above QuadriFlow's irregular share on `16/27`
   finished cells (`squirrel@10000` `50.8 %`, `flight_helmet@2500` `43.2 %`).
3. **`quad_default` thickens open scans (SHAPE family: `ours_default` loses `14 of 90` arm-cells on `bunny` and
   `helen_bust`, out of `15/90` total `ours_default` SHAPE losses; `0/90` on `ours_pick`).** Repro (`rc=0`, exact match):
   `fymesher run recipes/gallery/quad_default.json ~/.cache/fymesher-bench/converted/stanford-bunny.obj -o out
   --set budget.tris=5000` (`bunny@2500`): `close.mode: "auto"` inside `quad.route_a` voxel-closes the open scan into a
   two-sided slab (`1,806` quads + `342` tris, `0.79x` budget, hidden area `34.5 %`, `mean_vis` `0.01130` vs QuadriFlow
   `0.00136`, `116` quads `SJ <= 0`; `2` components at `@750`). Pre-declared `quad_scan_open` avoids it (`0.00047`,
   hidden `0 %`), so `docs/QUADS.md` missing-list item 1 (open-shell guard on `close.mode: "auto"`) closes this for
   default users.

Runner-up (4th, `9 of 90` SHAPE arm-cells lost by `ours_flow` on `gopro_clamp`, out of `16/90` total `ours_flow` SHAPE
losses): `flow` on `gopro_clamp` lands at `0.64–0.65x` budget and tears the closed CAD body (`20–44` boundary edges,
hidden area `10–19 %`, `sil_iou_min` `0.79–0.85`; at `@10000`, `rc=0`: `6,366` quads + `36` tris in OBJ [`38`
`tri_fallback` / `399` flipped before fix in `quad_report.json`], `44` boundary edges, `101` quads `SJ <= 0`). Repro:
`fymesher run recipes/gallery/quad_hardsurface.json
~/.cache/fymesher-bench/converted/t10k-1483721-gopro-longboard-clamp.obj -o out --set budget.tris=20000 --set
'quad.integer_solver="flow"'`.

## Contact sheets (wireframe over shaded, coral-orange = leftover triangles, `< 135 KB` JPEG each)

Six overview sheets in `out/quads_v02/` (`ours best arm | QuadriFlow defaults | voxel + quads`):
- `gearbox_q750.jpg`: QuadriFlow tears gaping holes through the housing floor and collapses half the silhouette (`IoU 0.577`), while `ours_flow` keeps the closed outer rim (`IoU 0.924`) with a few orange fallback triangles (`96 %` quads).
- `armadillo_q10000.jpg`: QuadriFlow's grid flow across the torso and thighs is visibly more regular (`2 %` irregular vs `ours_pick` `15 %` with scattered orange chest/arm triangles), whereas `ours_pick` holds sharper claws, ears, and snout (`mean_vis` `0.00028` vs `0.00049`).
- `helen_bust_q2500.jpg`: QuadriFlow lays down a clean `100 %` quad grid (`2 %` irregular) that softens facial detail, `ours_pick` preserves sharper nose/brow contours (`0.00029` vs `0.00060`) with `9 %` orange triangles, and voxel+quads punches Swiss-cheese holes through the thin open pedestal (`IoU 0.878`).
- `flight_helmet_q2500.jpg`: QuadriFlow melts the goggles into blocky blobs, drops the hanging side strap, and leaves crumbled hose debris (`IoU 0.893`), while `ours_default` preserves the lenses, hose, and strap (`IoU 0.965`) despite `10 %` orange triangles (`26 %` irregular).
- `squirrel_q2500.jpg`: QuadriFlow cancels on Blender's `1e-4f` world-unit edge check, voxel+quads extrudes jagged cheek spikes (`mean_vis` `0.00165`), and `ours_default` retains a clean silhouette (`0.00091`) with `8 %` orange ear/tail triangles.
- `gopro_clamp_q2500.jpg`: `ours_default` crisply preserves all three mounting prongs and the through-hole (`IoU 0.974`), whereas QuadriFlow warps the beam and collapses the outer prong (`IoU 0.904`) and voxel+quads fuses the prongs solid.

Four worst-QUAD-loss sheets in `out/quads_v02/validate/` (`ours_pick | QuadriFlow defaults`, top unrendered `ours_pick` QUAD losses):
- `gearbox_q2500.jpg`: `ours_pick` (`quad_hardsurface`) leaves a sawtooth band of `780` orange triangles (`73 %` quads, `SJ 0.53`, `56 %` irregular) along the top housing rim to hold the silhouette (`IoU 0.940`), whereas QuadriFlow forms a regular cylindrical wall grid (`SJ 0.82`, `24 %` irregular) but tears open the lower housing (`IoU 0.891`).
- `hub_q750.jpg`: `ours_pick` (`quad_hardsurface`) crowds skewed quads and `152` orange triangles (`82 %` quads, `SJ 0.69`, `43 %` irregular) around the top bore and bolt ring to keep the circular base flange (`IoU 0.894`), whereas QuadriFlow gets clean barrel quads (`SJ 0.84`, `18 %` irregular) by eroding half the bottom flange (`IoU 0.674`).
- `helen_bust_q750.jpg`: QuadriFlow wraps the bust and pedestal in a nearly pole-free `100 %` quad grid (`4 %` irregular, `SJ 0.92`) that erases the face into a smooth oval, while `ours_pick` (`quad_scan_open`) keeps brow/cheek structure (`2.8x` lower `mean_vis`) at the cost of jagged crown facets and `172` orange triangles (`79 %` quads, `26 %` irregular).
- `flight_helmet_q750.jpg`: `ours_pick` (`quad_default`) suffers large spiked orange triangles on the front oxygen hose and visor (`82 %` quads, `SJ 0.72`, `41 %` irregular) while keeping more of the helmet silhouette (`IoU 0.919`), whereas QuadriFlow produces uniform quad tubes (`SJ 0.86`, `22 %` irregular) by amputating the front hose and goggle detail (`IoU 0.808`).

## Validation (`FYM-Q2v`)

- **63-run independent re-measurement (`out/quads_v02/validate/{rerun9_rows,rerun9_comparison}.json`):** 9 pre-declared
  cells (`fandisk` CAD, `armadillo` organic, `helen_bust` open shell x `10000, 2500, 750`) re-run across all 7 arms
  (`bl_qf_default`, `bl_qf_sharp`, `bl_voxel`, `ours_default`, `ours_pick`, `ours_flow`, `ours_matched`), one Blender at
  a time via `orch-res`, and re-scored with the merged release CLI: **`0.00000000 %` max relative delta** (`0` diffs across
  `945` numeric + `252` boolean checks) on all 15 geometry, quad-quality, and topology columns; only `seconds` (`56/63`)
  and `peak_rss_mb` (`12/63`, `2.1–6.2 %`) vary with shared-host load, changing `0` verdicts.
- **Independent CSV W/T/L recomputation:** matched all `FYM-Q2` tables 100 % under `table.py`'s original logic and caught
  the 24-vs-30 `ours_pick` multi-part omission, now fixed and regression-tested in
  `scripts/quads_bench/test_quads_bench.py`.

## Reproduce

```bash
export TMPDIR=<scratch>; CLI=<fymesher release binary>
python scripts/quads_bench/run_bench.py blender --bin $CLI --work $TMPDIR/q2                  # one Blender at a time, via orch-res
python scripts/quads_bench/run_bench.py ours    --bin $CLI --work $TMPDIR/q2 --workers 2
python scripts/quads_bench/run_bench.py matched --bin $CLI --work $TMPDIR/q2 --workers 2
python scripts/quads_bench/run_bench.py blender --bin $CLI --work $TMPDIR/q2 --arms bl_roundtrip --budgets 750   # frame check
python scripts/quads_bench/run_bench.py collect --work $TMPDIR/q2 --out rows.json
python scripts/quads_bench/table.py rows.json --md table.md --json summary.json --csv quads_vs_blender_v01.csv
python scripts/quads_bench/make_sheets.py --rows rows.json --summary summary.json --cells gearbox:750,... \
    --frames F --out out/quads_v02 --jobs-out jobs.json --sheets-out sheets.json   # then quad_render_sheets.py
```

Every run is resumable (`record.json` per run dir). Pure-python parts are tested by `scripts/quads_bench/test_quads_bench.py`
(10 tests, collected by repo-root pytest).

## Caveats

- One seed, one machine, shared load; wall times are indicative (geometry and quad metrics are deterministic to `0.00 %`).
- RSS compares our standalone CLI process (`86–554 MB`) with the whole headless Blender process (`~300 MB` base, `0.3–4.2 GB`).
- `ours_matched` targets `bl_qf_default`'s reached `tri_equiv` when `bl_qf_default` missed `2Q` by `> 5 %`, else `bl_qf_sharp`'s.
- No Instant Meshes arm (S3 binary URL returned HTTP 403).
