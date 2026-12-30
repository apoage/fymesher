# FYM-DC1: plain `fymesher decimate` against Blender's Decimate COLLAPSE (2026-12-18)

Question: why did plain `fymesher decimate` lose 11 of 16 cells of FYM-PG9 to Blender's Decimate (collapse mode), and
which default makes it at least Blender's equal on every class?

## Method

- Same protocol as FYM-PG9 (its scripts are reused): 8 public models (2 CAD, 2 scans, 2 generated, 2 game props),
  budgets 5 % and 1 % of the input triangles, Blender 5.3 Decimate COLLAPSE with the ratio searched to the budget,
  every output scored with `fymesher bench-score <input> <out> --samples 200000 --seed 1`; `mean_vis` (visible-weighted
  mean two-sided distance) ratio ours / Blender; tie band 0.98-1.02.
- Run-to-run swing: both decimators are deterministic (main and Blender reproduce PG9's numbers to the last digit);
  re-scoring the same outputs with bench-score seeds 1 / 2 / 3 moves the ratio by at most 1.6 % (median 0.3 %), so
  the 2 % band is wider than the measurement noise.
- Held-out: 8 more public models, pre-registered in `heldout_models.json` (committed before the first run), not used
  for any choice.

## Why the old default lost (Blender's rule set, read from source)

Blender's collapse (`source/blender/bmesh/tools/bmesh_decimate_collapse.cc`, as read for docs/research/
UV_PROBLEM_v02_SOURCES.md G1-02): position-only Garland-Heckbert quadrics with optimal placement
(`bm_decim_calc_target_co_db`); constraint planes ONLY on mesh-boundary edges (`bm_decim_build_quadrics`,
`BOUNDARY_PRESERVE_WEIGHT 100`); legality = topology (`bm_edge_collapse_is_degenerate_topology`) plus a face-flip test
(`bm_edge_collapse_is_degenerate_flip`); no crease planes, no normal-turn limit, no locked vertices.

Our old default added a constraint plane of weight 100 (relative to area-weighted face planes) on EVERY edge whose
dihedral exceeds 35 deg. On scans and generated meshes the noise puts many edges above 35 deg (gso-squirrel: 28 460 of
101 151 edges), so the queue order was dominated by these planes instead of the surface error. Ablation on the 16
train cells (W/T/L against Blender, median ratio):

| setting (crease_deg / crease_weight / max_normal_turn_deg) | W/T/L | median |
|---|---|---|
| 35 / 100 / 60 (old default) | 4/1/11 | 1.26x |
| 35 / 100 / 90 (only the turn guard) | 4/1/11 | 1.31x |
| 35 / 0.5 / 60 (only the weight) | 15/0/1 | 0.83x |
| 35 / 0.5 / 90 | 15/1/0 | 0.79x |
| 60 / 0.5 / 60 | 15/1/0 | 0.79x |
| 60 / 0 / 90 (no boundary planes) | 15/1/0 | 0.80x |
| 60 / 0.5 / 90 (= recipes/game/qem_zero_crease, the NEW default) | 16/0/0 | 0.77x |
| 60 / 2 / 85 (recipes/game/qem_balanced) | 16/0/0 | 0.78x |

The weight is the cause; the angle and the turn guard add a little. The new default is the best single game recipe of
FYM-B1 (qem_zero_crease) made the default of the plain path.

## The two budget stalls (1 %)

- gso-squirrel is a closed surface of genus 98 (Euler -194: scan tunnels). An edge collapse that keeps the topology
  (link condition) cannot get far below a few hundred faces per hundred handles; strict QEM stops at 1162 (new
  weights) / 1418 (old); Blender stops at 1238. khr-flight-helmet (85 parts, open) stops at 1154 / 1791; Blender 1047.
- The legality guard that forbids going further is the link condition (topology preservation) of strict pass 1. It
  protects the genus and manifoldness. The existing FYM-D1 stall recovery (Garland & Heckbert 1997 vertex-pair
  contraction, Popovic & Hoppe 1997 fold cleanup; passes 2-4 run only after strict QEM stalled above the budget) with
  the FYM-WT1 keep-closed rule is now on by default: squirrel reaches 674 (closed), helmet 946.
- Honest limit: on the squirrel, strict QEM itself loses volume on the way to its floor (volume / input 0.90 at 1238
  faces, 0.57 at 1162). Until FYM-FIX295 the recovery then silently lost more (0.34 at 1100 and 674, one collapse that
  fell back to the far end of a long edge). A recovery collapse may no longer take a closed component below 0.80 of its
  volume at recovery start (`decimate::RECOVERY_MIN_VOLUME_RATIO`): the squirrel reaches 672 faces at 0.57 (mean_vis
  0.0291, silhouette IoU min 0.67; before 0.0495 / 0.46). When every remaining collapse is refused the run stops above
  its budget (exit 4 beyond the 10 % tolerance); `stats.recovery` reports the recovery's collapses and refusals. The
  numbers in Results below were measured before this limit. At Blender's own count (budget 1238) the default gives
  0.0077 = 0.20x Blender. The routed voxel recipe reaches 0.0032 at 674: topology-changing remeshing, not a collapse
  default. Since FYM-FIX319 (owner,
  2026-12-26) `decimate` stops before the first collapse that would take a closed part's volume below 0.80 (per part since FYM-FIX333): it
  writes the mesh and exits 4 (the squirrel at 674 or 1100: 1182 faces), so a closed input's budget is not always
  reached. `--allow-volume-loss` restores the report of FYM-FIX303: the run continues to the budget, `stats.volume` is in
  the JSON when the closed components end below 0.80 (in total or one of them), and one stderr `note:` is printed when a
  closed input ends below 0.80 in total. Since FYM-FIX312 `decimate` also names whole parts that disappear, open or
  closed, with their area share, in one stderr `note:`; they are still deleted. A component can lose most of its volume
  inside a total above 0.80: since FYM-FIX333 that stops the run for a closed part.

## Results (new default = `fymesher decimate` with no flags)

| set | old default W/T/L (median) | new default W/T/L (median, worst) |
|---|---|---|
| train, 16 cells | 4/1/11 (1.26x) | 15/0/1 (0.79x, 1.25x = squirrel @ 1 %: 674 tris vs Blender's 1238, see above) |
| held-out, 16 cells | 6/0/10 (1.25x) | 14/1/1 (0.79x, 1.09x = arena-triposr-baby-penguin @ 1 %) |

Per class, held-out new: CAD 4/0/0, scan 4/0/0, generated 3/0/1, game props 3/1/0; no class is worse than the old
default. CAD wins kept (held-out CAD 0.13-0.83x, train 0.29-0.90x). Watertightness: every closed input stays closed
(train 4 closed inputs, held-out 4; all exits 0). Determinism: 6/6 outputs identical at 1 and 4 threads. The pre-DC1
output is `--crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off` (12/12 byte-identical
to main). Tables: out/dc1/table_train.md, out/dc1/table_heldout.md (lead checkout, not tracked).

## Not changed

`decimate.qem` / `builtin:decimate` (router comparator, recipes) keep their documented defaults (35 / 100 / 60, no
stall recovery): their bytes are unchanged; the `--weights` / `--controls` paths of `fymesher decimate` take the new
flag defaults.

## Second-model validation (FYM-DC1v, 2026-12-18)

Pre-registered 10 unseen public models (`heldout2_models.json`, commit `a84e00b0`, 0 overlap with train or `heldout_models.json`:
2 CAD, 2 scans, 2 generated, 2 game props, 2 organic) at 5 % and 1 % (20 cells; tie band 0.98-1.02; bench-score seeds 1/2/3
move ratios on 3 sample cells by 0.08-1.08 %):

| class (4 cells each) | new vs OLD W/T/L (median) | new vs Blender W/T/L (median) | old vs Blender W/T/L |
|---|---|---|---|
| CAD (`caliper-roller-hook`, `mk7-extruder-part`) | 3/0/1 (0.79x) | 3/0/1 (0.44x) | 3/0/1 |
| scan (`gso-threshold-porcelain-teapot-white`, `obja-diane-iv`) | 4/0/0 (0.59x) | 4/0/0 (0.89x) | 0/1/3 |
| generated (`arena-trellis-bowl`, `arena-unilat3d-tshirt`) | 4/0/0 (0.70x) | 3/1/0 (0.78x) | 1/0/3 |
| game props (`khr-water-bottle`, `khr-chair-damask`) | 3/0/1 (0.40x) | 3/0/1 (0.78x) | 1/0/3 |
| organic (`crane-spot`, `crane-blub`) | 4/0/0 (0.71x) | 3/0/1 (0.95x) | 0/0/4 |
| **total (20 cells)** | **18/0/2 (0.68x)** | **16/1/3 (0.89x)** | **5/1/14 (1.16x)** |

- **Owner default rule:** every one of the 5 classes improves strongly over the old default (per-class medians 0.40x-0.79x).
  Both `new vs OLD` losses (`mk7-extruder-part` @ 1 %, budget 53; `khr-chair-damask` @ 1 %, budget 100) are budget-stall
  cells where `new` reaches the requested budget (52 and 100 tris) while `old` stalls far above it (112 and 350 tris;
  Blender also stalls at 98 and 135 tris). At `old`'s stalled counts `new` wins both (0.61x at 112 tris; 0.073x at 350 tris);
  at equal face count `new` beats `old` on 18/18 cells. The third `new vs Blender` loss is `crane-spot` @ 1 % (58 tris:
  0.0121 vs 0.0116 = 1.05x). On `gso-threshold-porcelain-teapot-white`, `new` keeps the closed scan watertight at 5 % and
  1 % where Blender opens it on both.
- **Hard guards (all 20 new + 32 DC1 = 52 cells, verified directly from the written `.glb` files):** 52/52 exit 0 (at
  both `RAYON_NUM_THREADS=1` and `4`), 52/52 byte-identical at `RAYON 1 vs 4` (`cmp`), 26/26 closed inputs keep 0 boundary
  and 0 non-manifold edges in the written `.glb` file, 52/52 keep the input's signed volume sign (`vol_out / vol_in`
  positive on all 52; closed cells min 0.34, median 0.99).
- **`arena-triposr-baby-penguin` @ 1 % ablation:** reproduced (`new` 0.001914 vs Blender 0.001762 = 1.086x, `refused`
  1168; `old` 0.003755 = 2.13x). Removing the 90 deg turn guard (`--max-normal-turn-deg 180`) lowers `refused` to 597
  but slightly worsens `mean_vis` to 0.001960 (1.112x), falsifying the turn-guard hypothesis (for single-vertex moves
  sharing an unchanged opposite edge `e`, `(n_old x e) . (np - p1) == n_old . n_new`, so 90 deg already matches the sign
  boundary of Blender's opposite-edge flip test; the 1.09x gap comes from quadric / boundary weighting on the 165 open
  boundary edges).
- **Unchanged callers:** 36/36 CLI invocations (6 each for `builtin:decimate`, `decimate.qem` module defaults,
  `recipes/game/*.json`, `--work`, internal callers `quad`/`remesh`/`field --predecimate`/`voxel`, and explicit legacy
  flags) plus `scripts/bench/baselines/arms.py` `qem` arm are `cmp`-identical to `main` (`aa27abdf`).
