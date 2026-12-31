# `scripts/router/`: Explicit Tree Router + Measured Selection (`FYM-RT1` / `FYM-RT2` / `FYM-MP1` / `FYM-RT3` / `FYM-I3` / `FYM-RT4` / `FYM-RT4v` / `FYM-RT5` / `FYM-RT6`)

> **FYM-FIX299 (2026-12-26):** the replay tables here were made without the live inner-parts guard and with the voxel budget pre-filter, so they are history. Live `route.py` defaults: set v1 `21W/2T/7L` (26/30 pass), set v2 `19W/1T/10L` (22/30 pass). Current figures: `docs/design/ROUTER_v03.md` section 5.

> **FYM-FIX306:** the tree reads `crease35_length` (crease length / sqrt(area), independent of tessellation) instead of the edge share `crease35_share`; refitted on set v1 only, it splits once on `crease35_length < 18` and then `tris_per_component < 13`. Default replay (diverse, k = 3 and 5) W/T/L is the same on v1, v2 and v3. Older sections that name `crease35_share` are history.

> **FYM-INT301:** every arm of the stored set-v1 and set-v2 cells was re-run and re-scored with the CLI at `53a127c9` (`refresh_cells.py`), the tree was refitted on set v1 only, and a third held-out set was added (`data/models_v3.json` + `data/cells_v3_heldout.json`: 20 public models x 25 % / 5 %). Set v1 / v2 verdicts did not move at k = 3 (live `21W/2T/7L` and `19W/1T/10L`); set v3 live `33W/1T/6L` (34/40 pass), oracle `37W/0T/3L`. Figures: `docs/design/ROUTER_v03.md` section 5.

Python router over the `fymesher` CLI (`docs/design/ROUTER_v03.md`): ONE explicit, readable decision tree (`recipes/tree/router_v1.json`, never a learned black box) paired with a measured best-of-*k* arbiter that runs *k* leaf candidates against the input mesh (round-robin over recipe families under default `--pick diverse`; top-*k* by leaf rank under `--pick rank`), enforces fail-closed guards from `scripts/bench/score.py`, and keeps the lowest `mean_vis`.

## Files

- `route.py`: online router CLI (`fymesher.route/1`). Measures 9 CLI-reported input properties (`fymesher info`, 50k-sample self `bench-score`, `fymesher features --mode dihedral --angle 35/15`), walks the tree, runs *k* leaf candidates (`--pick diverse` default: round-robin over non-prefiltered recipe families; `--pick rank`: top-*k* by leaf rank; + `builtin:decimate` comparator for `--want tris` in arbiter mode; static `--no-arbiter` runs only rank-1 with no comparator), scores against the input (`fymesher bench-score --samples 200000 --seed 1`), enforces guards, widens by **one capped wave** of `--widen-m` (default 3) untried arms when all initial leaf candidates fail guards (`--pick diverse`: best untried arm of each untried family first, then by global rank; `--pick rank`: next *m* by global rank; quads: leaf remainder), and writes `routed.<ext>` (+ `routed_quads.obj` when `--want quads`) and `route.json` (each written to a temp file and atomically renamed; a re-run into an existing `--out` removes previous router outputs once argument checks pass). If still nothing passes, exits 3 and writes the best guard-failing usable mesh as `routed_best_failing.<ext>` with `best_failing.guard_reasons` (never `routed.<ext>`). Records `pick`, `families_tried`, `winner_is_comparator` (true when `builtin:decimate` won), and `notes` (e.g., `budget >= input faces`).
- **Function-search family** (FYM-FS1 / FS1b): `route.py` adds the arm `structure` (`scripts/structure/run.py`, exit 10 = declined) after the leaf picks; OPT-IN (`--families +structure`; not in the default pool, lead decision 2026-12-14: v2 cells 0 W / 10 T / 0 L, FS1bv 16 routes 0 W / 16 T / 0 L, +60..+230 s per route), `--families -structure` is still accepted (no-op); it obeys `--purpose`, and its passing never stops the widening (it is additive).
- `fit_tree.py`: mechanical greedy tree fitter (`max_depth=2`, `min_leaf=4`, `min_leaf_models=3`, `min_gain=1.0`, shrunk per-model ranking `shrink_models=3.0`, `penalty=5.0`, `loss_cap=4.0`, 2 s.f. cuts, 9 `FIT_PROPS`, 34-arm tris pool) with a unit-scale minimum-gap rule (`MIN_ABS_GAP`: 0.01 for `[0,1]` shares, 1.0 for counts/genus, 0.5 for binary; `MIN_REL_GAP=0.10`). Writes full per-leaf `ranking_all` and `fit.prefilter` evidence from the fit cells only. Supports `--holdout MODEL` / `fit_holdout()` (fails closed via `forbid_models` if a held-out model appears in fit inputs).
- `evaluate.py`: rebuilds `data/cells_v1.json` or set-v2 cells live (`build-cells-live --set v1|v2`, 34 pool arms), re-scores stored Blender meshes (`rescore-baseline`), replays held-out static routing (`static-replay`, running the real `route.route(arbiter=False)` path), replays `rank` vs `diverse` candidate picking (`replay-pick`), evaluates set v1 (`run`, accepting `--blender-rows` to overlay re-scored Blender rows without mutating `cells_v1.json`), and evaluates out-of-family set v2 (`run-v2`, tree fitted on set v1 only, failing closed if any `MODELS_V2` name appears in fit inputs) with comparator-win counts in every summary table.
- `data/cells_v1.json`: 30 set-v1 cells (10 public models × 3 budgets) with the 29 original `FYM-RT1v` arms + `crease35_share`/`crease15_share`/`genus` from `FYM-RT2` + 5 `FYM-MP1`/`MP1v` arms (`builtin:game-multipart`, `multipart_coverage`, `multipart_hull_fallback`, `multipart_merge`, `thin_shell_tight`) rebuilt live + original stored Blender 5.3.0 rows kept as history.
- `refresh_cells.py`: re-measures stored cells (or builds the cells of a model list) with today's binary, one checkpoint file per finished cell, so an interrupted run resumes: `refresh_cells.py --cells C --out C --ckpt DIR --work DIR --fymesher BIN --set v2 --seconds data/arm_seconds_v1_v2.json` (set v1 also `--overlay-in/--overlay-out` for the Blender rows; `--models data/models_v3.json` for set v3).
- `data/models_v3.json` & `data/cells_v3_heldout.json` (FYM-INT301): third held-out set, 20 public models in neither set, 5 each hard-surface / organic / authored multipart / generated, 34 pool arms + `bl_collapse` / `bl_planar` / `bl_voxel`. Never fitted on.
- `data/blender_rows_rescored_v1.json` & `data/blender_rows_rescored_v1_report.json`: stored Blender 5.3.0 candidate meshes re-scored with the current `fymesher bench-score` (200k samples, seed 1, post-FYM-D3 OBJ ear clipping; `FYM-RT3` F2, independently verified bit-identical in `FYM-I3`). All current tables below use these re-scored Blender rows; old rows remain in `cells_v1.json` as history.
- `data/models_v2.json`: manifest of 10 out-of-family public models (source, licence, cache path) for set v2.
- `test_route.py`: unit, leak-invariance (v1 + all 10 real v2 models across transfer & replay), mutant-killing, visible-area & comparator-absent guard, F1–F6 regression, capped widening, `best_failing`, minimum-gap, equal-face recount, and live CLI tests; FYM-RT4 / RT4v families / diverse pick / pre-filter / replay / leak tests; FYM-RT5 second try, explained branches, static self-checks, replay pins (79 tests; collected by the repo-root `pytest` run and CI since FYM-RT5).
- `data/cells_v2_34arms.json`: the set-v2 stored cells (verbatim copy of `out/router_v3/cells_v2_34arms.json`, 958 KB, public models, no paths; FYM-RT5) so the v2 numbers reproduce from the repo. `data/d7_broken_rows.json`: the scored D7 hand-broken rows (7 kinds x 6 cells, FYM-RT5).
- `rt5_v2_once.py`: the ONE set-v2 run of the FYM-RT5 second-try rules (off / near_miss / closest).
- `purpose.py`: FYM-RT6 purpose rule files (`recipes/tree/purpose/<name>.json`): loading / checking, combining several purposes, the screen-size contour scale, M2, and the banded lexicographic selection. `purpose_eval.py`: identity (main vs branch on stored cells), stored replay, live routes with M2, tables, contact sheets (numpy software render). `purpose_labels.py`: rule-card agreement with the owner's pair labels. `test_purpose.py`: 16 tests (rule files, guards kept, screen scale, selection bands, M2, default = static_prop on stored cells, family filter, selection decides the winner, CLI refusal, labels tool on synthetic labels).

## FYM-RT4 / FYM-RT4v: family-diverse candidates (`--pick diverse`, the default) + cheap pre-filter

- **Families (ONE table, `route.FAMILY_BY_MODULE`):** an arm's family = the family of the FIRST step of its recipe file whose module is listed (`voxel.remesh` -> `voxel`, `remesh.tri` -> `remesh`, `quad.route_a` -> `quad`, `decimate.qem_multipart` -> `multipart`, `decimate.qem_vis` -> `qem_vis`, `decimate.work` -> `work`, `decimate.qem` -> `qem`); builtins read `crates/fymesher-core/recipes/<name>.json`; `vc_ours` (the `fymesher voxel` subcommand) is `voxel`. Never derived from the name. `route.py --list-pool` prints the table, every pool arm with its family and source, and the pre-filter rules with their evidence. 34 arms: qem 14, qem_vis 6, voxel 6, multipart 5, work 2, remesh 1.
- **Rule (stated, not fitted):** leaf candidates = round-robin over families in leaf-rank order (round 1 = the best arm of each family, families ordered by that arm's leaf rank; round 2 = the second best of each; ... until k); the ONE widening wave (`--widen-m`, default 3) = the best untried arm of each family NOT yet tried (comparator included; families ordered by that arm's global rank), then the remaining untried arms by global rank. Leaves carry the full ranking (`ranking_all`, written by `fit_tree.py` from v1 fit cells only). `route.json` records `pick` (mode, rule, fired pre-filter rules, skipped families), `families_tried`, and per candidate `family` + `why`. `--pick rank` = the old behaviour (top-k by leaf rank, widening by global rank; byte-equal to pre-RT4 `main` verified across 6 live cells); static `--no-arbiter` is the leaf's rank 1 in both modes.
- **Pre-filter (`route.PREFILTER_RULES`, `--pick diverse` only; evidence written by `fit_tree.py` under `fit.prefilter`, over the v1 fit cells only):** `multipart` skipped when `components < 2` (1 component: nothing to split; on `cells_v1` it fires on 15/30 cells, multipart passes the guards in 13 of them but holds the best passing arm in only 1: it duplicates plain QEM there; fires on 0/30 set-v2 cells); (Deleted by FYM-FIX299; the rest of this bullet is history.) `voxel` skipped when `budget_ratio > 0.10` (stated a priori: fires on 10/30 `cells_v1`, voxel passed in 1, best in 0). **Untuned v2 report:** on set v2 `budget_ratio > 0.10` fires on 10/30 cells (the 25% budget tier), where voxel passed guards in 2 cells and was best in 1 — costing one oracle win (`khr-chair-damask@2496`, where `work_tuned` passes guards and loses to Blender while skipped `voxel_hi_decimate` would have won). The threshold is **not** tuned on v2.
- **Replay (no new mesh runs; `evaluate.py replay-pick --work DIR --cells-v2 out/router_v3/cells_v2_34arms.json`):** the real `route.route()` per stored cell; v1 leave-one-model-out, v1 -> v2 fitted strictly on v1 only (`ranking_all`, family ordering, `global_ranking`, and `fit.prefilter` all zero-leak from v2); W/T/L vs the best stored (v1: F2 re-scored) Blender row, 3 % band, guard fail = L; arm runs and summed stored seconds (`data/arm_seconds_v1_v2.json`, run + score) of the arms actually run.

| set | pick | k | W / T / L | pass | arm runs | seconds (stored) | comparator wins |
|---|---|---|---|---:|---:|---:|---:|
| v1 LOMO | rank | 3 | 21 / 2 / 7 | 24/30 | 129 | 207.6 | 1 |
| v1 LOMO | rank | 5 | 22 / 1 / 7 | 24/30 | 186 | 337.2 | 1 |
| v1 LOMO | **diverse** | 3 | 21 / 2 / 7 | 24/30 | 140 | 458.4 | 1 |
| v1 LOMO | diverse | 5 | 21 / 2 / 7 | 24/30 | 198 | 664.5 | 1 |
| v1 LOMO | oracle (34 arms) | all | 25 / 2 / 3 | 27/30 | 1020 | 3682.3 | 0 |
| v1 -> v2 | rank | 3 | 15 / 1 / 14 | 17/30 | 165 | 866.0 | 2 |
| v1 -> v2 | rank | 5 | 16 / 0 / 14 | 17/30 | 225 | 1088.2 | 2 |
| v1 -> v2 | **diverse** | 3 | **17 / 1 / 12** | **21/30** | 168 | 1052.7 | 3 |
| v1 -> v2 | diverse | 5 | 17 / 1 / 12 | 21/30 | 216 | 1472.1 | 3 |
| v1 -> v2 | oracle (34 arms) | all | 21 / 0 / 9 | 24/30 | 1020 | 11039.5* | 1 |

  *\*Stored v2 oracle seconds (`11039.5 s`) include 6 × 900 s pre-RT4 `multipart_hull_fallback` timeouts; re-run live in `FYM-RT4v` with the fixed `part_proxy::convex_hull` (outside sets + edge->face map + dual back-side disk repair for `f32`-coplanar CAD plates), all 6 finish `rc=0` in `0.09–0.28 s` (`0.84–1.16 s` run+score; `5.59 s` total), `0/6` pass guards, so the v2 oracle W/T/L (`21/0/9`, `24/30` pass) is unchanged and summed oracle seconds drop to **`5645.0 s`** (`diverse` never ran `multipart_hull_fallback`).*
- **Plain answer, default decision & honesty caveat (`FYM-RT4v`):**
  - Target ("close at least half the gap to the oracle on BOTH sets at `<= 1.5x` arm runs") is **not met**: at `k=3`, `diverse` closes **2 of 6 W** on v2 (`15/1/14 -> 17/1/12`, `17/30 -> 21/30` pass, `1.02x` runs, `1.22x` seconds; new wins `khr-chair-damask@300`, `ph-camera-01@300`, `ph-cashregister-01@496` via `voxel_hi_decimate`, one new loss `ph-metal-office-desk@300`) and **0 of 4 W** on v1 (`21/2/7`, `24/30` pass, `1.09x` runs, `2.21x` seconds: v1's misses are within a family — `multipart_merge` vs `multipart_coverage`, `voxel_nostall` vs `voxel_hi`, `qem_open_boundary` vs `qem_balanced`).
  - **Why `--pick diverse` stays the default (and the 1-bit test-set caveat):** on v1 alone `diverse` ties `rank` at default `k=3` (at `2.21x` seconds) and trails by 1 W at `k=5` (`21/2/7` vs `22/1/7`, `ph-anthurium-botany-01@672`). `--pick diverse` is kept as the default because at default `k=3` it makes the router actually exercise the non-QEM families (`voxel`, `multipart`, `work`, `remesh`) and yields `+2 W` and `+4/30` guard-passing outputs on out-of-family set v2 at `1.02x` arm runs — **note plainly that because set v2 is the held-out set, choosing `diverse` over `rank` as the default is a small (1-bit) selection on the held-out set**, so v2's `17W/1T/12L` is conditional on that 1-bit choice (`--pick rank` reproduces the `FYM-I3` baseline byte-for-byte).
  - **Live verification (`FYM-RT4v`):** live `route.py --pick diverse --k 3` across 10 set-v2 cells (all 7 cells that differ from `rank k=3` plus 3 unchanged cells) matched the stored replay **10/10** (same leaf, tried arms, widening, winner, and verdict; `3.14–13.22 s` wall per route).

## FYM-RT5: within-family second try (`--second-try`, default `closest`) - rules STATED IN ADVANCE

Written and committed BEFORE the one set-v2 run (owner rule: state, fit on v1 by LOMO only, run v2 once, report).
Trigger (all rules): arbiter mode, `--want tris`, `--pick diverse`, the ONE widening wave ran and still no candidate
passes the guards. At most 2 extra arm runs per route (`SECOND_TRY_MAX`); each is the NEXT-ranked untried arm of an
eligible tried family (leaf `ranking_all` order, then global rank); pre-filtered families never. route.json:
`second_try: {mode, triggered, tries: [{family, arm, from_arm, because, guard, margin, passed}], rescued}`.

- **Rule A `near_miss`** (the brief's rule): a family is eligible when one of its tried rows failed EXACTLY ONE guard
  and that guard is a near miss; families by margin, smallest first. Near-miss table (`route.NEAR_MISS_TABLE`):
  margin = |value - limit| / |limit| from the guard's reason line, near miss = margin <= 0.20, i.e. within 20 % of the
  limit (tris_out <= 1.2 x 1.02 x budget; additive guards `hidden_area_share` / `sliver_area_share` / `sliver_tri_share`
  / `back_facing_vis_share` <= 1.2 x (input + delta); boundary_edges <= 1.2 x limit;
  area ratios >= 0.64 or <= 1.5; component_coverage >= 0.8 x limit; normal deviation <= 1.2 x cap; haus_vis <= 1.2 x
  limit; sil_iou_min >= 0.8 x limit; sil_contour <= 1.2 x limit). Never a near miss: pinch_vertices / components_out
  (topology change), manifold / watertight lost, missing values, status / run failures, uniform error.
- **Rule B `closest`**: a family is eligible when one of its tried rows is a usable on-budget mesh that failed quality
  guards only (status ok, tris_out within 1.02 x budget, mean_vis present); families ordered by the router's own
  `best_failing()` order of that row (fewest failed guards, then lowest mean_vis); one next arm per family, 2 families.
  Reason: a family whose arm reaches the budget but breaks a quality guard has siblings with other parameters
  (multipart: coverage vs merge culls; voxel: grid size); a family that stalls over the budget rarely does.
- **Alternative C (property split inside a family), NOT adopted on v1 evidence**: `qem_open_boundary` vs
  `qem_balanced`: where both pass (16 v1 cells) `qem_open_boundary` has the lower mean_vis in 13, at boundary_edge_share
  0.0 to 0.153 (closed inputs included), so no input property separates the siblings; it is a ranking matter. Those
  misses (anthurium@672, dead-tree@1018/5090) have a passing winner, so no second-try rule reaches them either.
- **Selection rule (stated)**: the default is the rule with more v1 LOMO wins vs Blender at k=3, ties -> fewer arm runs;
  if neither gains on v1, the default stays `off`. Set v2 is then run ONCE for off / near_miss / closest and reported
  as it comes (`scripts/router/rt5_v2_once.py`).

v1 LOMO replay (k=3 / k=5, diverse; fitted on v1 only):

| second try | k | W / T / L | pass | arm runs | seconds |
|---|---|---|---|---:|---:|
| off (RT4) | 3 | 21 / 2 / 7 | 24/30 | 140 | 458.4 |
| near_miss | 3 | 21 / 2 / 7 | 24/30 | 143 | 461.4 |
| closest | 3 | **23 / 2 / 5** | **26/30** | 150 | 502.0 |
| off (RT4) | 5 | 21 / 2 / 7 | 24/30 | 198 | 664.5 |
| near_miss | 5 | 21 / 2 / 7 | 24/30 | 203 | 673.6 |
| closest | 5 | 23 / 2 / 5 | 26/30 | 209 | 712.4 |
| oracle | 34 | 25 / 2 / 3 | 27/30 | 1020 | 3682.3 |

near_miss fires on 2 cells (sweatshirt@508, wheel-rim@300), rescues 0. closest fires on 6 cells and wins
crane-sdcc-building@1975 (multipart_coverage failed manifold + pinch -> multipart_merge passes, W) and
ph-portable-generator@300 (multipart_merge failed coverage + normal deviation -> multipart_coverage passes, W);
khr-flight-helmet@947 stays L (its voxel arm stalled over budget, so voxel is not eligible). Default: `closest`.

**Set v2, run ONCE after the statement above was committed (`aeb1a90`), reported as it came** (`rt5_v2_once.py`;
tree fitted on v1 only; RT4 rows and the oracle for comparison):

| set | second try | k | W / T / L | pass | arm runs | seconds |
|---|---|---|---|---|---:|---:|
| v2 | off (RT4 diverse) | 3 | 17 / 1 / 12 | 21/30 | 168 | 1052.7 |
| v2 | near_miss | 3 | 18 / 1 / 11 | 22/30 | 176 | 1070.8 |
| v2 | **closest (default)** | 3 | **18 / 1 / 11** | **22/30** | 183 | 1112.2 |
| v2 | off | 5 | 17 / 1 / 12 | 21/30 | 216 | 1472.1 |
| v2 | near_miss | 5 | 17 / 1 / 12 | 21/30 | 222 | 1485.7 |
| v2 | closest | 5 | 17 / 1 / 12 | 21/30 | 233 | 1537.3 |
| v2 | rank (FYM-I3) | 3 | 15 / 1 / 14 | 17/30 | 165 | 866.0 |
| v2 | oracle | 34 | 21 / 0 / 9 | 24/30 | 1020 | 11039.5 |

- **Honest label on rule choice & order of events (`FYM-RT5v`):** git history confirms the rule text, `NEAR_MISS_TABLE`,
  rule B (`closest`), and selection rule were committed in `aeb1a90` BEFORE `cells_v2_34arms.json` (`d6c8fcb`) and
  before the v2 run, with zero v2 numbers or constants prior to `aeb1a90` and zero changes to second-try rule code
  afterward. However, rule B's shape (excluding over-budget stalls, ordering 2 families by `best_failing()`) was designed
  after seeing the 3 known v1 within-family misses (where the two multipart misses fail 2 guards each and `near_miss`
  gained 0 on v1). **v1 LOMO protects the tree fit, NOT the choice of rule shape:** the v1 `+2 W` (`21/2/7 -> 23/2/5`)
  is **in-sample for the rule choice**; the held-out evidence is set v2's **`+1 W` at `k=3`** (`17/1/12 -> 18/1/11`,
  `21/30 -> 22/30` pass, on `ph-metal-office-desk@300`, where both `near_miss` and `closest` win +1 W, and `0` gain at
  `k=5`; on top of RT4's 1-bit `diverse` default selection).
- v2 gain: +1 W at k=3 for both rules, the same cell: ph-metal-office-desk@300 (RT4's one new loss; second try reaches
  `qem_zero_crease`, W). k=5: no gain. Gap to the oracle at k=3: v1 4 -> 2 W (in-sample for rule choice), v2 4 -> 3 W
  (held-out). Arm runs: v1 1.07x, v2 1.09x of RT4 diverse.
- After the static self-checks below were added (same commit series, rules unchanged), every W / T / L, pass count and
  winner of every replay row is identical; only near_miss arm runs move (v1 143 -> 141, v2 176 -> 175) because rows in
  dropped-comparator cells now fail more than one guard. Independently recounted (`FYM-RT5v`): 30/30 v2 cells match
  (`18W/1T/11L`, `22/30` pass, `183` runs).
- **Live verification (`FYM-RT5v`, branch CLI):** **6/6 live routes** match the replay identically (winner, exact arms
  run, verdict) — the 3 changed cells (`crane-sdcc-building@1975` LOMO `multipart_merge` W 9 runs 18.0 s;
  `ph-portable-generator@300` LOMO `multipart_coverage` W 8 runs 15.9 s; `ph-metal-office-desk@300` shipped
  `qem_zero_crease` W 9 runs 8.3 s) plus 3 unchanged cells (`crane-blub@710` LOMO `vis_qem_mild` W 4 runs 3.0 s;
  `khr-flight-helmet@947` LOMO none L 8 runs 29.7 s; `ph-camera-01@300` shipped `voxel_hi_decimate` W 7 runs 9.5 s).
  `--second-try off` writes byte-identical `routed.glb` to pre-RT5 `main` on **6/6** audit cells.

### `route.json` schema additions (`fymesher.route/1`, FYM-RT5)

- `path[]`: every visited split node records `node`, `branch`, `when_text`, and a non-empty `tests` list (never `[]`,
  never `(or not measured)` when the value is in `properties`). Each test entry has `{prop, op, cut, measured, holds,
  text}` (plus `else_of: <earlier_branch_idx>` on else-branches, where `when_text` holds the measured explanation and
  `tree_when_text` keeps the tree file's static text; `{always: true, holds: true, text}` only when a node has no
  earlier branch). Unmeasured properties say `"<prop> not measured (test ... cannot hold)"`. Verified 0 issues across
  12 live routes and 12 stored routes.
- `second_try`: `{mode, max_runs, triggered, tries: [{family, arm, from_arm, because, guard, margin, passed}], rescued}`.
  Candidates run in this phase carry `role: "second_try"` and a `why` string naming the family, prior arm, and reason.

### FYM-RT5 static self-checks (audit D7 P3-5)

With no comparator (`--no-arbiter`, `--want quads`, dropped comparator) a candidate with 2 %-of-bbox vertex noise passed
on 2 of the D7 audit's 6 cells (spot@1000, boombox@1500) and a 30 %-flipped one on lantern@1300 (normal deviation 42.8 <
45). Two self-checks in `score.abs_selfcheck_guard_reasons`, thresholds from the set-v1 cells only:
- back-facing: `back_facing_vis_share > input + 0.20` (honest v1 arms: max 0.169; the 30 %-flipped kinds: 0.24 to 0.40);
- uniform error (vertex noise): `normal_dev_vis_deg > 15` AND `haus_vis < 5 x mean_vis` (simplification concentrates its
  error: haus / mean >= 5.63 on every honest v1 arm with nd > 15; 2 % noise: 4.1 to 6.4). Considered and rejected: a
  plain normal-deviation cap (honest v1 arms reach 42.3 deg); `mean_vis x sqrt(budget / components)` (separates spot,
  not boombox's 14 parts).
- Result (`FYM-RT5v` live re-run): all 7 D7 broken kinds x 6 cells rejected in static mode (**42/42**, before: 39/42),
  plus 4 % holes (**6/6** rejected) and duplicated outer shells (**6/6** rejected, even at half-budget within `tris_out`
  budget via `hidden_area_share`, `area_ratio > 1.25`, and `components_out`).
- **Stated weak-corruption limits (comparator-absent static mode, `FYM-RT5v` break sweep on the 6 D7 cells):**
  `1%` noise passes on 3/6 (`spot`, `fandisk`, `boombox`: `nd = 11.1..14.9° <= 15°`), `0.5%` noise passes on 4/6
  (`fox`, `spot`, `fandisk`, `boombox`), `10%` flipped faces passes on 2/6 (`boombox`, `lantern`: open/multi-part inputs
  with `bf = 0.08..0.09 <= 0.20`), and `0.95x` uniform shrink passes on 4/6 (`area_ratio >= 0.90`, `nd <= 13.0°`).
- **Honest arms audit:** of 543 v1 rows passing old static guards, 1 is newly rejected (`ph-dead-tree-trunk@1018`
  `qem_cad_strict`, `hv/mv=4.87`, `nd=20.5°`, already fails comparator guards and is 4.0x worse than Blender: 0 honest v1
  arms lost; static replay v1 stays `19W/2T/9L`, `23/30`). Set v2 (reported, not fitted): 4 of 243 newly rejected —
  `crane-snakeboard@300` `vc_ours` (fails 3 comparator guards), `ph-drill-press-01@2926` `qem_hard_nostall` (`bf=0.209`,
  `nd=44.0°`), `ph-wine-barrel-01@541` `builtin:decimate-vis` (`nd=41.1°`), and borderline false-positive
  `ph-wine-barrel-01@541` `qem_zero_crease` (`nd=17.8°`, `hv/mv=4.20` on a uniformly curved cylinder, still 2.47x worse
  than Blender); no replay verdict moved.

## FYM-RT6: the router takes a PURPOSE (`--purpose`, `--screen-px`, `--m2`)

Design: `docs/research/TOPOLOGY_BY_PURPOSE_v01.md` section 6 (the owner, FYM-OQ-15: the tool is a router with a target,
never one filter). `route.py --purpose NAME` (repeatable) reads `recipes/tree/purpose/NAME.json`
(`fymesher.purpose_rules/1`, loaded and checked by `purpose.py`; an unknown purpose or an invalid file is refused, exit 2).
Rule files today: `static_prop` (the default) and `low_poly`. Each line of a rule file names its card
(TOPOLOGY_BY_PURPOSE_v01 section 2) and its evidence. A rule file holds:
- `want` (default output kind; an explicit `--want` wins);
- `families.allowed` (`all`, or a list of `FAMILY_BY_MODULE` families: other families are skipped in the leaf fill, the
  widening wave and the second try, and a row of a skipped family can never win);
- `guards`: all 19 of today's guards (`route.guard_reasons`), one per line, each `kept` or `screen_scaled` (the only
  executable change today, allowed for the comparative contour guard only; any other value is refused);
- `select`: `lowest_mean_vis` (today) or `lexicographic`: ordered keys, each with a tie band (a lexicographic
  semiorder, Tversky 1969: values within the band of the best count as equal, the next key decides, the earliest row
  breaks a final tie);
- `cards`: every card of the purpose, `measure: null` where nothing measures it today (the file shows the gap).

Several purposes: families = intersection, a guard changes only when every named purpose changes it (the stricter rule
wins), selection = the first named purpose's. `route.json` gets ONE new field `purpose` (names, rule files,
`screen_px`, families allowed / skipped, guard changes, the contour tolerance used, and the selection trace per key:
rows in, values, rows kept, skipped keys with the reason).

**Default = old behaviour.** `static_prop` writes out today's guards and lowest-mean_vis selection.
Proof: `purpose_eval.py identity` replays main's `route.py` and this one over all 60 stored cells (v1 LOMO trees,
v2 tree fitted on v1) in 3 modes (diverse k=3, rank k=3, static): **180/180 `route.json` identical** apart from
`purpose` / `seconds_total`. Live (CLI, 10 v1 low-budget cells): **10/10 `routed.*` byte-identical (`cmp`)** and
`route.json` identical apart from `purpose` and timings (5 cells exit 0, 5 exit 3 on both sides).

**`low_poly` (game environment, low poly; `recipes/tree/purpose/low_poly.json`)**, built only from sourced or
owner-stated cards that are measurable today (or with the small python M2 check):
- families: `qem`, `qem_vis`, `voxel`, `multipart` (the design table's low_poly rows); `work`, `remesh`, `quad` not
  allowed (the design table lists `work_tuned` / `clean_remesh_decimate` for static_prop only).
- guards: all kept, except the comparative contour guard, which is taken at the screen size (`LP_ENOUGH_SIDES` [MARMO],
  [KILA]; `LF_SCREEN_ERROR_1PX` [GODOT-LOD], [SG-REMESH]): tolerance = 1 px at `--screen-px` = 512 / 1.1 / N frame px
  (bench-score frames are 512 px over 1.1 x the object's extent; N = 256 -> 1.82 px; N >= 466 -> stricter than today).
  NOT relaxed (open owner questions): overlapping shells (`components_out`, `LP_OVERLAP_OK_STATIC`, unsourced) and
  capped holes (`LP_CAP_HOLES`).
- selection, lexicographic: 1 `budget_reached` (`LP_BUDGET_IN_TRIANGLES`; every passing row has it), 2 `sil_iou_min`
  band 0.01 (`LP_SILHOUETTE_PER_TRIANGLE`; bench-score's 32 directions at 512 px, the comparative guard's own tolerance),
  3 contour px at `--screen-px`, below 1 px = 0, band 1 px (`LP_ENOUGH_SIDES`), 4 M2 share of triangles that buy no
  silhouette, band 0.05 (stated a priori; `scripts/topo_purpose/silhouette_budget.py`, 128 directions at `--screen-px`,
  only on rows still tied, only on meshes <= 2000 triangles, skipped when a tied row is unmeasured or with `--m2 off`),
  5 `mean_vis` (`LP_INTERPRET_NOT_REPRESENT`, owner-stated: surface distance only breaks ties).

**Evaluation** (`purpose_eval.py`; outputs in `out/router_purpose_v01/`, untracked; `--screen-px 256`, diverse k=3).
Stored replay of the 60 cells (no meshes, so no M2):

| set | cells | picks changed | passing low_poly / default | changed picks: IoU min better / worse (> 0.01) | contour px better / worse (> 1 px) | mean_vis worse (> 3 %) |
|---|---:|---:|---|---|---|---:|
| v1 (LOMO) | 30 | 2 | 26 / 26 | 1 / 0 | 0 / 0 | 1 |
| v2 (held out) | 30 | 3 | **20 / 22** | 1 / 0 | 1 / 0 | 0 |

Live (real CLI, default tree; 20 low-tier cells of v1 + v2, and the 10 v1 models at 150 / 400 / 1,000 triangles):
**3 of 50 picks changed**; passing 30 (low_poly) vs 29 (default); M2 share of the default picks: median 0.115
(0.005 to 0.737, 29 picks); route time median 27.3 s vs 23.1 s, max **340.9 s vs 63.8 s** (M2 is pure python).

| cell | default -> low_poly | IoU min | contour px @256 | M2 free share | mean_vis | Blender (stored, same budget): IoU / px / mean_vis |
|---|---|---|---|---|---|---|
| ph-metal-office-desk@300 (v2 low) | qem_zero_crease -> qem_open_boundary | 0.969 -> 0.986 | 2.21 -> 0.41 | 0.737 -> 0.595 | 0.000705 -> 0.00023 | 0.967 / 1.06 / 0.00192 |
| ph-anthurium-botany-01@150 | none (exit 3) -> qem_open_boundary | - -> 0.739 | - -> 0.85 | - -> 0 | - -> 0.00223 | - |
| ph-rusted-wheel-rim-01@1000 | vis_qem_mild -> multipart_coverage | 0.948 -> 0.956 | 1.53 -> 1.36 | 0.122 -> 0.036 | 0.00126 -> 0.00147 | - |
| ph-rusted-wheel-rim-01@822 (v1 mid, stored + live) | vis_qem_mild -> qem_balanced | 0.937 -> 0.952 | 1.86 -> 1.82 | 0.073 -> 0.095 | 0.00154 -> 0.00163 | 0.912 / 2.49 / 0.00241 |
| khr-chair-damask@2496 (v2 high, stored + live) | work_tuned -> none | 0.713 -> - | 6.52 -> - | - | 0.00889 -> - | 0.990 / 0.17 / 0.0004 |
| ph-cashregister-01@2482 (v2 high, stored + live) | work_tuned -> none | 0.976 -> - | 1.44 -> - | - | 0.00138 -> - | 0.991 / 0.42 / 0.000602 |

Where low_poly is worse, plainly: (1) it loses 2 of 22 passing v2 cells (`khr-chair-damask@2496`,
`ph-cashregister-01@2482`), both because `work` is not an allowed family and `work_tuned` was the only passing arm;
(2) `ph-rusted-wheel-rim-01@1000`: M2 decides (IoU and contour inside their bands) for a mesh with 17 % higher mean_vis
and a visibly rougher hub; (3) `ph-anthurium-botany-01@150`: the default refuses (exit 3); low_poly, which skips the
remesh arm, reaches `qem_open_boundary`, which passes the comparator-absent guards with IoU min 0.739 (a scattered
leaf cloud on the contact sheet); (4) cost: M2 makes some routes up to 9x slower. Where it is better: `ph-metal-office-desk@300`
is better on every measure and beats the stored Blender row on IoU, contour and mean_vis. Picks change rarely
because the selection only re-orders the guard-passing rows among k = 3 (+ comparator); at these budgets 0 or 1 row
passes in most cells. The overlap guard (`components_out`) is the only failed guard of 11 low_poly rows in 4 stored
v2 cells (`khr-toy-car@1089`, `ph-camera-01@6747`, `ph-drill-press-01@14628`, `ph-metal-office-desk@345`) and of 4
live rows (`khr-toy-car@1089`, `ph-anthurium-botany-01@400` x 3); these are the cells where relaxing it would decide.

**Labels (`purpose_labels.py`)**: reads the owner's `labels.json` from the TQ5 page (`fymesher.topo_pair_labels/1`)
and the pair manifest; per rule card measurable on a pair (render triangles, mean_vis, haus_vis; silhouette IoU,
contour and M2 through `--pair-measures`; a quad-share control) it reports decidable pairs, agreement, a Wilson 95 %
interval, rule ties (3 % band) and the owner's '=' answers, and orders the rules by the lower bound (a proposal for the
low_poly key order). Exit 3 when no labels file exists. Not run on real labels: none exported yet.

## Usage

```bash
# Route a single mesh (triangles, arbiter k=3, --pick diverse default, 1 widening wave of 3, default tree recipes/tree/router_v1.json)
FYMESHER_BIN=/path/to/fymesher python3 scripts/router/route.py \
  --in mesh.glb --budget 2000 --out /tmp/out_dir [--k 3] [--pick diverse|rank] [--widen-m 3] [--no-arbiter] [--want tris|quads] [--time-cap-s 600]

# FYM-RT6: route for a purpose (rule file recipes/tree/purpose/<name>.json; default static_prop = the behaviour above)
python3 scripts/router/route.py ... --purpose low_poly [--screen-px 256] [--m2 on|off]
python3 scripts/router/purpose_eval.py stored --work DIR --json OUT.json        # replay low_poly vs default on the 60 stored cells
python3 scripts/router/purpose_labels.py labels.json --manifest out/topo_pairs_v01/pairs_manifest.json

# Refit recipes/tree/router_v1.json mechanically from cells_v1.json
python3 scripts/router/fit_tree.py \
  --cells scripts/router/data/cells_v1.json --out recipes/tree/router_v1.json

# Run tests (also part of the repo-root pytest run; CLI tests find the CLI like the MCP tests:
# FYMESHER_BIN > target/release > $CARGO_TARGET_DIR > PATH, skip only when it is truly absent)
FYMESHER_BIN=/path/to/fymesher python3 -m pytest -q scripts/router

# FYM-RT5: within-family second try (default closest; off = RT4); the one v2 run of the stated rules
python3 scripts/router/route.py ... --second-try closest|near_miss|off
python3 scripts/router/evaluate.py replay-pick --work DIR --cells-v2 scripts/router/data/cells_v2_34arms.json --second-try closest
python3 scripts/router/rt5_v2_once.py --cells-v2 scripts/router/data/cells_v2_34arms.json --work DIR --json OUT
```

Exit codes and argument handling (`FYM-RT3` F4/F6):
- `0` ok (guard-passing mesh written atomically as `routed.<ext>`; `winner_is_comparator` flags when plain `builtin:decimate` won).
- `2` refused / bad arguments (`--out` must be outside any git work tree and must not overlap `--in`; `--budget >= 1`, `--k >= 1`, `--widen-m >= 0`, `--time-cap-s` finite and `> 0`; `--out` is created only after all argument checks pass, so refused calls leave no empty `--out` directory and never touch prior outputs).
- `3` no candidate passed the guards (`status: no_candidate_passed`; any prior `routed.<ext>` is removed once arguments are accepted, and the best failing mesh and its reasons are written as `routed_best_failing.<ext>` / `route.json`, never `routed.<ext>`).
- A budget `>=` input face count is accepted (not refused) and recorded in `route.json` `notes`.

## Guards & Comparator Rule

`--exact-slivers` is an opt-in for the `static_prop` triangle arbiter. A long triangle can span
an unchanged planar strip on a rod or blade. After widening, plain decimation alone may re-enter
selection if only sliver limits failed, both surfaces are closed manifolds, the component count is
unchanged and the output hits the exact budget. It requires perfect worst-view IoU, zero contour
error, complete component coverage, no hidden area, visible backs, bake errors or pinches, area
ratio within 1e-7 of unity, mean/max visible distances ≤ 1e-9/1e-7 and mean/p95 visible normal
errors ≤ 1e-5 degrees. These sampled checks do not certify smooth shading or UV interpolation.
The candidate records `waived_sliver_reasons`; it remains excluded as a comparator. Normal
selection and inner-part protection still apply. The default and benchmark guards are unchanged.

Every candidate is checked by `route.guard_reasons()` using the single set of shared thresholds and helpers in `scripts/bench/score.py`:
- Absolute / input-anchored: `status == "ok"`, `0 < tris_out <= 1.02 * budget`, manifold & watertight preserved, `hidden_area_share <= in + 0.05`, `sliver_area_share <= in + 0.02`, `sliver_tri_share <= in + 0.05`, `boundary_edges <= 1.10 * in + 8`, **visible-area ratio** (`score.area_ratio_visible`): `area_ratio * (1 - hidden_out) / (1 - hidden_in)` in `[0.80, 1.25]` plus total `area_ratio <= 1.25` (falls back to total `area_ratio` in `[0.80, 1.25]` when `hidden_area_share` is absent), `component_coverage >= in - 0.05`, `normal_dev_vis_deg <= 45°`.
- Comparative (`score.comparative_guard_reasons`): `haus_vis <= 1.10x`, `sil_iou_min >= -0.01`, `sil_contour_px_max <= +1.0 px`, `pinch_vertices`, `components_out`, and `normal_dev_vis_deg <= min(comp + 5°, 45°)` against `builtin:decimate`, **only when `builtin:decimate` passes its own absolute guards** (`comparator_for`).
- Comparator-absent (`comparator=None`: dropped comparator, `--no-arbiter` static mode, `--want quads`): input-anchored `pinch_vertices <= in`, `components_out <= in`, and the unified shape guard `score.abs_shape_guard_reasons()` (`haus_vis <= 0.12` AND `sil_iou_min >= 0.65`, failing closed if either metric is missing; constants `ABS_HAUS_VIS_CAP = 0.12`, `ABS_SIL_IOU_MIN_FLOOR = 0.65` in `scripts/bench/score.py`). Rejects 14/14 MP1v broken meshes, 5/5 GLM-R8 broken meshes, and GLM-R8's squash sweep from `<= 0.25` (`0.50` passes, as rejecting it false-rejects valid v1 rows) while rejecting **0/543** abs-passing rows on set v1 (`0` wins moved) and catching single-metric blind-spot exploits that a pure `AND` rule misses. FYM-RT5 adds the self-checks `score.abs_selfcheck_guard_reasons()` (back-facing share `<= in + 0.20`; uniform error: not (`normal_dev_vis_deg > 15` and `haus_vis < 5 x mean_vis`)): all 7 D7 hand-broken kinds x 6 cells rejected, 1/543 v1 rows newly rejected (not an honest arm).

## Set v1 Evaluation (`FYM-I3` `--pick rank` Baseline, 34 Arms, Re-Scored Blender 5.3.0, 3% Tie Band, Guard Fail = L)

All 10 public models × 3 budgets (`data/cells_v1.json`, 34-arm pool) evaluated against **F2 re-scored Blender 5.3.0 rows** (`data/blender_rows_rescored_v1.json`; 120/136 rows bit-identical across 9 models, 16 `crane-sdcc-building` rows updated for FYM-D3 ear-clipping, `0` W/T/L verdict changes; old rows remain in `cells_v1.json` as history). Tree mechanically fitted by `fit_tree.py` (4 tris leaves: `crease35_share < 0.054` and `tris_per_component < 3000.0` / `< 13.0`, `shrink_models=3`, `min_leaf_models=3`, capped 1-wave widening `--widen-m 3`). Static arm `(c)` runs the real `route.route(arbiter=False)` path (`FYM-RT3` F1). *Pool caveat:* the 29 `recipes/game/*.json` recipes were authored on these same 10 models (zero mechanical holdout leak verified across all 10 models). Raw CSV/JSON/MD: `out/router_v3/` (untracked local output).

| Arm (set v1 held-out LOMO, 30 cells) | Guard pass | vs Blender (re-scored) | Of W: comparator wins | Equal-face `<= 2%` (N) | vs decimate | Before: RT2v (29 arms) | Before: MP1v (34 arms, uncapped) |
|---|---:|---|---:|---|---|---|---|
| `(a) a_decimate` | 21/30 | 6W / 1T / 23L | 6 | 6W/1T/18L (25) | 0W/21T/9L | 6W / 1T / 23L | 6W / 1T / 23L |
| `(b) b_best_single` (`qem_balanced`) | 22/30 | 17W / 2T / 11L* | 0 | 17W/2T/6L (25) | 21W/1T/8L | 17W / 2T / 11L | 17W / 2T / 11L |
| `(c) c_routed_static` (real `--no-arbiter`) | 23/30 | **19W / 2T / 9L*** | 0 | 19W/2T/2L (23) | 21W/2T/7L | 15W/2T/13L *(F1: 19/2/9)* | 13W/1T/16L *(F1: 18/1/11)* |
| `(d3) d_routed_arbiter_k3` (`--widen-m 3`) | 24/30 | **21W / 2T / 7L** | **1** (`gopro@2372`) | 21W/2T/1L (24) | 22W/2T/6L | 21W / 2T / 7L | 22W / 3T / 5L |
| `(d5) d_routed_arbiter_k5` (`--widen-m 3`) | 24/30 | **22W / 1T / 7L** | **1** (`gopro@2372`) | 22W/1T/1L (24) | 22W/2T/6L | 22W / 2T / 6L | 23W / 3T / 4L |
| `(e) e_oracle` (34 arms) | **27/30** | **25W / 2T / 3L** | 0 | 25W/2T/0L (27) | 26W/1T/3L | 23W / 1T / 6L (6 unsolv) | 25W / 2T / 3L (3 unsolv) |
| **Unsolvable cells (0 passing arms)** | **3/30** | `sweatshirt@508`, `bldg@395`, `wheel-rim@300` | — | — | — | 6/30 | 3/30 |

*\*Fair static comparison (GLM-R8 F1/F7): `(b) b_best_single` is guarded WITH the comparator (`17W/2T/11L`, 22/30), whereas `(c) c_routed_static` runs `--no-arbiter` (no comparator, `19W/2T/9L`, 23/30). Under the same static-mode guards (no comparator), `b_best_single` ALSO scores `19W/2T/9L` (24/30 pass): static routing ties `b_best_single` on like-for-like guards, and static W/T/L depends on the fitter constants (earlier `10W/0T/20L` in RT1v / immutable commit `7d16708` was an artifact of comparator-guarded evaluation + fitter constants; real RT1v `--no-arbiter` was `14W/0T/16L`). Arbiter `k=3` (`21W/2T/7L`, incl. 1 comparator win on `gopro-longboard-clamp@2372`) is insensitive to the tree's fitter constants (GLM-R8 F7). In-sample v1 (34 arms): static `15W/2T/13L` (24/30, 2 compW), `k=3` `21W/2T/7L` (24/30, 1 compW), `k=5` `24W/1T/5L` (25/30, 0 compW), oracle `25W/2T/3L` (27/30).*

**Set v1 guard & pool ablation (all rows with F1 real static, F2 re-scored Blender, F3 unified shape guard, RT2 `--widen-m 3`):**

| Arm (set v1 held-out) | Q1: 29 arms · OLD area guard | Q2: 29 arms · NEW vis guard | Q3: 34 arms · OLD area guard | Q4: 34 arms · NEW vis guard |
|---|---|---|---|---|
| `c_routed_static` | 19W/2T/9L (23/30) | 19W/2T/9L (23/30) | 19W/2T/9L (23/30) | 19W/2T/9L (23/30) |
| `d_routed_arbiter_k3` | 21W/2T/7L (24/30) | 21W/2T/7L (24/30) | 21W/2T/7L (24/30) | 21W/2T/7L (24/30) |
| `d_routed_arbiter_k5` | 22W/2T/6L (24/30) | 22W/2T/6L (24/30) | 22W/1T/7L (24/30) | 22W/1T/7L (24/30) |
| `e_oracle` (unsolvable) | 23W/1T/6L (6 unsolv) | 23W/2T/5L (5 unsolv) | 23W/1T/6L (6 unsolv) | **25W/2T/3L (3 unsolv)** |

- **Why held-out `k=3` stays `21W/2T/7L` (not MP1v's `22W/3T/5L`):** `100%` of v1's oracle unlock (`6 -> 3`: `khr-flight-helmet@947` via `voxel_nostall_decimate`, `crane-sdcc-building@1975` via `multipart_merge`, `ph-portable-generator@300` via `multipart_coverage`) depends on the loosened visible-area guard, and under RT2's capped 1-wave global widening (`--widen-m 3`, 129 total `k=3` runs vs 261 uncapped), all top-9 `global_ranking` arms are QEM variants — so `k=3`/`k=5` stop before reaching those three non-QEM / multipart rescue arms. Adding `multipart_coverage` at leaf3 rank 4 also displaced `qem_open_boundary` from `k=5` on `ph-dead-tree-trunk@1018` (`22W/2T/6L -> 22W/1T/7L`).

## Set v2 Out-of-Family Transfer (`FYM-I3` `--pick rank` Baseline, 34 Arms, Tree Fitted on Set v1 Only)

10 brand-new public models (`data/models_v2.json`, CC0-1.0 / CC-BY-4.0, disjoint from set v1 and absent from all recipes/tree fits) × 3 budgets (25/5/1%, min 300) = 30 cells: 29 old arms + sequential Blender 5.3.0 baseline (`bl_collapse`, `bl_planar`, `bl_voxel`) reused verbatim from `out/router_v2/cells_v2.json`, plus the 5 new MP1/MP1v arms built live (`150` CLI runs, max 2 parallel, `timeout 900`, `prlimit 12GB`; `out/router_v3/cells_v2_34arms.json`, untracked). Tree (`recipes/tree/router_v1.json`) and `b_best_single` (`qem_balanced`) fitted on **set v1 only**.

| Arm (set v2 transfer, 30 cells) | Guard pass | vs Blender (all 30) | Of W: comparator wins | Equal-face `<= 2%` (N) | vs decimate | Before: RT2v (29 arms, old guard) |
|---|---:|---|---:|---|---|---|
| `(a) a_decimate` | 12/30 | 8W / 1T / 21L | 8 | 8W/1T/16L (25) | 0W/12T/18L | 9W / 1T / 20L (13/30) |
| `(b) b_best_single` (`qem_balanced`, v1) | 11/30 | 10W / 0T / 20L* | 0 | 10W/0T/16L (26) | 11W/0T/19L | 10W / 0T / 20L (11/30) |
| `(c) c_routed_static` (real `--no-arbiter`) | 15/30 | **13W / 0T / 17L*** | **2** | 13W/0T/2L (15) | 12W/3T/15L | 10W / 0T / 20L (12/30) |
| `(d3) d_routed_arbiter_k3` (`--widen-m 3`) | **17/30** | **15W / 1T / 14L** | **2** | **15W/1T/1L** (17) | 14W/3T/13L | **15W / 1T / 14L** (17/30) |
| `(d5) d_routed_arbiter_k5` (`--widen-m 3`) | **17/30** | **16W / 0T / 14L** | **2** | **16W/0T/1L** (17) | 15W/2T/13L | **16W / 0T / 14L** (17/30) |
| `(e) e_oracle` (34 arms) | **24/30** | **21W / 0T / 9L** | **1** | 20W/0T/1L (21) | 23W/1T/6L | 18W / 0T / 12L (22/30, 8 unsolv) |
| **Unsolvable cells (0 passing arms)** | **6/30** | `cashreg@300`, `drill@585`, `desk@1724`, `gutter@824/300`, `barrel@300` | — | — | — | 8/30 |

*\*On like-for-like static-mode guards (no comparator), `b_best_single` scores `14W/0T/16L` (15/30 pass), still ahead of `c_routed_static` (`13W/0T/17L`, 15/30 pass, 2 comparator wins on `crane-snakeboard@5920/@1184`). Comparator wins at `k=3`/`k=5` (`--pick rank`): `crane-snakeboard@5920` and `ph-metal-office-desk@345` (`--pick diverse` adds `ph-camera-01@6747` = 3 comparator wins). Sensitivity excluding `bl_voxel` (`--pick rank`): `k=3` `16W/1T/13L`, `k=5` `17W/0T/13L`, oracle `22W/0T/8L`. New-arm set-v2 pass rates: `multipart_coverage` `4/30` (4W), `builtin:game-multipart` `1/30` (0W), `multipart_merge` `1/30` (0W), `thin_shell_tight` `0/30`, `multipart_hull_fallback` `0/30` (6/30 originally timed out at 900 s under pre-RT4 `O(n*F^2)` `part_proxy::convex_hull`; re-run live in `FYM-RT4v` with the fixed hull + `f32`-coplanar dual-disk repair, all 6 finish `rc=0` in `0.09–0.28 s` run / `0.84–1.16 s` scored, `0/6` pass guards, leaving the `21W/0T/9L` oracle unchanged).*

**Set v2 guard & pool ablation (tree fitted on set v1 only):**

| Arm (set v2 transfer) | Q1: 29 arms · OLD area guard | Q2: 29 arms · NEW vis guard | Q3: 34 arms · OLD area guard | Q4: 34 arms · NEW vis guard |
|---|---|---|---|---|
| `a_decimate` | 9W/1T/20L (13/30) | 8W/1T/21L (12/30) | 9W/1T/20L (13/30) | 8W/1T/21L (12/30) |
| `c_routed_static` (real `--no-arbiter`) | 14W/0T/16L (16/30) | 13W/0T/17L (15/30) | 14W/0T/16L (16/30) | 13W/0T/17L (15/30) |
| `d_routed_arbiter_k3` (`--widen-m 3`) | 15W/1T/14L (17/30) | 15W/1T/14L (17/30) | 15W/1T/14L (17/30) | 15W/1T/14L (17/30) |
| `d_routed_arbiter_k5` (`--widen-m 3`) | 16W/0T/14L (17/30) | 16W/0T/14L (17/30) | 16W/0T/14L (17/30) | 16W/0T/14L (17/30) |
| `e_oracle` (unsolvable) | 18W/0T/12L (8 unsolv) | 20W/0T/10L (7 unsolv) | 19W/0T/11L (7 unsolv) | **21W/0T/9L (6 unsolv)** |

**Plain verdict on models the recipes were never tuned on (set v2):**
- **Under `--pick rank` (`FYM-I3` baseline), the arbiter result stays `15W/1T/14L` at `k=3` (`16W/0T/14L` at `k=5`, `17/30` pass; 2 comparator wins); under default `--pick diverse` (`FYM-RT4` / `FYM-RT4v`, see table above), `k=3` rises to `17W/1T/12L` (`21/30` pass, 3 comparator wins, `168` vs `165` arm runs; 1-bit default selection on v2 noted above)** — v1's `21/30` still does **not** hold out-of-family. Under `--pick rank`, neither the 5 new recipes nor the visible-area guard adds a single win to `k=3` or `k=5` because RT2's QEM-only 1-wave widening cap tries only global ranks 1–9 (`qem`/`qem_vis`); when `--pick rank` `k=3`/`k=5` passes guards, it wins `15W/1T/1L` (`k=3`) and `16W/0T/1L` (`k=5`) on equal-face (`<= 2%`) meshes, and beats `b_best_single` and static routing on pass count (`17/30` vs `11/30` comparator-guarded / `15/30` static-guarded).
- **How much of the oracle gain (`18W -> 21W`, unsolvable `8 -> 6`) depends on the loosened area guard:** **2 of the 3 new oracle wins** (`ph-camera-01@300` via `voxel_hi_decimate` and `ph-cashregister-01@496` via `vis_drop_balanced`) require the loosened visible-area lower bound (while the new `area_ratio_visible <= 1.25` upper bound also drops `a_decimate` on `ph-metal-office-desk@300` and `work_tuned` on `ph-metal-office-desk@1724`); **1 of the 3 new oracle wins** (`khr-sunglasses@300` via `multipart_coverage`, `ar=0.907, arv=0.899`) works even under the **old** total-area guard. None of the 3 is reached by capped QEM-only 1-wave widening (`--widen-m 3`).

## `--want quads` (3 Public Models Exercised)

Candidates: `builtin:remesh-quad-dominant`, `builtin:remesh-quad`, `builtin:remesh-quad+flow` (`--set quad.integer_solver=flow`).
- `crane-blub @ 2000` (`rc=0`, 23.9 s): winner `builtin:remesh-quad-dominant` (`93.9%` quads, `mv=0.00061`). `builtin:remesh-quad` was identical. `+flow` hit `100.0%` quads and lower `mv=0.00044`, rejected by `components_out 2 > input 1`.
- `t10k-1483721-gopro-longboard-clamp @ 2500` (`rc=0`, 205.8 s): winner `builtin:remesh-quad-dominant` (collapsed to `884` tris, `44.4%` quads, `mv=0.00301`). `builtin:remesh-quad` was identical. `+flow` hit budget (`2469` tris, `99.8%` quads, `mv=0.00335`), rejected by `watertight lost; boundary_edges 19; components_out 2 > 1`.
- `si-helen-keller-bust @ 2500` (`rc=3`, 49.9 s): **no winner**; all 3 failed `hidden_area_share` + `normal_dev_vis_deg` (`49.2–62.9°`) because builtin `quad.route_a` S1c-closes open thin shells (`+flow` reached `100.0%` quads and lower `mv=0.00528` vs `0.00809` greedy, still failing the same guards).

## CLI-Reported Properties (`FYM-RT2`)

| property | CLI source | where documented |
|---|---|---|
| `crease35_length` (FYM-FIX306) | `fymesher features <in> --mode dihedral --angle 35 --length-per-area` field `feature_length_per_sqrt_area` (crease length / sqrt(area)) | `docs/API.md` CLI block (`fymesher features`) |
| `crease15_share` | `fymesher features <in> --mode dihedral --angle 15` field `feature_edges` / `fymesher info` `topology.edges` (rough / noisy surface; still tessellation-dependent, the current tree does not split on it) | `docs/API.md` |
| `genus` | `fymesher info` `topology.euler`, `components` (closed manifold inputs only, else not measured) | `docs/API.md` `topology_report` (Euler) |

The former `crease35_share` (the share of feature edges, the `Cr35%` column of `docs/BEAT_BLENDER.md` §2) fell as a mesh was subdivided, so one surface landed in two leaves; `crease35_length` does not (both count dihedral `> angle` plus boundary/non-manifold edges). Still missing from the CLI: thin-feature/thin-wall share and open/multi-component genus.

## FYM-R5 / FYM-R5v: consolidation arm for generated meshes (`--consolidate auto`, opt-in; default `off`)

Opt-in (`--consolidate auto`; default `off` after FYM-R5v found `8/24` false fires of `buried_under_main_body` on a
fresh non-generated set) signal-gated extra candidate of family `consolidate`
(`recipes/gallery/generated_consolidate_decimate.json`; quads: `generated_consolidate_quad_noise.json`, Q4 size rule
only) when the input has 2+ components and either one buried under a main body (>= 1 fully hidden component, largest
component >= 0.5 of the area) or all pieces weld into one at 1e-5 x diagonal. Under `--wt-preference banded` (pre-FYM-R7v;
default `--wt-preference` is now `absolute`, below), on such inputs (when the purpose allows `consolidate`), a watertight
passing candidate within `+1.0 dB` (`WT_MAX_LOSS_DB`) of the best passing open candidate overrides non-watertight passing
candidates. Details: `docs/status/FYM-R5-consolidate-arm.md`, `docs/status/FYM-R5v.md`, `docs/API.md`.

## FYM-R6: `--consolidate auto` decides from `fymesher diagnose` (`--consolidate-rule layers`, default rule)

The rule behind `--consolidate auto` is now FYM-DG2's layers rule on `fymesher diagnose`'s `route_signals` (one
`diagnose` call per route): fire iff `inner_parts == 0 AND (double_shell_area_share >= 0.5 OR cavities >= 3)`
(`route.LAYERS_RULES`). `--consolidate-rule r5` selects the FYM-R5 rule above (the paragraph above describes that
rule). `--consolidate on` adds the arm on every input. Whatever the rule, a consolidated candidate that has fewer
closed inner parts than the input (`diagnose` `inner_parts`) is marked `inner_parts_lost` and cannot win. The default
`--consolidate` stays `off` (validated by FYM-R7v: 4/24 false fires on fresh deliberate public multi-part models, with
0.084 dB score margin and 0 failing guards on `crane-inigo-dragon` tris and part-fusing / thin-wall collapse on
`abc-00000050` quads). Measurement (86 pre-registered models): `scripts/router/r6_eval.py`; hostile fixtures:
`scripts/router/r6_fixtures.py` + `scripts/diagnose/dg2_fixtures.py`; numbers in docs/status/FYM-R6.md.

## FYM-R7 / FYM-R7v: `--wt-preference` (default `absolute`) and `--keep-inner-parts` (FYM-K1: now an alias, default keep)

`--wt-preference absolute` (the default since FYM-R7v) makes a guard-passing watertight candidate beat a guard-passing
open one with no dB band whenever the input has no open boundary (`boundary_edges == 0`, including non-manifold inputs
such as `double_shell_00__gen`) or consolidation fired / was forced, and skips demoting open candidates on
non-generated inputs with `boundary_edges > 0` (`verdict: skipped_open_input`) so deliberate openings and open parts are
never sealed or dropped (`0 W / 110 T / 0 L` on R6+R7's 110, `0 W / 40 T / 0 L` on R7v's 40, `0` losses `> 1 dB`, and
`0` cells less watertight under `--consolidate auto`; `wide`: within 3 dB on every route; `banded`: FYM-R5v's +1 dB
fired-only rule). `--keep-inner-parts on` (FYM-R7; FYM-K1 made it the default as `--inner-parts keep` and the alias of it, see below) checks the would-be winner of every arm with
`fymesher diagnose` (input vs candidate `inner_parts`, FYM-R6's `inner_parts_lost`): a candidate that lost closed inner
parts cannot win unless every purpose drops interiors by design (`low_poly`: labelled `interior_dropped_by_design`).
Both pick only among candidates that already ran (`route.select_with_preferences`). Tests: `test_r7_preferences.py`,
`test_r7v_defaults.py`; measurement: `r7_eval.py`, `r7v_fixtures.py`, `r7v_eval.py`; numbers: `docs/status/FYM-R7.md`,
`docs/status/FYM-R7v.md`.

## FYM-K1: `--inner-parts keep|drop` (default keep; it depends on the target)

Owner decision 2026-12-16: deliberate inner parts (closed parts nested inside another part: a lamp's bulb, a bottle's
liquid, screws in a housing) are KEPT by default; `--inner-parts drop` is the aggressive result. Which one applies: the
explicit switch, else the purpose rule file's `inner_parts.policy` (data: `recipes/tree/purpose/static_prop.json` keep,
`low_poly.json` drop by design, card LP_DELETE_HIDDEN; several purposes: keep wins), else keep. `--keep-inner-parts
on|off` is the FYM-R7 alias (on = keep, off = drop). keep: the would-be winner is checked with `fymesher diagnose`
(lazy, as FYM-R7); a candidate keeps them when it keeps >= `INNER_KEEP_ALL_SHARE` = 0.9 of the input's inner-part VOLUME
(`route_signals.inner_part_volume`, not the count). When no guard-passing candidate does, `INNER_PARTS_FALLBACK`
(data): the largest kept share wins (`inner_parts_partially_kept`), else the purpose's best one with a stderr warning
(`inner_parts_lost`); never exit 3 only because of inner parts. `GENERATED_SHELL_RULES` (double-shell area share >= 0.5
or 3+ cavities) is recorded as advisory (`generated_shell.advisory: true` in `route.json`, FYM-K1v conservative
default: nested closed parts stay protected under `keep` and are removed only under `drop`). `--inner-parts drop` from
the switch = the router before K1 (no check, no extra CLI call); a purpose that drops by design checks the winner and
labels it `interior_dropped_by_design`. route.json `inner_parts` = {policy, source (default | purpose | switch), why,
purposes, keep_all_share, input_inner_parts, input_inner_part_components, input_inner_part_volume, generated_shell,
outcome (kept | partially_kept | lost | dropped_by_design | no_inner_parts | not_judged | not_checked), fallback,
checked, seconds, commands}; `winner.inner_parts` = the outcome. Tests: `test_k1_inner_parts.py`; measurement:
`k1_eval.py`, `k1v_eval.py`; numbers: `docs/status/FYM-K1.md`, `docs/status/FYM-K1v.md`.
`scripts/lod/make_lods.py --inner-parts` accepts `keep`, `drop`, a per-LOD comma list (`keep,keep,drop,drop`), or
`drop-from:N` (LOD `N` and higher drop).
