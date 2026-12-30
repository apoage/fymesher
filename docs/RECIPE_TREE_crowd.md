# Crowd Recipe Tree (`GLM-C1`)

3,826 unread lines of crowdsourced practitioner research (three FYM-R3 research lanes, 456 archived source URLs) turned into cards and placed into one search tree alongside the spec/longshot trees. **No benchmarking was done in this lane** (another lane benchmarks): every crowd card here is `untested` (recipe smoke-validated exit 0 only) or `blocked(needs X)`.

Sources: `review FYM-R3a-recipes-budgets-lods` (52 cards), `FYM-R3b-recipes-tool-pipelines.md` (71), `FYM-R3c-recipes-topology-rules.md` (51). Data: `recipes/tree/crowd_tree.json` (tree, schema `fymesher.search_tree/1`), `recipes/tree/budgets_crowd.json` (budget tables + rules), `recipes/crowd/*.json` (7 runnable recipes).

## 1. Counts

| bucket | count | where |
|---|---:|---|
| cards extracted (dedup across 3 files, ids A01–A52 / B01–B71 / C01–C51) | 174 | crowd_tree.json `dropped_duplicates` lists every one |
| placed in tree | 23 | 7 recipes + 2 runnable-now + 14 blocked |
| RUNNABLE-WITH-PARAMS (recipe written, `fymesher run` exit 0) | 7 | `recipes/crowd/{B17,B49,B71,C09,C26,C39,C40}.json` |
| RUNNABLE-NOW (named builtin implements it) | 2 | B69 (`builtin:decimate`), C32 (`builtin:decimate` + `clean.t210`) |
| BLOCKED | 14 | see §4 |
| NOT-A-RECIPE → budget tables | 15 entries | `budgets_crowd.json` `entries` + `switch_rules` |
| NOT-A-RECIPE → rule of thumb / engine knob | 38 | `budgets_crowd.json` `rules[]` |
| dropped duplicates (dup of spec_tree R / longshot_tree L cards, or cross-file dup) | 98 | each records which card it duplicates |

Validation runs (all exit 0, one JSON `run.json` + outputs): B49, C39, C09 on the synthetic hard-surface assembly `angle_bracket_holes_01__clean.glb`; C40 on the thin-sheet `folded_sheet_00__clean.glb`; C26, B71, B17 on the public scan `stanford-bunny.obj` (~69k tris). C26 hit its 1,000-face budget exactly (the 69:1 extreme reduction shards the open scan into 68 components — the card's own warning, see §3). One fix during validation: a quad-route recipe must save with `what: "artefact:quad_lod_dir"`, `writer: "quad.lod_dir"` (B17), not the triangle `out.glb` save.

## 2. The 15 cards most likely to help our weak spots

Weak spots: multi-part hard-surface props at 1–2 % budgets, thin sheets, open scans.

| # | card | what it adds | status |
|---|---|---|---|
| 1 | **C39** conservative hidden-interior cull on LOD0 before reducing (shipped case −58 % verts, zero visual change) | recipe: `analysis.visibility` → `cull.hidden_components(min_vis_area_share=0.05, keep_largest=1)` → QEM; frees budget that interior shells waste at 1–2 % | untested (exit 0) |
| 2 | **B49** component-imbalance gate: never unweighted global QEM ≤ 10 % when component sizes vary > 10x | recipe: `decimate.qem_multipart(min_component_tris=64, keep_largest=1)` — the per-component floors our 1 % cells stall without | untested (exit 0) |
| 3 | **C26** extreme ~70:1 reduction: pre-weld narrow gaps, then guards OFF (crease_deg 80, weight 1, no turn/min-angle guards) | recipe validated on bunny at 69:1; hits exact budget where guarded QEM stalls | untested (exit 0) |
| 4 | **B71** sliver gate: min angle < 5° or aspect > 40 → isotropic remesh (3 passes, 30°) before decimating | recipe; thin sheets and CAD tessellations are exactly this input | untested (exit 0) |
| 5 | **C40** camera-locked assets: hemisphere visibility **weights** (cone z, 90°) not hard culling — undersides that shadows see keep surface | recipe = new parameterization of `qem_vis` (cone views); L18 is the sphere variant | untested (exit 0) |
| 6 | **B17** close holes + pre-decimate (route A `predecimate=100000`) before quad remesh — direct huge→tiny punches holes | recipe; targets the quad >6k-tris timeout/stall gap (spec ranked gap #3) | untested (exit 0) |
| 7 | **C09** sculpted smooth hard-surface: rebuild a snapped low-poly cage (remesh) instead of heavy collapse | recipe `clean.t210` → `remesh.tri`; card's manual cage/bevel/bake tail stays blocked | untested (exit 0) |
| 8 | **B69** regime split: single-shot QEM for clean ≤ 2M tris, staged ~50 % steps only for raw noisy 50M+ scans | `builtin:decimate` is the clean arm; staged arm == tested spec R20 | untested |
| 9 | **C32** craggy rocks: crease-preserving decimation (crease_deg 60, weight 100) over quad remesh + post repair | `builtin:decimate` params + `clean.t210` | untested |
| 10 | **C36** when decimation folds scan LODs, rebuild each LOD from the dense point cloud (Poisson) instead | blocked: needs `poisson_reconstruction` + point-cloud IO | blocked |
| 11 | **C11** CAD/arch panels: weld 1e-5 → planar dissolve 1–5° → delimit material/seam/sharp/UV → re-triangulate | blocked: needs n-gon planar dissolve (spec R16 verdict FAILED without it) | blocked |
| 12 | **C14** props with handles (genus > 0): topology-preserving QEM (lock Euler characteristic) | blocked: our QEM has no preserve-topology switch | blocked |
| 13 | **C01** bent pipes: weld only inner-bend rings, keep outer silhouette rings → −35–40 % tris without faceting | blocked: needs edge-loop/curvature-signed ring selection | blocked |
| 14 | **B65** stitch/average normals across shared open borders after independent LOD reduction (modular kits, terrain tiles) | blocked: needs normal-attribute IO (R10's border *lock* is tested and HELD; the normal stitch is the untested half) | blocked |
| 15 | **C18** character LODs: derive vertex importance from the bone hierarchy (10x weight, > 0.8 hard locks on head/hands) | blocked: needs skin-weight/bone IO | blocked |

## 3. Contradictions found (also in `budgets_crowd.json` `disagreements`)

1. **Fixed-ratio ladders vs error-driven reduction.** Engine presets (A01–A03, A13, A22, A23: 50 %/step, [50,25,10] %) vs Simplygon 2026 + A11/C41 ("never ratio; max-deviation = sphere diameter / on-screen px"). Our R04 verdict (PARTIAL) already sides with error-driven but we lack the error stop — the crowd ratio numbers land in `budgets_crowd.json` as caps, not as routing.
2. **One smoothing group vs hard edges (C06 vs C50).** Star-Citizen-style mid-poly (1-segment chamfers + ONE smoothing group) vs "never one smoothing group even with MikkTSpace". Reconciler: C50's failure mode needs *zero* chamfers; C06 assumes they exist.
3. **Voxel wrap vs voxel resample cost (A51).** Kitbash voxel wrap is our tested far-LOD winner, but Nanite's SDF resample of a 2M-tri bust needed 13M voxels = **6x the source data** with worse fidelity: voxel wrap is for dirty/hidden-interior far proxies, never sharp hero detail.
4. **Hard cull vs soft weights on undersides (C39 vs C40).** Delete 100 % occluded interior on LOD0 (ConservativeMode) vs never hard-cull what shadows/reflections see. Budget- and camera-dependent; both parameterizations are now in `recipes/crowd/` to be tested against each other.
5. **Hair-card budget units.** MetaHuman specs count *vertices*; UE5 Hair Card Generator and C31 count *triangles* (already flagged in `budgets.json`).
6. **Era drift.** B68: 2016-era mobile budgets (300–1,500 tris) still circulate; modern standalone-XR heroes run 10k–30k. Crowd budget bands are era-tagged per entry.
7. **Cross-file duplicate pressure.** 98 of 174 crowd cards duplicate spec/longshot cards (the R3 lanes mined the same canonical sources: UE LOD presets, meshoptimizer trio, ZBrush/Houdini/MeshLab knobs, billboard/impostor far LODs, hair ladders). Every drop is recorded with the card it duplicates — the crowd lane's value is the **delta** (numbers, settings, failure lore), preserved verbatim in evidence.

## 4. What is blocked on what (14 placed + notable dropped)

| missing block | cards |
|---|---|
| normal/UV attribute IO (load/save) | C08 (seams at hard edges + island straightening), B65 (border normal stitch), B66 (foliage-card normals from a dome) — also reason A19 (atlas/chart aggregation) was dropped into the bake gap |
| skin-weight / bone IO | C17 (quad-strip reduction preserving skinning; its quad-LOD-chain half IS runnable: `builtin:quad-all`), C18 (bone-derived importance) |
| vertex-color IO | C19 (painted importance weights, 10x multiplier) |
| n-gon planar dissolve module (5°, delimit sharp/seam/material/UV) | C11, B26 (planar-quadric QEM weight) — spec R16 tested FAILED without it |
| NURBS/B-Rep tessellation (chord/sag tolerance) | C38 (sag = min(max_sag, bbox·ratio) per part) |
| Poisson / surface reconstruction + point-cloud IO | C36 |
| primitive fitting (cylinder proxy) + bake | C05 (shared 8–12-sided cylinder proxy at distance) |
| edge-loop / curvature-signed ring selection | C01 (bent-pipe inner-bend welds) |
| topology-preserving collapse switch | C14 |
| cross-asset co-reduction (matching seams across interchangeable parts) | C20 |
| per-face adjacency-ring hidden cull (finer than component cull) | C39's ConservativeMode analogue — component-level cull is the safe approximation used in the recipe |
| sliver share as a router property (gate input) | B71's gate — the recipe runs unconditionally; a `metric.quality`-derived gate would skip the remesh on clean inputs |
| screen-px / max-deviation stop in QEM | the whole error-driven family (A11/C41; spec ranked gap #1) |
| impostor/billboard bakers | all dropped billboard-family cards (A17/A18/B40–B42/C29/C30; spec ranked gap #5) |

## 5. Files this lane touches

- `recipes/crowd/{B17,B49,C09,C26,B71,C39,C40}.json` — router recipes, `fymesher run`-validated exit 0 (12 GB cap, 900 s kill timeout, nice 10).
- `recipes/tree/crowd_tree.json` — schema `fymesher.search_tree/1`; 23 candidates under measurable-property nodes; `dropped_duplicates[]` accounts for all 174 cards.
- `recipes/tree/budgets_crowd.json` — 15 numeric entries (UEFN, MSFS 7-tier, glTF MSFT_lod, VRChat, Fortnite per-class, Roblox cap, vegetation ladder, CAD ladder, texel-density tiers, terrain VDPM, AAA characters, mobile 2026, hair cards, FPS viewmodel, bake-source ceiling) + 3 screen-switch rules + 38 rule cards + 6 disagreements.
- `docs/RECIPE_TREE_crowd.md` — this file.

Not done here (by design): benchmarking any crowd recipe against baselines (the benching lane owns that); pytest `test_refresh_facts.py` (needs the cargo lease); no edits to spec/longshot/search trees.
