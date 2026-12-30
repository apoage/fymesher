# FYM-X1: Structure-Protected Decimation (v01)

**Lane:** FYM-X1 (Python driving existing `fymesher` CLI; zero Rust changes)  
**Code:** [`scripts/spikes/protect/`](../../scripts/spikes/protect/) (`protect_arm.py`, `detect.py`, `policy.py`, `metrics.py`, `mesh_io.py`, `test_protect.py`)  
**Data & Sheets:** `out/protect_v01/{results.csv,results.json,coverage_summary.json,sheet_*.jpg}` (untracked local output; regenerate with `python scripts/spikes/protect/run_bench.py --out-dir out/protect_v01`, then `render_sheets.py`; needs a built CLI and the spike venv of `scripts/spikes/README.md`)  
**Recipe Tree:** [`recipes/tree/protect_tree.json`](../../recipes/tree/protect_tree.json) (`fymesher.search_tree/1`)

## 1. Blunt Verdict

**Partially on solid ground — strong on partial labelling and structural fidelity, NOT yet a general error win over plain QEM through today's CLI controls.**

- **Partial labelling works dramatically better than whole-term replacement:** S2 (`STRUCTURE_SPIKE_v03.md`) explained **0–7%** of real props via whole-object CSG programs (0.6% on `khr-flight-helmet`). Partial structure detection here labels **36.5–90.9%** of real hard-surface/CAD/multi-part props (`crane-sdcc-building` 90.9%, `ph-rusted-wheel-rim-01` 50.0%, `t10k-1483721-gopro-longboard-clamp` 37.4%, `ph-portable-generator` 37.0%, `khr-flight-helmet` 36.5% = **61x S2**), **70–75%** of noisy synthetic CAD, and **0.0%** on all 3 organic negatives (`stanford-bunny`, `arena-nerdy-bear`, `ph-dead-tree-trunk`), leaving organics bit-identical to plain QEM across all 9 cells.
- **Where protection wins on error (`mean_vis` vs input, ±3% tie band):** `prot_all` is **5 WIN / 16 TIE / 24 LOSE** vs `plain_qem` across 45 cells, **22W / 9T / 14L** vs `bl_collapse` (45 cells), **31W / 2T / 9L** vs `bl_planar` (42 cells), **5W / 6T / 19L** vs `bb_best_single` (`qem_open_boundary`, 30 cells), **3W / 6T / 21L** vs `bb_oracle` (30 cells), and **5W / 8T / 17L** vs `l07_sil_creases` (30 cells).
  - *Genuine unconfounded error wins:* `syn-box-boss-r2 @ 1089` (`1086t vs 1088t`: `prot_all` `mv=0.00113, hv=0.0104, iou=0.976` beats `plain_qem` `0.00122, 0.014, 0.970` and both Blender arms `0.00114/0.00116`; `prot_c` alone hits `0.00106`, -13.1%; `prot_a` hits `0.00112`, -8.4%). Scored against noiseless ground-truth CAD, `prot_a` beats `plain_qem` and `bl_collapse` on `syn-box-boss-r2` at both 5% (`0.00086 vs 0.00094/0.00093`) and 1% (`0.00143 vs 0.00155/0.00146`), and reduces Hausdorff & normal deviation on all 3 noisy synthetic shapes. On `gopro-clamp @ 474`, `prot_a` (`0.000183`) beats `plain_qem` (`0.000187`) and ties `bb_oracle` (`0.00018`).
  - *Confounded stall wins (must disclose):* The other 4 `prot_all` wins (`generator @ 300`, `sdcc @ 1975/395`, `flight-helmet @ 947`) keep 20–38% more triangles (`1169t vs 841t`, `4582t vs 3358t`, `1599t vs 1154t`) because `fymesher decimate --weights` (`main.rs:703-711`) hardcodes `max_normal_turn_deg=60°` and `stall_recovery=false` whereas `game:qem_zero_crease` uses `90°`. They are NOT equal-budget wins.
- **Where protection wins ONLY on structure metrics (paying 1.02–1.60x `mean_vis`):**
  - **Exact bilateral symmetry** (`sym_surf_haus_rel = 0.0000` vs `0.0053–0.0954` on plain/Blender) on 6/7 symmetric models (`wheel-rim`, `gopro-clamp`, `crane-blub`, `syn-box-boss`, `syn-l-extrusion`, `syn-fillet-box`); on `wheel-rim @ 300`, `prot_all` also raises silhouette IoU `0.654 -> 0.709` (vs Blender `0.379`).
  - **Instance topology identity** (`inst_topo_id`: `anthurium 0%->100%`, `flight-helmet 10%->90%`, `generator 7%->21%`) at `1.00–1.02x` `mean_vis` when policy `(e)` runs alone.
  - **Flat-area wasted triangles** on noisy synthetic CAD cut **20–30%** (`syn-box-boss 795->638`, `syn-l-extrusion 441->327`, `syn-fillet-box 549->386`; `prot_a` cuts up to **33.5%**).
  - **Rim regularity & planarity:** `rim_seg_cv` improves on `gopro-clamp` (`0.79->0.67`) and `flight-helmet` (`1.04->0.79`); `generator` planarity improves 4.8x (`0.0773->0.0160`).
- **Where protection loses & why:** (1) **High budgets (25%/5%)** on clean CAD (`gopro @ 11858`: `0.000026 vs 0.000001`) and textured scans (`si-helen-keller-bust` 1.64–2.42x, pedestal flat tris `79->236`), where QEM is already accurate and snapping/locking adds micro-drift or starves the non-planar face; (2) **Policy (d) symmetry seam cost** (`+0.04x` to `+0.35x` `mean_vis`) because Python must `lock` clipped seam vertices so half-decimation stays watertight, preventing seam sliding; (3) **Multi-part hidden interiors at tight budgets** (`flight-helmet @ 947`, `generator @ 1321` 2.76x), where single-mesh QEM lacks visibility culling (`bb_oracle` wins 10x with `decimate_multipart`) and static per-group budgets fragment the QEM heap; (4) **Policies (b)/(c) without native edge-cost multipliers** rely on pre-collapse locks + post-snap, which hurt tight-budget `wheel-rim @ 300` (`1.36x`).
- **Which policy carries the gain:** **Policy (a)** (planar interior collapse + boundary protection) is the safest geometric win (**5W / 25T / 15L** vs plain QEM; best clean-design scores; 20–34% fewer wasted flat tris). **Policy (e)** (re-instancing) delivers 90–100% topology identity at ~0% error cost (`0.98–1.02x`). **Policy (d)** (symmetry) delivers exact `0.0000` symmetry at `1.02–1.35x` cost. **Policies (b)/(c)** need native Rust curve/edge constraints to beat QEM reliably.

## 2. Label Coverage vs S2 Whole-Term Replacement

| Model | Class | Input F | Noisy | Total% | Pl% | Cyl/Co% | Rev% | Fil% | Rep% (G) | Rims | Sym | S2 Whole% |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `crane-sdcc-building` | hard-surface | 39,498 | N | **90.9** | 25.4 | 1.7 | 0.0 | 3.8 | 90.9 (20) | 4 | 1 | — |
| `ph-rusted-wheel-rim-01` | hard-surface | 16,440 | N | **50.0** | 0.5 | 17.8 | 31.7 | 0.0 | 0.0 (0) | 8 | 2 | — |
| `si-helen-keller-bust` | photoscan | 149,999 | N | **42.0** | 42.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 0 | — |
| `t10k-1483721-gopro-clamp` | cad | 47,432 | N | **37.4** | 35.4 | 2.0 | 0.0 | 0.0 | 0.0 (0) | 13 | 2 | 84.4 |
| `ph-portable-generator` | hard-surface | 26,419 | N | **37.0** | 26.6 | 0.4 | 0.0 | 0.0 | 13.9 (15) | 11 | 0 | — |
| `khr-flight-helmet` | multi-part | 94,722 | N | **36.5** | 22.9 | 3.8 | 0.0 | 0.0 | 10.4 (14) | 15 | 0 | 0.6 |
| `arena-trellis-sweatshirt` | organic | 50,802 | Y | **5.3** | 5.3 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 0 | — |
| `ph-anthurium-botany-01` | thin-sheet | 67,152 | Y | **1.7** | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 (1) | 0 | 0 | — |
| `crane-blub` | organic | 14,208 | N | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 1 | — |
| `ph-dead-tree-trunk` | photoscan | 101,802 | N | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 0 | — |
| `syn-box-boss-r2` | syn-cad | 108,864 | Y | **75.0** | 75.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 3 | 1 | 99.6 |
| `syn-l-extrusion-r2` | syn-cad | 60,648 | Y | **75.0** | 75.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 1 | 99.6 |
| `syn-fillet-box-r2` | syn-cad | 86,156 | Y | **70.2** | 70.2 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 3 | 100.0 |
| `stanford-bunny` | organic-neg | 69,451 | N | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 0 | — |
| `arena-nerdy-bear` | organic-neg | 79,516 | N | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 0 | 0 | — |

*(S2 real-prop baseline on `deltic_engine`/`drill_press`/`flight_helmet` was 0.6–6.6%; partial detection unlocks 36–91% coverage on all 5 real hard-surface/CAD props while maintaining 0.0% false positives on organic negatives. Note: tightening noisy cylinder residual to `0.008*diag` dropped the noisy boss wall on `syn-box-boss-r2` to 0% while retaining its 3 rim circles + 7 planes + symmetry.)*

## 3. Policy (a)–(e) Ablation & Arm Comparison at Lowest Budget (1%, min 300t)

| Model (b2) | Plain QEM | `prot_a` | `prot_b` | `prot_c` | `prot_d` | `prot_e` | `prot_all` | `bb_best` | `bb_orac` | `l07` | `bl_col` | `bl_pln` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `generator` (300)* | .02798 | .02992 | .02798 | .02384 | .02798 | .02731 | **.02475*** | .03071 | .01523 | .02968 | .04058 | .03976 |
| `sdcc-bldg` (395)* | .00543 | .00438 | .00543 | .00380 | .00645 | .00540 | **.00312*** | .00474 | .00858 | .00736 | .00578 | .00580 |
| `wheel-rim` (300) | .01317 | .01317 | .01876 | .02400 | .01538 | .01317 | .01788 | .02557 | .01003 | .02136 | .02908 | .02889 |
| `tree-trunk` (1018) | .00050 | .00050 | .00050 | .00050 | .00050 | .00050 | .00050 | .00049 | .00050 | .00048 | .00049 | .00069 |
| `keller-bust` (1500) | .00039 | .00064 | .00039 | .00039 | .00039 | .00039 | .00064 | .00040 | .00040 | .00040 | .00051 | — |
| `crane-blub` (300) | .00147 | .00147 | .00147 | .00147 | .00156 | .00147 | .00156 | .00141 | .00146 | .00149 | .00158 | .00176 |
| `sweatshirt` (508) | .00466 | .00590 | .00466 | .00466 | .00466 | .00466 | .00590 | .00542 | .00368 | .00519 | .00539 | .00600 |
| `anthurium` (672) | .00069 | .00069 | .00069 | .00069 | .00069 | .00069 | .00069 | .00065 | .00065 | .00065 | .00068 | .00074 |
| `flight-hlm` (947)* | .04380 | .03791 | .03729 | .04895 | .04380 | .04312 | **.03597*** | .04058 | .00379 | .04525 | .04276 | .04830 |
| `gopro-clamp` (474) | .00019 | **.00018** | .00020 | .00021 | .00022 | .00019 | .00025 | .00018 | .00018 | .00018 | .00048 | .00059 |
| `syn-box-boss` (1089) | .00122 | .00112 | .00122 | **.00106** | .00135 | .00122 | **.00113** | — | — | — | .00114 | .00116 |
| `syn-l-ext` (606) | .00137 | .00181 | .00137 | .00137 | .00185 | .00137 | .00219 | — | — | — | .00141 | .00138 |
| `syn-fillet` (862) | .00117 | .00128 | .00117 | .00117 | .00129 | .00117 | .00146 | — | — | — | .00109 | .00111 |
| `bunny` (695) | .00144 | .00144 | .00144 | .00144 | .00144 | .00144 | .00144 | — | — | — | .00144 | .00165 |
| `nerdy-bear` (795) | .00142 | .00142 | .00142 | .00142 | .00142 | .00142 | .00142 | — | — | — | .00146 | .00181 |

*\*Stall-confounded multi-part cells (`decimate --weights` 60° turn guard): `generator` 1169t vs 841t, `sdcc` 4582t vs 3358t, `flight-hlm` 1599t vs 1154t. Full 45-cell table (including 25%/5% budgets, `haus_vis`, `sil_iou_min`, `normal_dev_vis_deg`, and clean-design synthetic scores) is in `results.csv` and hand-back.*

## 4. Structure Metrics at Lowest Budget (`plain_qem / prot_all / bl_collapse`)

| Model | `planarity_mean` | `flat_wasted` | `rim_seg_cv` | `sym_haus_rel` | `inst_topo_id` | `crease_straight` |
|---|---|---|---|---|---|---|
| `ph-portable-generator` | .0773 / **.0160** / .0145 | 0 / 0 / 0 | 1.39 / 1.48 / 1.04 | — | .07 / **.21** / .04 | .0111 / .0120 / — |
| `crane-sdcc-building` | .0022 / .0505 / .0019 | 0 / 0 / 0 | 1.49 / 1.69 / 1.34 | .0248 / **.0179** / .0181 | .25 / .17 / .35 | .0100 / **.0092** / .0068 |
| `ph-rusted-wheel-rim-01` | — | 0 / 0 / 0 | 0.54 / 0.62 / 0.49 | .0927 / **.0000** / .0954 | — | — |
| `si-helen-keller-bust` | .0006 / .0006 / .0007 | 79 / 236 / 60 | — | — | — | — |
| `crane-blub` | — | — | — | .0103 / **.0000** / .0105 | — | — |
| `ph-anthurium-botany-01` | — | — | — | — | .00 / **1.00** / .00 | — |
| `khr-flight-helmet` | .0031 / .1053 / .0200 | 0 / 0 / 0 | 1.04 / **.79** / .82 | — | .10 / **.90** / .15 | — |
| `gopro-longboard-clamp` | .0000 / .0001 / .0001 | 0 / 0 / 0 | 0.79 / **.67** / .76 | .0053 / **.0000** / .0083 | — | — |
| `syn-box-boss-r2` | .0011 / .0011 / .0010 | 795 / **638** / 774 | 0.42 / 0.77 / 0.48 | .0097 / **.0000** / .0103 | — | — |
| `syn-l-extrusion-r2` | .0016 / .0027 / .0015 | 441 / **327** / 434 | — | .0161 / **.0000** / .0149 | — | — |
| `syn-fillet-box-r2` | .0012 / .0018 / .0012 | 549 / **386** / 537 | — | .0080 / **.0000** / .0079 | — | — |

*(Clean-design check on noisy synthetic CAD: `prot_a` beats `plain_qem` on `syn-box-boss` at b1 `0.00086 vs 0.00094` & b2 `0.00143 vs 0.00155`, and improves Hausdorff & normal deviation on all 3 shapes (`nd` -0.3° to -1.9°); `prot_all` loses on `syn-l-extrusion`/`syn-fillet-box` vs clean design only because of policy (d) symmetry seam locks.)*

## 5. Rust Controls Needed (Exact `file:line`)

Python emulation hits four walls in today's CLI that require native Rust hooks (all four slots already have scaffolding):

1. **Expose `max_normal_turn_deg`, `stall_recovery`, `locked`, `face_weights` across CLI & router:** `DecimateParams` already has `face_weights` (`crates/fymesher-core/src/decimate.rs:47`), `locked` (`decimate.rs:50`), and `stall_recovery` (`decimate.rs:53-60`), but `decimate --weights` (`crates/fymesher-cli/src/main.rs:680-711`) uses `..Default::default()` (`max_normal_turn_deg=60.0`, `stall_recovery=false`), causing premature stalls on multi-part assets, and `QemParams` (`crates/fymesher-core/src/modules/decimate.rs:28-41`), `DecimateQemVis` (`modules/decimate_vis.rs:244-256`), and `DecimateQemMultipart` (`modules/decimate_multipart.rs:149-154`) cannot bind external locks/weights.
2. **Decoupled crease-plane weights & per-edge collapse cost multipliers:** `decimate.rs:341-348` scales boundary/crease constraint planes by `face_weights[f]` (`(p.crease_weight * len2) * wf`), so lowering planar face weights weakens adjacent creases/corners. Decouple crease weights at `decimate.rs:341-366` and add `edge_cost_scale: Option<HashMap<(u32, u32), f64>>` applied in `place()` (`decimate.rs:416`) and `place_cands()` (`decimate.rs:756-761`) so axial cylinder edges and planar interior edges collapse first without locking boundary vertices or distorting quadrics.
3. **Curve- and primitive-constrained vertex placement:** `crates/fymesher-core/src/asset.rs:510-515` already reserves `AnalysisKind::{Curves, Structure, Relations}`. Bind per-vertex constraint manifolds (plane proxy, plane-plane line, 3-plane corner, cylinder/revolve ring, symmetry plane) in `place()` (`decimate.rs:386-418`) and `place_cands()` (`decimate.rs:730-762`) so candidate optima project onto their constraint before evaluating `qq.eval(o)` and `cos_turn` — replacing post-hoc snapping and eliminating frozen symmetry seams.
4. **Instance-aware multipart decimation:** In `crates/fymesher-core/src/multipart.rs:1055-1100` (`decimate_multipart`), accept optional `Analysis::Relations` (slot in `modules/decimate_multipart.rs:149-154`) to group congruent components into one `CompWork` prototype, budget it by visible group area in `allocate_budgets` (`multipart.rs:1056`), and rigid/mirror-clone `CompDone.mesh` across copies — unifying `inst_topo_id = 1.0` with visibility culling and zero QEM heap fragmentation.

## 6. Prior Art & Recipe Tree Placement

- **Prior art:** Salinas, Lafarge & Alliez (CGF 2015, *Structure-Aware Mesh Decimation*, abstract/summary read) couple planar proxies + proxy-intersection lines/corners directly into QEM placement — exactly the missing control #3 above. Garland & Heckbert (SIGGRAPH 1997, implemented/read in `decimate.rs:335-366`) add perpendicular boundary/crease constraint planes to vertex quadrics, which `decimate.rs` already does (modulo `face_weights` coupling). Hoppe (1999) / Cohen-Steiner et al. (VSA, 2004; referenced in `docs/PAPERS.md`) motivate feature-preserving quadrics and planar proxy approximation.
- **Place in recipe tree ([`recipes/tree/protect_tree.json`](../../recipes/tree/protect_tree.json)):** Sits *between* S2 whole-object structure replacement (synthetic/100%-explained CAD at `<= 0.25%` budget) and plain/visibility QEM (`qem_zero_crease`, `decimate_multipart`). Gate strictly on `budget_ratio <= 0.05`: route organic/scan (`total_labeled_share < 0.10`, no repeats) straight to plain/vis QEM; route multi-part hidden interiors (`hidden_area_share >= 0.20`) to `decimate_multipart` + future instance-aware `(e)`; apply `(a)` planar interior collapse on noisy CAD / flat-heavy hard-surface at `<= 5%`; apply `(d)` symmetry and `(e)` re-instancing opt-in when exact symmetry or identical instance topology is required.

## 7. Smallest Next Lane

**`FYM-X2` (Rust, ~350 LOC):** Wire controls #1, #2, and #4 first (`DecimateWeightsFile` turn/stall parity at `main.rs:703-711`, decoupled crease weight + `edge_cost_scale` at `decimate.rs:341-418`, and `Analysis::Relations` prototype cloning in `multipart.rs:1055-1100`), then re-run this exact 15-model x 3-budget Python suite to test whether removing the 60° stall confound and hard locks turns `(a)+(b)+(e)` into clean equal-budget error + structure wins.

## 8. Native Controls (`protect_arm_v2.py`) Re-Measurement at Equal Parameters (re-measured at equal parameters, review R5)

**Data:** `out/protect_v03/{results.csv,results.json,summary.json}` (untracked local output; regenerate with `python scripts/spikes/protect/run_bench.py --out-dir out/protect_v03` using the `protect_arm_v2.py` arm as described below) (15 models x 3 budgets = 45 cells; stored Blender `bl_collapse` / `bl_planar` carried over unchanged from `out/protect_v02/results.json`).

Review R5 finding `e-1` noted that `scripts/spikes/protect/protect_arm_v2.py` switched engines by the byte size of `controls.json` (`> 900 KB` -> `fymesher decimate --controls`, `max_normal_turn_deg=60°`; else `decimate.qem` module with `max_normal_turn_deg=90°`), so 9 of 45 cells (the 3 noisy CAD models `syn-*-r2`) ran under a different turn guard than `plain_qem` (which used `90°`), while `v1_weights` mixed `90°` fallbacks with `60°` `--weights` runs (`crease_weight=0.8`).

**Equal-parameter fix (`FYM-T37v`):** Removed the size-based engine switch in `scripts/spikes/protect/protect_arm_v2.py` (default `engine="cli"`, fixed `run.json` `controls_report` parsing for explicit `qem90`) and added `PolicyConfig.use_cli_plain` in `policy.py`. Every fresh arm (`plain_qem`, `v1_weights`, `prot_v2`) on all 45 cells ran `fymesher decimate` with identical decimator parameters: **`crease_deg=60.0`, `crease_weight=0.5`, `max_normal_turn_deg=60.0`, `min_angle_deg=0.0`, `stall_recovery=false`**.

### 8.1 Win / Tie / Loss Summary (±3% tie band; re-measured at equal parameters, review R5)

| Comparison | Scope | `mean_vis` (W/T/L) | `haus_vis` (W/T/L) | `sil_iou_min` (W/T/L) | N |
|---|---|---:|---:|---:|---:|
| **`prot_v2` vs `plain_qem`** | All 45 cells | **7 / 25 / 13** | **9 / 24 / 12** | **5 / 39 / 1** | 45 |
| **`prot_v2` vs `plain_qem`** | Equal-count (`\|da-db\| <= max(2, 2%)`) | **2 / 25 / 12** | **4 / 24 / 11** | **0 / 39 / 0** | 39 |
| **`prot_v2` vs `v1_weights`** | All 45 cells | **25 / 16 / 4** | **28 / 13 / 4** | **5 / 40 / 0** | 45 |
| **`prot_v2` vs `v1_weights`** | Equal-count | **19 / 16 / 4** | **22 / 13 / 4** | **1 / 38 / 0** | 39 |
| `v1_weights` vs `plain_qem` | All 45 cells | 5 / 18 / 22 | 7 / 15 / 23 | 5 / 38 / 2 | 45 |
| `v1_weights` vs `plain_qem` | Equal-count | 3 / 16 / 21 | 4 / 14 / 22 | 1 / 38 / 1 | 40 |
| `prot_v2` vs `bl_collapse` (stored) | All 45 cells | 30 / 7 / 8 | 21 / 4 / 20 | 6 / 37 / 2 | 45 |
| `prot_v2` vs `bl_planar` (stored) | All 42 cells | 34 / 2 / 6 | 28 / 3 / 11 | 14 / 26 / 2 | 42 |

**Honest reading:**
- **Organic/photoscan/thin-sheet passthrough:** **21/45 cells** (all 7 unstructured models: `arena-nerdy-bear`, `arena-trellis-sweatshirt`, `crane-blub`, `ph-anthurium-botany-01`, `ph-dead-tree-trunk`, `si-helen-keller-bust`, `stanford-bunny`) pass through at exact `1.00x` (`0` regressions on `si-helen-keller-bust` / `sweatshirt`, fixing X1's pedestal regression).
- **`v2` decisively beats `v1_weights`** at equal parameters (**25W/16T/4L** all, **19W/16T/4L** equal-count on `mean_vis`; **28W/13T/4L** on `haus_vis`) and beats stored Blender baselines (**30W/7T/8L** vs `bl_collapse`, **34W/2T/6L** vs `bl_planar`).
- **vs `plain_qem` on `mean_vis`:** **5 of the 7 wins are unequal-count stall cells** (both `plain_qem` and `v2` hit the `60°` turn guard and stall above budget, with `v2` retaining +3.2% to +18.1% more triangles on `crane-sdcc-building` b1 `4482t vs 4070t` & b2 `4202t vs 4070t`, `khr-flight-helmet` b2 `1829t vs 1644t`, `ph-portable-generator` b2 `1245t vs 1054t`, `ph-rusted-wheel-rim-01` b2 `370t vs 332t`; on `ph-portable-generator` b1 `1514t vs 1321t` `v2` stalls and loses `2.27x`). On the 39 equal-count cells, `v2` has **2 wins / 25 ties / 12 losses** (`mean_vis`) and **4 wins / 24 ties / 11 losses** (`haus_vis`): both equal-count `mean_vis` wins are on `syn-l-extrusion-r2` (`3032t/3032t` `0.00069 vs 0.00072` = `0.96x`; `606t/606t` `0.00110 vs 0.00137` = `0.80x`).
- **Structure metrics (`prot_v2` vs `plain_qem`, all applicable cells, ±3% band):** `planarity_mean_rel` **12W / 11T / 5L** (N=28), `flat_tris_wasted` **9W / 14T / 7L** (N=30; cuts wasted flat tris on `syn-l-extrusion-r2` b2 `432->328`, `syn-fillet-box-r2` b2 `553->440`, `syn-box-boss-r2` b2 `789->754`, with `79->79` unchanged on `si-helen-keller-bust`), `rim_seg_cv` **10W / 5T / 3L** (N=18; `wheel-rim` b2 `0.89->0.51`, `generator` b2 `1.35->1.02`, `gopro-clamp` b2 `0.79->0.76`), `rim_intact_share` **5W / 12T / 1L** (N=18), `crease_straight_p95_rel` **3W / 2T / 3L** (N=8).

### 8.2 Full 45-Cell Table (actual face counts, `mean_vis`, `haus_vis`, `sil_iou_min`; re-measured at equal parameters, review R5)

| Model | Budget | `plain_qem` (t / mv / hv / iou) | `v1_weights` (t / mv / hv / iou) | `prot_v2` (t / mv / hv / iou) | `bl_collapse` (t / mv) | `bl_planar` (t / mv) | `v2/pl` | Eq |
|---|---:|---|---|---|---|---|---:|:---:|
| `arena-nerdy-bear` | 19879 | 19878 / .00008 / .0011 / .999 | 19878 / .00008 / .0011 / .999 | 19878 / .00008 / .0011 / .999 | 19878 / .00009 | 19878 / .00012 | 1.00x | Y |
| `arena-nerdy-bear` | 3976 | 3976 / .00032 / .0039 / .994 | 3976 / .00032 / .0039 / .994 | 3976 / .00032 / .0039 / .994 | 3976 / .00034 | 3976 / .00041 | 1.00x | Y |
| `arena-nerdy-bear` | 795 | 794 / .00145 / .0114 / .974 | 794 / .00145 / .0114 / .974 | 794 / .00145 / .0114 / .974 | 794 / .00146 | 794 / .00181 | 1.00x | Y |
| `arena-trellis-sweatshirt` | 12700 | 12700 / .00018 / .0025 / .998 | 12700 / .00019 / .0025 / .998 | 12700 / .00018 / .0025 / .998 | 12700 / .00024 | 12928 / .00218 | 1.00x | Y |
| `arena-trellis-sweatshirt` | 2540 | 2540 / .00091 / .0101 / .988 | 2540 / .00093 / .0101 / .989 | 2540 / .00091 / .0101 / .988 | 2540 / .00113 | 2535 / .00330 | 1.00x | Y |
| `arena-trellis-sweatshirt` | 508 | 508 / .00497 / .0481 / .914 | 508 / .00500 / .0499 / .923 | 508 / .00497 / .0481 / .914 | 508 / .00539 | 508 / .00600 | 1.00x | Y |
| `crane-blub` | 3552 | 3552 / .00012 / .0009 / .997 | 3552 / .00012 / .0017 / .997 | 3552 / .00012 / .0009 / .997 | 3552 / .00013 | 3532 / .00129 | 1.00x | Y |
| `crane-blub` | 710 | 710 / .00061 / .0058 / .988 | 710 / .00064 / .0097 / .984 | 710 / .00061 / .0058 / .988 | 710 / .00068 | 710 / .00570 | 1.00x | Y |
| `crane-blub` | 300 | 300 / .00147 / .0122 / .972 | 300 / .00155 / .0116 / .967 | 300 / .00147 / .0122 / .972 | 300 / .00158 | 300 / .00176 | 1.00x | Y |
| `crane-sdcc-building` | 9874 | 9873 / .00002 / .0012 / .988 | 9874 / .00015 / .0095 / .954 | 9873 / .00002 / .0014 / .988 | 9825 / .00293 | 9830 / .00288 | 1.06x | Y |
| `crane-sdcc-building` | 1975 | 4070 / .00530 / .0321 / .357 | 4952 / .00318 / .0242 / .532 | 4482 / .00118 / .0101 / .535 | 2110 / .00764 | 2119 / .00730 | 0.22x | N |
| `crane-sdcc-building` | 395 | 4070 / .00530 / .0321 / .357 | 4784 / .00319 / .0242 / .532 | 4202 / .00192 / .0195 / .534 | 2577 / .00578 | 2231 / .00580 | 0.36x | N |
| `khr-flight-helmet` | 23680 | 23679 / .00005 / .0018 / .998 | 23680 / .00006 / .0024 / .998 | 23679 / .00006 / .0019 / .998 | 23680 / .00013 | 23677 / .00211 | 1.04x | Y |
| `khr-flight-helmet` | 4736 | 4736 / .00052 / .0084 / .983 | 4736 / .00050 / .0094 / .985 | 4736 / .00057 / .0091 / .983 | 4729 / .00094 | 4728 / .00317 | 1.08x | Y |
| `khr-flight-helmet` | 947 | 1644 / .04725 / .2672 / .343 | 1611 / .03755 / .1815 / .431 | 1829 / .00716 / .0650 / .745 | 1102 / .04276 | 1074 / .04830 | 0.15x | N |
| `ph-anthurium-botany-01` | 16788 | 16787 / .00005 / .0012 / .990 | 16788 / .00005 / .0012 / .990 | 16787 / .00005 / .0012 / .990 | 16788 / .00007 | 17054 / .00063 | 1.00x | Y |
| `ph-anthurium-botany-01` | 3358 | 3358 / .00023 / .0053 / .955 | 3357 / .00023 / .0053 / .955 | 3358 / .00023 / .0053 / .955 | 3358 / .00025 | 3350 / .00119 | 1.00x | Y |
| `ph-anthurium-botany-01` | 672 | 672 / .00072 / .0143 / .845 | 671 / .00072 / .0209 / .846 | 672 / .00072 / .0143 / .845 | 672 / .00068 | 672 / .00074 | 1.00x | Y |
| `ph-dead-tree-trunk` | 25450 | 25450 / .00004 / .0006 / .998 | 25450 / .00004 / .0006 / .998 | 25450 / .00004 / .0006 / .998 | 25450 / .00004 | 25693 / .00049 | 1.00x | Y |
| `ph-dead-tree-trunk` | 5090 | 5090 / .00016 / .0024 / .992 | 5090 / .00016 / .0024 / .992 | 5090 / .00016 / .0024 / .992 | 5090 / .00016 | 5078 / .00089 | 1.00x | Y |
| `ph-dead-tree-trunk` | 1018 | 1018 / .00051 / .0060 / .975 | 1018 / .00051 / .0060 / .975 | 1018 / .00051 / .0060 / .975 | 1018 / .00049 | 1018 / .00069 | 1.00x | Y |
| `ph-portable-generator` | 6605 | 6605 / .00024 / .0059 / .994 | 6605 / .00030 / .0093 / .991 | 6604 / .00029 / .0077 / .991 | 6603 / .00076 | 6598 / .00264 | 1.22x | Y |
| `ph-portable-generator` | 1321 | 1321 / .00498 / .0481 / .905 | 1369 / .02683 / .1995 / .657 | 1514 / .01130 / .1143 / .802 | 1306 / .00408 | 1304 / .00618 | 2.27x | N |
| `ph-portable-generator` | 300 | 1054 / .02938 / .2034 / .554 | 1149 / .02921 / .1995 / .641 | 1245 / .02112 / .1815 / .684 | 463 / .04058 | 466 / .03976 | 0.72x | N |
| `ph-rusted-wheel-rim-01` | 4110 | 4110 / .00026 / .0050 / .992 | 4108 / .00026 / .0033 / .992 | 4110 / .00030 / .0042 / .989 | 4110 / .00127 | 4170 / .00256 | 1.18x | Y |
| `ph-rusted-wheel-rim-01` | 822 | 822 / .00158 / .0128 / .935 | 822 / .00170 / .0442 / .930 | 822 / .00193 / .0242 / .923 | 822 / .00241 | 822 / .00470 | 1.23x | Y |
| `ph-rusted-wheel-rim-01` | 300 | 332 / .02224 / .1295 / .565 | 346 / .02168 / .1238 / .635 | 370 / .00902 / .0722 / .847 | 302 / .02908 | 304 / .02889 | 0.41x | N |
| `si-helen-keller-bust` | 37500 | 37499 / .00003 / .0007 / .999 | 37499 / .00007 / .0008 / .999 | 37499 / .00003 / .0007 / .999 | 37500 / .00004 | - / - | 1.00x | Y |
| `si-helen-keller-bust` | 7500 | 7499 / .00011 / .0022 / .997 | 7500 / .00027 / .0035 / .996 | 7499 / .00011 / .0022 / .997 | 7499 / .00014 | - / - | 1.00x | Y |
| `si-helen-keller-bust` | 1500 | 1499 / .00040 / .0074 / .991 | 1499 / .00064 / .0085 / .989 | 1499 / .00040 / .0074 / .991 | 1500 / .00051 | - / - | 1.00x | Y |
| `stanford-bunny` | 17363 | 17362 / .00009 / .0011 / .999 | 17362 / .00009 / .0011 / .999 | 17362 / .00009 / .0011 / .999 | 17362 / .00009 | 17362 / .00011 | 1.00x | Y |
| `stanford-bunny` | 3473 | 3473 / .00034 / .0036 / .995 | 3473 / .00034 / .0036 / .995 | 3473 / .00034 / .0036 / .995 | 3473 / .00035 | 3472 / .00040 | 1.00x | Y |
| `stanford-bunny` | 695 | 695 / .00145 / .0177 / .980 | 695 / .00145 / .0177 / .980 | 695 / .00145 / .0177 / .980 | 695 / .00144 | 694 / .00165 | 1.00x | Y |
| `syn-box-boss-r2` | 27216 | 27216 / .00042 / .0034 / .994 | 27215 / .00066 / .0065 / .992 | 27216 / .00045 / .0043 / .993 | 27216 / .00042 | 27214 / .00042 | 1.08x | Y |
| `syn-box-boss-r2` | 5443 | 5442 / .00065 / .0055 / .983 | 5442 / .00077 / .0073 / .983 | 5442 / .00067 / .0076 / .983 | 5442 / .00065 | 5442 / .00065 | 1.02x | Y |
| `syn-box-boss-r2` | 1089 | 1088 / .00125 / .0154 / .970 | 1086 / .00117 / .0119 / .975 | 1088 / .00150 / .0189 / .964 | 1088 / .00114 | 1088 / .00116 | 1.19x | Y |
| `syn-fillet-box-r2` | 21539 | 21538 / .00042 / .0033 / .996 | 21536 / .00071 / .0067 / .993 | 21538 / .00046 / .0043 / .995 | 21538 / .00043 | 21538 / .00043 | 1.10x | Y |
| `syn-fillet-box-r2` | 4308 | 4308 / .00065 / .0054 / .989 | 4306 / .00083 / .0062 / .988 | 4308 / .00066 / .0057 / .990 | 4308 / .00065 | 4308 / .00065 | 1.01x | Y |
| `syn-fillet-box-r2` | 862 | 862 / .00117 / .0108 / .982 | 860 / .00142 / .0122 / .980 | 862 / .00114 / .0106 / .980 | 862 / .00109 | 862 / .00111 | 0.98x | Y |
| `syn-l-extrusion-r2` | 15162 | 15162 / .00042 / .0037 / .995 | 15161 / .00100 / .0098 / .987 | 15162 / .00046 / .0044 / .996 | 15162 / .00043 | 15160 / .00043 | 1.09x | Y |
| `syn-l-extrusion-r2` | 3032 | 3032 / .00072 / .0070 / .987 | 3030 / .00115 / .0097 / .984 | **3032 / .00069 / .0060 / .990** | 3032 / .00071 | 3032 / .00071 | **0.96x** | Y |
| `syn-l-extrusion-r2` | 606 | 606 / .00137 / .0138 / .977 | 606 / .00199 / .0138 / .972 | **606 / .00110 / .0119 / .978** | 606 / .00141 | 606 / .00138 | **0.80x** | Y |
| `t10k-1483721-gopro-longboard-clamp` | 11858 | 11858 / .00000 / .0001 / 1.000 | 11856 / .00003 / .0018 / 1.000 | 11858 / .00000 / .0001 / 1.000 | 11858 / .00001 | 12034 / .00008 | 1.00x | Y |
| `t10k-1483721-gopro-longboard-clamp` | 2372 | 2372 / .00002 / .0007 / .999 | 2372 / .00004 / .0019 / .999 | 2372 / .00002 / .0007 / .999 | 2372 / .00005 | 2372 / .00049 | 1.06x | Y |
| `t10k-1483721-gopro-longboard-clamp` | 474 | 474 / .00019 / .0054 / .988 | 472 / .00024 / .0103 / .982 | 474 / .00022 / .0057 / .988 | 474 / .00048 | 474 / .00059 | 1.15x | Y |
