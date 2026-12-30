# FYM-TQ2: Topology Score v1.1 & Out-of-Sample Selection-Rule Test

> **REVIEW R3 (2026-12-11): Not usable for selection until the review R3 findings B1-B3, B5, B6 are fixed.** v1.1 imports the ridge quadric fit unchanged and builds on the B1/B2 code paths. Evidence: score and search measurements repeated in review R3.

> **Frozen v1.1 definition** committed **before** candidate scoring at **`153d32e`** (`153d32e0623f8f67582edd5490696c104603f526`, `scripts/spikes/toposcore/toposcore_v11.py`, `SCORE_VERSION_V11="1.1.0"`). **Pre-run modeller prior labels** committed **before** generating or scoring any candidates at **`8a95e6e`** (`8a95e6e69f428d97684d69d8ccce8c2a2a173efc`, `scripts/spikes/toposcore/oos_priors_v11.py`). **Zero v1.0 files modified.** Tree spec: `recipes/tree/toposcore_tree.json`. Disagreement sheets (`32` JPEGs, `102–160 KB` each): `out/toposcore_v11/`.

## 1. Five v1.1 Fixes (vs Frozen v1.0 `f099e9e`)

1. **`C3 landmark_loops` (External guides or 2-field consensus, else `n/a`)**: Never reads the candidate generator's own detections. Priority: (a) external `guides.json` (`loops[*].points`) or landmarks JSON; (b) strict 2-field consensus on `S_in` requiring two independent scalar fields within `0.030d` — protrusions: multi-scale mean curvature `H>=3.0, pers>=0.25` AND (`sdf<0.60, pers>=0.25` [disabled on open shells `miss>0.25` or `bnd_share>0.005`] OR `geo_centroid pers>=0.25`); sockets: `H<=-1.8, pers>=0.25` AND `vis_ao>=0.40, pers>=0.20` with non-collar guard `d_prot>=0.095d` — paired bilaterally (`n_paired>=2`); (c) else `n/a` (`applicable=False`, excluded from `FOLLOWS`).
   - **7-model GT benchmark (`landmarks_gt.py`, kind-aware)**: v1.0 K1-fused found `36/53` GT with **`57` spurious (`39%` precision)**; v1.1 consensus found **`22/22` (`100%` precision, `0` spurious on every model)**: `synth_face` 6/0, `lincoln_mask` 2/0, `helen_bust` `n/a` (0/0), `nerdy_bear` `n/a` (0/0), `armadillo` 4/0, `spar3d_fox` 5/0, `crane_spot` 5/0, `coast_rocks`/`gopro_clamp` `n/a` (0/0).
   - **Zero spurious loops rewarded on actual `rings_quad @ 5k`**: `encircled_spurious = 0` on all 7 GT models (`synth_face` 4 GT/0 spur, `lincoln_mask` 0/0, `helen_bust` n/a, `armadillo` 1/0, `crane_spot` 5/0, `spar3d_fox` 4/0, `nerdy_bear` n/a).
2. **Region Mask (`face_mask` / deforming-region submesh + `whole`)**: Optional boolean per-face mask computes all 10 components inside the extracted submesh (`region`) while also reporting `whole`. On real stitched partial templates (`lincoln_mask`, `helen_bust` at 1.5k/5k/20k): `lincoln_mask@5k` (`22.5%` faces / `42.4%` area) lifts `USABLE 0.351 -> 0.575 (+0.224)`, `T 0.325 -> 0.400`; `lincoln_mask@20k` (`12.5%` faces) lifts `USABLE 0.332 -> 0.646 (+0.314)`, `T 0.286 -> 0.453`; `helen_bust@5k` (`26.6%` faces) lifts `USABLE 0.331 -> 0.492 (+0.161)` (`F 0.418 -> 0.219` as the open back rim crease sits outside the smooth face mask); `helen_bust@20k` lifts `USABLE 0.318 -> 0.547 (+0.229)`.
3. **`C2 feature_capture` (2-pass smoothed dihedral `35°` on INPUT polygon mesh, ignoring quad diagonals)**: Area-weighted dual face-normal smoothing (`2` damped passes, `alpha=0.5`) directly on `S_in`'s original polygon faces (never triangulating quads), requiring `smoothed >= 35°` AND `raw >= 20°` (anti-halo guard) and connected chains `>= 0.04d`.
   - `human_head/lod1.obj`: `58.13d` (self-`C2=0.228`) $\to$ **`4.35d` (`self-C2=1.000`)**; `armadillo`: `3575.62d` (`0.077`) $\to$ **`0.00d` (`n/a`)**; `gopro_clamp`: `10.86d` (`0.989`) $\to$ **`1.72d` (`1.000`)**. *Honest caveat*: `gopro_clamp` `T0 -> T2` (24k remesh + 0.15% noise) `C2` drift is `0.443` (`0.994 -> 0.551`) vs v1.0 `0.388` (`0.990 -> 0.602`) because 0.15% noise tilts remeshed sharp CAD facets; smooth-torus Part B spurious `C2` leakage (`-0.05..-0.07`) is 100% gone (`n/a`). *(re-measured, review R3: the v1.0 side of these numbers is the B1 vertex-id bug — `features --dump` edges read in the wrong id space — not pure voting noise; with the ids read correctly self-C2 is 1.000 / 1.000 / 0.847 on `armadillo` / `crane_spot` / `head` before any smoothing.)*
4. **`C6 poles` (Interior-vertex-normalized star density)**: Replaces raw `exp(-0.15 * star_excess)` with `rho_star = star_excess / |V_int|` and `s_count = exp(-8*rho_exc) * exp(-20*rho_star)`.
   - Synthetic 96%-quad torus (36 `v6` stars) vs shattered: v1.0 `<0.10` (`0.05`) vs `<0.05`; v1.1 **`0.225` vs `<0.05`**. Real meshes: `synth_face@5k remesh_qd` (99% quad) `C6=0.371` (v1.0 `0.00`), `crane_spot@5k remesh_qd` `0.247` (v1.0 `0.01`), `poseable_hand@5k remesh_qd` `0.192` vs shattered `gopro_clamp@20k remesh_qd` (53% quad) `0.000` and `decimate` `0.000`.
5. **`C5 symmetry` (Thin-PCA & normal-extent rejection)**: Rejects mirror planes whose normal aligns with a thin axis (`sigma_n / sigma_1 < 0.25`) OR whose reflection asymmetry exceeds `asym_med / sigma_n > 0.08` or `asym_p80 / sigma_n > 0.20`. Chiral `tpl:hand` (`am_rel=0.087`), `tpl:foot` (`0.164`), `pub:poseable_hand` (`0.132`), `synth_hand`, and thin chiral F-plate all return `is_symmetric=False` (`C5=n/a`); all bilateral shapes (`human_head`, `human_body`, `quadruped_body`, `synth_face`, `crane_spot`, `gopro_clamp`, etc.) stay `True`. *(re-measured, review R3: this rejection does not make the score rotation invariant — the reflection-ICP still stops up to 5.75° off a world-axis mirror plane and passes the gate: head template C5 0.9999 at yaw 0° vs 0.264 at yaw 5–85°, T 0.720 → 0.511–0.603; the tube-station count, hence C4 applicability, still changes with pose.)*

## 2. Re-Validation: v1.0 vs v1.1 (Part A Ordering & Part B Sensitivity)

### 2.1 Part A — By-Construction Ordering (`14/14` Shapes Ordered `Good > ALL Bad` on Both v1.0 & v1.1)

| Shape (Good Variant) | v1.0 Good (`T`) | v1.1 Good (`T`) | v1.0 Worst-to-Best Bad (`T`) | v1.1 Worst-to-Best Bad (`T`) | Main v1.1 Shift |
|---|---:|---:|---|---|---|
| `human_head` (`artist_tpl`) | 0.523 | **0.627** | 0.312–0.329 | 0.403–0.422 | `C2` 0.23→1.00, `C6` 0.49→0.70 |
| `human_body` (`artist_tpl`) | 0.603 | **0.746** | 0.326–0.416 | 0.316–0.540 | `C2` 0.23→1.00, `C6` 0.45→0.60 |
| `hand` (`artist_tpl`) | 0.484 | **0.698** | 0.249–0.261 | 0.253–0.390 | `C5` chiral→`n/a`, `C2` 1.00 |
| `stylized_head` (`artist_tpl`) | 0.620 | **0.771** | 0.293–0.298 | 0.425–0.440 | `C2` 1.00, `C3` consensus |
| `quadruped_body` (`artist_tpl`) | 0.524 | **0.672** | 0.245–0.265 | 0.257–0.349 | `C2` 1.00, `C6` +0.15 |
| `animal_head` (`artist_tpl`) | 0.461 | **0.585** | 0.289–0.293 | 0.393–0.399 | `C2` 1.00, `C6` +0.10 |
| `foot` (`artist_tpl`) | 0.519 | **0.768** | 0.236–0.248 | 0.262–0.390 | `C5` chiral→`n/a`, `C2` 1.00 |
| `primitive_capsule` (`tpl`) | 0.941 | **0.941** | 0.305–0.437 | 0.307–0.437 | Unchanged (`0.98/0.90`) |
| `primitive_rounded_box` | 0.868 | **0.900** | 0.341–0.553 | 0.382–0.569 | `C2` clean on box edges |
| `sphere` (`quadsphere_8v3`) | 0.935 | **0.935** | 0.394–0.684 | 0.396–0.697 | UV `v32` still penalized (`0.70`) |
| `capped_cyl` (`INSET_GRID`) | 0.866 | **0.896** | 0.695–0.818 | 0.730–0.828 | Inset > rim > polar preserved |
| `FILL_T_JOINT` / `BENDY_3` | 0.797 / 0.842 | **0.797 / 0.926** | 0.626 / 0.534 | 0.626 / 0.615 | `BENDY` `C2` diagonal fix |
| `synth_face` (`k1_rings`) | 0.517 | **0.538** | 0.269–0.340 | 0.265–0.443 | `U` 0.68 vs bad `0.25–0.30` |

### 2.2 Part B — Single-Defect Sensitivity (`v1.0` / `v1.1` $\Delta$ on Target vs Off-Target)

| Perturbation (Target) | $\Delta C_1$ (v10/v11) | $\Delta C_2$ (v10/v11) | $\Delta C_4$ | $\Delta C_5$ | $\Delta C_6$ (v10/v11) | $\Delta C_7$ | $\Delta C_8$ | $\Delta C_9$ | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `poles_onto_crease` ($C_6$) | -.001/-.001 | -.011/**.000** | .000 | .000 | -.413/**-.625** | -.006 | -.042 | +.013 | Sharper $C_6$, 0 $C_2$ leak |
| `spiral_major_torus` ($C_7$) | -.003/-.003 | -.057/**—** | .000 | -.132 | .000/.000 | **-.625** | .000 | -.001 | Spurious $C_2$ gone |
| `spiral_minor_torus` ($C_4,C_7$) | -.025/-.025 | -.067/**—** | **-1.00** | -.234 | .000/.000 | **-.625** | .000 | -.003 | Spurious $C_2$ gone |
| `break_loops_torus` ($C_7$) | -.006/-.006 | +.007/**—** | .000 | -.020 | -.724/-.678 | **-.334** | -.663 | -.009 | Tri-split poles+patches |
| `skew_quads_torus` ($C_9$) | -.351/-.351 | -.049/**—** | .000 | -.198 | .000/.000 | .000 | .000 | **-.126** | $C_6=C_7=C_8=0$, no $C_2$ leak |
| `rotate_45_off_curv` ($C_1,C_4$) | **-.846**/-.846 | -.536/-1.00 | **-1.00** | -.010 | .000/.000 | -.036 | -.510 | +.065 | Exact $45^\circ$ crease miss |
| `break_symmetry_head` ($C_5$) | -.010/-.010 | -.004/-.106 | — | **-.365** | -.004/-.002 | .000 | .000 | -.085 | Surgical on $C_5$ |
| `zigzag_creases_cube` ($C_2$) | — / — | **-.730**/-.730 | — | -.042 | .000/.000 | .000 | .000 | -.054 | Surgical on $C_2$ |

## 3. Out-of-Sample Selection-Rule Test (42 Cases: 8 In-Sample + 34 OOS)

All 18 models are public (`~/.cache/fymesher-bench`) or posed synthetic template copies (**zero `private/` paths**). Candidates: `decimate`, `remesh_qd` (`builtin:remesh-quad-dominant`), `rings_quad`, `template` (where accepted; stitched partial templates scored with v1.1 `region` mask), and Blender QuadriFlow (`orch-res blender`, `timeout -s KILL 900`). Pre-registered filters: `tri_equiv <= 1.45*B`, `manifold==True` (relaxed only if zero manifold arms exist). Band variants (`s = sqrt(5000/B)`, `s_lin = 5000/B`):
- **`tq1_abs`**: `mv <= best + 0.0010`, `hv <= best + 0.035`
- **`mixed_3x_abs`**: `mv <= max(3*best, best + 0.0008)`, `hv <= max(3*best, best + 0.025)`
- **`budget_sqrt`**: `mv <= best + 0.0010*s`, `hv <= best + 0.035*s`
- **`mixed_budget_sqrt`**: `mv <= max(3*best, best + 0.0008*s)`, `hv <= max(3*best, best + 0.025*s)`

| Split (n) | `tq1_abs` | `mixed_3x_abs` | `budget_sqrt` | `mixed_bdg_sqrt` | `bdg_linear` | `error_only` | `topo_only` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **IN-SAMPLE** TQ1 @ 5k (`n=8`) | 4/8 (50%) | 4/8 (50%) | 4/8 (50%) | 4/8 (50%) | 4/8 (50%) | 0/8 (0%) | 3/8 (38%) |
| **OOS** Budget Shift 1.5k/20k (`n=16`) | 5/16 (31%) | 4/16 (25%) | 5/16 (31%) | 5/16 (31%) | 6/16 (38%) | 1/16 (6%) | 6/16 (38%) |
| **OOS** 10 New Models (`n=18`) | 5/18 (28%) | 5/18 (28%) | 5/18 (28%) | **6/18 (33%)** | 3/18 (17%) | 1/18 (6%) | 5/18 (28%) |
| **OOS ALL (`n=34`)** | 10/34 (29%) | 9/34 (26%) | 10/34 (29%) | **11/34 (32%)** | 9/34 (26%) | 2/34 (6%) | 11/34 (32%) |
| **OOS Prior Avail & Manifold (`n=21`)** | 10/21 (48%) | 9/21 (43%) | 10/21 (48%) | **11/21 (52%)** | 9/21 (43%) | 2/21 (10%) | 11/21 (52%) |
| **OOS Decimate-Trap Rate (`n=34`)** | 13/34 (38%) | 15/34 (44%) | 13/34 (38%) | 14/34 (41%) | 13/34 (38%) | 29/34 (85%) | 2/34 (6%) |

| Split | Model | B | Prior (Status) | `tq1_abs` | `mixed_3x` | `bdg_sqrt` | `mix_bdg` | Agree (`tq1`/`mix_bdg`) |
|---|---|---:|---|---|---|---|---|---|
| IN-5K | `synth_face` | 5k | `rings_quad` (OK) | `rings_quad` | `rings_quad` | `rings_quad` | `rings_quad` | Y / Y |
| IN-5K | `lincoln_mask` | 5k | `quadriflow` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | Y / Y |
| IN-5K | `helen_bust` | 5k | `quadriflow` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | Y / Y |
| IN-5K | `armadillo` | 5k | `remesh_qd` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (`remesh_qd` !M) |
| IN-5K | `crane_spot` | 5k | `rings_quad` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | N / N (rings `mv`>.001) |
| IN-5K | `spar3d_fox` | 5k | `remesh_qd` (OK) | `remesh_qd` | `remesh_qd` | `remesh_qd` | `remesh_qd` | Y / Y |
| IN-5K | `nerdy_bear` | 5k | `remesh_qd` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (`remesh_qd` !M) |
| IN-5K | `gopro_clamp` | 5k | `remesh_qd` (OK) | `quadriflow` | `decimate` | `quadriflow` | `decimate` | N / N (QF beats rqd) |
| OOS-B | `synth_face` | 1.5k | `quadriflow` (OK) | `quadriflow` | `remesh_qd` | `quadriflow` | `quadriflow` | Y / Y |
| OOS-B | `lincoln_mask` | 1.5k | `quadriflow` (OK) | `decimate` | `quadriflow` | `quadriflow` | `quadriflow` | N / Y (bdg rescues) |
| OOS-B | `helen_bust` | 1.5k | `quadriflow` (OK) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (rim `hv=.105`) |
| OOS-B | `armadillo` | 1.5k | `remesh_qd` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (`remesh_qd` !M) |
| OOS-B | `crane_spot` | 1.5k | `quadriflow` (OK) | `decimate` | `decimate` | `quadriflow` | `quadriflow` | N / Y (bdg rescues) |
| OOS-B | `spar3d_fox` | 1.5k | `remesh_qd` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (`remesh_qd` !M) |
| OOS-B | `nerdy_bear` | 1.5k | `remesh_qd` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (`remesh_qd` !M) |
| OOS-B | `gopro_clamp` | 1.5k | `remesh_qd` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (`remesh_qd` !M) |
| OOS-B | `synth_face` | 20k | `rings_quad` (OK) | `rings_quad` | `rings_quad` | `quadriflow` | `quadriflow` | Y / N (20k shrink hurt) |
| OOS-B | `lincoln_mask` | 20k | `template` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | N / N (prior wrong!) |
| OOS-B | `helen_bust` | 20k | `quadriflow` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | Y / Y |
| OOS-B | `armadillo` | 20k | `quadriflow` (OK) | `quadriflow` | `decimate` | `decimate` | `decimate` | Y / N (20k shrink hurt) |
| OOS-B | `crane_spot` | 20k | `rings_quad` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | N / N (rings `mv`>.001) |
| OOS-B | `spar3d_fox` | 20k | `remesh_qd` (OK) | `remesh_qd` | `remesh_qd` | `remesh_qd` | `remesh_qd` | Y / Y |
| OOS-B | `nerdy_bear` | 20k | `remesh_qd` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (`remesh_qd` !M) |
| OOS-B | `gopro_clamp` | 20k | `remesh_qd` (OK) | `quadriflow` | `decimate` | `decimate` | `decimate` | N / N (prior wrong!) |
| OOS-N | `poseable_hand` | 5k | `remesh_qd` (OK) | `remesh_qd` | `remesh_qd` | `remesh_qd` | `remesh_qd` | Y / Y |
| OOS-N | `schleich_lion` | 5k | `quadriflow` (FAIL) | `remesh_qd` | `remesh_qd` | `remesh_qd` | `remesh_qd` | N / N (QF cancelled) |
| OOS-N | `crane_blub` | 5k | `quadriflow` (OK) | `remesh_qd` | `remesh_qd` | `remesh_qd` | `remesh_qd` | N / N (prior wrong!) |
| OOS-N | `stanford_bunny` | 5k | `quadriflow` (!M) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (QF open !M) |
| OOS-N | `baby_penguin` | 5k | `quadriflow` (FAIL) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (QF fail+trap!) |
| OOS-N | `unique3d_cat` | 5k | `quadriflow` (FAIL) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (QF fail+!M) |
| OOS-N | `rocker_arm` | 5k | `quadriflow` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | Y / Y |
| OOS-N | `synth_body_01` | 5k | `template` (DECL) | `rings_quad` | `decimate` | `rings_quad` | `decimate` | N / N (genus-4 decl) |
| OOS-N | `synth_hand` | 5k | `template` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | N / N (prior wrong!) |
| OOS-N | `synth_styl_head` | 5k | `template` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | N / N (`mv` .0002 over) |
| OOS-N | `schleich_lion` | 1.5k | `quadriflow` (FAIL) | `decimate` | `decimate` | `remesh_qd` | `remesh_qd` | N / N (bdg rescues rqd) |
| OOS-N | `schleich_lion` | 20k | `quadriflow` (FAIL) | `remesh_qd` | `remesh_qd` | `remesh_qd` | `remesh_qd` | N / N (QF cancelled) |
| OOS-N | `crane_blub` | 1.5k | `quadriflow` (OK) | `remesh_qd` | `remesh_qd` | `quadriflow` | `quadriflow` | N / Y (bdg rescues) |
| OOS-N | `crane_blub` | 20k | `quadriflow` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | Y / Y |
| OOS-N | `rocker_arm` | 1.5k | `remesh_qd` (OK) | `remesh_qd` | `remesh_qd` | `quadriflow` | `remesh_qd` | Y / Y |
| OOS-N | `rocker_arm` | 20k | `quadriflow` (OK) | `quadriflow` | `quadriflow` | `quadriflow` | `quadriflow` | Y / Y |
| OOS-N | `synth_body_01` | 1.5k | `quadriflow` (OK) | `decimate` | `decimate` | `decimate` | `decimate` | N / N (prior wrong!) |
| OOS-N | `synth_body_01` | 20k | `template` (DECL) | `quadriflow` | `quadriflow` | `decimate` | `decimate` | N / N (20k shrink hurt) |

## 4. Disagreement Audit (32 Visual Sheets) & Remaining Wrong Cases

Every disagreement produced a `< 165 KB` JPEG in `out/toposcore_v11/` (`32` sheets). Visual inspection splits the `23–25` OOS misses into three distinct buckets:
1. **Upstream generator gaps (`13/34` OOS prior misses)**: QuadriFlow cancelled on `12/42` cases (`schleich_lion` ×3, `baby_penguin`, `unique3d_cat`, `spar3d_fox` ×3, `nerdy_bear` ×3, `poseable_hand`); `template` declined `synth_body_01` (genus-4 voxel bridges); `builtin:remesh-quad-dominant` produced non-manifold edges on `13/39` cases (unlike TQ1's cleaned `recipes/gallery/` recipes), causing `6` OOS + `2` in-sample decimate fallbacks (`armadillo`, `nerdy_bear`, `spar3d_fox@1.5k`, `gopro_clamp@1.5k`); QuadriFlow on `stanford_bunny@5k` was visually immaculate (`T=0.505, IoU=0.980`) but flagged `manifold=False` on bottom scan holes (`stanford_bunny_b5000_disagree.jpg`). *(Note: `remesh_qd` also hit the `240s` per-case timeout cap on `lincoln_mask/armadillo/synth_body_01 @ 20k`; none were priors.)*
2. **Pre-run prior was WRONG, rule was RIGHT (`5` OOS cases)**: `synth_hand_b5000_disagree.jpg` (`template` missed posed thumb `IoU=0.709`, QF `0.962` clean); `crane_blub_b5000_disagree.jpg` (QF pinched thin tail peduncle `hv=0.0374` vs intact `remesh_qd` `0.0077`); `lincoln_mask_b20000_disagree.jpg` (stitched `template` rough ear/back seam `mv=0.00334` vs QF `0.00037`); `gopro_clamp_b20000_disagree.jpg` (`remesh_qd` spiked `T=0.301` vs crisp QF `T=0.710`); `synth_body_01_b1500_disagree.jpg` (QF collapsed limbs `IoU=0.732`).
3. **Genuine remaining rule defects (`4` failure modes)**:
   - **Two-sided budget scaling hurts at 20k**: `budget_sqrt` rescued `lincoln_mask@1.5k`, `crane_spot@1.5k`, `crane_blub@1.5k`, `schleich_lion@1.5k`, but shrinking `hv` to `0.0175d` at 20k wrongly rejected clean QF on `armadillo_b20000_disagree.jpg` (`hv=0.0353, IoU=0.977`), `gopro_clamp_b20000_disagree.jpg`, `synth_body_01_b20000_disagree.jpg`, and `rings_quad` on `synth_face@20k`.
   - **Arithmetic-mean decimate trap**: On `baby_penguin_b5000_disagree.jpg`, 0%-quad `decimate` (`F=0.498, U=0.209 → T=0.354`) beat 99%-quad `remesh_qd` (`F=0.277, U=0.397 → T=0.337`) despite being unriggable triangles.
   - **Single-point Hausdorff rim cliff**: `helen_bust_b1500_disagree.jpg` rejected visually clean QF (`IoU=0.950, mv=0.00213`) solely on open-back rim `hv=0.1052`.
   - **Hairline `mean_vis` miss**: `synth_stylized_head_b5000_disagree.jpg` dropped clean `template` (`T=0.620, IoU=0.958`) by `0.0002d` against noisy input (`mv=0.00288` vs `0.00267`).

## 5. Recommended Selection Rule (Post-Hoc Calibrated — Requires Fresh OOS Check)

For **static props**, keep TQ1's error-only rule. For **deforming / editable assets**, replace two-sided scaling and pure arithmetic mean with:
1. **Upstream prerequisite**: add post-manifold repair to `builtin:remesh-quad-dominant` (and open-hole weld on QuadriFlow).
2. **Pre-filter**: `tri_equiv <= 1.45*B`, `manifold==True`, and soft silhouette floor `sil_iou_min >= 0.90` (applied whenever ≥1 manifold arm passes).
3. **One-sided budget-scaled error band** (`s(B) = max(1.0, sqrt(5000/B))` — widens at coarse budgets, never shrinks below 5k tolerances at 20k):
   `mean_vis <= max(3*best_mv, best_mv + 0.0010*s(B))` AND `haus_vis <= best_hv + 0.035*s(B)`.
4. **Usability floor + score pick**: if any in-band candidate has `USABLE >= 0.30`, restrict to `USABLE >= 0.30` (blocks the `baby_penguin` decimate trap without banning `decimate` when all quad arms collapse), then pick `argmax(topo_score_v11)` (using `region` score for stitched partial templates).

*Post-hoc diagnostic on these 42 cases (NOT fresh OOS)*: with strict current `manifold==True`, `12/34` OOS (`12/21` where prior avail & manifold, `9/34` decimate picks); simulating manifold repair (`strict_manifold=False`), **`6/8` in-sample (`0/8` decimate traps)** and **`16/34` OOS (`5/34` decimate picks; `16/27` where prior exists)**. Fresh OOS check + Rust `metric.topology` port (with `Analysis::Guides` for `C3`) is the next gate.
