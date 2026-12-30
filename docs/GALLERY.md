# Mesh Gallery (`FYM-G1`, `gallery_v01`)

Visual and numeric audit of every current mesh-producing arm on 8 public models (`~/.cache/fymesher-bench`, read-only; no private models, none > 3 M tris) at 10%, 2%, and 0.5% budgets (min 500). Binary: release `fymesher` built from `main` + `b387238` (`decimate-vis`). Re-run: `python3 scripts/gallery/run_gallery.py --out <dir>`.
Full untracked meshes, 152-row `gallery.csv`, `index.md`, and 4 detail/cut-away sheets (`{flight_helmet,deltic_engine}_{closeup,cutaway}.jpg`): `out/gallery_v01/`. Selected contact sheets are committed under `docs/gallery/`.

## Models (8 public, 0 private)

| short | category | file (`~/.cache/fymesher-bench/...`) | tris | comp / bnd / nm / hid% | sheet |
|---|---|---|---:|---|---|
| `coast_rocks` | photoscan-1 (dense noisy open) | `raw/ph-coast-rocks-01/coast_rocks_01_1k.gltf` | 679,936 | 1 / 1228 / 0 / 0.0% | [sheet](gallery/coast_rocks_sheet.jpg) |
| `lincoln_mask` | photoscan-2 (dense noisy closed) | `raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb` | 150,000 | 1 / 0 / 0 / 0.1% | [sheet](gallery/lincoln_mask_sheet.jpg) |
| `flight_helmet` | hard-surface-1 (manifold multi-part) | `raw/khr-flight-helmet/FlightHelmet.gltf` | 94,722 | 85 / 296 / 0 / 30.7% | [sheet](gallery/flight_helmet_sheet.jpg) |
| `drill_press` | hard-surface-2 (industrial soup) | `raw/ph-drill-press-01/drill_press_01_1k.gltf` | 58,511 | 190 / 3716 / 13 / 13.8% | [sheet](gallery/drill_press_sheet.jpg) |
| `nerdy_bear` | organic / character-like | `raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb` | 79,516 | 19 / 0 / 0 / 0.2% | [sheet](gallery/nerdy_bear_sheet.jpg) |
| `cloth_curtain` | thin-sheet / open-boundary | `raw/obja-curtain-024b7a/024b7af4893a438abeafa86bf13d09ab.glb` | 230,400 | 1 / 1440 / 0 / 0.0% | not distributed |
| `deltic_engine` | multi-part hidden interior | `converted/t10k-134705-napier-deltic-engine.obj` | 131,548 | 33 / 1860 / 175 / 39.7% | not distributed |
| `gopro_clamp` | CAD sharp creases | `converted/t10k-1483721-gopro-longboard-clamp.obj` | 47,432 | 1 / 0 / 0 / 0.5% | not distributed |

## Results (2% budget metrics; `tris` shows 10%/2%/0.5% ratio vs target; `WT/MF` from `info`/`bench-score`)

Arms: `decimate` (plain QEM), `decimate-vis` (`builtin:decimate-vis`), `work` (`builtin:work` S1b+fair), `remesh` (tri), `voxel` (ladder), `quad` (`builtin:quad` route A on 4 models finishing < 15 min; skipped on the other 4), `clean` (`builtin:clean` T210, unbudgeted).

| model | arm | 10% / 2% / 0.5% tris (x tgt) | 2% mvis | 2% haus | 2% iou | 2% ndev | 2% hid% | sliv% | bnd | WT/MF | wall / RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| coast_rocks | decimate | 1.00x / 1.00x / 1.00x | 0.0003 | 0.0043 | 0.958 | 16.7° | 0.0 | 0.0 | 107 | N/Y | 4.1s / 151M |
| coast_rocks | decimate-vis | 1.00x / 1.00x / 1.00x | 0.0003 | 0.0043 | 0.959 | 16.6° | 0.0 | 0.0 | 107 | N/Y | 8.2s / 162M |
| coast_rocks | work | 1.00x / 1.00x / 1.00x | 0.0002 | 0.0040 | 0.956 | 14.5° | 0.0 | 0.0 | 173 | N/Y | 13.2s / 159M |
| coast_rocks | remesh | 4.24x / 19.57x / 30.88x | 0.0008 | 0.0248 | 0.913 | 11.8° | 0.0 | 1.6 | 78 | N/N | 427.4s / 362M |
| coast_rocks | voxel | 1.00x / 1.00x / 1.00x | 0.0031 | 0.0231 | 0.862 | 83.5° | 0.4 | 3.6 | 0 | Y/Y | 12.7s / 199M |
| coast_rocks | clean | 680,964 (unbudgeted) | 0.0029 | 0.0254 | 0.831 | 72.0° | 0.1 | 45.7 | 64 | N/Y | 37.1s / 209M |
| lincoln_mask | decimate | 1.00x / 1.00x / 1.00x | 0.0014 | 0.0128 | 0.986 | 10.8° | 0.1 | 0.0 | 0 | Y/Y | 1.0s / 45M |
| lincoln_mask | decimate-vis | 1.00x / 1.00x / 1.00x | 0.0013 | 0.0129 | 0.987 | 10.5° | 0.1 | 0.0 | 0 | Y/Y | 1.7s / 48M |
| lincoln_mask | work | 1.00x / 1.00x / 1.00x | 0.0008 | 0.0114 | 0.985 | 8.2° | 0.0 | 0.0 | 0 | Y/Y | 1.9s / 47M |
| lincoln_mask | remesh | 1.63x / 7.50x / 25.18x | 0.0198 | 0.0774 | 0.833 | 25.1° | 0.1 | 1.7 | 0 | Y/Y | 23.9s / 80M |
| lincoln_mask | voxel | 1.00x / 1.00x / 1.00x | 0.0012 | 0.0101 | 0.990 | 10.2° | 0.1 | 0.0 | 0 | Y/Y | 3.1s / 55M |
| lincoln_mask | quad | 1.00x / 0.93x / 0.97x (91/86/58%Q) | 0.0007 | 0.0146 | 0.990 | 10.1° | 0.1 | 0.0 | 0 | Y/Y | 619.8s / 202M |
| lincoln_mask | clean | 150,000 (unbudgeted) | 0.0000 | 0.0000 | 1.000 | 0.0° | 0.1 | 0.0 | 0 | Y/Y | 1.2s / 45M |
| flight_helmet | decimate | 1.00x / 1.00x / 3.58x | 0.0069 | 0.0585 | 0.842 | 23.1° | 16.7 | 0.1 | 57 | N/Y | 0.6s / 30M |
| flight_helmet | decimate-vis | 1.00x / 1.00x / 3.49x | 0.0052 | 0.0546 | 0.868 | 21.3° | 12.6 | 0.4 | 58 | N/Y | 1.1s / 33M |
| flight_helmet | work | 0.99x / 0.94x / 3.55x | 0.0130 | 0.1027 | 0.592 | 20.3° | 2.5 | 0.5 | 42 | N/Y | 2.5s / 32M |
| flight_helmet | remesh | 3.21x / 14.50x / 56.67x | 0.0036 | 0.0645 | 0.928 | 13.8° | 23.1 | 3.8 | 200 | N/N | 10.5s / 60M |
| flight_helmet | voxel | 1.00x / 1.00x / 3.15x | 0.0055 | 0.0334 | 0.863 | 18.3° | 5.9 | 0.2 | 0 | Y/Y | 1.8s / 44M |
| flight_helmet | clean | 74,333 (unbudgeted) | 0.0005 | 0.0878 | 0.976 | 0.3° | 11.7 | 3.2 | 495 | N/N | 8.5s / 39M |
| drill_press | decimate | 1.00x / 2.49x / 5.83x | 0.0146 | 0.1669 | 0.560 | 51.4° | 2.8 | 1.6 | 294 | N/Y | 0.1s / 20M |
| drill_press | decimate-vis | 1.00x / 2.39x / 5.60x | 0.0143 | 0.1154 | 0.658 | 56.4° | 3.7 | 2.0 | 293 | N/N | 0.6s / 22M |
| drill_press | work | 0.96x / 3.39x / 7.93x | 0.0058 | 0.0698 | 0.738 | 50.9° | 2.9 | 11.6 | 336 | N/Y | 2.1s / 24M |
| drill_press | remesh | **refused**: 13 non-manifold edges | - | - | - | - | - | - | - | - | 0.0s / 12M |
| drill_press | voxel | 1.00x / 1.00x / 1.64x | 0.0072 | 0.1230 | 0.537 | 35.4° | 0.1 | 0.3 | 0 | Y/Y | 0.5s / 23M |
| drill_press | clean | 42,011 (unbudgeted) | 0.0087 | 0.1459 | 0.672 | 1.5° | 11.9 | 6.0 | 75 | N/Y | 3.6s / 27M |
| nerdy_bear | decimate | 1.00x / 1.00x / 1.00x | 0.0015 | 0.0095 | 0.981 | 12.3° | 0.2 | 0.0 | 0 | Y/Y | 0.2s / 24M |
| nerdy_bear | decimate-vis | 1.00x / 1.00x / 1.00x | 0.0015 | 0.0095 | 0.983 | 12.2° | 0.1 | 0.0 | 0 | Y/Y | 1.2s / 29M |
| nerdy_bear | work | 0.99x / 0.97x / 0.91x | 0.0016 | 0.0194 | 0.961 | 11.0° | 0.1 | 0.0 | 0 | Y/Y | 0.8s / 27M |
| nerdy_bear | remesh | 1.12x / 4.10x / 13.02x | 0.0205 | 0.1013 | 0.796 | 27.7° | 0.3 | 1.5 | 0 | Y/Y | 9.4s / 49M |
| nerdy_bear | voxel | 1.00x / 1.00x / 1.00x | 0.0013 | 0.0113 | 0.983 | 11.4° | 0.1 | 0.0 | 0 | Y/Y | 0.7s / 34M |
| nerdy_bear | quad | 0.99x / 0.99x / 0.97x (91/69/49%Q) | 0.0010 | 0.0120 | 0.983 | 11.9° | 0.1 | 0.0 | 0 | Y/Y | 240.3s / 111M |
| nerdy_bear | clean | 79,196 (unbudgeted) | 0.0000 | 0.0053 | 1.000 | 0.0° | 0.1 | 0.0 | 0 | Y/Y | 0.3s / 30M |
| cloth_curtain | decimate | 1.00x / 1.00x / 1.00x | 0.0001 | 0.0009 | 0.996 | 3.9° | 0.0 | 28.2 | 208 | N/Y | 0.8s / 58M |
| cloth_curtain | decimate-vis | 1.00x / 1.00x / 1.00x | 0.0001 | 0.0009 | 0.996 | 3.9° | 0.0 | 28.2 | 208 | N/Y | 1.7s / 63M |
| cloth_curtain | work | 1.00x / 1.00x / 1.00x | 0.0001 | 0.0022 | 0.997 | 4.1° | 0.0 | 22.9 | 181 | N/Y | 1.1s / 61M |
| cloth_curtain | remesh | 1.06x / 0.98x / 1.02x | 0.0039 | 0.0341 | 0.889 | 30.7° | 0.0 | 0.1 | 118 | N/N | 6.1s / 89M |
| cloth_curtain | voxel | 1.00x / 1.00x / 1.00x | 0.0019 | 0.0252 | 0.811 | 97.2° | 0.4 | 21.3 | 0 | Y/Y | 2.8s / 87M |
| cloth_curtain | quad | 1.00x / 0.96x / 0.95x (95/92/80%Q) | 0.0023 | 0.0443 | 0.904 | 57.3° | 2.2 | 0.1 | 0 | Y/Y | 324.6s / 150M |
| cloth_curtain | clean | 230,400 (unbudgeted) | 0.0000 | 0.0000 | 1.000 | 0.0° | 0.0 | 0.0 | 1440 | N/Y | 36.7s / 64M |
| deltic_engine | decimate | 1.00x / 1.45x / 5.81x | 0.0052 | 0.0347 | 0.889 | 43.6° | 19.6 | 1.9 | 1213 | N/N | 0.5s / 35M |
| deltic_engine | decimate-vis | 1.00x / 1.44x / 5.75x | 0.0050 | 0.0359 | 0.894 | 44.9° | 18.3 | 1.3 | 1201 | N/N | 2.3s / 38M |
| deltic_engine | work | 0.99x / 2.18x / 9.04x | 0.0064 | 0.0468 | 0.843 | 30.1° | 10.1 | 0.9 | 1609 | N/N | 8.3s / 40M |
| deltic_engine | remesh | **refused**: 175 non-manifold edges | - | - | - | - | - | - | - | - | 0.1s / 26M |
| deltic_engine | voxel | 1.00x / 1.00x / 2.33x | 0.0036 | 0.0253 | 0.912 | 23.8° | 9.0 | 1.9 | 0 | Y/Y | 6.2s / 48M |
| deltic_engine | clean | 118,814 (unbudgeted) | 0.0001 | 0.0257 | 0.997 | 3.2° | 35.3 | 7.8 | 1604 | N/N | 23.1s / 52M |
| gopro_clamp | decimate | 1.00x / 1.00x / 1.00x | 0.0001 | 0.0033 | 0.995 | 2.9° | 0.5 | 22.8 | 0 | Y/Y | 0.1s / 17M |
| gopro_clamp | decimate-vis | 1.00x / 1.00x / 1.00x | 0.0001 | 0.0032 | 0.995 | 2.9° | 0.6 | 23.1 | 0 | Y/Y | 0.5s / 19M |
| gopro_clamp | work | 0.77x / 1.77x / 3.13x | 0.0033 | 0.0197 | 0.824 | 29.1° | 3.7 | 20.6 | 0 | Y/Y | 1.5s / 20M |
| gopro_clamp | remesh | 1.00x / 1.23x / 1.95x | 0.0031 | 0.0332 | 0.758 | 17.8° | 0.6 | 0.7 | 0 | Y/Y | 3.5s / 65M |
| gopro_clamp | voxel | 1.00x / 1.00x / 1.00x | 0.0006 | 0.0068 | 0.956 | 9.0° | 0.3 | 18.6 | 0 | Y/Y | 1.6s / 30M |
| gopro_clamp | quad | 0.30x / 0.98x / 0.98x (50/44/32%Q) | 0.0022 | 0.0877 | 0.863 | 35.3° | 4.4 | 0.8 | 0 | Y/Y | 44.1s / 72M |
| gopro_clamp | clean | 47,432 (unbudgeted) | 0.0000 | 0.0034 | 1.000 | 0.0° | 0.6 | 33.1 | 0 | Y/Y | 0.2s / 21M |

## Where our meshes look good

- **Closed smooth organic / scans (`lincoln_mask`, `nerdy_bear`)**: `quad` yields clean 86–91% quad loops and beats QEM 2x on `lincoln_mask` (0.0007 vs 0.0014, iou 0.990); `voxel` beats plain QEM at every budget in 0.7–3.1 s; `work` beats QEM 30–40% on noisy scans (`coast_rocks`, `lincoln_mask`).
- **Sharp CAD & single-sided cloth with QEM (`gopro_clamp`, `cloth_curtain`)**: `decimate` / `decimate-vis` preserve creases, bolt holes, and cloth folds down to 0.5% (iou 0.984–0.986, < 1 s).
- **Hidden-interior stripping at 2% (`flight_helmet`, `deltic_engine` cut-aways)**: `voxel` hollows the 85-part helmet (30.7% -> 5.9% hidden) and merges the 33-part engine into 1 solid hull (39.7% -> 9.0% hidden, beating QEM); `decimate-vis` beats plain QEM by 21–25% at 10%/2%.

## Ranked defect list (top 10 — decides what we build next)

1. **`remesh` (tri) stalls 4x–57x over budget with pinched cubist geometry & `[NM]` output** (`flight_helmet` 56.7x, `coast_rocks` 30.9x / 427 s, `lincoln_mask` 25.2x pinched face + red flipped cheek, `nerdy_bear` 13.0x origami torso, `gopro_clamp` collapsed bolt holes; refused on 13/175 NM edges). Voting locks dense noisy creases while collapsing the body. **Fix lane:** **no lane yet** (known M6 failure, `ROADMAP.md` §M6; NM pre-repair needs `SPINE` Pillar 1 `P1-solid`).
2. **QEM (`decimate` / `decimate-vis`) stalls 2.4x–5.8x and shatters multi-part open props into torn orange shards at 2%–0.5%** (`flight_helmet` 0.5% iou 0.36, ndev 66–73°, stand gone; `drill_press` 5.8x stall, exploded hood; `deltic_engine` 5.8x stall, ndev 44°). Per-part manifold/boundary guards freeze tiny open parts while eating the outer shell. **Fix lane:** **`ROADMAP` L5** (crumb/island drop + stall repass) + **`ROADMAP` L9 / `SPINE` Pillar 2** (route coarse multi-part props to voxel proxy).
3. **Hidden interior junk kept by `decimate`, `decimate-vis`, and `clean`** (`deltic_engine` cut-away: 39.7% -> `decimate-vis` 38.3% at 10% / 18.3% at 2%, `clean` 35.3%; `flight_helmet` cut-away: 30.7% -> `decimate-vis` 28.4% at 10% / 12.6% at 2%, still 85 parts). `w_floor = 0.125` never deletes occluded components. **Fix lane:** **`SPINE` Pillar 1 (`P1-solid`, `P1-order`)** + **`ROADMAP` L5** (hard hidden-component culling before QEM).
4. **`voxel` shreds single-sided thin sheets & balloons/inverts open boundaries** (`cloth_curtain` shredded into jagged vertical strips, ndev 97.2°, iou 0.811; `coast_rocks` open skirt sealed with ndev 83.5°, 10x worse `mvis`). 3-axis winding fails below 1.42-cell thickness and creates inverted double walls on open sheets. **Fix lane:** **`ROADMAP` L9 / `SPINE` Pillar 2** (route open thin sheets away from `voxel`); **no lane yet** for thin-sheet voxel extraction.
5. **`voxel` shatters thin hard-surface parts into floating confetti & rounds sharp creases/gear teeth** (`drill_press` levers turn into mid-air confetti cloud, iou 0.42–0.59; `deltic_engine` gear teeth blurred, 0.5% stalls 2.3x; `gopro_clamp` mounting tabs fused; `flight_helmet` chin straps broken, 0.5% stalls 3.2x). Sub-voxel rods fragment and QEF sharp mode is off. **Fix lane:** **`ROADMAP` L5** (QEF `--sharp`, thin-part cell rule, crumb drop before QEM) + **L5b** (tri refit) + **L6–L8** (CAD templates).
6. **`builtin:clean` (T210) deletes large visible parts on multi-part open props & creates 45.7% slivers on open skirts** (`drill_press` belt housing & base deleted, iou 0.672; `coast_rocks` Liepa seal -> 45.7% slivers, ndev 72°; `flight_helmet` opened goggle holes `bnd 296 -> 495` + pinch `[NM]`). Confetti drop kills open visible sub-parts (`vol <= 0`). **Fix lane:** **`SPINE` Pillar 1 (`P1-solid`)**; **no lane yet** for multi-part-safe `clean.t210`.
7. **`builtin:quad` (route A) breaks on CAD & open cloth and is slow (4–10 min)** (`gopro_clamp`: 70% budget undershoot at 10%, 32–50% quads, crinkled rails + orange flipped faces, ndev 35–38°; `cloth_curtain`: S1c closed sheet into an inverted orange quilt, ndev 57–71°; `lincoln_mask` 620 s). **Fix lane:** **`ROADMAP` L6–L8** (exact CAD templates) + **L9** (keep open sheets off `quad`); **no lane yet** for faster/flip-free Route A CAD quads (M3/M4 parked).
8. **`builtin:work` (S1b) pinches CAD rings into spikes, flips faces, and stalls 3x–9x on multi-part props** (`gopro_clamp` bolt rings pinched, ndev 43.5°, 3.1x stall; `deltic_engine` 9.0x; `drill_press` 7.9x; `flight_helmet` 3.6x). Defect fairing tuned for smooth working copies wrecks thin CAD rings. **Fix lane:** **`ROADMAP` L9** (restrict `decimate.work` to noisy scans where it wins); **no lane yet** for CAD-safe S1b fairing.
9. **Heavy sliver triangles (14–35% area) in QEM & voxel LODs on flat CAD panels and thin sheets** (`gopro_clamp`: QEM 19–28%, voxel 14–35%, `min_angle < 0.005°`; `cloth_curtain`: QEM 15–28%, voxel 12–26%). `min_angle_deg` guard defaults to 0 (off). **Fix lane:** **`SPINE` Pillar 5 (`P5-guard` / L5 `DecimateParams`)** + **`ROADMAP` L8** (CDT planar/extrusion templates).
10. **Flipped normals / self-intersections and dropped UVs/normals across all arms** (visible orange backfaces in `flight_helmet`, `drill_press`, `deltic_engine`, `gopro_clamp`; `io.rs` strips UV0/normals/materials on every load). **Fix lane:** **`SPINE` Pillar 5 (`P5-check`, `P5-guard`)** + **Pillar 3 (`P3-io`, `P3-attr`)** + **Pillar 4 (`P4-bake`)**.
