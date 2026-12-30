# RATE_DISTORTION_v02: a fair reference, 16 models, the function search's place, a displaced distance, cheap predictors

Lane FYM-RD2, 2026-12-16. Measurement lane: scripts + docs only, no product code. Harness: `scripts/rd/` (RD1's, extended).
Results (not tracked): `out/rd_v02/{rows.json, curves_<model>.png, summary.md, signals.json, predictors.md, view/*.blend}`.

The owner's frame: retopology plus a baked texture is a compression problem with information split over layers. RD1
(`RATE_DISTORTION_v01.md`) put every layer on one bit axis on 6 models. This pass removes RD1's main bias, widens the
set, and asks whether a signal that costs seconds says where the bits should go.

## 1. What changed against v01, and why

| v01 | v02 | why |
|---|---|---|
| one reference: the source with its own maps | two: (a) = v01's; (b) = the source re-parameterised ONCE (Blender Smart UV, the unwrap of arms b-e) and re-baked from the source at 4096 px (`scripts/bake/bake.py`, 5 maps), `run_rd.refb` | under (a) the keep-UV arm (a) resamples the reference's own texels, every other arm goes through a second parameterisation; under (b) no arm's layout equals the reference's |
| 6 models | 16, pre-registered (hand-back): 5 textured props, 3 dense scans (one with a real colour map), 3 CAD parts, 3 generated meshes (one with vertex colour only), 2 organic characters | RD1 finding (i): 6 models are too few for any predictor |
| function search: spike engine (`run.py --budget`) | terms engine (`--engine terms --levels`), `--families +brep_patches` on CAD, FYM-FS12's output guard; one ladder run, then one run per level when the ladder found a program but one level declined | FS12 section 4: the spike engine declines shapes the terms engine accepts (khr-water-bottle) |
| arm e scored on renders only (its `bench-score` ran on the undisplaced base) | `scripts/rd/geodist.py`: the displaced surface rebuilt in numpy (Blender's rule: welded base, subdivision, vertex normals, (value - 0.5) x strength) and its two-sided distance to the source | RD1 open gap (iii) |
| map side S {128, 256, 512, 1024} | S {128, 512, 1024} for every model | the pre-registered cut rule: the projection exceeded 8 h; models were not cut |
| 4 signals on 6 models, descriptive | 20+ signals, leave-one-out and nested leave-one-out rules on 16 models (`predictors.py`) | finding (i) |
| a vertex-colour source could not be baked | `run_rd.bake_high` gives such a source a 4 x 4 white base-colour texture; Blender's glTF importer multiplies COLOR_0 into the base colour, so `bake.py` bakes the vertex colours (checked: the baked base colour of arena-triposr-baby-penguin has per-channel std 29 of 255) | the penguin |

Reference (a) was confirmed in code: every candidate with maps, the keep-UV arm and the unreduced source included, is
resized to S, block-encoded and DECODED (`run_rd.maps_rate` -> `rate.map_rate` -> `rate.encode_decode`, etcpak +
texture2ddecoder), and the decoded pixels are written into the candidate GLB that is rendered (`run_rd.swap_images`).
What (a) does not remove: the keep-UV arm's texels sit exactly on the reference's texel grid.

Reference (b) has a floor: the re-baked source scored against (a) has FLIP 0.009-0.036 on nine of the ten mapped
models (`scores_a_floor.json`). On si-helen-keller-bust it is 0.045, and there the re-baked reference looks like the
BARE geometry (the source mesh without any map scores FLIP 0.015 against (b) and 0.053 against (a)): `bake.py` does
carry the source's normal-map detail (verified FYM-BK4 / BK4v), and this floor comes from `bake.py`'s pre-BK4v output
material being always double-sided while the open-bottom bust source is single-sided (25 % bake FLIP 0.0494 double-sided
vs 0.0118 / 0.0135 single-sided) together with the 1024 px Smart-UV atlas on 150k faces, so RD2's double-sided (b) is
not a valid ground truth for that model.

Arm e's geometry (`geodist.py`): Blender renders arm e as Simple subdivision + Displace; the numpy rebuild uses midpoint
subdivision to the closest triangle count under the brief's 400k cap and Blender's rules for welding, vertex normals
(corner-angle weighted) and the offset. The distance is the point-to-triangle distance to candidate triangles (those
of the nearest dense surface samples and the nearest centroids): an upper bound at most one sample spacing above the
true distance (tested against brute force: `test_rd2.py`), on 100k area-weighted samples each way, relative to the
source bounding-box diagonal, NOT visibility-weighted.

Predictors (`predictors.py`, pre-registered in the hand-back): the target is the winner's map share (map bytes /
R_gpu) per budget; one-signal rules by leave-one-out (LOO), two-signal rules by nested LOO (the pair is chosen inside
each fold); verdict "predictable" iff the nested-LOO MAE is at most half the LOO-mean baseline at >= 4 of 6 budgets.

## 2. Results

Run 2026-12-16 14:20-20:19 (about 6 h wall clock on a shared machine; Blender lease waits included). CLI
`fymesher-0e9a1907` (main 0e9a190) for every new row; RD1's arms a / b / c / e / f on its six models are RD1's rows
(`fymesher-85455b8`; `rows.json` field `build`). Blender 5.3.0. 716 candidates scored against (a), 607 against (b)
(where (b) differs). Tables: `out/rd_v02/summary.md`; predictors: `out/rd_v02/predictors.md`.

**2.1 Keep-UV under the fair reference.** On the ten mapped models arm a wins the budgets >= 446 KiB under (b) exactly
where it wins under (a): 37 of 40 cells under (a), 33 of 40 under (b), and the 4 lost cells are all the bust, where (b)
is not valid (above). Its lead over the best other arm shrinks under (b) in 35 of the 36 cells of the nine valid models
(by up to 0.020 FLIP: obja-gas-stove at 8192 KiB; khr-boombox 0.0155 -> 0.0022 and khr-lantern 0.0133 -> 0.0012 at
8192 KiB) and grows by 0.0003 in one (si-lincoln-life-mask, 446 KiB): part of RD1's margin was the shared layout, none
of the ranking was.

| model | a wins >= 446 KiB: (a) / (b) | a's lead at 446 / 8192 KiB: (a) -> (b) | floor of (b) |
|---|---|---|---|
| khr-water-bottle | 4/4 / 4/4 | 0.0366 -> 0.0316 / 0.0116 -> 0.0088 | 0.018 |
| khr-lantern | 2/4 / 2/4 | -0.012 -> -0.019 / 0.0133 -> 0.0012 | 0.024 |
| khr-boombox | 4/4 / 4/4 | 0.0104 -> 0.0054 / 0.0155 -> 0.0022 | 0.036 |
| si-helen-keller-bust | 4/4 / 0/4 | 0.037 -> -0.036 / 0.043 -> -0.033 | 0.045 ((b) not valid) |
| arena-trellis-sweatshirt | 4/4 / 4/4 | 0.065 -> 0.064 / 0.034 -> 0.027 | 0.012 |
| obja-gas-stove-056ccf | 4/4 / 4/4 | 0.207 -> 0.194 / 0.275 -> 0.255 | 0.028 |
| obja-modular-pipes-f43677 | 4/4 / 4/4 | 0.105 -> 0.100 / 0.063 -> 0.050 | 0.026 |
| si-lincoln-life-mask | 3/4 / 3/4 | 0.026 -> 0.026 / 0.031 -> 0.023 | 0.021 |
| arena-trellis-bowl | 4/4 / 4/4 | 0.010 -> 0.009 / 0.006 -> 0.002 | 0.009 |
| obja-diane-iv-louvre-museum-84dbfc | 4/4 / 4/4 | 0.103 -> 0.100 / 0.066 -> 0.055 | 0.019 |

The six map-less sources (3 CAD parts, the bunny, spot, the vertex-colour penguin) have (b) == (a); on them the
unreduced or lightly reduced mesh wins every budget it fits (maps never pay on clay, as in RD1). khr-lantern loses
446 / 1176 KiB to the re-bake (b 4000 faces S128) under BOTH references: that is the grid cut (RD1's winner there was
S = 256, no longer in the grid), not the reference. si-lincoln-life-mask at 3104 KiB goes to e (4000 faces + a 1024 px
height map) under both. The gas stove's baked arms (b-e) carry bake.py's one-material output with alphaMode BLEND (its
glass material), which EEVEE draws see-through: they lose by 0.19-0.26 FLIP; the reference (b) of that model was
switched to MASK 0.5 (reference only, `run_rd.refb_alpha_fix`).

**2.2 The function search (terms engine).** It emits on 5 of 16 models (13 of the 53 levels asked): khr-water-bottle 3/3,
khr-lantern 3/3, obja-gas-stove 2/2, obja-modular-pipes 3/3, t10k-cord-spool 2/2 (with `+brep_patches`); it declines
every level on the other 11 (explained visible share 0.0000; khr-boombox 0.0153 < 0.05); the FS12 guard failed none
of the emitted levels (every ladder that found a program emitted all its levels; obja-gas-stove ran one level per run). Does a found description buy bits?
- Rendered (FLIP under (b), R_gpu): it wins no budget on any model. It is on the pooled lower hull only on khr-lantern
  (d 250 faces + 128 px maps, 97 KiB, FLIP 0.137, between vertex colour at 28 KiB and the re-bake at 130 KiB); at
  every budget it trails the winner, by 0.015 (t10k-cord-spool) to 0.255 (obja-gas-stove) FLIP.
- Geometry (two-sided distance at equal or fewer mesh bytes than any other arm's mesh): yes on
  obja-modular-pipes (250 faces 13 KiB: 8.3e-3 vs quad 1.15e-2; 1000 faces 49 KiB: 2.8e-3 vs 5.4e-3) and
  t10k-cord-spool (250 faces 9 KiB: 2.8e-4 vs keep-UV 3.3e-4); no on khr-water-bottle, khr-lantern, obja-gas-stove
  (gas stove 250 faces: 1.5e-2 against 1.6e-3 for the height-map arm at fewer bytes).
So: a description buys geometric bits on 2 models, rendered bits on none (one hull point, no budget win).

**2.3 The height-map arm with its displaced geometry.** Displacing helps the base mesh's distance on scans and
organic / generated shapes (median base / displaced distance ratio: bunny 3.6, lincoln 3.1, bust 1.4, spot 5.1, bowl
7.1, penguin 1.4) and hurts on props and CAD with sharp steps (lantern 0.07, water bottle 0.35, abc 0.01, cord spool
0.27: an 8-bit height along a smooth normal cannot hold a step). At the lowest budget (64 KiB) the height-map arm is
the best GEOMETRY only on si-lincoln-life-mask (250 faces + 128 px: 3.4e-3) and arena-trellis-sweatshirt (300 faces:
1.2e-2, the only other fitting point is quad); on the bust the vertex-colour mesh (4000 faces, 4.5e-4) beats it 46x,
on the bunny the plain 4000-face mesh (3.5e-4 vs 8.3e-4). Rendered (FLIP (b)) it wins 64 KiB on lincoln and the
sweatshirt and 3104 KiB on lincoln. RD1's "a height map wins the lowest budgets on scans" holds for one scan of three
(lincoln); on the bust it was a FLIP-(a) result at 169 KiB that the S grid cut and (b) both remove.

**2.4 Cheap predictors.** Pre-registered verdict: **predictable** (nested-LOO MAE <= 0.5 x baseline at 5 of 6 budgets
under (b), 4 of 6 under (a)). The rule that carries it is trivial: has_colour_map (with UV stretch or a colour
spectrum as the second signal): clay and vertex-colour sources put no bits in maps, textured ones do. POST-HOC (not
pre-registered), inside the 10 sources with a rendered map: **not predictable from these** (0 of 6 budgets; the best
single signals are the input face count (Spearman -0.97 at 8192 KiB, LOO MAE 0.12 vs baseline 0.25) and the
curvature spectrum at 169 KiB (-0.78)).

## 3. What changed against v01, in one list

- Keep-UV's wins survive a reference it does not share a layout with (9 of 9 valid mapped models); its margin was
  partly the shared layout (up to 0.020 FLIP).
- The function search through the terms engine emits on the water bottle (spike: declined) and on 3 new models; it buys
  geometric bits on 2 models and rendered bits on none.
- The height-map arm's geometry is now measured: it helps scans and soft shapes, hurts sharp ones; it is the lowest-
  budget geometric winner on 1 of 3 scans.
- With 16 models the map share is predictable from "is there a colour map"; among textured sources it is not, from
  these signals.

## 4. Citations

v01's records (BaTex3, Yang-Lee-Kuo, Shoham-Gersho, Caillaud et al., Portaneri et al., Hasselgren et al., Nehmé et
al., FLIP) stand; verified there on Crossref / DataCite (2026-12-15). New in v02 (Crossref API / Open Library, 2026-12-16):

| work | record | used for |
|---|---|---|
| Ericson, "Real-Time Collision Detection" | Morgan Kaufmann, ISBN 978-1-55860-732-3 (Open Library record: published 2004-12-22); the section number 5.1.5 (closest point on a triangle) is from memory, NOT verified | `geodist.point_triangle_distance` (and it is tested against brute force) |
| Stone, "Cross-validatory choice and assessment of statistical predictions" | J. R. Stat. Soc. B 36(2):111-133, 1974, doi:10.1111/j.2517-6161.1974.tb00994.x | leave-one-out assessment |
| Varma, Simon, "Bias in error estimation when using cross-validation for model selection" | BMC Bioinformatics 7:91, 2006, doi:10.1186/1471-2105-7-91 | why the pair is chosen INSIDE each fold (nested LOO) |

## 5. Caveats

- Geometric distance is not visibility-weighted; FLIP is from 12 views x 3 rigs (v01's protocol).
- The grid cut (S = 256 dropped) changes some v01 winners under (a) (khr-lantern 446 / 1176 KiB).
- Reference (b) inherits RD2's bake setup limits on open single-sided scans (pre-BK4v double-sided output material + 1024 px Smart-UV atlas on 150k faces: bust; normal-map detail itself is carried, FYM-BK4 / BK4v).
- RD1's rows were reused (another build); only arm d and the (b) scores are new on those six models.
- Python CAD inputs: the CLI reads no STL; the two Thingi10k parts were converted in python (trimesh, exact-duplicate
  vertices merged, no normals: flat shading).
