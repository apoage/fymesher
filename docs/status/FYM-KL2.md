<!-- status-fragment: id=FYM-KL2; date=2026-12-17; title=--source generated|authored|auto hint; aggressive route: guard, closing ladder, bowl skin, bake miss fallback; clean close:outer zips slits (BEFORE REVIEW) -->
## FYM-KL2: `--source generated|authored|auto`; aggressive-route fixes (BEFORE REVIEW)

**What was built.** One hint, `--source auto|generated|authored` (default `auto`), on `scripts/lod/make_lods.py`,
`scripts/router/route.py` and the Blender add-on (one 'Source' drop-down). Precedence everywhere: explicit switch >
source hint > purpose / route default > default. `generated` = `make_lods --route aggressive`, inner parts drop,
router `--consolidate on`; `authored` = keep / off; `auto` writes the same outputs as before and prints one advice line
(`looks generated: try --source generated`) when the generated-shell rule fired. The aggressive route stays a
`make_lods.py` route, not a router purpose: `route.py` returns one geometry mesh, the aggressive route needs a new UV
layout and a bake from the original per LOD (`route.py --source generated` is the router's aggressive geometry).
Aggressive route changes (`scripts/lod/aggressive.py`): an **authored-asset guard** (without `--source generated`,
exit 2 with one line when a clean skin's silhouette IoU min against the input is < 0.9 or its bbox diagonal < 0.9 of
the input's); a **closing radius ladder** (`max_close` 1, 2, then KL1's unbounded closing) against webbing; a
**`keep_closed` skin** when the `close: outer` skin invents more than 2 % of the diagonal (the capped bowl); the bake
runs with the new `bake.py --miss-fallback nearest` (missed texels take the nearest source point's colour,
`fallback_pct` reported next to the unchanged `ray_miss_pct`). Crate: `fymesher clean` with `close: outer | force`
now zips collinear slit loops under the default `fill: minimal` (it opened the closed public carrot, exit 3).

**Measured** (pre-registration `scripts/lod/study/KL2_PREREG.md`, committed before the first run; harness
`scripts/lod/study/kl2_study.py`; same renderer and reference frames as FYM-KL1; PSNR = lit, 12 views x 3 rigs).
Pass cells KL1 -> KL2: public generated 13 -> **16** / 27 (the trellis2 bowl's 3 cells), authored kept 5 -> 5 / 8,
game props 0 -> 0 / 7 (ray miss gate); no cell went from pass to fail. Guard: refused exactly the 4 pre-registered
authored models (glass vase, lantern, toy car, traffic cone: KL1's aggressive cells there were all 1.4 to 16 dB below
bake); boombox, milk truck, chair, water bottle run (water bottle: KL1 and KL2 6 to 7 dB below bake: the guard does not
catch that loss, it is not silhouette).

| model | LOD / target | KL1: miss %, PSNR, pass | KL2: miss % (fallback %), PSNR, pick, pass | bake PSNR |
|---|---|---|---|---:|
| arena-3dtopia-xl-sweatshirt | LOD1 / 6000 | 0.0, 41.115, PASS | 0.0 (0.0), 41.115, decimate, PASS | 40.896 |
| arena-3dtopia-xl-sweatshirt | LOD2 / 2400 | 0.001, 37.587, PASS | 0.001 (0.001), 37.588, decimate, PASS | 37.715 |
| arena-3dtopia-xl-sweatshirt | LOD3 / 900 | 0.032, 31.307, fail (psnr_vs_bake) | 0.032 (0.032), 31.308, decimate, fail (psnr_vs_bake) | 32.338 |
| arena-sf3d-tshirt | LOD1 / 6000 | 0.0, 36.543, PASS | 0.0 (0.0), 36.543, decimate, PASS | 36.807 |
| arena-sf3d-tshirt | LOD2 / 2400 | 0.001, 35.515, PASS | 0.001 (0.001), 35.515, decimate, PASS | 35.55 |
| arena-sf3d-tshirt | LOD3 / 900 | 0.005, 33.372, PASS | 0.005 (0.005), 33.372, decimate, PASS | 33.596 |
| arena-spar3d-fox | LOD1 / 6000 | 0.0, 42.001, PASS | 0.0 (0.0), 42.001, decimate, PASS | 40.752 |
| arena-spar3d-fox | LOD2 / 2400 | 0.002, 35.587, PASS | 0.002 (0.002), 35.587, decimate, PASS | 36.226 |
| arena-spar3d-fox | LOD3 / 900 | 0.025, 27.315, fail (psnr_vs_bake) | 0.025 (0.025), 27.315, decimate, fail (psnr_vs_bake) | 30.63 |
| arena-trellis-bowl | LOD1 / 6000 | 0.0, 52.592, PASS | 0.0 (0.0), 52.592, decimate, PASS | 52.302 |
| arena-trellis-bowl | LOD2 / 2400 | 0.003, 48.794, PASS | 0.003 (0.003), 48.794, decimate, PASS | 48.175 |
| arena-trellis-bowl | LOD3 / 900 | 0.027, 43.206, PASS | 0.027 (0.027), 43.209, decimate, PASS | 42.505 |
| arena-trellis-sweatshirt | LOD1 / 6000 | 0.496, 38.714, PASS | 0.496 (0.496), 38.721, decimate, PASS | 38.621 |
| arena-trellis-sweatshirt | LOD2 / 2400 | 0.751, 31.376, fail (psnr_vs_bake) | 0.751 (0.751), 31.411, decimate, fail (psnr_vs_bake) | 33.666 |
| arena-trellis-sweatshirt | LOD3 / 900 | 2.006, 22.845, fail (ray_miss,psnr_vs_bake) | 2.006 (2.006), 22.855, decimate, fail (ray_miss,psnr_vs_bake) | 27.473 |
| arena-trellis2-baseball-hat | LOD1 / 6000 | 27.059, 36.735, fail (ray_miss) | 27.059 (27.059), 36.717, decimate, fail (ray_miss) | 30.11 |
| arena-trellis2-baseball-hat | LOD2 / 2400 | 27.493, 32.085, fail (ray_miss) | 27.493 (27.493), 32.074, decimate, fail (ray_miss) | 22.628 |
| arena-trellis2-baseball-hat | LOD3 / 900 | 35.891, 24.041, fail (ray_miss) | 35.891 (35.891), 24.038, decimate, fail (ray_miss) | 22.628 |
| arena-trellis2-bowl | LOD1 / 6000 | 16.819, 31.966, fail (ray_miss,psnr_vs_bake) | 0.003 (0.003), 42.897, decimate, PASS | 38.176 |
| arena-trellis2-bowl | LOD2 / 2400 | 16.779, 29.079, fail (ray_miss,psnr_vs_bake) | 0.013 (0.013), 36.895, decimate, PASS | 33.489 |
| arena-trellis2-bowl | LOD3 / 900 | 16.754, 17.949, fail (ray_miss,psnr_vs_bake) | 0.35 (0.35), 29.426, decimate, PASS | 28.888 |
| arena-unilat3d-tshirt | LOD1 / 6000 | 2.464, 40.682, fail (ray_miss) | 2.464 (2.464), 40.502, decimate, fail (ray_miss) | 37.851 |
| arena-unilat3d-tshirt | LOD2 / 2400 | 2.687, 33.463, fail (ray_miss,psnr_vs_bake) | 2.687 (2.687), 33.387, decimate, fail (ray_miss,psnr_vs_bake) | 36.761 |
| arena-unilat3d-tshirt | LOD3 / 900 | 2.856, 27.329, fail (ray_miss,psnr_vs_bake) | 2.856 (2.856), 27.296, decimate, fail (ray_miss,psnr_vs_bake) | 30.598 |
| khr-boombox | LOD1 / 2400 | 0.001, 31.587, PASS | 0.001 (0.001), 31.587, decimate, PASS | 32.226 |
| khr-boombox | LOD2 / 900 | 0.68, 27.421, fail (psnr_vs_bake) | 0.659 (0.659), 27.523, closed_r1, fail (psnr_vs_bake) | 28.942 |
| khr-cesium-milk-truck | LOD1 / 2400 | 0.011, 35.893, PASS | 0.011 (0.011), 35.893, decimate, PASS | 36.622 |
| khr-cesium-milk-truck | LOD2 / 900 | 0.124, 30.651, PASS | 0.124 (0.124), 30.652, decimate, PASS | 30.39 |
| khr-chair-damask | LOD1 / 2400 | 0.002, 21.772, PASS | 0.002 (0.002), 21.772, decimate, PASS | 21.886 |
| khr-chair-damask | LOD2 / 900 | 0.648, 20.786, PASS | 0.648 (0.648), 20.785, decimate, PASS | 21.439 |
| khr-glass-vase-flowers | all | KL1: 2 cells, both fail (psnr_vs_bake) | **refused, exit 2** | |
| khr-lantern | all | KL1: 2 cells, both fail (psnr_vs_bake) | **refused, exit 2** | |
| khr-toy-car | all | KL1: 2 cells, both fail (ray_miss,psnr_vs_bake) | **refused, exit 2** | |
| khr-traffic-cone | all | KL1: 2 cells, both fail (psnr_vs_bake) | **refused, exit 2** | |
| khr-water-bottle | LOD1 / 2400 | 0.002, 32.649, fail (psnr_vs_bake) | 0.002 (0.002), 32.862, closed_r1, fail (psnr_vs_bake) | 40.202 |
| khr-water-bottle | LOD2 / 900 | 16.759, 31.495, fail (ray_miss,psnr_vs_bake) | 16.759 (16.759), 31.535, decimate, fail (ray_miss,psnr_vs_bake) | 37.568 |
| game prop A | LOD1 / 12000 | 17.624, 22.507, fail (ray_miss) | 12.12 (12.12), 24.713, closed_r1, fail (ray_miss) | - |
| game prop A | LOD2 / 3200 | 6.637, 18.274, fail (ray_miss) | 6.637 (6.637), 18.253, decimate, fail (ray_miss) | - |
| game prop A | LOD3 / 1600 | 18.404, 19.03, fail (ray_miss) | 13.208 (13.208), 19.059, closed_r1, fail (ray_miss) | - |
| game prop A | LOD4 / 500 | 22.264, 15.893, fail (ray_miss) | 17.914 (17.914), 15.399, closed_r1, fail (ray_miss) | - |
| game prop B | LOD1 / 3200 | 13.518, 22.417, fail (ray_miss) | 10.652 (10.652), 22.362, closed_r1, fail (ray_miss) | 17.195 |
| game prop B | LOD2 / 1600 | 12.759, 20.372, fail (ray_miss) | 10.151 (10.151), 20.362, closed_r1, fail (ray_miss) | 17.195 |
| game prop B | LOD3 / 500 | 11.209, 17.734, fail (ray_miss) | 8.855 (8.855), 17.809, closed_r1, fail (ray_miss) | 17.195 |
| unirig-tripo-carrot | LOD1 / 6000 | 0.002, 38.312, PASS | 0.002 (0.002), 38.316, decimate, PASS | 37.861 |
| unirig-tripo-carrot | LOD2 / 2400 | 0.014, 35.49, PASS | 0.014 (0.014), 35.435, decimate, PASS | 35.575 |
| unirig-tripo-carrot | LOD3 / 900 | 0.073, 30.514, fail (psnr_vs_bake) | 0.074 (0.074), 30.531, decimate, fail (psnr_vs_bake) | 32.877 |

**Webbing (game props).** The ladder's radius-1 closing was enough on every LOD that needed closing (prop B all 3, prop
A 12000 / 1600 / 500); max ray miss (the share of texels whose cage ray does not reach the source = the low's invented
surface) A 17.6 / 6.6 / 18.4 / 22.3 % -> 12.1 / 6.6 / 13.2 / 17.9 %, B 13.5 / 12.8 / 11.2 % -> 10.7 / 10.2 / 8.9 %;
PSNR A +2.2 dB at 12000, about 0 at 3200 / 1600, -0.5 dB at 500; B within 0.1 dB. By eye
(`<out view dir>/../kl2/KL2.blend`): A at 1600 hangs the parts apart (KL1 webbed them); A at 500 is still a web. The
ray-miss gate (< 2 %) is still missed on both props.

**Capped bowl.** Cause: the K1 clean drops the hidden gap faces of the trellis2 bowl, which opens its rim loops;
`close: outer` then fills them with a lid (skin -> input p99 7.3 % of the diagonal; KL1 baked the lid: 16.8 % ray
miss). The `keep_closed` skin (watertight, invents 0) is chosen: ray miss 0.003 / 0.013 / 0.35 %, PSNR +4.7 / +3.4 /
+0.5 dB vs bake (KL1: -6.2 / -4.4 / -10.9).

**Missed bake texels.** (b) delivered (`--miss-fallback nearest`, default in the aggressive route): it fills every
missed texel in the colour maps (fallback % = ray miss % in every cell) but moves PSNR by < 0.1 dB (the missed texels
are on invented surface the original does not show). (a) bake from the clean skin + colour transfer and (c) a larger
cage on missed faces were not done. The trellis2 hat (skin invents 17 %; its `keep_closed` skin invents the same) keeps
27 to 36 % ray miss.

**Function search on prop A** (< 2 h): it declines because a region is a whole welded component and acceptance is
all-or-nothing per region (one revolve term, loss 14.8 h vs accept 2.5 h). A hand fit of the post on the 51,200-face
LOD: cylinder radius 1.4 % of the diagonal, mean residual 0.36 h, 4 % of the area. Smallest change: sub-component
region proposals with partial acceptance; not small, not implemented.

**Not done / open.** Step 4 (a) and (c); the hat; prop webbing at 500 faces; the ray-miss gate on both props.
