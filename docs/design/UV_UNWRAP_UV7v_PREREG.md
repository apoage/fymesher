# FYM-UV7v: pre-registration of the held-out set (written and committed BEFORE the first measurement run)

Task: review FYM-UV7v, part A. Second-model validation of lane FYM-UV7
(`fymesher uv --wrap` on scans, region merging on CAD, tiny-island absorption). 16 public models from the local
bench cache (`~/.cache/fymesher-bench/raw/`, public sets only; nothing private) that the lane FYM-UV7 did NOT use
(not in its 16 + 8 sets: docs/design/UV_UNWRAP_UV7.md section 1).

Prepared exactly as the lane's sets (out/unwrap_v06/uv6/scripts/prep16.py): exact-duplicate vertex weld; above
30,000 faces decimated to 20,000 with the base CLI's `decimate --allow-open` (main ce2d1b0c). Topology columns
from a read-only census before the run (census.json in this directory: duplicated triangle groups after the weld,
edges used by more than two faces).

| # | class | model | source set | raw faces | dup tri groups | singular edges | boundary edges |
|---|---|---|---|---|---|---|---|
| 1 | scan | crane-inigo-dragon | Crane | 500,000 | 0 | 0 | 0 |
| 2 | scan | obja-desert-pillar-terrain-raw-867910 | Objaverse | 816,572 | 0 | 0 | 1,900 |
| 3 | scan | obja-bull-sculpin-head-enophrys-7b56f2 | Objaverse | 1,074,221 | 5 | 64 | 8,771 |
| 4 | scan | si-apollo11-cm-exterior | Smithsonian | 241,166 | 0 | 731 | 6,060 |
| 5 | scan | si-shuttle-discovery | Smithsonian | 150,000 | 16 | 93 | 4 |
| 6 | CAD | quadwild300-gearbox | QuadWild | 128,606 | 0 | 0 | 0 |
| 7 | CAD | quadwild300-impeller | QuadWild | 26,126 | 0 | 0 | 0 |
| 8 | CAD | t10k-134705-napier-deltic-engine | Thingi10K | 131,548 | 19 | 175 | 1,612 |
| 9 | CAD | t10k-44950-mk7-extruder-part | Thingi10K | 5,280 | 0 | 0 | 0 |
| 10 | CAD | t10k-81221-nautilus-gear | Thingi10K | 6,948 | 0 | 0 | 0 |
| 11 | game prop, duplicated / non-manifold faces | kenney-kart-oobi | Kenney | 3,464 | 580 | 870 | 136 |
| 12 | game prop, duplicated / non-manifold faces | t10k-53090-sopa-coin | Thingi10K | 3,180 | 1,060 | 1,590 | 0 |
| 13 | game prop, duplicated / non-manifold faces | khr-a-beautiful-game | Khronos | 1,499,072 | 1,108 | 1,664 | 0 |
| 14 | organic closed | stanford-dragon | Stanford | 871,414 | 0 | 108 | 0 |
| 15 | organic closed | stanford-happy-buddha | Stanford | 1,087,716 | 23 | 274 | 0 |
| 16 | organic closed | unirig-tripo-carrot | UniRig / Tripo | 289,924 | 0 | 0 | 0 |

Class notes: "scan" = photogrammetry / reconstruction meshes (Crane, Objaverse scans, Smithsonian 3D); "CAD" =
engineered parts (QuadWild, Thingi10K STL). Rows 11-13 are the only class with deliberate duplicates.

Arms: `default` (no flag) | `wrap on main` (`--wrap` with main's CLI ce2d1b0c = FYM-UV6 wrap) | `wrap on the branch`
(`--wrap` with this branch's CLI = FYM-UV7 wrap). All at `--texture-size 1024 --margin-px 4`.

Measures per model (direction): islands [lower]; top5_share = 3D area share of the 5 largest islands [higher];
seam_ratio = seam length / total edge length [lower]; stretch_l2 [lower]; stretch_linf (worst triangle) [lower];
wrapped_area_share (report.wrap; main's CLI does not report it) [higher]; tiny_islands = islands of <= 2 triangles
recounted from the written atlas [lower]; packing = UV area / bounding square [higher]; seconds [reported];
flipped + overlapping (exact SAT) must be 0 + 0; 3D mesh untouched (corner positions identical, WATERTIGHT RULE).

Default rule (owner's; part D): per (model, measure) cell over islands, top5_share, seam_ratio, stretch_l2,
stretch_linf, packing; ratio oriented so that > 1 = better; tie within 2 %; a cell is "> 1 dB worse" when worse
by more than F, read under BOTH F = 1.122 (20 log10) and F = 1.259 (10 log10). Default iff W >= L AND no cell
> 1 dB worse AND the guarantee holds on all 16. `--wrap` stays a switch whatever the result.
