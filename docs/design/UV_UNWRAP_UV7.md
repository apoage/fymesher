# FYM-UV7: `fymesher uv --wrap` on scans and CAD (region cleanup, region merging, tiny-island merging)

Status: in progress (lane FYM-UV7). Opt-in: everything here acts only under `--wrap` (`wrap.on`); the default
`fymesher uv` output is unchanged.

## 1. Pre-registration (written and committed BEFORE the first measurement run, 2026-12-17)

Sets (all public, from the local bench cache; nothing private):

- UV6's 16 models, unchanged, with UV6's halves (out/unwrap_v06/uv6/inputs16/manifest.json, prepared by UV6's
  prep16.py): DEV (tuning allowed) = crane-blub, f360-45907, gso-schleich-lion, gso-threshold-porcelain-teapot,
  kenney-washer-dryer, obja-diane-iv (bust), rocker-arm, stanford-bunny. UV6-HELD = crane-spot, fandisk, gso-squirrel,
  kenney-firetruck, khr-boombox, quadwild300-bracketinches, si-helen-keller-bust, t10k-70922-atari-cartridge-housing.
  Note: the UV6-held models were already seen by the UV6 hand-back and are named in the UV7 brief (fandisk, squirrel,
  helen bust); they are held-out for tuning (no parameter is chosen on them) but not unseen.
- NEW-HELD (8, never used by UV6, never used for tuning): scans si-lincoln-life-mask, stanford-armadillo,
  gso-reef-star-cushion-flipflops-size-8-black, gso-tag-dishtowel-green; CAD quadwild300-hub,
  quadwild300-lowercontrolarm, f360-49896-6387ac02-0000-0032e, abc-00000050. Prepared exactly as UV6's set
  (exact-duplicate weld; above 30,000 faces decimated to 20,000 by the base CLI's `decimate --allow-open`).
- HELD-OUT for the owner's default rule = UV6-HELD + NEW-HELD (16 models); NEW-HELD is also reported alone.

Arms: `default` (no flag) | `uv6wrap` (`--wrap` of the base CLI = main 767972e9) | `uv7wrap` (`--wrap` of this
branch) | Blender Smart UV Project 66 degrees (view file only; UV6's numbers stand for it).

Measures per model (direction): islands [lower]; top5_share = area in the 5 largest islands [higher]; seam_ratio =
seam length / edge length [lower]; stretch_l2 [lower]; stretch_linf (worst triangle) [lower]; wrapped_area_share
(report, wrap arms) [higher]; tiny_islands (islands of <= 2 triangles, measured on the written atlas) [lower];
packing [higher]; seconds [lower; reported, not in the rule]; flipped + overlapping (exact) must be 0.

Default rule (the owner's, applied to uv7wrap vs default on the 16 held-out models): per (model, measure) cell over
islands, top5_share, seam_ratio, stretch_l2, stretch_linf, packing: ratio oriented so that > 1 = better; tie within 2
%; a cell is "> 1 dB worse" when worse by more than a factor F. The owner has not fixed F: reported under BOTH
readings, F = 1.122 (20 log10, amplitude dB) and F = 1.259 (10 log10, power dB). Default iff W >= L AND no cell > 1 dB
worse AND the guarantee holds on all 16. `--wrap` stays a switch whatever the result (the flip is the lead's and the
owner's).

Bake: UV6's 4 textured props (out/unwrap_v06/uv6/inputs_bake4: boombox, water-bottle, chair-damask, lantern),
UV6's bake script; PSNR within 0.5 dB of the default arm counts as "no loss".

## 2. Why UV6's wrap fell back (diagnosis, measured on main 767972e9)

- Scans: the brief's assumption (too many, too ragged feature regions) does not hold: UV6 found ONE region on the
  squirrel and both busts. Their surfaces carry topological noise: Euler characteristic -194 on the squirrel (genus
  98), genus about 11 and 12 on the two busts (one border loop each), while the genus-0 blobs (crane-blub, lion) wrap.
  A diagnostic build (an eprintln at every exit of `try_wrap`) showed every attempt, the whole region and every Voronoi
  half down to about 600 faces, ending at the cut limit with L2 stretch up to about 9500: the cut graph that opens the
  dozens of tiny handles tears the map apart.
- Washer-dryer (game prop): 271 duplicated triangles and 368 edges used by four faces (coincident sheets); 542 faces
  have all three edges singular, and the unwrapper's adjacency makes every singular edge a seam, so each of those faces
  is its own island in EVERY arm (the default unwrap has 572 islands, 546 of them with one or two triangles).
- CAD: regions are feature-bounded and frozen, so the default pipeline's merging never sees them (fandisk 6 -> 12).

## 3. Method (all under `wrap.on`; each step a named parameter, defaults in docs/API.md, FYM-UV7 section)

1. Singular edges (`wrap.pair_singular`): the half-edges of an edge used by more than two faces are paired, opposite
   directions only, flattest continuation first. Guéziec, Taubin, Lazarus, Horn 2001, "Cutting and Stitching:
   Converting Sets of Polygons to Manifold Surfaces" (IEEE TVCG) cut a mesh at its singular edges into manifold pieces;
   the pairing here is that cut seen from the faces (the mesh itself is not changed). NOT opened in this lane (cited
   from the title only; the method is a plain greedy pairing).
2. Topological noise (`wrap.handle_share`): Guskov and Wood 2001, "Topological Noise Removal", Graphics Interface 2001
   (opened, sections 1.3, 2.2, 2.3): "a small region is grown around a seed face" in Dijkstra order over the dual graph
   inside an epsilon-ball; when "the genus of the grown region becomes non-zero" a handle lies inside, and only handles
   "completely contained in small regions of the mesh" are removed; the paper then cuts the mesh and seals the holes.
   Here the mesh is not touched (WATERTIGHT RULE): the smallest grown region with genus > 0 is taken out of the wrap
   regions (its faces go to the default charts), which leaves the region one handle fewer. Radius = `handle_share` x
   bounding-box diagonal over centroid distances (the paper uses dual hop counts 4 to 12 on 184K to 4M faces).
3. Feature lines (`wrap.feature_lo_deg`, `wrap.min_line_share`): Lévy, Petitjean, Ray, Maillot 2002, "Least Squares
   Conformal Maps for Automatic Texture Atlas Generation", section 3.1 "Detect Features" (opened; Algorithm 1 grows a
   feature curve from a sharp edge and keeps it only "if (length(detected_feature) > min_feature_length)"): edges
   above the low angle that join at vertices form lines; a line counts only with at least one edge above
   `feature_deg` (hysteresis) and a length of `min_line_share` x the diagonal. Note: UV6's wrap.rs and design doc cite
   this paper's "section 4" for feature-bounded charts; the segmentation is its section 3.
4. Small regions: UV6's join of regions below `min_region_share` into the neighbour with the longest shared border is
   kept. Boundary smoothing: the region borders after the line filter are feature lines (seams belong on them); the
   FYM-UV2 shortest-path straightening (`borders::straighten`, Sander et al. 2003; D-Charts section 3.3 does the same:
   "we find the shortest path, within the fuzzy area, between these points") is not applied to wrap regions (it would
   move seams off creases, and it requires both parts to stay disks, which closed wrap regions are not).
5. Region merging (`wrap.merge`, `wrap.merge_curv_deg`, `wrap.merge_tries`): Sander, Snyder, Gortler, Hoppe 2001,
   "Texture Mapping Progressive Meshes", section 4.1 (opened): "We iteratively apply the merge operation with lowest
   cost" (here: largest shared border first, in batches of disjoint pairs). Cheap test: Julius, Kraevoy, Sheffer 2005,
   "D-Charts", section 3.3 "Merging charts" (opened): "Adjacent charts can be merged if the Gaussian curvature along
   their shared boundary is zero" (here: the summed absolute angle defect at the border vertices that become interior,
   at most `merge_curv_deg`). Real test: Zhou, Snyder, Guo, Shum 2004, "Iso-charts", section 3 (opened): "we merge
   small charts together if the parameterization stretch of the merged chart is less than the user specified stretch
   value" (here: the union is wrapped again by UV6's cut / flatten / augment and kept when within both stretch bounds
   and its cut is shorter than the two charts' cuts plus the shared border). Fill rule (`wrap.merge_min_fill`, added
   after the first full run, where abc-00000050's packing fell to 0.225 of the default's): the union must also fill its
   bounding rectangle at least min(fill of either chart, `merge_min_fill`), the rule of the default pipeline's merge.
6. Tiny islands (`wrap.tiny_faces`): after all charts are solved, an island of at most `tiny_faces` triangles is
   taken apart and each triangle is unfolded onto a neighbouring chart across the shared edge (the unfolding step of
   FYM-UV4's `param::unroll`), kept only when the chart stays a disk, its map valid and its stretch within the bound.
7. Cap (`wrap.cap_default`): the default unwrap of the same model is run too; when the wrap result has more charts, the
   default result is returned and `report.wrap.kept_default` is true.
8. Splitting depth (`wrap.split_depth` 4 -> 8, a changed default): after steps 1-3 most remaining scan failures were
   parts that still wrapped above the L2 bound; halving further fixed them on the dev half (diane 625 -> 234 islands,
   wrapped share 0.17 -> 0.88; lion 24 -> 11; teapot 25 -> 14; every other dev model equal or better). Chosen on the
   dev half only.

Tried and dropped (dev half): a "peel" step that cut off the faces above `max_stretch_linf` from a part that met the
L2 bound (counter `fail_bound_linf_only` showed 0 such parts on all dev scans: they fail on L2, never on Linf alone);
`cone_deg` 360 and `max_cuts` 32 (no change in islands or wrapped share).

## 4. Results (pre-registered sets and arms; default and UV6 wrap from main 767972e9, UV7 wrap from this branch)

Medians per split (islands / top-5 area share / seam ratio / L2 / Linf / packing / wrapped share / islands of <= 2
triangles / seconds):

| split | arm | islands | top5 | seam | L2 | Linf | pack | wrapped | tiny | s |
|---|---|---|---|---|---|---|---|---|---|---|
| dev 8 | default | 88.5 | 0.38 | 0.059 | 1.00 | 1.10 | 0.66 | - | 0.5 | 1.7 |
| dev 8 | UV6 wrap | 23.5 | 0.74 | 0.043 | 1.01 | 2.73 | 0.65 | - | 2.5 | 8.6 |
| dev 8 | UV7 wrap | 12.5 | 0.89 | 0.030 | 1.03 | 2.75 | 0.64 | 1.00 | 0 | 15.4 |
| held-out 8 (UV6) | default | 104 | 0.63 | 0.104 | 1.00 | 1.10 | 0.62 | - | 0.5 | 1.4 |
| held-out 8 (UV6) | UV6 wrap | 62.5 | 0.66 | 0.074 | 1.01 | 2.68 | 0.60 | - | 3.5 | 2.3 |
| held-out 8 (UV6) | UV7 wrap | 58 | 0.88 | 0.041 | 1.01 | 2.84 | 0.61 | 0.97 | 0 | 4.5 |
| new held-out 8 | default | 95.5 | 0.44 | 0.068 | 1.00 | 1.10 | 0.67 | - | 1.5 | 1.6 |
| new held-out 8 | UV6 wrap | 46.5 | 0.60 | 0.061 | 1.00 | 2.44 | 0.69 | - | 3 | 7.9 |
| new held-out 8 | UV7 wrap | 43.5 | 0.73 | 0.048 | 1.00 | 2.40 | 0.65 | 0.98 | 0 | 16.2 |

flipped + overlapping: 0 + 0 on all 72 outputs. "wrapped" for the two main arms is not reported by main's CLI (UV6
wrapped almost no scan surface: every scan region ended at the cut limit, section 2). Seconds were measured with
other lanes' jobs on the machine; UV7's include the default unwrap run by `cap_default`.

Owner's default rule (win / tie / loss per cell, at most one cell more than 1 dB worse, guarantee): FAILS under both
readings. F = 1.122: held-out 16 W/T/L 52/15/29 with 18 cells worse than F; new held-out 8 29/8/11 with 9. F = 1.259:
held-out 16 52/15/29 with 15; new held-out 8 29/8/11 with 8. All but two of the bad cells are Linf (the wrap bound
3.0, kept by the brief, against the default's 1.1); the others are packing on abc-00000050 (0.22 of the default's)
and quadwild300-bracketinches (0.41).

Known weakness: merged CAD charts can be long and bent (abc-00000050 packing 0.68 default, 0.33 UV6 wrap, 0.15 UV7
wrap; bracketinches 0.58 / 0.53 / 0.24; teapot 0.66 / 0.63 / 0.34), although `merge_min_fill` holds per merge; the
cause was not measured in this lane (open question in the hand-back).
Per-model rows, the view file and the bake check: the hand-back of the lane and out/unwrap_v07/.

Bake check (4 textured props, 1k base colour + normal, PSNR of 4 unlit views, UV7 wrap minus default): boombox -0.20 dB,
water bottle +0.53, chair (damask) -0.53, lantern -0.10; 3 of 4 within the pre-registered 0.5 dB, the chair 0.03 dB
outside; no seam line visible at render size. WATERTIGHT: `--wrap` output triangles equal the input's on 6 models.
