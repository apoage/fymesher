# UV unwrapper, FYM-UV6: proper wrap (`fymesher uv --wrap`, opt-in)

Status: experiment `UV6` (2026-12-16). Code: `crates/fymesher-core/src/uv/wrap.rs`
(stage), `uv/param.rs` (`local_border_loop`, `tutte_local`, `tri_linf`), `uv/mod.rs` (hook before the default
segmentation). Tests: `uv/tests_uv6.rs`. Measures: `scripts/uv/wrap_measures.py`.

## 1. What it is for

Visual review of FYM-UV3 / FYM-UV4 found the default comparable to Smart UV and UV3's fewer-islands mode of limited
use, with excessive fragmentation on organic models (Keenan Crane's cow / fish). A proper wrap: few, large
islands, seams where an artist would put them (on creases, on the hidden side), stretch bounded.

The default pipeline segments first (region growing) and merges afterwards (split-then-merge). `--wrap` goes the
other way: start from whole regions bounded only by closed crease loops and add cuts only while the distortion
bound is broken.

## 2. Method (every step with its source; quotes checked in the papers' text on 2026-12-16)

1. **Regions** - flood fill across edges whose dihedral is at most `wrap.feature_deg` (60 degrees): seams on the
   model's creases, the feature-based charts of Lévy, Petitjean, Ray, Maillot 2002 (LSCM paper, section 4). An open
   crease line splits nothing; only a closed crease loop bounds a region. Regions below `min_region_share` (0.2 %) of
   the area join the neighbour with the longest shared border.
2. **Seam cost** - edge length x (1 + `visibility_weight` x V) / (1 + `curvature_weight` x dihedral / 90 deg), V = the
   larger `fymesher visibility` score (64 sphere directions) of the two faces. The visibility factor follows Seamster
   (Sheffer and Hart, "Seamster: Inconspicuous Low-Distortion Texture Seam Layout", IEEE Visualization 2002, section 6:
   "Set the weight of each interior mesh edge W(e) = V(e)|e|"); the `1 +` and the curvature discount are this lane's
   choices.
3. **Cut to a disk** - Gu, Gortler, Hoppe, "Geometry Images", SIGGRAPH 2002, section 3.2 ("Initial cut": remove a seed
   triangle, remove triangles across boundary edges, then "repeatedly identify a vertex adjacent to exactly one edge
   (i.e. a dangling edge), and remove both"). Here: border loops of the region are first joined by cheapest-cost paths
   (the paper straightens its cut paths as shortest paths; a cylinder side then opens along one ruling); a closed
   genus-0 region is opened by a cheapest-cost slit between its two geodesically farthest vertices (own choice; the
   paper adds "two adjacent mesh edges"); handles are found by the paper's face removal ordered most expensive edge
   first (the paper orders by geodesic distance from the seed), then dangling edges are pruned.
4. **Flatten** - exact isometric unroll when the cut region is developable (FYM-UV4 `param::unroll`), else LSCM
   (Lévy et al. 2002) or Tutte, then ARAP (Liu et al. 2008, injective line search), `wrap.arap_iters` 30.
5. **Cut augmentation** while L2 > `wrap.max_stretch` (1.15) or worst-triangle stretch > `wrap.max_stretch_linf` (3.0)
   (Sander et al. 2001): Gu et al. 2002 section 3.2 "Iterated cut augmentation": map the cut mesh with its border on a
   circle by Tutte's barycentric embedding (the paper uses Floater's shape-preserving weights: "any protrusion of the
   mesh experiences high geometric stretch under a Floater parametrization"), take a vertex of the triangle with
   maximal stretch as extremal point, add the shortest (here: cheapest-cost) path from it to the current boundary,
   repeat (at most `wrap.max_cuts` 16). Before that, interior cone points (angle defect, Meyer et al. 2003, above
   `wrap.cone_deg` 30) are cut to first, largest first (Seamster section 6.1 picks high-curvature terminal vertices).
   The paper stops when the stretch grows; here the bound decides.
6. **Fallback** - a region that cannot meet the bound with cuts is split in two (the pipeline's Voronoi split) and the
   parts wrapped again, up to `wrap.split_depth` 4 levels; what is left goes through the default charts
   (`report.wrap.fallback_faces`). Wrap charts are frozen (not merged, not re-routed), packed by the default packer and
   checked by FYM-UV5's exact guarantee; a chart that breaks it is split like any chart.

Not built: OptCuts / Autocuts-style joint optimisation, Variational Surface Cutting, boundary-first flattening (the
brief's list); the steps above reuse the repo's flatteners.

## 3. Measurement (pre-registered 16 public models, 8 dev / 8 held out)

Models: 5 organic, 5 hard-surface, 3 scans, 3 game props (public sets only), split before any run. Arms: default,
FYM-UV3 fewer-islands mode, `--wrap`, and two Blender references (Smart UV Project 66 deg; Minimum Stretch on sharp
seams). `wrap.max_stretch_linf` was tuned on the dev half only (2.0 -> 3.0: with 2.0 most regions exhausted the 16 cuts
and fell back to default charts). Medians:

| measure | half | default | UV3 | wrap | Blender smart | Blender min-stretch |
|---|---|---|---|---|---|---|
| islands | dev | 88.5 | 63 | 23.5 | 217.5 | 77 |
| islands | held-out | 106 | 74 | 64.5 | 185.5 | 153 |
| top-5 island area share | dev | 0.378 | 0.429 | 0.740 | | |
| top-5 island area share | held-out | 0.626 | 0.569 | 0.659 | | |
| seam length / total edge length | dev | 0.059 | 0.060 | 0.043 | | |
| seam length / total edge length | held-out | 0.104 | 0.099 | 0.074 | | |
| seam share on visible edges | held-out | 0.782 | 0.775 | 0.766 | | |
| seam share on creases | held-out | 0.581 | 0.616 | 0.675 | | |
| stretch L2 | held-out | 1.000 | 1.001 | 1.009 | | |
| stretch Linf | held-out | 1.099 | 1.099 | 2.782 | 1.805 | 7.648 |
| texel-density spread | held-out | 1.022 | 1.023 | 1.076 | | |
| packing | held-out | 0.616 | 0.622 | 0.585 | | |

Guarantee: 0 flipped and 0 overlapping triangles in every fymesher arm on all 16 models (the Blender references
overlap). Against Blender (held out, per model) wrap reaches Smart UV on islands 8/8, seam length 7/8, packing 8/8,
L2 6/8, Linf 3/8, and Minimum Stretch on islands 8/8, seam length 7/8, Linf 5/8.

Default decision (owner's rule, held out): 25 W / 19 T / 28 L, 10 cells more than 1 dB worse (mostly worst-triangle
stretch and texel-density spread). Fewer islands and worst-case stretch pull in opposite directions, so `--wrap`
stays a switch; default output is byte-identical (20 / 20 models).

Where it does not help: scans and messy meshes (non-manifold, many small regions) mostly fall back to default charts
(one scan: all faces); a CAD export with many tiny crease regions gets more islands than the default. Both are true of
this UV6 method only: since FYM-UV7 (`docs/design/UV_UNWRAP_UV7.md`) `--wrap` pairs singular edges and takes small
handles out first, so scans wrap (a squirrel scan 88 %, a bust 90 % of its surface) and feature lines are filtered.
