# UV_UNWRAP v01: fymesher's own UV unwrapper (FYM-UV1)

Status: built; second pass FYM-UV2 (section 5) is the default (fymesher-core `uv`, CLI `fymesher uv`, router module `uv.unwrap`); measured with the FYM-X1b harness
(section 4). No baking: the output is UVs only. Interface: docs/API.md "FYM-UV1".

Decision 2026-12-13 (FYM-OQ-22): aim to outperform manual UV unwrapping by reimplementing the published
methods listed below in Rust.

## 1. Pipeline and sources

| stage | method | source | how it entered the code |
|---|---|---|---|
| welding / adjacency | exact-position weld; an edge joins 2 faces only when exactly 2 faces use it with opposite directions | standard | written |
| 1 charts | greedy region growing; cost = 2 x normal deviation + 4 x normal seam + 0.01 x roundness change + 6 x border straightness reward (min(0, (l_out - l_in)/(l_out + l_in))); stop at cost 2; hard cone 75 deg | Lévy, Petitjean, Ray, Maillot 2002 (LSCM paper, section 4, segmentation); cost terms and default weights of xatlas `ClusteredCharts` (MIT) | re-written from the formulas, not line-ported |
| 1 seeds | farthest-point: next seed = free face farthest (centroid-step Dijkstra) from every chart so far | farthest-point sampling (Eldar et al. 1997), as the brief asks | written |
| 1 disks | Euler characteristic 1 + one fan per vertex, else a two-seed graph-Voronoi split (double sweep), recursively | standard topology | written |
| 2 initial map | LSCM, two far-apart pinned vertices, normal equations + sparse Cholesky (`faer` 0.24, already a dependency) | Lévy et al. 2002 | written |
| 2 fallback start | Tutte embedding, border on a circle by arc length, uniform weights (valid for a disk) | Tutte 1963; Floater 1997 | written |
| 2 refinement | ARAP local/global (closest rotation per triangle, one prefactored global solve), free border | Liu, Zhang, Xu, Gotsman, Gortler 2008 | written |
| 2 flip-free | line search: largest step before any triangle's signed area reaches 0, x 0.8 | Smith and Schaefer 2015 | written |
| 2 bound | Sander L2 stretch per chart; a chart above `max_stretch` or that flips / overlaps itself is split and redone | Sander, Snyder, Gortler, Hoppe 2001 | written |
| 2 merge | neighbour charts ranked by shared border / smaller perimeter, matched batches, kept when the union is a disk, valid, L2 <= `merge_stretch` and fills its rectangle >= min(parts, 0.7) | farthing 0.24 `uv::param::merge_charts` (MIT-0) | re-written from its source |
| 3 rotation | minimum-area enclosing rectangle by rotating calipers on the convex hull, longer side along U | Freeman and Shapira 1975; Andrew 1979 | written |
| 3 placement | conservative texel bitmap per chart, Chebyshev-dilated by the margin, first free position in row-major order, 0 / 90 deg | xatlas bitmap packer (MIT) | re-written, simplified (no brute-force / best-fit search) |
| 3 scale | texels-per-unit search: start at 70 % fill, move to the largest scale that fits | farthing `parameterize` (MIT-0) | re-written |
| 4 checks | flips (signed area < -1e-12), overlaps (exact SAT on the 6 edge normals, touching is not overlap), [0, 1]^2; on failure split the offending charts and re-pack (6 rounds), else `Error::Uv` | scripts/uv/uv_metrics.py definitions (FYM-X1b) | written |

UVs are snapped to multiples of 2^-24 so the glTF `1 - v` values written for `.glb` are exact and the checks hold for
the file as written. Positions and triangles are never changed (seams only split UV wedges).

## 2. Determinism
No hash-map iteration decides anything (welding maps by key; edge lists are read per key; heaps break ties by face
index); charts are solved with rayon and collected in input order. Test: `uv1_deterministic_across_thread_counts`
(1 / 8 / 16 threads, equal bits) and the CLI test (3 processes, equal bytes).

## 3. What is left (ranked)
1. Border straightness: smooth chart borders after growing (xatlas' chart-border straightening / a boundary
   relaxation pass) and weigh straightness in the merge score; the main readability loss against uvunwrap.
2. Linf: split or refuse merges whose worst triangle stretch exceeds a bound (the merge test only bounds L2).
3. Packing density: try more placements per chart (xatlas brute-force / best-fit) and fill the unused atlas height
   by a final scale-up; uvunwrap packs 0.69 vs our 0.65 median on the X1b set.
4. Speed: 5-10x slower than uvunwrap (packing dominates: up to 12 scale tries, each a full re-raster).
5. Seed relaxation (xatlas `maxIterations`, Lloyd-style re-seeding) is not implemented: one growth pass only.

## 4. Measurements (FYM-X1b harness, scripts/uv/uv_metrics.py unchanged; arm `fymesher-uv` in scripts/uv/methods.py)
Same gutter for every arm: 4 px at 1024. uvunwrap 0.3.0 and xatlas-tuned re-run fresh; Blender Smart UV 66 = stored
X1b rows. Inputs: the 16 X1b meshes and the 12 public generated models of FYM-GM1 decimated to 5 % with `fymesher
decimate` (688 .. 76,282 triangles). Seconds = the CLI's own `unwrap_seconds` (load / save excluded, like the
in-process arms). Full tables: out/unwrap_v02/table.md (not in the repository).

| set | arm | qualified (0 flips, 0 overlaps) | median islands | median single-tri islands | median stretch L2 | median Linf | median straight share | median packing | median s |
|---|---|---|---|---|---|---|---|---|---|
| X1b 16 | fymesher-uv | 16/16 | 18 | 0 | 1.006 | 2.63 | 0.77 | 0.65 | 0.27 |
| X1b 16 | uvunwrap | 16/16 | 47.5 | 12.5 | 1.002 | 1.41 | 0.83 | 0.69 | 0.03 |
| X1b 16 | xatlas-tuned | 14/16 | 49.5 | 9.5 | 1.012 | 2.38 | 0.85 | 0.60 | 2.35 |
| X1b 16 | blender-smart66 (stored) | 6/16 | 125 | 48 | 1.011 | 1.67 | 0.88 | 0.47 | 0.00 |
| generated 12 | fymesher-uv | 12/12 | 34.5 | 3 | 1.006 | 5.17 | 0.26 | 0.63 | 0.72 |
| generated 12 | uvunwrap | 12/12 | 194.5 | 74.5 | 1.001 | 2.61 | 0.49 | 0.60 | 0.14 |
| generated 12 | xatlas-tuned | 3/12 | 212.5 | 57.5 | 1.028 | inf | 0.64 | 0.52 | 5.45 |

fymesher-uv vs uvunwrap, meshes better / equal / worse: X1b 16: islands 16/0/0, single-tri islands 12/4/0, stretch L2
1/3/12, Linf 2/1/13, straight share 3/1/12, packing 3/0/13, seconds 1/0/15. Generated 12: islands 12/0/0, single-tri
12/0/0, stretch L2 0/1/11, Linf 0/0/12, straight share 0/0/12, packing 6/0/6, seconds 0/0/12.
Under the X1b ranking rule (pre-registered there; weights 2 on islands / single-tri / L2 / straight share) uvunwrap
still scores slightly better: 21.06 vs 21.62 (X1b 16) and 18.67 vs 19.42 (generated 12). Peak RSS of the CLI: at most
145 MB (hi3dgen-bowl, 31,770 tris); 94 MB on 76,282 tris.

Reading: the pass line holds everywhere, and the maps are far less fragmented (2.6x / 5.6x fewer islands, almost
no single-triangle islands), but chart borders are ragged (region growing + merging; straight share 0.26 on the
generated set) and the worst triangle stretch (Linf) is higher (large merged charts flattened by ARAP).

## 5. FYM-UV2: second pass (chart borders, Linf bound, packing), now the defaults

Every new stage is a published method; the defaults were chosen on a DEV half (14 meshes) and checked on a held-out
half (14 meshes, split by object before the first run). Full numbers: the FYM-UV2 hand-back and out/unwrap_v03/ (not
in the repository).

| stage | method | source | default |
|---|---|---|---|
| border re-routing | every border shared by two charts runs between two chart corners (>= 3 charts, or 2 charts and the mesh border); it is replaced by the shortest edge path between the same corners inside a 3-ring band of the two charts, edge cost = length x (1 + (1 - feature strength)), feature strength = dihedral / seam angle clamped to [0, 1]; kept only if strictly cheaper, both charts stay disks, and (after merging) both re-flatten validly with no growth of their L2 or Linf stretch | Sander, Wood, Gortler, Snyder, Hoppe 2003 "Multi-chart geometry images", section 4 (boundary optimisation) | on, after segmentation and on the final charts |
| merge straightness | merge ranking x (1 + w x crookedness of the shared border) | xatlas' straightness reward (MIT), applied to the merge ranking | off (w = 0: no DEV gain) |
| Linf bound | a chart whose worst triangle stretch (Sander Linf) exceeds `max_stretch_linf` is split and redone like the L2 bound; merges above it are refused; ARAP vs start: the map inside both bounds wins | Sander, Snyder, Gortler, Hoppe 2001 | 1.1 |
| rotations | 0 / 90 / 180 / 270 degrees per chart, best (lowest bottom, then row, then column) | xatlas bitmap packer (MIT) | 4 rotations |
| chart order | height, then area | xatlas; Lévy et al. 2002 'Tetris' packing | off (area order kept: lower DEV score with height order) |
| row pruning | every atlas row keeps its longest free run; a row band that cannot hold the chart's widest row is skipped (exact: same placements) | standard bitmap packing bookkeeping | on (output bytes unchanged: 28 / 28 meshes identical to UV1 in UV1 mode) |

UV1 behaviour: `--max-stretch-linf 0 --params '{"border":{"reroute":false},"pack":{"rotations":2}}'` (byte-identical
to the UV1 CLI on all 28 comparison meshes).

Results (fresh uvunwrap 0.3.0 and xatlas-tuned rows; X1b ranking rule, lower = better; 2-arm = ours v2 vs uvunwrap):

| set | ours v1 | ours v2 | uvunwrap | xatlas-tuned | blender smart66 (stored) | 2-arm v2 / uvunwrap |
|---|---|---|---|---|---|---|
| X1b 16 | 29.88 | 24.12 | 31.00 | 42.81 | 53.69 | 15.31 / 20.69 |
| generated 12 | 26.42 | 19.83 | 28.42 | 45.33 | - | 14.25 / 21.75 |

Medians, ours v2 (X1b 16 / generated 12): islands 49 / 112.5 (uvunwrap 47.5 / 194.5), single-triangle islands 0.5 /
4.5 (12.5 / 74.5), L2 1.000 / 1.000, Linf 1.10 / 1.10 (1.41 / 2.59), straight share 0.82 / 0.55 (0.83 / 0.49),
packing 0.681 / 0.648 (0.687 / 0.602), 0 flips and 0 overlaps on 28 / 28.

Reading and costs: most of the gain comes from the Linf bound, which trades UV1's very low island count (18 / 34.5)
for near-isometric charts (L2 1.000, angle distortion ~0); the island count is now about uvunwrap's on X1b (49 vs
47.5) and below it on the generated set (112.5 vs 194.5). Border
re-routing helps a little (it cannot make an edge path on an irregular triangulation straight in UV: the straight
share counts runs that turn < 10 degrees between edges). Speed is NOT at the target: median seconds 0.48 / 2.0 vs
uvunwrap 0.06 / 0.20 (many small charts make packing slower; the row pruning is exact but gives little).
