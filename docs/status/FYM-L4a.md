<!-- status-fragment: id=FYM-L4a; date=2026-12-06; title=L4a voxel ladder (2026-12-06, FYM-L4a + reworks L4ar-L4au, merged in `771923a`; reviewed PASS) -->
## L4a voxel ladder (2026-12-06, FYM-L4a + reworks L4ar-L4au, merged in `771923a`; reviewed PASS)

`fymesher_core::voxel` + `fymesher voxel`: voxel remesh of the outer visible shell (3-axis signed-winding vote with
leaky lines abstaining, sparse 8^3 brick sign grid, exterior flood that cannot pass a crossed node segment, narrow-band
BVH distance to the visible faces, surface nets with per-sheet vertex splitting, guarded projection, optional QEF) and
`vc_ours` = one voxel remesh at 8 x the largest budget + QEM (`decimate`, unchanged) to each budget. Always closed,
edge-manifold, outward, deterministic (1 vs 16 threads byte-equal); tests `crates/fymesher-core/tests/voxel.rs` (32)
+ `crates/fymesher-cli/tests/voxel_cli.rs` (6) + unit tests in `voxel/guard.rs` (7) and `voxel/extract.rs` (1). Method, design choices and the rejected alternatives: module docs and
docs/API.md `fymesher voxel`.

Measured (release, dev box shared with other jobs: walls indicative; `/usr/bin/time -v` peaks; distances
`fymesher dist --samples 100000`, as fractions of the bounding-box diagonal; hidden = area share never seen by
`fymesher visibility`, 64 directions). `vc` = `fymesher voxel --budgets 8000,2000,500` (one run, wall/peak of the
whole ladder), `qem` = `fymesher decimate --target-faces B`.

| input (tris, hidden in) | voxel surface faces, ladder wall, ladder peak | B | vc faces / comp | vc mean r->c / c->r, Haus | vc hidden | qem faces / comp | qem mean r->c / c->r, Haus | qem hidden |
|---|---|---|---|---|---|---|---|---|
| icosphere 1,280 (0) | 63,912 f, 0.4 s, 26 MB | 500 | 500 / 1 | 0.00098 / 0.00097, 0.0040 | 0 | 500 / 1 | 0.00087 / 0.00087, 0.0031 | 0 |
| cylinder 2,400 (0) | 51,504 f, 4.3 s, 37 MB | 500 | 500 / 1 | 0.00051 / 0.00052, 0.0048 | 0 | 500 / 1 | 3e-9, 9e-9 | 0 |
| double shell 163,840 (0.485) | 64,032 f, 0.7 s, 36 MB | 8000 / 2000 / 500 | exact / 1 | r->c vs the OUTER shell at 8000 / 2000 / 500: 0.000075 / 0.00027 / 0.00105 | 0 | exact / 2 | r->c vs the OUTER shell at 8000 / 2000 / 500: 0.00013 / 0.00052 / 0.00208 | 0.485 |
| double shell 2,621,440 (0.485) | 64,032 f, 14.3 s, 400 MB | 8000 / 2000 / 500 | exact / 1 | r->c vs the OUTER shell at 8000 / 2000 / 500: 0.000073 / 0.00027 / 0.00106 | 0 | exact / 2 (22 s, 562 MB) | r->c vs the OUTER shell at 8000 / 2000 / 500: 0.00013 / 0.00051 / 0.00201 | 0.485 |
| crate working copy 73,321 (0.064, open) | 49,256 f, 0.4 s, 24 MB | 8000 / 2000 / 500 | exact, closed / 1 | 0.0026 / 0.0035 / 0.0069 (r->c), Haus 0.037-0.039 | 0.023-0.028 | 7,999 / 1,999 / **1,485 (stall)**, not manifold, 6-7 comp | 0.0007 / 0.0043 / 0.0120, Haus 0.019 / 0.029 / 0.104 | 0.033-0.054 |
| barrel work copy 200,000 (0) | 53,080 f, 0.7 s, 48 MB | 8000 / 2000 / 500 | exact / 1 | 0.00051 / 0.00116 / 0.00322 | 0 | exact / 1 | 0.000065 / 0.00038 / 0.00215 | 0-0.0003 |
| private scan A 1,001,266 (0.021) | 55,708 f, 6.9 s, 777 MB | 8000 / 2000 / 500 | 8000 / **3540 (stall)** / 3540, 4 comp | 0.00126 / 0.00249 / -, Haus 0.017-0.023 | 0.0015-0.0105 | exact / 1 (9-11 s, 777 MB) | 0.00026 / 0.00104 / 0.00327, Haus 0.004-0.022 | 0.014-0.019 |

- **1 GB rule**: the 2.6 M double shell at the resolution a 50k output needs (`--faces 50000`: 400,008-face voxel
  surface, cell 0.49 % of the side, 216^3 nodes): peak **401 MB**, 12.5 s (visibility 7.8 s, sign 0.2 s, extraction
  2.1 s); the sparse structures were 20.6 MB (3,485 per-node bricks, 12 B per per-node-brick node). The peak is the
  input + visibility, not the grid.
- **Private scan A at 3,198 faces vs the professional LOD** (all three measured to the raw scan): theirs mean r->c
  0.00047, Haus 0.0051, 1 component, hidden 0.021; plain QEM 0.00064, 0.0067, 1 comp, hidden 0.017; **ours (vc)
  0.0034, 0.025, 9 components, hidden 0**. Ours loses clearly (5-7x the professional LOD's mean error).
- **Where the ladder wins**: hidden-shell inputs (double shell: hidden 0.485 -> 0, one component, about half the error
  of QEM on the visible shell at every budget, because QEM spends half its faces inside) and open / broken working
  copies (crate: closed manifold at every budget, reaches 500 where QEM stalls at 1,485, lower error at 2000 / 500).
  **Where it loses**: clean closed inputs (barrel, quickstart meshes: QEM of the original is 1.1-8x more accurate; the
  voxel step rounds sharp edges, up to ~0.5 cell), thin-part props (scan A: planks about a cell thick break into
  crumbs, QEM on the voxel surface stalls at 3,540 faces with 12,211 refused collapses; the stall cause (review
  REV-FYM-L4a item 4) is the link condition on the sub-voxel planks (63 % of the refusals: both sides of a plank about
  0.86 cells thick share neighbours), not the few 2-face zero-VOLUME "pillow" crumbs it also leaves, whose area is
  2e-5 to 5e-3), and crate Hausdorff (0.037 vs 0.019 at 8000: thin slats lost at a 1.7 % cell).
- For lane L5 (not done here, `DecimateParams` untouched): crumb / island drop before QEM (the project’s `islands` rule),
  a stall repass, locked vertices, visibility weights; the voxel step should take its cell from the thin parts too.
- **Ladder LODs can self-intersect, like plain `decimate`** (S5 of REV-FYM-L4a; counted, not fixed: it needs an
  intersection-free QEM, lane L5). `closed_manifold: true` in the ladder JSON means closed and edge-manifold only,
  self-intersections are not checked. Counted with exact predicates (L4ar): scan A LODs 139 / 707 crossing face pairs
  (8000 / 3,560), crate 3 / 13 / 26, barrel 0 / 0 / 32 (8000 / 2000 / 500); plain QEM of the inputs also crosses
  (review: barrel 11-49, scan 18-153, crate 582-873 pairs).

### L4ar rework (2026-12-06, FYM-L4ar): vertex moves without self-intersections

The review (REV-FYM-L4a, M1) found that projection and `--sharp` crossed faces on valid input (private scan A, closed
and manifold: 5 pairs at the ladder cell, 66 at the `--faces 3198` cell; cubes touching at a corner with `--sharp`;
a holed sphere folded two faces back to back). Every move now goes through `voxel/guard.rs` (module docs): it is kept
only if no incident face touches or crosses another face, no edge folds (normal cos < -0.9) and the vertex stays
1e-3 cell from every vertex it shares no face with; otherwise it backs off to 1/2, 1/4, 1/8 of the move or stays.
Also: a memory bound with three checks (`max_faces`, 20 M estimated faces, about 4 GB peak for a single shell; `max_crossings`, 3e8, about 11 B per crossing, counting ALL faces incl. hidden; and the actual surface cells, `2 x cells` vs `max_faces`, which catches hidden closed bubbles): inputs that used to abort under an 8 GB address-space cap (exit 134), such as 43^3 octahedra at cell 0.0016 or icosphere 4 + 200 hidden copies at cell 0.0016, now exit 2 with one line, and `voxel cube.obj --cell 0.0005` is exit 2 with a one-line error, budgets below 4 refused, `--faces` with `--cell` /
`--budgets` a one-line error, a `note:` on stderr when the cell is clamped, `-o` equal to the input refused.

Measured (release, `fymesher voxel --cell C`, raw voxel surface, projection on unless noted; pairs = crossing or
touching face pairs, folds = edges with normal cos < -0.99, both with exact predicates; distances two-sided in cells,
`fymesher dist --samples 100000`, the double shell against its outer shell):

| input, cell | pairs / folds before -> after | Hausdorff before -> after | mean before -> after | moves kept / backed off / still short |
|---|---|---|---|---|
| cube 0.05 | 0 / 0 -> 0 / 0 | 0.585 -> 0.585 | 0.0150 -> 0.0150 | 2402 / 0 / 0 |
| cube 0.05 `--sharp` | 0 / 0 -> 0 / 0 | 0.165 -> 0.165 | 0.0026 -> 0.0026 | QEF 236 / 0 / 0 |
| cylinder 0.04 (96 seg.) | 0 / 0 -> 0 / 0 | 0.524 -> 0.524 | 0.0132 -> 0.0132 | 4684 / 0 / 0 |
| cylinder 0.04 `--sharp` | 0 / 0 -> 0 / 0 | 0.182 -> 0.182 | 0.0052 -> 0.0052 | QEF 3475 / 0 / 0 |
| quickstart icosphere 0.05 | 0 / 0 -> 0 / 0 | 0.061 -> 0.061 | 0.0061 -> 0.0061 | 7526 / 0 / 0 |
| double shell 163,840, 0.02 | 0 / 0 -> 0 / 0 | 0.008 -> 0.008 | 0.0024 -> 0.0024 | 47150 / 0 / 0 |
| crate 73,321, ladder cell 0.0172 | 0 / 2 -> 0 / 0 | 3.80 -> 3.80 | 0.1425 -> 0.1428 | 23206 / 300 / 132 |
| crate, `--sharp` | **48** / 4 -> **0** / 0 | 3.67 -> 3.67 | 0.1271 -> 0.1273 | QEF 24027 / 218 / 1 |
| barrel 200,000, ladder cell 0.0119 | 0 / 0 -> 0 / 0 | 0.594 -> 0.594 | 0.0356 -> 0.0356 | 26398 / 0 / 0 |
| barrel, `--sharp` | 0 / 0 -> 0 / 0 | 0.521 -> 0.521 | 0.0268 -> 0.0267 | QEF 26083 / 50 / 0 |
| private scan A, ladder cell 0.0235 | **5** / 1 -> **0** / 0 | 2.61 -> 2.61 | 0.0899 -> 0.0901 | 25010 / 167 / 54 |
| private scan A, `--faces 3198` cell 0.0372 | **66** / 3 -> **0** / 1 | 2.62 -> 2.62 | 0.1827 -> 0.1827 | 7284 / 201 / 103 |

- The one fold left on scan A at the coarse cell is in plain surface nets (`--no-project` has it too, byte-identical
  before and after): a plank thinner than a cell, outside the documented range (>= 1.42 cells); the moves add none.
- **Accuracy cost**: none measurable on the bounds. The smooth bound (0.25 cell) and the sharp bound (1 cell) hold,
  and `--sharp` still takes the cube from 0.585 to 0.165 cells (cylinder 0.524 -> 0.182). Means change by <= 0.0003
  cell. Clean inputs without `--sharp` lose no move at all (0 backed off, 0 short; barrel with `--sharp`: QEF 50 backed off, projection 13 backed off / 5 short); the refusals are on the broken crate and the scan.
- **Time and memory cost**: the guard runs single-threaded, about 10-15 us per vertex. Projection stage at the
  ladder's resolution (50-56 k faces): 0.004-0.03 s -> 0.12-0.4 s (indicative, shared box; 10-30x, not 1.3x); the quickstart icosphere at `--cell 0.005` (1.5 M
  faces): 0.12 -> 11.6 s; at `--cell 0.0014` (19.1 M faces, just under the memory bound): total 35 -> 170 s, peak
  3.54 -> 3.81 GB. Ladder peaks unchanged (scan A 777 MB, crate 26 MB, barrel 47 MB). The scan A ladder now stalls
  at 3,560 faces (3,540 before).
- Refused tries by rule (`guard` in the JSON), scan A at 0.0372: fold 257, inverted 190, intersection 8, near
  vertex 8.
