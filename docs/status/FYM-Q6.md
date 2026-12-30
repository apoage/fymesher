<!-- status-fragment: id=FYM-Q6; date=2026-12-16; title=FYM-Q6 quad LODs at large budgets: the ring collapse and the walk check a change locally (same output bytes) -->
## FYM-Q6 quad at large budgets: up to 7x faster (1.1x to 7.3x at 16,000 to 32,000 triangles, 5x to 8x on a 16000,4000,1000 chain), same output bytes (2026-12-16)

- Cause: the LOD ring collapse (`quad/lod.rs` `reduce_guarded` -> `apply_ring`) rebuilt the whole mesh and ran the full
  `PolyMesh::check` for every ring it TRIED (17,532 tries for 550 taken rings on armadillo at 32,000): O(faces) per
  try, so the stage grew like budget^2.3 to 2.9 (armadillo 32,000: 881 s of a 948 s run). The triangle-pairing walk
  (`cleanup::pair_by_walk_keep`) did the same with two full checks per candidate path.
- Fix (default, output-identical): `StepTables` computes the defect count of a ring's or a path's result from the faces
  it touches (edges, directed edges, pinch fans, the triangulation's diagonal choices, duplicate faces; the global
  degeneracy threshold is bracketed and summed exactly in `check`'s order only when an area falls inside the bracket);
  the result mesh is built only for the ring that is taken; the fold count is carried from step to step. Debug builds
  compare every decision, count and result with the old path. Cancel checkpoints added to both loops.
- Measured (dev box, 4 threads): 16,000 triangles abc-00000050 106.5 -> 23.5 s, si-lincoln-life-mask 35.5 -> 46.2 s
  (box load; that cell takes 6 rings), stanford-armadillo 166.7 -> 55.5 s; 32,000: 94.9 -> 64.8, 115.9 -> 103.8,
  948.3 -> 129.7 s; chain 16000,4000,1000: 377 / 428 / 544 -> 47 / 75 / 85 s. Every mesh file of 18 matrix cells, 3
  chains, 12 closed models x 2 budgets and 4 held-out models x 3 budgets is byte-identical to main.
  docs/perf/study/q6_quad_large_budgets_20261216.csv. Still super-linear: the walk's restart after each pairing
  (now the largest LOD stage at 32,000) and the per-step tables of the ring loop.
