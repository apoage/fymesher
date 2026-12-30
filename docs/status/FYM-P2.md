<!-- status-fragment: id=FYM-P2; date=2026-12-15; title=Where the seconds go, and what a GPU would buy: profile, two CPU wins, one wgpu spike measured, not landed -->
# Where the seconds go, and what a GPU would buy

**Profile (FYM-P2):** every long command measured at 10 k / 325 k / 1.5 M faces (wall, CPU, peak RSS; stage split from the CLI timers and a gdb sampling profiler, `scripts/perf/pmp_gdb.py`, because `perf` is blocked on the dev box): docs/perf/GPU_STUDY_v01.md, raw rows docs/perf/study/p2_profile_devbox_20261215.csv. The one GPU-shaped hot spot is visibility ray casting (visibility, voxel, clean / consolidate, and every `bench-score` of the router); quad time is single-threaded CPU work (scale ladder, LOD ring collapse), decimation is a sequential priority queue.

**CPU wins (byte-identical):** the quad scale-ladder rungs run in parallel (`quad::ladder_extract`, route A only; folded in ladder order) and the refit's closest-point queries run in parallel: 12 invocations `cmp`-identical, quad 1.1-2.4x faster (docs/perf/study/p2_cheap_wins_20261215.csv); test `p2_quad_ladder` (1 vs 4 threads, mutant-checked).

**GPU spike (not in the build):** the f32 tier of the visibility ray test as a wgpu compute shader was measured (GPU_STUDY_v01.md section 4); it was tested in experiment `P2` (cargo feature `gpu`, new third-party dependencies: the owner decides). This tree has no wgpu, no `gpu` feature and no `visibility --gpu`.
