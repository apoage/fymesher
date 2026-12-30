# Where the seconds go, and what a GPU would buy (FYM-P2, 2026-12-15)

Study objective (2026-12-14): measure the potential for GPU acceleration before rewriting the remesher.

> **Landing note (FYM-I13):** the GPU spike measured below was tested in experiment `P2` and is not in the build (no `gpu` feature, no wgpu dependency, no `visibility --gpu` in this tree).

## Set-up

- CLI: main 586cf5f, `cargo build --release` (profile has `debug = 1`), 4 rayon threads (the worker unit's cap; the
  dev box has more cores, so every `CPU / wall` below is out of 4, not 16). Each command ran alone, one at a time.
- Inputs (public, `~/.cache/fymesher-bench/raw`): **S** `khr-chair-damask` 9,984 faces (textured glTF sample),
  **M** `arena-hi3dgen-ornate-harp` 325,386 faces (AI-generated), **L** `arena-triposg-fox` 1,525,648 faces
  (AI-generated). Budgets: S 1,000, M and L 5,000.
- Wall, CPU and peak RSS: `/usr/bin/time -v` around `timeout prlimit --as=12e9 <cmd>`; raw rows:
  [p2_profile_devbox_20261215.csv](study/p2_profile_devbox_20261215.csv).
- Where inside: `perf record` is blocked on the dev box (`perf_event_paranoid = 4`), so the stage split comes from
  (1) the CLI's own stage timers (quad `--params '{"timing":true}'`, clean per-step seconds, voxel / uv stage seconds,
  router step seconds) and (2) a gdb sampling profiler written for this study ([scripts/perf/pmp_gdb.py](../../scripts/perf/pmp_gdb.py):
  gdb stops the process every 0.25-0.5 s and records every thread's stack; 13-133 stops per run). Python scripts:
  `cProfile` (py-spy cannot read the venv's Python 3.14). Timer numbers are exact; sampler shares are +-5-10 points.
- Timings between two runs of the same command on this shared machine vary by up to ~25 % (e.g. quad flow M 37.6 s
  in the profile pass, 28.6 s in the cheap-win pass); comparisons below are always same-pass pairs.

Kinds of work: **(a)** embarrassingly parallel and regular (GPU-friendly), **(b)** parallel but irregular (CPU threads
first), **(c)** inherently sequential, **(d)** overhead (process spawn, repeated work, Python call overhead).

## 1. Profile per command (wall seconds, S / M / L)

| command | S | M | L | CPU/wall M, L | peak RSS L |
|---|---|---|---|---|---|
| decimate | 0.04 | 2.4 | 14.5 | 0.97, 0.97 | 314 MB |
| decimate --attributes | 0.10 | 3.0 | 14.1 | 0.98, 1.00 | 315 MB |
| voxel | 0.19 | 2.2 | 10.2 | 2.48, 2.87 | 268 MB |
| visibility (64 dirs) | 0.09 | 4.6 | 31.1 | 3.66, 3.45 | 205 MB |
| clean (T210 default) | 1.5 | 23.0 | 25.3 | 2.28, 2.65 | 306 MB |
| clean fill=fair | 1.4 | 22.1 | 32.0 | 2.36, 2.38 | 338 MB |
| run generated_consolidate | 0.7 | 19.2 | 46.9 | 2.63, 1.74 | 428 MB |
| run generated_consolidate_quad | 8.7 | 48.4 | 163.5 | 1.67, 1.19 | 450 MB |
| quad greedy | 9.6 | 33.5 | 120.7 | 1.02, 0.82 | 350 MB |
| quad flow | 12.7 | 37.6 | 80.2 | 0.97, 0.80 | 350 MB |
| uv | 1.2 | 14.4 | 95.2 | 2.54, 2.52 | 903 MB |
| make_lods.py (auto) | 34.6 | 13.9 | not run | 2.13 (S), 0.94 | - |
| route.py (k 3) | 4.2 | 65.2 | not run | 3.22 (S), 2.27 | - |
| structure/run.py | 4.5 | 67.7 | not run | 1.09 (S), 1.59 | - |
| structure/run.py --engine terms --split parts | >900 (cap) | >900 (cap) | not run | - | - |

The scripts were not run at L (a route / structure run at 1.5 M faces is several times the M time; the M split
already answers the question). `--split parts` hit the 900 s cap at S and M (exit 124): its time is unknown beyond that.

### Top stages (M unless marked; source: T = CLI timer, P = gdb sampler share, C = cProfile)

| command | stage | seconds | share | kind of work | class |
|---|---|---|---|---|---|
| decimate | QEM edge-collapse loop (`try_decimate_core`) | ~1.9 | ~80 % (P) | priority-queue edge collapse; heap `cmp` alone 38 % of samples | c |
| decimate | load + weld | ~0.3 | ~10 % (P) | file IO, hashing | d |
| voxel | visibility (face_visibility, 64 dirs) | 1.51 (L 8.04) | 70 % (L 79 %) (T) | BVH ray casts | **a** |
| voxel | extract / project / sign | 0.40 (L 1.4) | 19 % (T) | voxel grid / SDF, nearest-point | a/b |
| visibility | ray casts (`occluded_world_slack`) | ~4.0 (L ~27) | 88 % (P) | BVH ray casts (any-hit) | **a** |
| clean | visibility rays (k1 + k3 sets, all passes) | 11.0 (L 18.5) | 48 % (L 77 %) (T) | BVH ray casts | **a** |
| clean | strip / repairs / seal / fill | ~11 | ~48 % (T) | irregular topology edits, hole fill DP | b/c |
| consolidate | clean.t210 step | 18.1 (L 35.9) | 94 % (L 77 %) (T) | as clean | a + b |
| consolidate | weld.components + skin.outer | 1.0 (L 10.0) | 5 % (L 21 %) (T) | hashing, exact predicates, CDT | b |
| quad greedy | LOD ring collapse (`lod::reduce_guarded`) | 13.4 (L 70.6) | 40 % (L 58 %) (T) | sequential collapses; each attempt re-checks the WHOLE mesh (`PolyMesh::check` 36 % of samples) | c + d |
| quad greedy | scale ladder (7 rungs: position field + extraction) | 11.4 (L 12.2) | 34 % (L 10 %) (T) | Instant-Meshes-style local smoothing per rung, single-threaded | b |
| quad greedy | refit to the input | 2.7 (L 4.0) | 8 % (T) | nearest-point queries + CG solve | a (queries) / b |
| quad greedy | walk / cleanup (L) | 1.6 (L 17.1) | 5 % (L 14 %) (T) | irregular mesh walk | c |
| quad greedy | working copy (decimate + fair) (L) | 2.2 (L 14.2) | 7 % (L 12 %) (T) | QEM + fairing solve | c / b |
| quad flow | scale ladder | 29.4 (L 45.9) | 78 % (L 57 %) (T) | position 17.7, min-cost flow 6.1, extraction 4.5 | b (flow: c) |
| consolidate_quad | quad.route_a step | 30.1 (L 115.5) | 62 % (L 71 %) (T) | as quad | b + c |
| uv | chart merge passes | 8.6 (L 69.9) | 60 % (L 73 %) (T) | repeated LSCM / ARAP chart solves (sparse Cholesky `Spd::new` 26 % of samples), overlap checks | b |
| uv | pack / segment / solve | 2.6 / 1.4 / 0.9 | 34 % (T) | bitmap packing, region growing, sparse solves | a (pack tests) / b |
| make_lods (S) | LOD4 bake: Blender Cycles bake (CPU device, 16 spp) | 26.6 | 77 % (T) | path-traced bake rays in Blender | **a** (Blender's own GPU device) |
| make_lods (S) | LOD4 geometry via route.py | 6.4 | 19 % (T) | see route | a + d |
| make_lods (S) | keep-uv LODs (3 x `fymesher run`) | 0.8 | 2 % (T) | QEM | c |
| route | candidate scoring (`bench-score` x 3 + comparator + input self-score) | ~38 | ~58 % (T) | each bench-score: 72 % `face_visibility` (P), input visibility recomputed every call | **a** + d |
| route | candidate runs (3 arms) | 23.3 | 36 % (T) | the arms' own commands | mixed |
| structure | curve fitting (`fit_curve` -> 92,372 `_piece` fits, ~120,000 tiny numpy `lstsq`) | 27.7 | 39 % (C) | Python call overhead on tiny arrays | d |
| structure | `program_search.occupancy` (1,599 calls) | 14.6 | 20 % (C) | point-in-polygon on grids, numpy | a |
| structure | `widened.detect_planar_proxies` | 13.8 | 19 % (C) | Python loops + numpy | d / b |

## 2. Classification: which stages are GPU work at all

Class (a) stages with more than 20 % of a command's wall time: **visibility ray casting** (visibility 88 %, voxel
70-79 %, clean 48-77 %, consolidate via clean, and 72 % of every `bench-score`, which is ~58 % of route.py), and the
Blender bake inside make_lods (77 % at S). Everything else that dominates is class (b), (c) or (d):

- (c) sequential: QEM decimation (priority queue), quad LOD ring collapse, min-cost flow. Published parallel variants
  exist and trade quality or determinism: Papageorgiou & Platis, "Triangular mesh simplification on the GPU",
  The Visual Computer 31(2) 2015 (independent sets of QEM edge collapses executed in parallel); Lee & Kyung,
  "Parallel mesh simplification using embedded tree collapsing", The Visual Computer 32 2016 (collapses trees of
  connected edges in parallel, reduction steered by an error threshold, not by an exact face budget);
  DeCoro & Tatarchuk, "Real-time mesh simplification using the GPU", I3D 2007 (Lindstrom-style vertex clustering
  with quadrics on the geometry shader: real-time but cluster-grid quality, no topology guarantees). None keeps
  "exactly this face budget, byte-identical, same collapse order"; each changes the output. Decimate is 2.4 s at
  325 k and 14.5 s at 1.5 M single-threaded: not the bottleneck of any command except `decimate` itself.
- (b) irregular: the quad position field (Instant Meshes, Jakob et al., SIGGRAPH Asia 2015, describes its operator
  as simple to parallelize; ours runs one thread per rung), UV chart solves, clean repairs. CPU threads first.
- (d) overhead: the whole-mesh validity check per ring-collapse attempt in quad LODs, the input's visibility
  recomputed in every `bench-score` of one router run, Python call overhead in the function search.

JAX: `python/jax_fields` (cross-field prototypes) imports JAX; the project venv has a CPU-only jaxlib
(`jax.devices()` = `[CpuDevice(id=0)]`); the function search (scripts/structure) does not use JAX (numpy / scipy).

## 3. Cheap wins done (CPU threads, byte-identical)

1. **quad: the 7 rungs of the scale ladder run in parallel** (`quad::ladder_extract`): each rung is a pure function
   of the work mesh, its BVH, the field and the snaps; results are folded in ladder order exactly as the serial loop
   did. Local rayon pool with 8 MiB stacks (the main thread's size). Route B (quadwild) keeps the serial loop (it
   logs per rung into a shared Vec). Debug dumps (`FYM_DEBUG_DIR` / `FYM_DEBUG_STAGES`) or
   `FYMESHER_QUAD_SERIAL_LADDER=1` force the serial loop.
2. **quad refit: closest-point queries in parallel**, accumulation serial in sample order.

12 invocations, base vs branch CLI, every output mesh `cmp`-identical
([p2_cheap_wins_20261215.csv](study/p2_cheap_wins_20261215.csv)):

| case | base s | branch s | speed-up | peak RSS MB base / branch |
|---|---|---|---|---|
| quad greedy S | 10.1 | 5.3 | 1.89 | 64 / 89 |
| quad flow S | 12.6 | 5.8 | 2.18 | 72 / 140 |
| quad greedy S 3000,1000 | 24.3 | 15.5 | 1.57 | 68 / 110 |
| quad greedy M | 40.1 | 24.3 | 1.65 | 115 / 184 |
| quad flow M | 28.6 | 11.7 | 2.44 | 128 / 354 |
| quad greedy M 10000,2500 | 166.3 | 166.7 | 1.00 | 124 / 234 |
| quad greedy L | 97.6 | 71.5 | 1.36 | 349 / 350 |
| quad flow L | 49.2 | 27.4 | 1.80 | 349 / 525 |
| consolidate_quad S | 8.8 | 5.0 | 1.75 | 66 / 92 |
| consolidate_quad M | 39.9 | 30.0 | 1.33 | 119 / 186 |
| run quad_default M | 39.6 | 34.7 | 1.14 | 165 / 230 |
| run quad_organic M | 49.2 | 46.3 | 1.06 | 127 / 183 |

Cost: peak RSS up to 2.8x (4 rungs alive at once). The 10000,2500 case gains nothing: its time is the LOD ring
collapse (class c + d), which these wins do not touch.

## 4. GPU spike: visibility ray casting on wgpu

Candidate by measured share: visibility ray casting (88 % of `visibility`, 70-79 % of `voxel`, 72 % of each
`bench-score`). Route: **wgpu compute** (pure Rust; Vulkan / Metal / DX12; no CUDA), cargo feature `gpu`, OFF by
default; CLI `fymesher visibility --gpu` (hidden flag; only a `--features gpu` build has it working).

How: the CPU builds the same BVH as today; the GPU gets its node array, its f32 triangle copy, per face the f32 ray
origins, per direction `d` and `1 / d` exactly as `Bvh::ray_setup` makes them, and per (face, direction) the side
(outer / inner / none) decided on the CPU in f64. One invocation traces 16 rays of one face with a stack-based BVH
traversal (the kernel family studied in Aila & Laine, "Understanding the efficiency of ray traversal on GPUs", HPG
2009) and the f32 triangle test of `occluded_world_slack` with its barycentric band; boxes get a little extra slack
so the GPU visits a superset of the CPU's nodes. A ray is "occluded" when a triangle is hit clearly inside the band,
"escaped" when nothing is hit, and "unresolved" when it met an ambiguous triangle and no clear hit: the CPU re-runs
every unresolved ray with the existing exact test. So the CPU path decides every hard case.

Measured (RTX 3090, 3 runs per size; the CPU column is the default build with 4 threads; seconds = the report's
`seconds.visibility`, i.e. from the end of the weld to the end of the scores, INCLUDING device creation, shader
compile, upload, kernel, download and the CPU re-check; rows: [p2_gpu_visibility_20261215.csv](study/p2_gpu_visibility_20261215.csv)):

| size | faces | rays | CPU s (3 runs) | GPU s (3 runs) | speed-up | of which: device / upload / kernel / CPU re-check | unresolved rays | GPU buffers | VRAM (process, sampled) |
|---|---|---|---|---|---|---|---|---|---|
| S | 9,984 | 0.64 M | 0.08 / 0.09 / 0.08 | 0.35 / 0.25 / 0.25 | 0.3x (slower) | 0.18-0.27 / 0.02 / 0.002 / 0.004 | 2.9 % | 1.3 MB | below sampling |
| M | 325,386 | 20.8 M | 3.61 / 4.14 / 4.14 | 0.70 / 0.86 / 0.75 | 4.8-5.5x | 0.27-0.32 / 0.02-0.03 / 0.034 / 0.13-0.15 | 1.9 % | 41 MB | 216 MiB |
| L | 1,525,648 | 97.6 M | 26.2 / 24.8 / 24.5 | 3.44 / 2.70 / 3.21 | 7.6-9.2x | 0.23-0.27 / 0.07-0.10 / 0.21 / 1.2-1.8 | 3.0 % | 189 MB | 488 MiB |

- **Tolerance: none needed.** The per-face scores file (`--scores`) was `cmp`-identical to the CPU's in 9 of 9 runs
  (S, M, L x 3). The default build (no feature) gives byte-identical `visibility --scores`, `voxel` and `clean`
  outputs to main (checked on M / S after the change).
- The kernel itself is 0.2 s for 97.6 M rays (~120x the 4-thread CPU); end-to-end is bounded by the fixed device
  set-up (~0.25 s) and the CPU re-check of the 2-3 % unresolved rays (1.2-1.8 s at L, now the largest part).
- The CPU baseline uses 4 threads (the unit's cap). Scaled to 16 cores (ray casting scales ~linearly: CPU / wall
  3.5-3.7 of 4 here) the CPU would be ~6.5 s at L, so the GPU's real margin on a 16-core box is ~2-2.5x at 1.5 M
  faces and ~1.3x at 325 k (estimate, not measured).
- What it buys per command (estimates from the shares above, marked est.): visibility L 31 s -> ~6 s; voxel L 10.2 s
  -> ~3.5 s (its visibility uses the same function; not wired, est.); route.py M 65 s -> ~45 s if every bench-score
  used it (est.). `clean` / consolidate use a different ray routine (per-face rotated direction sets, first escape
  wins): the same kernel ported to that routine would take their 48-77 % ray share (L 18.5 s) to ~2-3 s (est.).
- Cost: ~450 lines (wgsl 121, `visibility_gpu.rs` 156, the CPU-side set-up / re-check in `visibility.rs` ~150,
  CLI / driver glue ~30); 88 new crates in Cargo.lock, compiled only with the opt-in feature (wgpu 31 tree; licences
  read from the crates' Cargo.toml: 52 MIT OR Apache-2.0, 12 MIT, 5 Apache-2.0, 1 ISC, 1 Zlib, the rest dual / triple
  with MIT; all permissive); a ~2 min extra build with the feature; VRAM < 0.5 GiB at 1.5 M faces.

## 5. Answer (10 lines)

1. **decimate** (2.4 s / 14.5 s at 325 k / 1.5 M): one thread in a QEM priority queue (class c). A GPU does not help
   without changing the result (published parallel QEM variants trade quality / exact budget). Leave it.
2. **voxel** (2.2 / 10.2 s): 70-79 % is the visibility rays. GPU path exists for that function: est. 10.2 -> ~3.5 s at L.
3. **visibility** (4.6 / 31 s): measured on the GPU 5x (325 k) and 8-9x (1.5 M) faster, scores byte-identical; slower
   below ~50 k faces (0.25 s device set-up). Cost: built (opt-in feature).
4. **clean / consolidate** (23 / 25-47 s): 48-77 % rays (a different ray routine), rest irregular repairs. Porting the
   same kernel: est. -15 s at L per clean; ~2 days.
5. **quad** (34-38 s / 80-121 s): no GPU work. Single-threaded ladder + an O(n^2) LOD loop. Done: ladder rungs in
   parallel, 1.1-2.4x (byte-identical). Left: incremental mesh check in the LOD ring collapse (est. -50 s at L, CPU).
6. **uv** (14 / 95 s): 60-73 % chart-merge passes (sparse solves + serial checks): CPU threads, not GPU.
7. **route.py** (65 s at 325 k): ~58 % scoring, of which ~72 % visibility, and the input's visibility recomputed per
   candidate: cache it (est. -14 s, no GPU) and use the GPU path (est. a further -10 s).
8. **make_lods** (35 s at 10 k): 77 % is the Blender Cycles bake on the CPU device; Blender's own GPU device is the
   GPU answer there (not ours to write; changes bake bytes: owner decision).
9. **structure / function search** (68 s at 325 k): 39 % is Python overhead of ~120 k tiny least-squares fits; no JAX
   in it; vectorise first. `--split parts` exceeds 900 s even at 10 k faces: a separate problem.
10. So: remesh itself (quad / decimate) is not GPU work; the rays that score and clean meshes are, and pay off above
    ~300 k faces. CPU threads and removing repeated work buy more seconds, sooner.

## 6. What is left, ranked by seconds saved

| # | item | where | seconds saved (est. unless marked) | kind | cost |
|---|---|---|---|---|---|
| 1 | incremental defect / fold check in `lod::reduce_guarded` (today: whole-mesh `PolyMesh::check` per ring attempt) | quad, consolidate_quad, every quad recipe | L ~50-60 of 70.6 s; M ~10 of 13.4 s (timer: reduce 70.6 / 13.4 s) | c + d, CPU | 1-2 days, must stay byte-identical |
| 2 | UV chart-merge loop: parallel `is_disk`, O(n) `failed.retain` per merge | uv | L part of 69.9 s merge (not split further) | b / d, CPU | 1 day + measure |
| 3 | GPU kernel for clean's ray routine (`Scene::escapes`, `Bvh::occluded`) | clean, consolidate(_quad) | L ~15 s per clean (18.5 s rays measured) | a, GPU | ~2 days, on top of the spike |
| 4 | cache the INPUT visibility across the router's bench-score calls | route.py, make_lods bake route | M ~14 of 65 s | d | 0.5 day |
| 5 | wire `face_visibility_gpu` into bench-score / voxel / analysis.visibility behind the feature | route.py, voxel, recipes | M route ~10 s; voxel L ~6.5 s | a, GPU | 0.5 day |
| 6 | multi-threaded position field inside a rung (Instant Meshes' parallel smoothing) | quad | M flow ladder 29.4 s -> after the parallel rungs ~12 s left | b, CPU | 2-3 days, changes bytes unless done per-vertex-colour deterministic |
| 7 | Blender bake on the GPU device | make_lods (bake LODs) | S ~20 of 26.6 s (Cycles GPU vs CPU, not measured here) | a, existing tool | flag; owner decision (bake bytes change) |
| 8 | vectorise the function search's curve fitting | structure/run.py | M ~20 of 27.7 s | d | 1-2 days |
| 9 | decimate | decimate, keep-uv LODs | 0 without output change | c | - |
