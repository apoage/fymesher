<!-- status-fragment: id=FYM-D3-flat; date=2026-12-15; title=FYM-D3 plain decimate on noise-free dense meshes: the tie order that built giant fans, fixed; faster queue and less memory with identical bytes -->
## FYM-D3 plain decimate on noise-free dense meshes (2026-12-15)

- **Cause (counts from `FYMESHER_DECIMATE_COUNTS=1`, noise-free subdivided fandisk 200k -> 20k):** in an exactly flat
  region every collapse costs 0 and keeps costing 0; ties popped by edge key (lowest vertex id first), so one vertex
  kept absorbing its neighbours. Noise-free: 22.6 s, 4 148 932 pops for 93 568 collapses (1 866 890 zero-cost pops,
  ~19.7 refused per accepted), max valence 457, queue 3 628 390 entries (12x the edges). Same mesh with noise 5e-4:
  0.99 s, 908 060 pops, max valence 14. Hypotheses (a) ties + (d) fan growth confirmed, (b) the refusals are a
  consequence of the fan, (c) the singular-solve fallback is 3 quadric evaluations (not a cost). pmp_gdb on main: 32 %
  of the samples in the normal check over the fan (`norm`, `tri_normal_raw`, `cross`, `dot`).
- **Fix (opt-in per call, on for `fymesher decimate` and `decimate.qem`):** `DecimateParams::zero_ties_by_length`:
  on inputs of >= 20 000 faces candidates of cost exactly `+0.0` pop shortest edge first, then by edge key. After:
  0.65 s, 672 709 pops, max valence 62 (200k); noise-free 2M -> 100k 887 s -> 5.7 s. Internal callers (quad, remesh /
  field pre-decimation, working copy, attributes, multipart) keep the legacy order (their goldens pin it).
- **Same bytes everywhere (all callers):** 4-ary heap (+12.5 % initial headroom); stale entries dropped before a full
  queue doubles (+25 % exact headroom when > 87.5 % stay live, avoiding shallow-budget purge thrashing); edge
  incidences freed before the queue is allocated; exact-length vertex->face lists; owned input buffers reused
  (`try_decimate_owned`). Proof: `FYMESHER_DECIMATE_TIES=key` (legacy order) gives 80/80 public decimate runs (40
  models x 2 budgets) + 20/20 internal-caller runs byte-identical to main 85455b8; thread count 1 / 4 / 16 identical.
- **Default outputs that change:** inputs >= 20 000 faces with exact zero-cost ties: 4 of the 12 invocations
  (Stanford armadillo / dragon / happy-buddha decimate, builtin:decimate on armadillo: 14 / 548 / 780 zero-cost pops).
  Quality on 6 flat-heavy models (main -> D3; dist mean / Hausdorff in bbox-diag units, valence 6 share, max valence):
  fd200k noise-free 1.01e-8 / 1.46e-6 -> 8.9e-9 / 6.5e-7, v6 0.232 -> 0.267, max 108 -> 61; napier 1.87e-4 / 6.47e-3 ->
  1.86e-4 / 6.47e-3, max 28 -> 21; gopro, sesame, croco equal to 3 digits; tractor 4.64e-5 / 9.70e-4 -> 4.64e-5 /
  1.09e-3 (Hausdorff +12 %), max valence 30 -> 41.
- **Speed / memory, decimate to 100k, direct path** (`docs/perf/study/d3_decimate_20261215.csv`; main 81088ab):

| input | main s / GB | D3 s / GB |
|---|---|---|
| organic 2M | 11.8 / 0.38 | 9.4 / 0.33 |
| hard-surface 2M | 11.3 / 0.37 | 8.4 / 0.32 |
| noise-free 2M | 886 / 1.07 | 5.7 / 0.32 |
| organic 8M | 71.5 / 1.50 | 49.4 / 1.12 |
| hard-surface 8M | 80.3 / 1.52 | 43.3 / 1.13 |
| noise-free 8M | not run | 30.5 / 1.27 |
| organic 20M | 200.7 / 3.61 | 125.1 / 2.69 |
| hard-surface 20M | 216.8 / 3.61 | 118.4 / 2.69 |
| noise-free 20M | not run | 72.8 / 3.01 |
| 50M (EXTRAPOLATED, x2.5 faces, x1.05 log) | ~570 s / ~9 GB | ~310 s / ~6.7 GB (noise-free ~190 s / ~7.5 GB) |

- Not done: vertex->face lists as one arena (estimated <= 0.2 GB at 20M after the exact-length allocation, with
  garbage handling); the watertight `topo_summary` transient (~1.4 GB at 20M by P3's struct sizes, freed before the QEM arrays exist) is below the QEM peak (estimate, not measured separately).
