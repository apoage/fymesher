# ROUTER v01 in plain words (owner summary; full design: ROUTER_v01.md)

> **Superseded by [ROUTER_v02_summary.md](ROUTER_v02_summary.md)** (FYM-L0, 2026-12-06). Kept as history; do not build from this file.

**What fymesher becomes.** A box of separate tools ("modules"), each built from one paper, plus a "router" that runs
them in an order written in a small file (a "recipe"). Each module says which kind of shape it is good at. Parts a
module can explain (box, cylinder, extruded outline) get clean, known-good triangles; the rest is rebuilt the robust
way (voxel remeshing); then the pieces are sewn together.

**1. Modules.** Each has an id, a one-line description, typed settings, what it needs (e.g. "sharp edges") and what it
adds, and returns a report (time, memory, counts, quality). Shared results are computed once and cached. A new paper =
one new file + one line in a list, and it gets the common tests for free (same output on 1 and 4 threads, no crash on
broken input, unknown settings rejected). Today's stages are wrapped as they are; a "golden" test records their exact
output bytes first, so the move provably changes nothing.

**2. Router.** `fymesher run <recipe> <mesh> -o <dir>`; `fymesher modules` lists all modules (and feeds the README).
Steps can depend on measured numbers (hidden area, part count, share explained by shapes); `--explain` says which rule
fired and why. For hybrids the model is split into regions, modules bid with a confidence, the rest goes to the
fallback. Seams are cut into vertices once and both sides must use exactly those, so there are no cracks; a "zipper"
repairs sides that cannot.

**3. Known-good shapes.** Box, cylinder, cone, sphere, torus, extrusion, lathe each have a fixed layout; segment counts
follow from the allowed error (or pixel error on screen). Generated models keep the cleaned-up intended shape, checked
not to stray too far from the input; scans snap to the input. Triangles are solved; good all-quad caps are not.

**4. Fallback.** Inside/outside test -> distance grid -> surface extraction (simple robust method first, sharp corners
as a switch) -> fit to the input -> decimate to budget. Builds on the voxel step already in the hole-closing code.
Target: < 1 GB at 2 M input triangles.

**5. Benchmark.** `scripts/bench/` + CSVs in `docs/bench/` feeding the README. Generated test models with known answers,
labelled by shape kind; a "degrader" imitates AI-generator mistakes (tilted parts, wobbly circles, double skins, junk
inside) so results are scored against the clean design. Measures: distance (also visible-only), normal error, outline
overlap from 32 views (no renderer), a bake-error estimate (no baker exists), hidden triangles, closed/manifold, time,
memory. Baselines: our decimate, vertex clustering, our rebuild of the voxel + collapse ladder, optionally Blender.
**Win rule per shape kind:** beat the best baseline on its own kind by 5 % on >= 70 % of cases, never lose badly, and
stay out of other kinds. Only the whole router is judged on the mixed set: never worse than the fallback alone.

**6. Build order (12 lanes).** golden test -> framework (parallel: bench, generators, paper catalogue) -> fallback,
visibility-aware decimate, shape analysis, regions (parallel) -> relation clean-up -> templates -> seams -> hybrid.

**7. Risks.** Shape detection on real rounded models is unproven (then the fallback is the product); seams are where
hybrids break; our metrics are not the project’s render metrics. Cut first: quad templates, disk cache, Blender baselines.
