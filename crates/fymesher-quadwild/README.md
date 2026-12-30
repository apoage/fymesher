# fymesher-quadwild (Route B, GPL-3.0-or-later)

Pure-Rust implementation of the **Route B** patch-layout quad extraction backend for `fymesher`,
implementing `fymesher_core::quad::QuadBackend` behind the CLI's feature-gated `--backend route-b`
switch (owner decision `FYM-Q1` -> option D in `docs/LICENSE_DECISION.md`).

- **Licence of this crate:** `GPL-3.0-or-later` (see [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md)).
- **`fymesher-core` remains `MIT OR Apache-2.0`** and is untouched by this crate.
- Any binary built with `--features route-b` (the default CLI build) links this crate and is
  distributed under `GPL-3.0-or-later`. Building `fymesher-cli` with `--no-default-features`
  omits this crate completely and remains `MIT OR Apache-2.0`.
- **Rust only** — no C++ build dependencies (no Eigen, vcglib, OpenMesh, LEMON, or Gurobi).

## Pipeline (`RouteB`, rework-1 2026-12-03: one general pipeline, no shape classes)

The first version (commit 165ed98) was two prop-class special cases (one global cylinder axis, a box classifier, a fixed
per-cap quad count; review V-FYMESHER-M3B). It is kept, not compiled, in `attic_v01/`. The pipeline now is:

1. **Field + features (`lib.rs`, `dynmesh.rs`)**: the core's feature lines (as `quad_remesh_work` builds them), parallel
   feature chains suppressed, small gaps closed and spurs dropped at the layout scale; the core cross-field (M2,
   `field::cross_field`) re-solved on the working copy with curvature weight `field_w_curv` (default 0: the smoothest
   feature-aligned field; the core default 0.1 put 152 singularities on an icosphere, 12 at 0).
2. **Tracing (`trace.rs`)**: separatrices from field singularities (close +/- pairs cancel) and from feature vertices whose
   sector holds >= 3 quarter turns (a mesh-scale zigzag of a crease is not a corner: chord test), grown simultaneously
   (motorcycle graph) and inserted into the mesh by edge splits, so every patch boundary is a chain of mesh edges; a
   trace stops on any cut (a T-junction), joins a facing dangling end within reach, or is dropped when it dangles.
3. **Layout (`layout.rs`)**: regions = faces between cuts, measured cut open (per-wedge vertices); valid = disk whose
   boundary sectors are 1 or 2 quarter turns in field units with 3..6 corners. Repair traces, sliver retraction /
   absorption, QuadWild-style trace selection (merge while valid). **Per-chart safety:** a region still invalid at the
   end is cut to a disk (slits removed, extra loops joined by shortest paths) and gets 4 forced corners; counted and
   reported (`forced_patches`, `forced_area_share`). A region that cannot be made a disk fails the LOD (whole-LOD
   fallback to route A in the driver, reported).
4. **Quantisation (`quantize.rs` + `bimdf.rs` + `mcf.rs`)**: Bi-MDF over patch sides; arcs may be 0 (T-mesh collapse,
   retried at >= 1 when the collapsed mesh is not a manifold); 4 sides -> opposite sums equal, 3/5/6 sides -> the
   midpoint pattern; the spacing is bisected so 2 x quads lands at or under the budget. Multi-scale: when the coarsest
   quantisation still exceeds the budget, the layout is rebuilt at 2x, 4x, 8x the quad edge (`layout_scales`).
5. **Extraction (`grid.rs`)**: per-patch Tutte map (clamped cotangent weights, a convex rectangle or regular n-gon,
   boundary by arc length per arc so neighbours agree), integer grid / midpoint-pattern points located and lifted.
6. **LODs + guard (`driver.rs`)**: every LOD is quantised by route B directly at its own budget (no chained ring
   collapse from a finer LOD; only the core's in-LOD reduction when the quantisation could not fit). The guard compares
   each LOD with route A's (dense two-way distance to the HIGH: Hausdorff and mean, 2 % slack) and keeps route A's LOD
   where route B is worse, reported per LOD in `route_b_report.json` (`--rb-params '{"guard":"off"}'` = route B alone).

## Upstream papers & repositories read

1. **QuadWild** — Nico Pietroni, Stefano Nuvoli, Thomas Alderighi, Paolo Cignoni, Marco Tarini,
   *"Reliable Feature-Line Driven Quad-Remeshing"*, ACM Trans. Graph. 40(4) (SIGGRAPH 2021).
   - Repo: <https://github.com/nicopietroni/quadwild>, commit `9d1f27ad3c6e8b2800df27e2c14f70c5baf0250e` (GPL-3.0-or-later).
   - Tracer fork: <https://github.com/cgg-bern/xfield_tracer_fork>, commit `2913b67607a2515bdc8019c582939fb32affbaa0` (GPL-3.0-or-later).
2. **Bi-MDF** — Martin Heistermann, Jethro Warnett, David Bommes,
   *"Min-Deviation-Flow in Bi-directed Graphs for T-Mesh Quantization"*, ACM Trans. Graph. 42(4) (SIGGRAPH 2023).
   - Repo: <https://github.com/cgg-bern/quadwild-bimdf>, commit `e722c7e961982cf61db7c10812329dd0fc7d60df` (GPL-3.0-or-later).
   - Solver library (`libsatsuma`): <https://github.com/cgg-bern/libsatsuma>, commit `4e96979ecb11bbfe8d9c05e8f8be1ecb992ca5fd` (MIT).
3. **QEx / libQEx** — Hans-Christian Ebke, David Bommes, Marcel Campen, Leif Kobbelt,
   *"QEx: Robust Quad Mesh Extraction"*, ACM Trans. Graph. 32(6) (SIGGRAPH Asia 2013).
   - Repo: <https://github.com/hcebke/libQEx>, commit `517dcaa0cc87646baa89e52cfc8e23766776f6d5` (GPL-3.0-or-later).

Verbatim upstream licence texts live in [LICENSE](LICENSE) and [LICENSES/](LICENSES/).
