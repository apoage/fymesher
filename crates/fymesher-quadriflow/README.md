# fymesher-quadriflow (`quad.quadriflow`, MIT OR Apache-2.0, optional)

Router module `quad.quadriflow` and writer `quad.quadriflow_dir`: the **upstream QuadriFlow** solver (Huang, Zhou,
Niessner, Shewchuk, Guibas, SGP 2018; the solver behind Blender's "QuadriFlow Remesh") run as a **separate process**.

- **Nothing of QuadriFlow is in this crate** (owner decision FYM-OQ-13: not vendored, not linked). You build the
  executable out of tree: `scripts/quadriflow/build_upstream.sh <dir>` (upstream commit `810b7a0`, Eigen 3.4.0,
  Boost 1.86 headers; licences in `THIRD_PARTY.md`), then `export FYMESHER_QUADRIFLOW=<dir>/build/quadriflow`
  (or put `quadriflow` on `PATH`).
- **Build:** `cargo build --release -p fymesher-cli --features quadriflow`. The default CLI does not contain the module.
- **Parity:** with default params the module passes the flags Blender's remesher sets (`-f`, `-seed`, `-sharp`,
  `-boundary`) and reads the result back unchanged: on the same input it IS a standalone run
  (`scripts/quadriflow/acceptance.py` checks V / F / faces / positions per cell).
- **Extras (opt-in params):** `normalize` (solve in a unit box, map back), `budget_retries` (0..=2 extra solves with a
  proportional correction of the requested count, best of the solves kept; `budget_tol`, default 5 %),
  `target_tris` (for `$budget.tris`), `timeout_s` (process killed on expiry). Cleaning in front is a recipe step:
  `recipes/gallery/quad_quadriflow.json` (`clean.t210` -> `quad.quadriflow` -> `quad.quadriflow_dir`).
- **Output** (`quad.quadriflow_dir`): `lod0_quads_v01.obj`, `lod0_v01.glb` (triangulated), `quadriflow_report.json`
  (params, every solve's requested / reached count and seconds, polygon check).
