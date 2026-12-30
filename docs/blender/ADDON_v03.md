# fymesher add-on: UV unwrap, consolidate, clean, function search (FYM-B3, 2026-12-14)

View3D > Sidebar > fymesher > **Unwrap, Consolidate, Clean, Function Search** (`FYM_PT_tools`, `cli_ops.py`). Every
operator writes a NEW object and never changes the source. Tested headless only (Blender 5.3.0,
`blender_addon/tests/blender_v03_suite.py`, 21 checks); no GUI session, so this page has no screenshots.

**Exchange.** UV unwrap, consolidate (surface) and clean export the active mesh, together with the armature that deforms
it, as a GLB (Blender's glTF exporter). They run the CLI with `--attributes` where it applies and import the written
GLB. UV maps, materials (the source material is put back, with its full node tree), the active colour attribute, vertex
groups and the armature modifier come through; the suite checks all of them on a rigged cylinder (skin weights equal
within 1e-6). The glTF round trip bakes the object transform into the vertices: the result has an identity transform
in the same world place.

**Watertight.** Each result carries `fymesher_watertight` (the CLI's `watertight_check` JSON) and
`fymesher_watertight_summary`, e.g. `closed in -> closed out`. The panel shows the active object's summary. When a
closed input comes out open (exit 3), the operator stops with an error such as `watertight rule broken: closed in ->
OPEN out (6 boundary edges); the result was not imported`. Tick **Allow open** to pass `--allow-open` and import it
anyway. Allow open is on UV unwrap, consolidate and clean, and also on Remesh (CLI path), Preview and Decimate with
fym_protect.

## Operators

- **`fymesher.uv_unwrap`**: `fymesher uv in.glb -o out.glb --set S --texture-size N --margin-px M`.
  - Set 0 replaces the first UV map; the new map is called `fym_uv0`.
  - Set 1 adds `fym_uv1` and leaves the first map untouched (it needs one).
  - The report (charts, utilisation, flipped, overlapping) is stored in `fymesher_uv_report`.
- **`fymesher.consolidate`**: runs `recipes/gallery/generated_consolidate.json` through `fymesher run ... --attributes`
  (zip the patch borders, one outer skin, T210 clean with keep_closed).
  - Variant **Quads** runs `generated_consolidate_quad.json` with `--set budget.tris=<Budget>`. It is geometry only:
    `run --attributes` takes no quad steps.
  - The Quads variant is greyed out with the reason when its recipe file is not in the checkout. It is not on main at
    8afaf42 (this branch's base); lane FYM-GM2 adds it.
  - Both variants need a source checkout (`recipes/gallery`, or `$FYMESHER_REPO`).
- **`fymesher.clean`**: a one-step recipe `clean.t210` `{"fill": minimal|refine|fair, "keep_closed": bool}` through
  `fymesher run ... --attributes`. `fill` = the hole fill of FYM-H1 (Liepa 2003). `keep_closed` puts back dropped walls
  whose removal would open the mesh (FYM-GM1b).
- **`fymesher.function_search`** (opt-in): `python scripts/structure/run.py --in in.obj --out DIR --levels min,300,3000
  [--split parts]`.
  - It runs on the active object's triangles.
  - Every level is imported as `<name>_fym_fs_<level>`, with the level's watertight line from `program.json`.
  - A declined level (exit 10) is an error that shows the decline reason.
  - The operator is greyed out, with the reason as the tooltip and a panel label, unless a checkout with
    `scripts/structure/run.py` exists and its Python (`$FYMESHER_PYTHON`, else `<checkout>/.venv/bin/python`, else
    `python3`) imports numpy and scipy.

## Tests

- `blender_addon/tests/test_commands_v03.py` (12 tests, no Blender): command lines, the exit 2 / 3 paths (a shim and
  the real CLI's exit 3 on a box with a cube half sunk into it), `run --attributes` with each `fill`, the consolidate
  recipe, and the function search availability check.
- `blender_addon/tests/test_blender_v03.py` (`-m blender`, under `orch-res run blender`): the suite above.
