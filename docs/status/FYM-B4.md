<!-- status-fragment: id=FYM-B4; date=2026-12-14; title=FYM-B4 Blender Mesh panel: nine boxes at the top of the fymesher tab, add-on preferences + Check, Live re-run with debounce and cancel -->
## FYM-B4 Blender Mesh panel (2026-12-14)

The sidebar tab `fymesher` gained a top panel **Mesh** (`mesh_panel.py`) for the active object, with one box each for
the LOD chain (`scripts/lod/make_lods.py`), quad remesh (greedy / flow / QuadriFlow), voxel remesh, decimate (ratio
or target, keep UVs, protect weights), clean / fill, UV unwrap, consolidate, the function search levels and the router
(`scripts/router/route.py`). Every run is an asynchronous subprocess job (own process group, Cancel kills the group and
removes its temp dir) whose result is a new object named `<source>_<tag>_<faces>f` with a result line (faces, quad share,
WATERTIGHT / OPEN n, seconds, a budget miss). **Live** per box re-runs 0.6 s after the last value change and replaces the
box's previous Live result. Add-on preferences hold the CLI / checkout / Python / QuadriFlow paths (written to the
`FYMESHER_*` variables), timeout, memory cap and a Live face limit; **Check** runs `--version` + `modules --json`. The
older panels stay below, collapsed.

Tests: `blender_addon/tests/test_meshing_b4.py` (12) and `test_live_b4.py` (8) without Blender; the headless suite
`blender_b4_suite.py` (26 checks, Blender 5.3.0, `-m blender`). The zip `out/addon_v04/fymesher_blender.zip` installs and
enables in a throw-away config. Not run in a GUI session. User page: `docs/blender/N_PANEL_v04.md`; API: `docs/API.md`
section 7, "FYM-B4 additions".
