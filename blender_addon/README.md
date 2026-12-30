# fymesher Blender add-on (`fymesher_blender`, M4 + N1 + B3 + B4)

A View3D sidebar tab (View3D > Sidebar > fymesher) plus a custom **Fymesher Nodes** editor (Node Editor > Fymesher Nodes)
that expose fymesher's router modules as nodes, write analysis outputs (`fym_visibility`, `fym_feature`, `fym_component`,
`fym_term_id` / `fym_term_kind`, `fym_landmark`) as native Blender mesh attributes, ship three Geometry Nodes helper
groups (`FYM_Visualise_Attribute`, `FYM_Select_By_Label`, `FYM_Build_Protect`), and feed painted/computed `fym_protect`
weights and edge marks back to the CLI. It never re-implements the remesher: it calls the Rust core in-process
(`import fymesher`) or through the `fymesher` CLI (with timeouts, temp dirs only, never overwriting the source object).
Full node list, attribute table, and GUI walkthrough: [`docs/blender/NODES.md`](../docs/blender/NODES.md).

## Status: what is and is not built

Built (M4 + N1), exercised headless on Blender 5.3.0 by `tests/blender/smoke_addon.py` (13 checks, FYM-G12), `tests/blender/smoke_m4_v01.py` (17 checks),
`blender_addon/tests/blender_nodes_suite.py` (18 checks), and `blender_addon/demo_nodes.py`:

- **M4 guides & preview**: Stroke tool with snapping (`SURFACE` / `VERTEX` / `EDGE`), also from Blender annotation layers
  named `flow` / `feature` / `seam`; loop picker; pole empties; density paint (vertex group -> density spheres); symmetry
  plane X/Y/Z; guide export (`fymesher_guides_full`); low-budget quad preview (`fymesher quad`, route A); live preview
  tick; plain `fymesher.remesh` (isotropic triangles).
- **N1 named mesh attributes & round-trip** (`attributes.py`, `mesh_bridge.py`): `fymesher.attr_visibility`
  (`fym_visibility`, `fym_component`), `fymesher.attr_features` (`fym_feature`), `fymesher.attr_components`,
  `fymesher.attr_structure` (`fym_term_id`, `fym_term_kind`), `fymesher.attr_landmarks` (`fym_landmark`,
  `fym_landmark_kind`), `fymesher.attr_init_protect`, `fymesher.decimate_with_weights` (`fym_protect` ->
  `fymesher decimate --weights`), and `fymesher.edges_to_guides` (selected / sharp / freestyle / `fym_feature` edges ->
  guide loops & strokes). Exact triangulation <-> original polygon/edge index mapping preserves quads and n-gons.
- **N1 Fymesher Nodes** (`nodes.py`, `schema.py`): custom `FymesherNodeTree` dynamically generating one node class per
  module from `fymesher modules --json` (one node per catalogue module + `Mesh Input` + `Mesh Output`; the module count is whatever the CLI or the bundled snapshot reports), typed slots & bounded params,
  topological executor with per-node temp-dir cache & per-node preview, and lossless Recipe JSON <-> Node Tree round-trip
  across all 21 builtin recipes.
- **N1 Geometry Nodes groups** (`geo_groups.py`): `FYM_Visualise_Attribute`, `FYM_Select_By_Label`, `FYM_Build_Protect`
  (`fymesher.add_geo_group`, marked as assets).
- **FYM-B3** (`cli_ops.py`, `commands.py`; panel "Unwrap, Consolidate, Clean, Function Search"): `fymesher.uv_unwrap`
  (`fymesher uv`, set 0 / 1), `fymesher.consolidate` (recipes/gallery `generated_consolidate*.json`), `fymesher.clean`
  (`clean.t210` `fill` / `keep_closed`), `fymesher.function_search` (opt-in, `scripts/structure/run.py --levels`);
  GLB exchange keeps UVs, materials, colour and skin; every CLI operator shows the watertight result and has
  `Allow open` (`--allow-open`). Details: [`docs/blender/ADDON_v03.md`](../docs/blender/ADDON_v03.md).

- **FYM-B4 Mesh panel** (`mesh_panel.py`, `meshing.py`, `live.py`; the top panel of the tab): LOD chain, quad remesh
  (greedy / flow / QuadriFlow), voxel remesh, decimate (ratio / target, keep UVs, protect weights), clean / fill, UV
  unwrap, consolidate, function search levels and the router (Auto), each as an asynchronous job with Cancel and a
  result line; **Live** re-runs a box 0.6 s after a value change and replaces its previous Live result; add-on
  preferences (CLI / checkout / Python / QuadriFlow paths, timeout, memory cap, Live face limit) with **Check**. The
  older panels follow, collapsed. Exercised headless by `blender_addon/tests/blender_b4_suite.py` (26 checks). Details
  and the first-use walk: [`docs/blender/N_PANEL_v04.md`](../docs/blender/N_PANEL_v04.md).
  Decimate's **Allow volume loss** (off; `--allow-volume-loss`) continues where the CLI would stop with exit 4 to keep a closed shape; greyed with Keep UVs.

NOT built / NOT exercised in GUI:

- M5, the VLM "Propose guides" button / guides-from-VLM import with accept/reject: absent (docs/ROADMAP.md M5, docs/API.md §7).
- The extension does not bundle wheels or the CLI (see `docs/blender/NODES.md`).
- Interactive modal drawing (`fymesher.draw_stroke`), interactive `Shift+A` node menus, viewport shading of
  `fym_vis_color`, Weight Paint brushing, and UI responsiveness/progress/cancel on large meshes were **not** exercised in
  a GUI session (all verification ran headless under `blender -b --factory-startup`).
- The in-process path (`import fymesher` inside Blender's own Python 3.13) is NOT tested: headless tests only ran the CLI
  fallback. A wheel built for Blender's Python is not provided by this repo.
- The gate result of M4 is not a quality claim: STATUS records the M4 quad-quality gate items as failing and the project
  is parked for game props (docs/STATUS.md top). This add-on is a working front end, not a validated production tool.

## Install

Quick path for a new user: (1) install Blender 5.3.0 (minimum and only tested version); (2) get the
`fymesher` binary: it is not shipped as a download, build it with `cargo build --release -p fymesher-cli` (Rust
toolchain, binary at `target/release/fymesher`); (3) zip + install the add-on (below); (4) start Blender with
`FYMESHER_BIN=/path/to/fymesher` set, select a mesh, N-panel > fymesher > `fymesher Remesh`. Nothing in this add-on was
ever tried in a Blender GUI session: every check ran headless (`blender -b`); see "NOT built / NOT exercised" above.

Needs Blender with its bundled numpy (the add-on imports `bpy`, `bmesh`, `numpy`, `mathutils`).
From the repository root run `blender --command extension build --source-dir blender_addon/fymesher_blender`.
Disable any legacy copy, then choose Preferences > Get Extensions > Install from Disk and select the generated zip.

Legacy installation only (do not enable both copies):

1. Zip the package folder (from the repo root; the subshell keeps `$PWD` at the repo root):

   ```
   (cd blender_addon && zip -r fymesher_blender.zip fymesher_blender -x '*/__pycache__/*' '*.pyc')
   ```

2. Blender > Preferences > Add-ons > Install from Disk... > `fymesher_blender.zip`, then tick "fymesher".
   Headless equivalent (Blender 5.3.0, throw-away config dir `$D`; `$D` is any new empty directory, and `--factory-startup` enables it for the current session):

   ```
   D=$(mktemp -d); Z=$PWD/blender_addon/fymesher_blender.zip
   BLENDER_USER_RESOURCES=$D/res blender -b --factory-startup --python-exit-code 1 \
     --python-expr "import bpy; print('INSTALL', bpy.ops.preferences.addon_install(filepath='$Z')); print('ENABLE', bpy.ops.preferences.addon_enable(module='fymesher_blender'))"
   ```

   Expected: `INSTALL {'FINISHED'}` and `ENABLE {'FINISHED'}`. (Clean up the throw-away dir and untracked zip afterwards:
   `rm -rf "$D" blender_addon/fymesher_blender.zip`.)

   For development you can instead put `blender_addon/` on `sys.path` (the older `tests/blender/smoke_m4_v01.py` does
   this; `tests/blender/smoke_addon.py` installs from a zip).

## Pointing it at fymesher

There is **no preferences panel**. Resolution order, from the code (`operators.fymesher_exe`, `FYM_OT_remesh`):

1. `FYMESHER_BIN` environment variable (path to the `fymesher` executable), else `fymesher` on `PATH`.
   Set it before launching Blender, e.g. `FYMESHER_BIN=/path/to/target/release/fymesher blender`.
2. `Remesh` first tries `import fymesher` (PyO3 module) and only on ImportError falls back to the CLI.
   `Preview` always uses the CLI. With neither available you get an ERROR report ("neither the fymesher module nor the
   fymesher CLI was found" / "the fymesher CLI was not found (set FYMESHER_BIN or put fymesher on PATH)").

Build the CLI: `cargo build --release -p fymesher-cli` (binary `target/release/fymesher`). Check:

```
$ ./target/release/fymesher --version
fymesher 0.0.1
```

## Usage

Select a mesh, open the sidebar tab "fymesher":

1. Strokes: choose kind (flow / feature / seam) and snap mode, `Draw stroke` / `Draw loop` (modal: press the left
   mouse button and drag over the surface, release to finish), or draw Annotations on layers named
   `flow`/`feature`/`seam` and press `Annotations -> Guides`.
2. `Pick Edge Loop`: in Edit Mode select ONE edge (the edge loop through it is walked) or several selected edges that
   form one connected chain; a closed chain becomes an exact loop, an open chain a `feature` stroke, and an edge ring
   (parallel, unconnected edges) is rejected. `Add Pole`: pole empty at the 3D cursor (valence N);
   `Paint Density` + paint the vertex group, `Density scale`; `Symmetry` X/Y/Z.
3. `Preview (low budget)`: runs `fymesher quad ... --budgets N --mode quad-dominant --guides g.json` and creates
   `<name>_fym_preview`. The guide-check fields (exact loops exist, flow deviation, mirror identical) live in that
   object's `fymesher_check` custom property (JSON); the panel label shows only its first 60 characters, which is
   the start of the preview directory path.
4. `Export Guides` computes the guides and stores them in the object's `fymesher_guides_full` custom property; it
   writes a file (docs/API.md §guides, for `fymesher quad --guides` / `fymesher remesh --guides`) only when called
   from a script with `filepath=`, not from the panel button. `Clear Strokes + Loops` resets.
   `fymesher Remesh` creates `<name>_fym` (default 3200 faces).

## Tests

No Blender needed (guide helpers, attribute/mesh bridge, module schema parser, and 21-recipe Graph IR round trip):

```
$ python -m pytest blender_addon/tests/test_guides_io.py blender_addon/tests/test_nodes_schema.py blender_addon/tests/test_commands_v03.py
```

With Blender: `blender_addon/tests/test_blender_smoke.py` (M4), `blender_addon/tests/test_blender_nodes.py` (N1 nodes,
attributes, Geometry Nodes groups, and headless demo) and `blender_addon/tests/test_blender_v03.py` (FYM-B3) are **opt-in**: marked `blender` and deselected by `pytest.ini`
(its `addopts` deselects every opt-in marker, including `blender`), so a plain `pytest` never starts Blender. Run them under the machine-wide Blender lease:

```
cargo build --release -p fymesher-cli
orch-res run blender -- env FYMESHER_BIN=$PWD/target/release/fymesher \
  python -m pytest -m blender -rs \
  blender_addon/tests/test_blender_smoke.py blender_addon/tests/test_blender_nodes.py blender_addon/tests/test_blender_v03.py
```

Direct headless demo (public model -> attributes -> node tree == CLI -> `fym_protect` decimation gain):

```
orch-res run blender -- env FYMESHER_BIN=$PWD/target/release/fymesher \
  timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 \
  -P blender_addon/demo_nodes.py -- --out "$TMPDIR/demo_out"
```

The one add-on smoke (FYM-G12), `tests/blender/smoke_addon.py`, headless, one `SMOKE <check>: PASS|FAIL|SKIP` line per
check (install from a zip into a throw-away user dir, class/panel/node registration, every documented operator and
`fym_*` attribute name, `fymesher.remesh` on a generated cube and on a public model against the CLI run directly
(face count, vertex count, SHA-256 of the float32 geometry, and the OBJ text must match), all 21 builtin recipes JSON <->
node tree, clean unregister). Exit 0 = no FAIL. A missing CLI binary gives SKIP lines (never a silent pass); a missing
Blender means the script cannot start (the pytest wrapper skips with the reason):

```
orch-res run blender -- env FYMESHER_BIN=$PWD/target/release/fymesher \
  timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 -P tests/blender/smoke_addon.py
...
SMOKE RESULT PASS (13 pass, 0 fail, 0 skip)
```

(Without `orch-res`: drop the `orch-res run blender --` prefix.) The older M4 smoke `tests/blender/smoke_m4_v01.py`
(strokes, loops, poles, density, preview; 17 checks) is still run by `test_blender_smoke.py`.

## License

The extension ships under GPL-3.0-or-later (`LICENSE-GPL`), including installs from disk.
Our source remains MIT OR Apache-2.0. Only the default CLI links the GPL route-B crate,
not the extension or the core-only wheel. See `docs/LICENSE_DECISION.md`.
