# Fymesher in Blender: Nodes, Named Attributes & Geometry Nodes (v0.5.0, FYM-N1)

Verified headless on **Blender 5.3.0** (hash `02f0899d78e3`, Python 3.13.13), the minimum in both `bl_info` and the extension manifest.

## 1. What Blender 5.3.0 allows (verified live + official docs)

- **Cannot run Python/Rust inside C++ Geometry Nodes evaluation**: registering a `bpy.types.Node` with `poll(ntree) -> ntree.bl_idname == "GeometryNodeTree"` lets you insert it, but Blender's C++ depsgraph evaluator never invokes Python on it (verified: Cube -> custom node -> Group Output evaluates to `0 verts, 0 polys`). `bpy.types.GeometryNodeCustomGroup` (`https://docs.blender.org/api/current/bpy.types.GeometryNodeCustomGroup.html`) only wraps an internal `GeometryNodeTree` of built-in C++ nodes.
- **What works natively**:
  1. **Custom node tree** `FymesherNodeTree` (`bpy.types.NodeTree` / `Node` / `NodeSocket`, `NODE_MT_add` / `NODE_MT_swap` per 5.3 `custom_nodes.py`; `https://docs.blender.org/api/current/bpy.types.NodeTree.html`) with our own topological executor calling `fymesher run`.
  2. **Named mesh attributes** (`bpy.types.AttributeGroup`; domains `POINT`, `EDGE`, `FACE`, `CORNER`; `https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/attributes_reference.html`) readable/editable by native Geometry Nodes, Shaders, Weight/Vertex Paint, and Selection tools.
  3. **Geometry Nodes group assets** (`GeometryNodeTree`, `asset_mark()`) wrapping our `fym_*` attribute conventions. Note: Blender 5.3 replaced `mod["Socket_1"]` ID-property writes with `mod.properties.inputs.Socket_1.value` (add-on supports both).
  4. **Extension wheels**: `blender_manifest.toml` `wheels = [...]` + `blender --command extension build --split-platforms` (`https://docs.blender.org/manual/en/latest/advanced/extensions/python_wheels.html`) explicitly accepts `abi3` wheels (`cp310-abi3` covers Python 3.10-3.13+), one wheel per OS/arch.

## 2. Node list (`Fymesher Nodes`, generated from `fymesher modules --json`)

Every node class (`FymNode_<module>`) is generated at registration from `fymesher modules --json` (bundled fallback snapshot if `FYMESHER_BIN` is unset), with typed sockets (`Surface`, `Visibility`, `Features`, `CrossField`, `Guides`, `Measures`, `Report`) and bounded parameter widgets:

| Category | Nodes |
|---|---|
| **I/O** (2) | `Mesh Input` (`FymNode_MeshInput`, object picker + optional Candidate), `Mesh Output` (`FymNode_MeshOutput`, writes a NEW object; never overwrites source) |
| **Analysis** (4) | `analysis.visibility`, `features.dihedral`, `features.voting`, `field.cross` |
| **Transform** (17) | `bake.maps`, `clean.t210`, `cull.crumbs`, `cull.hidden_components`, `decimate.qem`, `decimate.qem_multipart`, `decimate.qem_vis`, `decimate.work`, `quad.route_a`, `remesh.tri`, `skin.outer`, `skin.self_shell`, `topo.drop_hidden`, `topo.split_pinch`, `uv.unwrap`, `voxel.remesh`, `weld.components` |
| **Metric** (5) | `metric.dist`, `metric.guide_check`, `metric.info`, `metric.mirror_asym`, `metric.quality` |

## 3. Attribute conventions (`fym_*`)

All polygon/edge attributes preserve exact mapping onto the **original** Blender polygons (quads + n-gons) and edges via `calc_loop_triangles()` face maps and `tobj` first-appearance vertex remapping (internal triangulation diagonals are ignored).

| Name | Domain | Type | Meaning | Written by | Read by |
|---|---|---|---|---|---|
| `fym_visibility` | `FACE` | `FLOAT` | Ray-escape visibility in `[0, 1]` (area-weighted mean over polygon tris) | `fymesher.attr_visibility`, node preview (`analysis.visibility`) | `FYM_Visualise_Attribute`, `FYM_Build_Protect`, user GN/Shaders |
| `fym_component` | `FACE` | `INT` | Edge-connected shell ID (`0..C-1`, largest shell first) | `fymesher.attr_visibility`, `fymesher.attr_components`, node preview | `FYM_Select_By_Label`, `FYM_Visualise_Attribute` |
| `fym_feature` | `EDGE` | `BOOLEAN` | Sharp / voting feature crease edge on original mesh edges | `fymesher.attr_features`, node preview (`features.*`) | `fymesher.edges_to_guides` (`FEATURE_ATTR`), `decimate_with_weights` (optional creases) |
| `fym_term_id` | `FACE` | `INT` | Structure primitive region ID (`0` = residual, `1..K` = fitted term) | `fymesher.attr_structure` (spike subprocess or numpy fallback) | `FYM_Select_By_Label`, `FYM_Visualise_Attribute` |
| `fym_term_kind` | `FACE` | `INT` | Structure primitive kind (`0`=residual, `1`=plane, `2`=cylinder, `3`=cone, `4`=sphere, `5`=box, `6`=extrusion, `7`=revolve) | `fymesher.attr_structure` (legend in `obj["fym_term_kind_legend"]`) | `FYM_Select_By_Label`, user GN |
| `fym_landmark` | `POINT` | `INT` | Ring landmark basin ID (`0` = none, `1..K` = landmark; details in `obj["fym_landmarks_json"]`) | `fymesher.attr_landmarks` (rings spike or 0D persistence fallback) | `FYM_Select_By_Label` / GN Point selection |
| `fym_landmark_kind` | `POINT` | `INT` | Landmark kind (`0`=none, `1`=socket, `2`=protrusion, `3`=handle) | `fymesher.attr_landmarks` | User GN / inspection |
| `fym_protect` | `FACE` | `FLOAT` | Per-face QEM quadric weight (`>= 0`; `1.0` normal, `> 1.0` protected) | `fymesher.attr_init_protect`, `FYM_Build_Protect` GN modifier, user paint/GN | `fymesher.decimate_with_weights` (`fymesher decimate --weights`) |
| `fym_vis_color` | `FACE` | `FLOAT_COLOR` | Red->yellow->green colour ramp of a scalar attribute | `FYM_Visualise_Attribute` GN modifier | `FYM_AttrPreview_Mat` shader / Viewport Colour Attribute view |
| `fym_selected` | `FACE` | `BOOLEAN` | Label-match face mask | `FYM_Select_By_Label` GN modifier | Downstream GN modifiers |

## 4. Geometry Nodes helper groups

Attach from **View3D > Sidebar (N) > fymesher > Attributes & GeoNodes** (`fymesher.add_geo_group`):

1. **`FYM_Visualise_Attribute`**: reads any float attribute (default `fym_visibility`), remaps `[Min Value, Max Value] -> [0, 1]`, colours red->yellow->green into `fym_vis_color`, and assigns `FYM_AttrPreview_Mat`.
2. **`FYM_Select_By_Label`**: matches an integer attribute (`fym_term_id`, `fym_component`, `fym_term_kind`) against `Label`, stores `fym_selected`, and optionally separates matching faces.
3. **`FYM_Build_Protect`**: writes `fym_protect` (`FACE`, `FLOAT`) = `Protected Weight` where `(fym_visibility < Visibility Threshold) OR (fym_mask > Mask Threshold)`, else `Base Weight`.

## 5. Step-by-step GUI walkthrough

1. Launch Blender with `FYMESHER_BIN=/path/to/fymesher blender`, install/enable `fymesher_blender`, and select any mesh (quads/n-gons supported).
2. **Inspect attributes**: open **View3D > Sidebar (`N`) > fymesher > Attributes & GeoNodes**. Click **Visibility -> Attributes**, **Features -> Attribute**, and **Structure Labels -> Attributes**. Open the Spreadsheet editor (`Face` / `Edge` domains) to inspect `fym_visibility`, `fym_component`, `fym_feature`, `fym_term_id`, `fym_term_kind`.
3. **Visualise & isolate natively**: click **Visualise Attribute** (switch viewport to Material Preview to see hidden red vs visible green). Click **Select by Label**, set `Attribute Name` to `fym_component` or `fym_term_id`, and scrub `Label` in the Modifier panel.
4. **Paint & feed back `fym_protect`**: add a vertex group named `fym_mask` and paint it in Weight Paint mode (weight > 0.5). Click **Build fym_protect** to combine `visibility < 0.25 OR fym_mask > 0.5` into `fym_protect`. Click **Decimate with fym_protect** (`Use Evaluated Modifiers` on): a new `<name>_fym_decimated` object is created keeping more triangles in the protected area; the source mesh is never modified.
5. **Marks -> Guides**: in Edit Mode mark edges Sharp (`Ctrl+E > Mark Sharp`) or Freestyle, then click **Edges / Marks -> Guide Loops** (choose `SHARP` or `FREESTYLE`) to generate exact guide loops.
6. **Node pipeline**: switch an editor to **Fymesher Nodes** (Node Editor header dropdown). In Sidebar (`N`) > **fymesher**, click **Import builtin:decimate-vis** (or press `Shift+A` to add `I/O`, `Analysis`, `Transform`, `Metric` nodes). Pick your mesh in **Mesh Input**, adjust `Budget Tris` or node params, click **Preview Node** on `analysis.visibility` (creates a preview copy with attributes) or **Execute Fymesher Tree** (writes the output object; re-running without edits hits the per-node temp cache). Use **Export Recipe JSON** to save a `"recipe": 1` file runnable with `fymesher run`.

## 6. NOT exercised in a GUI session

The headless smoke `tests/blender/smoke_addon.py` (install, registration, documented names, `fymesher.remesh` vs the CLI by face count + geometry hash, recipe round trips, unregister; usage in `blender_addon/README.md`) is the only automated check of the add-on as a whole. This file makes no "byte-identical" claim; the identical-OBJ comparison lives in `blender_addon/demo_nodes.py` (node tree vs `fymesher run`) and in the smoke (operator vs CLI).

Everything in this prototype was verified **headless** in Blender 5.3.0 (`blender -b --factory-startup`). The following GUI-only behaviours were **not** exercised interactively and rely on API-contract verification:
- Viewport rendering of `FYM_AttrPreview_Mat` / `fym_vis_color` in Solid Attribute, Material Preview, and Cycles/EEVEE modes.
- Interactive `Shift+A` Add/Swap menus (`NODE_MT_add` / `NODE_MT_swap`), drag-wiring sockets, node layout redraws, and sidebar button clicks in the `Fymesher Nodes` editor.
- Interactive Weight Paint brushing on `fym_mask`, Asset Browser dragging of the 3 `asset_mark()`ed Geometry Nodes groups, and interactive Undo (`Ctrl+Z`) across operators.
- UI responsiveness / progress feedback on large meshes (execution is synchronous in `execute()` today; Blender's UI blocks while the CLI subprocess runs).
