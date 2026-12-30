# fymesher add-on: the fast mesh bridge (FYM-B6, 2026-12-15)

View3D > Sidebar (`N`) > **fymesher** > **Mesh**. Nothing new to click: every box moves its mesh between Blender and
the CLI faster. This page adds to `docs/blender/N_PANEL_v05.md`. It covers what changed, the measured numbers, what is
exact, and the preference that brings the old way back.

**Verified headless only** (`blender -b --factory-startup`, Blender 5.3.0, its numpy 2.3.4): the suite
`blender_addon/tests/blender_b6_suite.py` (22 checks), the unit tests `blender_addon/tests/test_fast_io_b6.py` (13),
and the benches `scripts/blender_bridge/b6_bench.py` and `b6_panel_e2e.py`.

## What changed

Before B6 the panel moved meshes as Python objects. It wrote OBJ text from Python lists, read results line by line,
and built meshes with `from_pydata` (about 2 s per million faces each way). Attribute boxes used Blender's glTF
exporter and importer, which are Python too.

Now every attribute goes through `foreach_get` / `foreach_set` on numpy buffers of the attribute's own type (float32,
int32, bool). For those types Blender copies memory directly. A float64 or int64 buffer goes through a conversion per
element, and that is why the old export was slow even though it used `foreach_get`. The files are written and read by
numpy (`fast_io.py`), with no Python loop per vertex or face.

| hop | before | now |
|---|---|---|
| geometry boxes (quad, voxel, decimate without UVs, router) -> CLI | `in.obj`: Python text | `in.ply`: binary PLY (same vertices and triangles as the OBJ; the CLI sees the same mesh) |
| function search -> script | `in.obj` | `in.obj`, same text, written by one `%` format (scripts/structure/run.py reads OBJ / glTF only) |
| attribute boxes (clean, uv, decimate keep-UV, consolidate, diagnose, LOD) -> CLI | glTF exporter | native GLB writer (the exporter only for an object with a deforming armature: the skin) |
| decimate / voxel triangle results -> Blender | `out.obj` + Python reader + `from_pydata` | `out.glb` (the CLI's own GLB: bit-identical positions and triangles to its OBJ) + numpy + `foreach_set` |
| quad / router / function-search results (quads, n-gons) | Python OBJ reader + `from_pydata` | numpy OBJ reader + `foreach_set`. **Quads and n-gons stay quads and n-gons** |
| GLB results (attribute boxes, LOD chain, Diagnose overlay) | glTF importer | native GLB reader: positions welded like the importer's `merge_vertices`, UV maps, colour, custom normals, material slots (the source's own materials by name) |
| Mesh from FILE, Import result reduced | `preview.obj` | `preview.glb` (the full result is kept on disk as before; decimate / voxel full results are now `.glb`) |

The native GLB reader leaves the file to the glTF importer when it has a skin, morph targets, non-triangle primitives,
or textures on materials that are not the source object's.

## Measured: per stage, before -> after (seconds)

Synthetic grid (2 triangles per cell) with 2 UV maps, a byte colour per vertex, 2 materials, sharp edges + seams on one
column, custom normals. One size per Blender process, `orch-res run blender`, prlimit 10 GB. The load average was 7 to
27 (other jobs on the machine), so treat small differences as noise. Source: `$TMPDIR/bench2/b6_{before,after}_*.json`
(copied to `out/addon_v06/bench/`).

| stage (seconds) | 0.10 M | 0.40 M | 1.00 M | 2.00 M | 5.00 M |
|---|---:|---:|---:|---:|---:|
| export: mesh access (obj.data; an evaluated copy only with modifiers) | 0.000 -> **0.000** | 0.000 -> **0.000** | 0.000 -> **0.000** | 0.000 -> **0.000** | 0.000 -> **0.000** |
| export: triangulate + read positions / triangles | 0.019 -> **0.009** | 0.072 -> **0.022** | 0.179 -> **0.052** | 0.353 -> **0.101** | 0.886 -> **0.249** |
| export: geometry file write (OBJ text -> PLY binary) | 0.201 -> **0.003** | 0.807 -> **0.010** | 2.082 -> **0.022** | 4.025 -> **0.037** | 10.014 -> **0.098** |
| export: attribute GLB (glTF exporter -> native read + write) | 0.205 -> **0.120** | 0.773 -> **0.397** | 1.990 -> **1.018** | 3.749 -> **2.391** | 13.219 -> **9.240** |
| import: triangle result read (OBJ via Python -> CLI GLB via numpy) | 0.181 -> **0.001** | 0.682 -> **0.005** | 1.804 -> **0.016** | 3.736 -> **0.031** | 11.189 -> **0.081** |
| import: triangle result mesh build (from_pydata -> foreach_set) | 0.125 -> **0.009** | 0.642 -> **0.042** | 1.754 -> **0.113** | 3.192 -> **0.310** | 9.006 -> **0.804** |
| import: OBJ result read (Python -> numpy; the quads path) | 0.181 -> **0.104** | 0.682 -> **0.385** | 1.804 -> **0.984** | 3.736 -> **2.113** | 11.189 -> **5.574** |
| import: attribute GLB result (glTF importer -> native read + build + UVs / colour / normals / materials) | 0.173 -> **0.047** | 0.722 -> **0.196** | 1.875 -> **0.533** | 3.698 -> **1.712** | 11.458 -> **5.474** |
| lossless PLY container, every attribute (new only): export + import | 0.023 + 0.068 | 0.091 + 0.248 | 0.240 + 0.518 | 0.479 + 0.879 | 2.586 + 4.306 |

Stage peak RSS above the stage's start (MB), before -> after: geometry write 445 -> ~0 at 2 M (1,455 -> 79 at 5 M);
attribute GLB export 1,131 -> 459 at 2 M (2,719 -> 1,229 at 5 M); triangle result read + build 727 -> 49 at 2 M; GLB
result import 1,026 -> 347 at 2 M (2,458 -> 1,626 at 5 M). The 5 M row fits the 10 GB cap both ways (no MemoryError).
Files at 2 M faces: `in.obj` 107 MB, `in.ply` 44 MB, exporter GLB 60 MB, native GLB 80 MB (COLOR_0 as float, not
normalized ushort), triangle result GLB 36 MB.

**Worst case for the attribute GLB** (`--worst-colour`: a random colour on every corner, so no two corners of a vertex
can share a glTF vertex), 2 M faces: exporter 5.54 s -> native 0.92 + 3.71 = 4.63 s; importer 4.95 s -> native 3.11 +
0.60 = 3.71 s.

## Measured: the panel end to end (decimate to 100,000 faces)

Button -> export -> CLI job -> import -> result object (`b6_panel_e2e.py`, synthetic grid as above). "Bridge" = the
button (export) plus import. The CLI part is the same command on the same mesh. Run alone on the same two GLBs, the CLI
keep-UV decimate took 56.3 / 68.5 / 70.9 s (exporter GLB) and 68.8 / 70.5 / 63.2 s (native GLB) under load 17 to 22,
so the CLI time is noise and not a bridge effect.

| run | total before -> after (s) | bridge before -> after (s) | export before -> after (s) | import before -> after (s) |
|---|---:|---:|---:|---:|
| 1 M faces, geometry (PLY in, GLB back) | 9.97 -> 6.85 | 2.98 -> 0.45 | 2.30 -> 0.08 | 0.36 -> 0.02 |
| 2 M faces, geometry | 26.63 -> 16.14 | 5.63 -> 0.53 | 4.54 -> 0.15 | 0.58 -> 0.02 |
| 1 M faces, keep UVs (GLB both ways) | 30.67 -> 21.46 | 2.81 -> 1.56 | 2.00 -> 1.18 | 0.34 -> 0.08 |
| 2 M faces, keep UVs | 64.32 -> 87.18 | 5.62 -> 3.21 | 4.65 -> 2.43 | 0.39 -> 0.32 |

(bridge = total - CLI job time. The 2 M keep-UV total went UP only because its CLI job took 84.0 s against 58.7 s; see
the paragraph above.)

## Exactness (Blender -> file -> Blender, no CLI step)

The lossless PLY container (`fast_mesh.mesh_data` -> `fast_io.write_ply` -> `read_ply` -> `fast_mesh.new_mesh`)
compared field by field as raw bits:

| model (public) | faces | materials | UV maps | result |
|---|---:|---:|---:|---|
| Khronos ChairDamaskPurplegold (2 UV sets in the file) | 9,984 | 4 | 2 | bit-equal |
| Khronos FlightHelmet | 94,722 | 6 | 2 | bit-equal |
| Khronos ToyCar | 108,936 | 3 | 2 | bit-equal |
| Khronos CesiumMilkTruck | 3,624 | 4 | 2 | bit-equal |
| Khronos SunglassesKhronos | 13,396 | 5 | 2 | bit-equal |
| Khronos ABeautifulGame | 1,498,828 | 15 | 2 | bit-equal |
| Stanford bunny | 69,451 | 0 | 2 | bit-equal |
| Stanford armadillo | 345,944 | 0 | 2 | bit-equal |
| Blender monkey + a 12-gon (469 quads / n-gons) | 501 | 1 | 2 | bit-equal |
| synthetic grid | 2,000,000 | 2 | 2 | bit-equal |

Bit-equal means: positions (float32), corner vertices, polygon sizes, edges, corner edges, and every non-internal
attribute. That includes UV maps, colour attributes (byte colours as their exact sRGB floats), `sharp_edge`,
`uv_seam`, `sharp_face`, `material_index`, `custom_normal` (Blender 5's INT16_2D encoding, so the corner normals are
bit-equal too), and user attributes. Material slots come back by name, and the active / render UV map and the active /
default colour are restored. Missing models are added by the suite where a file lacks them: a byte corner colour, a
float point colour, a second UV map, random sharp edges + seams, and custom normals. Attributes whose names start with
`.` (selection, hide) are not carried.

The attribute boxes' GLB (the file the CLI reads) on the same models: positions bit-equal (the Y-up swap is exact),
triangles and materials equal, colours and corner normals bit-equal (float32), UVs within 1 - (1 - v) (at most 1 ulp of
1.0 = 6e-8; measured 0 on the public models, 3e-8 on the grid). glTF has no seams, sharp edges or polygons: the CLI gets
triangles, as before.

**Modifiers.** Before B6 the panel sent the BASE mesh (`obj.data` for OBJ; `export_apply=False` for the glTF
exporter), so modifiers were ignored. Now it sends the **evaluated** mesh (what the viewport shows) when the object has
an enabled viewport modifier. Example: a cube with Subdivision level 2 sends 96 faces, where before it sent 6. The
preference *Send the evaluated mesh* (on by default) switches this off. Quad guides and decimate Protect always use the
base mesh, because they index its vertices / polygons.

**Transforms.** The geometry boxes send LOCAL (object-space) coordinates, and the result is placed with the source's
matrix (as before). The attribute boxes send the world matrix as the GLB node matrix, so the CLI works in world space
(Y-up) and the result comes back at identity (as before). Tested: the PLY positions are bit-equal to the evaluated
local positions; the GLB world positions are within 2e-7 of matrix x local; the CLI's `bbox_diag` equals the world one.

## The old bridge

*Edit > Preferences > Add-ons > fymesher > Old mesh bridge (slow)*, or `FYMESHER_LEGACY_BRIDGE=1` in the environment,
restores the pre-B6 paths: `in.obj` / `out.obj` / `preview.obj`, from_pydata, and the glTF exporter / importer. The
suite check `legacy_bridge_preference` runs both decimate boxes with it.

## What is still slow, and why

- **The CLI itself** dominates every big run (6 to 84 s of the totals above). The bridge is now 0.5 s (geometry) and
  1.6 to 3.2 s (keep-UV) of a 1 to 2 M face run.
- **Attribute GLB export** (1.0 to 1.2 s per M faces): the glTF format needs one vertex per distinct (position,
  normal, UVs, colour) tuple, and finding them costs hashing all corners plus a sort of the corners that disagree with
  their vertex. The worst case (every corner different) costs 2.3 s per M.
- **OBJ results** (quad meshes, router, function search) still parse text: about 1 s per M faces with numpy
  (`np.fromstring`), against 1.8 s before. The CLI writes quads only as OBJ.
- **GLB result import** with UVs, colour and normals: about 0.85 s per M faces at 2 M. Most of it is the position weld
  (a sorted 64-bit hash of every glTF vertex, then an exact check of the merged ones).
- **Function search input** stays OBJ text (1.2 s per million vertices: Python's `repr` per coordinate), because its
  script reads only OBJ / glTF. It works on small objects.
- **Decimate with Protect** still writes its welded OBJ + weights through the older Python path
  (`attributes.write_protect_weighted_input`).
- The add-on's older operators outside the Mesh panel (`cli_ops.py`, `attributes.py`) still use the glTF exporter /
  importer and `from_pydata`.

## Tests

- `blender_addon/tests/test_fast_io_b6.py` (13, no Blender; one needs FYMESHER_BIN): the container is lossless for
  every attribute type, bad indices are refused, the OBJ reader equals the old reader on 5 OBJ dialects, the OBJ
  writer's text equals the old writer's, GLB round trip, raw GLB read = the old `read_glb`, node matrix, the CLI reads
  PLY like the OBJ (same `info`), and no per-element Python loop (line events in fast_io at 2 k and 200 k faces are
  equal).
- `blender_addon/tests/blender_b6_suite.py` (22 checks): exactness (table above), modifiers, transforms, quads
  arriving as quads, the loop detector (line events of fast_io + fast_mesh at 10 k and 400 k faces: 3,021 both) plus
  a time bound (400 k-face container trip 0.22 s <= max(80 x memcpy, 0.25 s) = 1.98 s, while the old path took 2.81 s
  and fails the bound), and the panel paths (geometry box, attribute box, the legacy preference, the Diagnose overlay,
  Mesh from FILE + reduced preview).
- Run: `orch-res run blender -- env FYMESHER_BIN=<cli> timeout -s KILL 900 python -m pytest -m blender -rs
  blender_addon/tests/test_blender_b6.py`.
