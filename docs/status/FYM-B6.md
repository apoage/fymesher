<!-- status-fragment: id=FYM-B6; date=2026-12-15; title=FYM-B6 Blender add-on fast mesh bridge: native buffers both ways (foreach_get / foreach_set in each attribute's own dtype), binary PLY / native GLB in, the CLI's GLB back, lossless PLY container -->
## FYM-B6 Blender add-on: the fast mesh bridge (2026-12-15)

The Mesh panel moves meshes through numpy buffers in each attribute's own dtype (`foreach_get` / `foreach_set`: a
memcpy) and numpy file code (`blender_addon/fymesher_blender/fast_io.py`, `fast_mesh.py`). Geometry boxes send binary
PLY (the same triangles the OBJ had), decimate / voxel results come back as the CLI's GLB (bit-identical to its OBJ),
attribute boxes write and read GLB natively (the glTF exporter / importer only for skins, morph targets, foreign
textures), quads and n-gons arrive as polygons. Objects with viewport modifiers now send the evaluated mesh (before:
the base mesh; preference 'Send the evaluated mesh'). The old bridge stays behind the preference 'Old mesh bridge' /
FYMESHER_LEGACY_BRIDGE=1.
Measured (Blender 5.3, synthetic grid, before -> after, 2 M faces): geometry export 4.4 -> 0.14 s, triangle result
import 6.9 -> 0.34 s, attribute GLB export 3.7 -> 2.4 s, GLB import 3.7 -> 1.7 s; panel decimate to 100 k: bridge share
5.6 -> 0.5 s (geometry), 5.6 -> 3.2 s (keep UVs). Lossless PLY round trip bit-equal on 8 public models + a quad / n-gon
mesh + a 2 M synthetic.

Tests: `blender_addon/tests/test_fast_io_b6.py` (13, no Blender), `blender_b6_suite.py` (22 checks, `-m blender`,
test_blender_b6.py). User page: `docs/blender/N_PANEL_v06.md`; API: `docs/API.md` "FYM-B6 additions". Not seen in a
GUI session.

## Not converted (still on the slow bridge)
After FYM-B6 these older paths still use `from_pydata` / the glTF exporter + importer (outside the Mesh panel's fast path; left as they are):
- the operators in `blender_addon/fymesher_blender/cli_ops.py` (the older CLI operators);
- the attribute operators in `blender_addon/fymesher_blender/attributes.py`, including the Protect path
  (`attributes.write_protect_weighted_input`).
