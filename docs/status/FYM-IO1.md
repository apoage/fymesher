<!-- status-fragment: id=FYM-IO1; date=2026-12-14; title=Input formats that blocked real files: webp/basisu GLB textures, PLY in, make_lods non-glb inputs, builtin:decimate --attributes -->
# Input formats that blocked real files (FYM-IO1)

Found while building the owner's view pack (FYM-V1). Each gap reproduced with main 4403ec8's CLI first.

- **TRELLIS.2 GLB** (`arena-trellis2-bowl`, `arena-trellis2-baseball-hat`): main refused
  `textures[0].source: Missing data; ... extensionsRequired[0] = "EXT_texture_webp": Unsupported extension`. The
  default (geometry-only) glTF path now resolves a texture's image from `EXT_texture_webp` / `KHR_texture_basisu`
  `source` and accepts the passthrough extensions in `extensionsRequired`, as the `--attributes` path already did
  (FYM-W1v); textures are never decoded, `--attributes` writes keep the image bytes and the extension lists. A required
  Draco / meshopt extension is refused as `compressed: not supported` naming it.
- **PLY in** (`fymesher_core::io_ply`, registry loader `ply`): ascii and binary little / big endian, polygons
  triangulated as OBJ's, normals / colours / UVs into the same wedge tables; point clouds, truncated bodies, indices out
  of range and hostile header counts (checked against the body before allocating, `bounds::PLY_MAX_ELEMENTS`) are
  one-line errors.
- **`scripts/lod/make_lods.py`** takes `.gltf` / `.obj` / `.ply` besides `.glb` (converted to `work/input.glb` by the
  CLI with `--attributes`; output stays `.glb`).
- **`run builtin:decimate --attributes`** (and **`run builtin:game-multipart --attributes`** with FYM-A12's multi-part
  chain) runs: a recipe with `load.weld exact` whose steps all carry attributes gets
  the attribute-preserving exact weld; `builtin:decimate` without `--attributes` is byte-identical.

Sweep of every `.glb` / `.gltf` / `.ply` under the public bench `raw/` with `fymesher info` (one process per file,
120 s, 12 GB): see the hand-back `review FYM-IO1-input-formats-that-block-real-files` and
`docs/API.md` "FYM-IO1 additions".
