# Benchmark model set (FYM-B0)

A local, class-labelled set of public meshes for judging mesh modules **per problem class**. The models are NOT in
the repository: `scripts/bench/fetch_models.py` downloads them from the sources below into `$FYMESHER_BENCH_DIR`
(default `~/.cache/fymesher-bench`), verifies each file against the sha256 pinned in `scripts/bench/models.json`,
and converts a copy when fymesher cannot read the original format. Only the script and the manifest are tracked.

## Classes

| class | what it stresses |
|---|---|
| `planar-hard-surface` | flat panels, boxes, machined parts: planar regions bounded by sharp edges |
| `revolution-round` | surfaces of revolution and round shapes: bottles, vases, wheels, barrels |
| `extrusion` | sketch-extrude shapes: a constant profile swept along a straight axis |
| `cad-sharp-features` | CAD solids with sharp feature curves, fillets, primitive patches |
| `organic` | smooth free-form shapes: animals, characters, sculpts |
| `thin-shell` | single-sided or near-zero-thickness surfaces: leaves, cloth, sheet metal |
| `mixed-assembly` | many separate parts, touching or interpenetrating |
| `double-shell-generated` | AI-generated meshes: marching-cubes blobs, double shells, hidden interior |
| `raw-soup` | real polygon soups: non-manifold, self-intersecting, open, multi-component |
| `scan` | 3D scans: noisy, dense, holes |
| `reference-game-topology` | clean game-ready props: what good low/mid-poly topology looks like |

A model can carry several classes. 120 models; per class: planar-hard-surface 19, revolution-round 20,
extrusion 13, cad-sharp-features 18, organic 30, thin-shell 18, mixed-assembly 24, double-shell-generated 17,
raw-soup 13, scan 21, reference-game-topology 17. Sizes run from 518 to 1.7 M triangles. Per-model sizes and
triangle counts: `fetch_models.py --list`. A census of the set (topology, hidden share, wall time, peak RSS) is in
`scripts/bench/census/`.

## Sources and licences

| source | models | licence | licence_class | attribution / terms |
|---|---:|---|---|---|
| [Thingi10K](https://huggingface.co/datasets/Thingi10K/Thingi10K) (HF, pinned revision; per-model metadata) | 27 | per model: Public Domain, CC0, CC-BY 3.0, CC-BY-SA 3.0 (NC/ND/GPL models excluded) | open | per-model text in the manifest (Thingiverse author + thing id; cite Zhou & Jacobson 2016) |
| [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/) (bunny, dragon, Happy Buddha; armadillo via the alecjacobson/common-3d-test-models zip) | 4 | Stanford terms: research use, no commercial use without permission | research-only | credit the Stanford Computer Graphics Laboratory |
| [Keenan Crane's 3D Model Repository](https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/) | 6 | CC0 1.0 | open | none required |
| [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models) (fandisk, rocker arm, Utah teapot) | 3 | no licence stated | unclear | classic research meshes (fandisk: CAD part Pratt & Whitney / Hoppe; AIM@SHAPE; Newell) |
| [ABC dataset](https://deep-geometry.github.io/abc-dataset/) (the one example model published on the site) | 1 | MIT (dataset release; rights stated in the [NYU archive record](https://archive.nyu.edu/handle/2451/59958)) | open | Koch et al. 2019 |
| [Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset) (3 extrude tools from the 152 MB r1.0.1 zip) | 3 | Fusion 360 Gallery Dataset License, non-commercial research | research-only | Willis et al. 2021 |
| [QuadWild "300"](https://www.quadmesh.cloud) benchmark (6 Mechanical models from the 171 MB zip) | 6 | no licence stated | unclear | Pietroni et al. 2021 |
| [Khronos glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) (pinned commit) | 13 | CC0 1.0 or CC-BY 4.0 per model | open | per-model text in the manifest |
| [Poly Haven](https://polyhaven.com/license) (1k glTF, loaded as published) | 14 | CC0 1.0 | open | none required |
| [Kenney kits](https://kenney.nl/assets) via [OpenGameArt](https://opengameart.org) | 5 | CC0 1.0 | open | none required |
| [Google Scanned Objects](https://fuel.gazebosim.org/1.0/GoogleResearch) (Gazebo Fuel) | 6 | CC-BY 4.0 | open | Google LLC, per-model text in the manifest |
| [Smithsonian Open Access 3D](https://www.si.edu/openaccess) | 5 | CC0 1.0 | open | none required |
| [Objaverse 1.0](https://huggingface.co/datasets/allenai/objaverse) (only CC-BY 4.0 objects) | 10 | CC-BY 4.0 per object | open | Sketchfab author per object (manifest) |
| [3d-arena](https://huggingface.co/datasets/3d-arena/3d-arena) generated meshes (TRELLIS, TRELLIS.2, TripoSG, TripoSR, InstantMesh, Unique3D, Hi3DGen, 3DTopia-XL, UniLat3D, SF3D, SPAR3D) | 15 | MIT (dataset card); generator terms apply (SF3D/SPAR3D: Stability Community Licence, outputs owned by the user, AUP applies) | open | per-model text in the manifest |
| [UniRig](https://github.com/VAST-AI-Research/UniRig) example (Tripo output), [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D) example | 2 | MIT / Apache-2.0 (repository licence) | open | repository |

Skipped (reason): ABC bulk data (only 7-8 GB `.7z` chunks), full Fusion 360 archives (2-3 GB), Mesh4Phys and
3DGen-Bench (gated on HuggingFace), QuadWild-BiMDF (Zenodo unreachable during the check), Instant Meshes /
QuadriFlow (no published input set), kenney.nl direct (expiring signed links; the OpenGameArt mirror is used),
Quaternius (Google Drive / itch.io only), threedscans.com (no licence stated), Smithsonian full-resolution zips
(0.2-5 GB) and Draco GLBs (fymesher cannot decode Draco), Khronos models that are NC / non-CC or declare
`extensionsRequired`, Hunyuan3D outputs (licence excludes the EU, UK and South Korea), MATE-3D (159-719 MB zips),
SAM 3D examples (SAM licence terms).

`licence_class` in the manifest: `open` (CC0, public domain, CC-BY, CC-BY-SA, MIT), `research-only` (non-commercial
terms), `unclear` (no licence stated by the publisher). `--open-only` fetches only `open` models.

**Not redistributable** (fetch them, do not re-publish them): every `research-only` and `unclear` model. CC-BY and
CC-BY-SA models may be redistributed only with the attribution text in their manifest entry (and, for SA, under the
same licence). Nothing from this set is committed to the repository.

## How to fetch

```
python3 scripts/bench/fetch_models.py --list                 # the manifest as a table, no network
python3 scripts/bench/fetch_models.py                        # all 120 models (~1.6 GB on disk) into ~/.cache/fymesher-bench
python3 scripts/bench/fetch_models.py --class raw-soup       # one class
python3 scripts/bench/fetch_models.py --open-only --max-gb 2 # only openly licensed models, with a size cap
python3 scripts/bench/fetch_models.py --paths                # id, classes, the file fymesher should load
python3 scripts/bench/census.py --bin <fymesher> --out census.csv   # info + visibility sweep over the set
```

A second run downloads nothing and re-verifies every sha256. Downloads are sequential (one connection, a
User-Agent, retries with backoff, resumable); files over 500 MB need `--allow-large` (a download stopped by the cap
leaves no `.part` behind). The script never writes inside the repository except when `--pin` records new hashes in
the manifest.

## Write safety (FYM-B0r)

The manifests are data, and the private one is generated and hand-edited, so no manifest field can steer a write:

- `load_manifest` rejects (exit 2, `unsafe ...`) an `id`, `group`, `file_name`, `extra_files[].name` or derived raw
  file name that is not a plain name (`[A-Za-z0-9][A-Za-z0-9._ -]*`, no `/`, no `..`, at most 128 characters), and a
  `load_path` / `archive_member` that is absolute or has a `..` part. The public manifest must use `https://` URLs
  (`file://` only in the private manifest, or with `--allow-file-urls` for tests and local mirrors); a redirect from
  https to any other scheme is refused.
- Every file or directory the bench scripts create, rename, truncate or unlink comes from one helper,
  `fetch_models.safe_target(dest, *parts)`: it resolves symlinks and refuses (`unsafe target ...`) any path that is
  not strictly inside the destination, that lies in the directory of a local (`file://`) source, under a drive root
  (`/run/media`, `/media`, `/mnt`; except mounts explicitly allowed by `FYMESHER_ALLOWED_DRIVES`, `scripts/fymesher_drives.py`), inside this repository, or below a directory that holds a `.git` (a git work tree
  nested in the destination). A symlink in the destination that points outside (or into such a place) is therefore
  refused, not followed. A multi-part `load_path` must start with a directory the tool creates (`raw`, `converted`,
  `archives`, `private`). Every `.part` is unlinked before it is opened for writing and a `.part` with more than one
  hard link is restarted, never resumed, so a planted link is not written through. `ply_to_obj.py` (standalone `SRC DST` runs the same output-directory check unless `--force-outside` is given), `census.py` (raw outputs),
  `blender_convert.py` (job outputs and the report) and `scan_inventory.py` (`--out`) use the same helpers.
- The destination (and census `--raw-dir`, Blender job `out_dir`, the inventory directory) may not lie inside this
  repository or any other git work tree, under `/run/media`, `/media` or `/mnt` (except mounts explicitly allowed by `FYMESHER_ALLOWED_DRIVES`), or under the directory of a local
  source, and may not be an ancestor of the repository or of a drive root, the home directory, or `/`. (The census CSV may be written into the repository, because it is committed.)
- Local sources are only opened for reading. Archives are checked against their pinned sha256 before a member is
  extracted; only regular-file members are extracted (symlink, hardlink and directory members are refused), and every
  new file is written as `<name>.part`, verified against its pin, then renamed.
- Tests: `python/fymesher_py_tests/test_bench_fetch_safety.py` (hostile manifests, symlinks in the destination,
  hostile archives, destination guards; everything under pytest's tmp_path, no network) and
  `test_bench_ply_to_obj.py`; both run in the default `pytest`.

Layout: `raw/<id>/` (the file as published; archive members extracted), `archives/` (downloaded archives),
`converted/<id>.obj` (copies fymesher can read: PLY/STL/OFF through `scripts/bench/ply_to_obj.py`). glTF/GLB/OBJ
models are loaded from `raw/` as published (no copy). A `converted/*.gltf` left by an older tool version is ignored
(the tool says so and does not delete it). Originals are never modified.

## Conversions and loader notes

- fymesher reads OBJ and glTF/GLB only. STL (Thingi10K) and PLY (Stanford) are converted by
  `scripts/bench/ply_to_obj.py` (PLY and OFF stream in bounded memory; STL keeps its distinct vertices and its faces
  in memory; bit-exact coordinates; STL vertices are merged only when their positions are bytewise identical, so the
  soups keep their defects). A native PLY/STL loader in the core would remove this
  step.
- Since FYM-T18 fymesher reads glTF buffers itself and never decodes images, so a `.gltf` whose textures are absent
  loads (the raw `raw/<id>/*.gltf` files load as they are). The fetcher still writes a geometry-only copy
  (`convert: gltf_strip_images`) into `converted/`, which points at the original `.bin` as `../raw/<id>/<name>.bin`.
  Since FYM-T25 a buffer URI with a `..` component is refused, so these copies no longer load; the raw `.gltf` loads
  instead. The manifest's `load_path` still names the copy (to be changed in the fetcher, not done yet).
- `gltf::import` also rejects files that declare an `extensionsRequired` entry (e.g. the two TRELLIS.2 outputs with
  `EXT_texture_webp`): they are in the set on purpose and currently fail to load.
- `tris` in the manifest is the triangle count of the file as published: for glTF the raw accessor triangles (index
  count / 3 over the triangle primitives; the Khronos scenes with instancing are summed over the default scene, see
  their `tris_note`). A loader that welds equal positions can report fewer faces (TRELLIS.2 baseball hat: 281270 raw,
  281256 after an exact weld).
- Formats Blender must convert (USD, FBX) go through `scripts/bench/blender_convert.py` (headless, records
  tri/quad/n-gon counts, UV islands and feature-edge density before triangulation). COLLADA (`.dae`) has no
  importer in Blender 5.x.

## Open generators for the `double-shell-generated` class (not run; candidates for a local GPU box)

| generator | code / weights licence | min VRAM (README) | output |
|---|---|---:|---|
| [TripoSR](https://github.com/VAST-AI-Research/TripoSR) | MIT / MIT | 6 GB | OBJ / GLB |
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | MIT / MIT | 8 GB | GLB |
| [Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2) | MIT / MIT | 10 GB | OBJ |
| [TRELLIS](https://github.com/microsoft/TRELLIS) | MIT / MIT | 16 GB | GLB |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | MIT / MIT | 24 GB | GLB (WebP textures: `EXT_texture_webp`) |
| [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D) | Apache-2.0 / Apache-2.0 | 27 GB (geometry + texture) | GLB |
| [InstantMesh](https://github.com/TencentARC/InstantMesh), [3DTopia-XL](https://github.com/3DTopia/3DTopia-XL), [UniLat3D](https://github.com/UniLat3D/UniLat3D), [Hi3DGen](https://github.com/Stable-X/Stable3DGen) | Apache-2.0 or MIT | not stated | OBJ / GLB |
| [SF3D](https://github.com/Stability-AI/stable-fast-3d), [SPAR3D](https://github.com/Stability-AI/stable-point-aware-3d) | Stability Community Licence; weights behind a sign-up form | 6 / 7 GB | GLB |
| [Hunyuan3D-2 / 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | Tencent Hunyuan community licence: does NOT apply in the EU, UK, South Korea | 6 / 10 GB | GLB |

## Unreal reference packs (`reference-game-topology`, private; FYM-B0d)

Seven marketplace packs from a local Unreal project (package versions UE4 514 to 522, UE5 1013 to 1018), read WITHOUT the editor by
`scripts/bench/ue/uasset_read.py` (see `scripts/bench/ue/README.md`). The packs are private: nothing about them is
tracked except these name-free numbers; packs are lettered by mesh count. The reader was validated against 23 meshes
that also exist as FBX: same triangle, welded-vertex, component and boundary-edge counts, two-sided Hausdorff
distance <= 6.6e-8 of the bbox diagonal.

Every cell is min / q1 / median / q3 / max over the LOD0 of each static mesh. `tris/m` is triangles per metre of bbox
diagonal; `split` is glTF vertices (split on position + normal + UV0) per welded vertex; `hidden` is the area share
with visibility score 0 from `fymesher visibility` on a 100-mesh sample (per-pack sample size in brackets).

| pack | meshes | tris | bbox diag (m) | tris/m | split | components | hidden [n] |
|---|---|---|---|---|---|---|---|
| A | 336 | 2 / 60 / 357 / 1124 / 49075 | 0.141 / 1.56 / 3.32 / 5.91 / 32.6 | 0.0613 / 12.9 / 147.2 / 698 / 15409 | 1 / 1.54 / 1.93 / 2.33 / 3.83 | 1 / 1 / 4 / 13 / 4637 | 0 / 0 / 0 / 0.0643 / 0.358 [35] |
| B | 307 | 2 / 76 / 536 / 2016 / 162448 | 0.0516 / 0.577 / 1.37 / 3.59 / 184.7 | 0.346 / 65.3 / 349.9 / 1145 / 14142 | 1 / 1.15 / 1.45 / 1.99 / 4.73 | 1 / 1 / 4 / 27 / 2769 | 0 / 0 / 0 / 1.0e-02 / 0.12 [32] |
| C | 155 | 2 / 204 / 652 / 1689 / 236652 | 0.0196 / 0.233 / 0.412 / 1.31 / 11 | 0.707 / 318.3 / 1496 / 3834 / 33900 | 1 / 1.14 / 1.36 / 1.67 / 3.75 | 1 / 1 / 2 / 5 / 10264 | 0 / 0 / 0.0115 / 0.0559 / 0.153 [16] |
| D | 136 | 2 / 51 / 200 / 840 / 7114 | 0.624 / 1.85 / 3.38 / 5.2 / 18 | 0.141 / 17.3 / 67.6 / 289.4 / 1192 | 1 / 1.31 / 1.75 / 2.44 / 4 | 1 / 1 / 3 / 15 / 121 | 0 / 0 / 1.8e-03 / 0.108 / 0.357 [14] |
| E | 13 | 2 / 12 / 94 / 768 / 8192 | 1.22 / 1.73 / 1.73 / 2.45 / 3.46 | 1.41 / 6.93 / 38.4 / 627.1 / 3902 | 1 / 1.15 / 1.26 / 2.4 / 3 | 1 / 1 / 1 / 1 / 2 | 0 / 0 / 0 / 0 / 0 [1] |
| F | 3 | 5590 / 7954 / 10317 / 13175 / 16033 | 0.31 / 0.57 / 0.83 / 0.87 / 0.911 | 11330 / 14695 / 18059 / 18684 / 19308 | 1.33 / 1.35 / 1.36 / 1.37 / 1.37 | 29 / 38.5 / 48 / 54 / 60 | 0.289 / 0.289 / 0.289 / 0.289 / 0.289 [1] |
| G | 1 | 636 / 636 / 636 / 636 / 636 | 0.374 / 0.374 / 0.374 / 0.374 / 0.374 | 1700 / 1700 / 1700 / 1700 / 1700 | 1.21 / 1.21 / 1.21 / 1.21 / 1.21 | 1 / 1 / 1 / 1 / 1 | 0 / 0 / 0 / 0 / 0 [1] |
| all | 951 | 2 / 76 / 396 / 1529 / 236652 | 0.0196 / 0.695 / 2.11 / 4.81 / 184.7 | 0.0613 / 39.3 / 248.1 / 1083 / 33900 | 1 / 1.25 / 1.67 / 2.2 / 4.73 | 1 / 1 / 3 / 13 / 10264 | 0 / 0 / 0 / 0.0492 / 0.358 [100] |

| pack | open | closed manifold | non-manifold | multi-component |
|---|---|---|---|---|
| A | 0.78 | 0.21 | 0.05 | 0.68 |
| B | 0.78 | 0.22 | 0.01 | 0.56 |
| C | 0.77 | 0.23 | 0.03 | 0.58 |
| D | 0.61 | 0.38 | 0.09 | 0.57 |
| E | 0.23 | 0.77 | 0.00 | 0.08 |
| F | 1.00 | 0.00 | 0.00 | 1.00 |
| G | 0.00 | 1.00 | 0.00 | 0.00 |
| all | 0.74 | 0.25 | 0.04 | 0.60 |

**LOD chains.** 165 of 951 meshes store real LOD geometry beyond LOD0 (pack A 162, C 2, F 1);
427 only carry reduction settings for engine-generated LODs (geometry is built by the editor and not
stored); 359 have LOD0 only. Nanite is enabled on 169 meshes; none stores a separate high-res source.
Per pack (stored / generated / LOD0 only / Nanite): A 162/2/172/0, B 0/223/84/0, C 2/153/0/154, D 0/49/87/0, E 0/0/13/11, F 1/0/2/3, G 0/0/1/1.

Stored LODs against their LOD0 (`dist` = two-sided `fymesher dist` as a fraction of the LOD0 bbox diagonal):

| LOD | n | tris / LOD0 tris | screen size | mean dist | Hausdorff |
|---|---|---|---|---|---|
| 1 | 165 | 0.152 / 0.5 / 0.647 / 0.69 / 1 | 0 / 0.02 / 0.0999 / 0.2 / 0.2 | 2.2e-17 / 2.2e-05 / 1.7e-04 / 6.7e-04 / 0.331 | 9.3e-16 / 2.0e-03 / 4.4e-03 / 8.1e-03 / 0.356 |
| 2 | 84 | 0.0853 / 0.236 / 0.302 / 0.41 / 0.803 | 0 / 0.05 / 0.05 / 0.1 / 0.98 | 6.6e-06 / 6.7e-04 / 1.4e-03 / 4.2e-03 / 0.0365 | 1.3e-03 / 8.4e-03 / 0.0125 / 0.0232 / 0.145 |
| 3 | 5 | 0.0967 / 0.155 / 0.155 / 0.155 / 0.155 | 0 / 0 / 0 / 0 / 0 | 1.8e-03 / 0.0187 / 0.0187 / 0.0187 / 0.0187 | 0.0189 / 0.144 / 0.144 / 0.144 / 0.144 |
| 4 | 4 | 0.109 / 0.109 / 0.109 / 0.109 / 0.109 | 0 / 0 / 0 / 0 / 0 | 0.0239 / 0.0239 / 0.0239 / 0.0239 / 0.0239 | 0.144 / 0.144 / 0.144 / 0.144 / 0.144 |

Generated LODs ask for these triangle fractions (median): LOD1 0.5 (n 427), LOD2 0.25 (n 401), LOD3 0.125 (n 232), LOD4 0.0625 (n 30), LOD5 0.0312 (n 30).
Payload formats over all 1209 stored LODs: legacy raw mesh 677, legacy mesh description 307, UE5 mesh description 225.

## Private additions

An optional private scan set can be added via `models.local.json` in `<dest>/private/` (same fields as
`models.json`, `file://` URLs allowed); `fetch_models.py --private` and `census.py --private` merge it. Nothing about
it is tracked.

## reference-game-topology (Unreal marketplace packs, private)

Relation to the section "Unreal reference packs" above (FYM-B0d, editor-free reader): the two count differently. B0d counts
only files named `SM_*` (11 fewer than the editor census: 10 in pack B, 1 in its pack F); its pack letters E-G are this
section's E (the three template packs); a Nanite mesh's LOD0 is the Nanite source in B0d and the fallback mesh here.
Counts agree otherwise (165 stored LOD chains + 437 generated-only = 602 meshes with 2 or more render LODs).

What professionally made game meshes look like, LOD chains included: the answer the pipeline is benchmarked
against. Source: the owner's Unreal project (marketplace packs; private, not redistributable: no names here,
packs are letters A-E by size). Every StaticMesh under `/Game` (962) was listed and every render LOD exported
as its own GLB with the headless editor (`scripts/bench/ue/`, FYM-B0e; UE 5.8.4 GLTFExporter, geometry + normals
+ UVs, no materials), plus, for Nanite meshes, the Nanite source triangles and the fallback mesh (= render LOD0).
Measured with `fymesher info` on every file, `fymesher dist` LOD k vs LOD0 on every LOD, `features --angle 30`
and `visibility` on a 150-mesh sample. Per-mesh rows: the private manifest (`group: ue-editor-export`, fields
`lods`, `lod_tris`, `lod_screen_sizes`, `lod_kind`, `nanite`, `pair`).

Checks: 23 meshes of pack A also exist as loose FBX (exported to GLB with Blender in FYM-B0c): editor LOD0
vs FBX LOD0 has the same triangle count on 23/23 and a two-sided Hausdorff distance of at most 4.4e-8 of the
bbox diagonal (units and axes agree: the exporter writes metres, Y up). 2538 of the 2539 exported files (2370 render LODs, 169 Nanite sources) load in
`fymesher info` with faces equal to the editor's triangle count (Nanite sources included); the one failure is an
invalid file: the exporter wrote 721 of 1617 indices of an imported LOD1 past its primitive's vertex count, and
fymesher rejects it with a one-line error. `nanite_source` files are written unwelded by the exporter (seam
split ratio about 6), so that column says nothing about their UVs.

| pack | meshes | >= 2 LODs | Nanite | LOD1+ generated / imported | authored screen sizes | GLB files | MB |
|---|---|---|---|---|---|---|---|
| A | 336 | 164 | 0 | 6 / 251 | 243 | 593 | 46 |
| B | 317 | 233 | 0 | 759 / 0 | 0 | 1076 | 216 |
| C | 155 | 155 | 154 | 306 / 4 | 0 | 773 | 148 |
| D | 136 | 49 | 0 | 79 / 0 | 126 | 215 | 10 |
| E (3 template packs) | 18 | 1 | 15 | 0 / 3 | 0 | 51 | 7 |
| all | 962 | 602 | 169 | 1150 / 258 | 369 | 2708 | 428 |

min / q1 / median / q3 / max (n) per pack:

| pack | LOD count | LOD0 tris | LOD0 bbox diag (m) | LOD0 tris per m diag | LOD0 tris per m^2 | LOD1/LOD0 tris | LOD1 screen size |
|---|---|---|---|---|---|---|---|
| A | 1 / 1 / 1 / 2 / 5 (n=336) | 2 / 60 / 357 / 1124 / 49075 (n=336) | 0.141 / 1.56 / 3.32 / 5.91 / 32.6 (n=336) | 0 / 13 / 147 / 698 / 15409 (n=336) | 0 / 3 / 34 / 427 / 48649 (n=336) | 0.152 / 0.503 / 0.65 / 0.69 / 1 (n=163) | 0 / 0.02 / 0.1 / 0.2 / 0.75 (n=164) |
| B | 1 / 1 / 4 / 4 / 6 (n=317) | 2 / 76 / 536 / 2016 / 162448 (n=317) | 0.0516 / 0.586 / 1.39 / 3.59 / 185 (n=317) | 0 / 64 / 352 / 1149 / 14142 (n=317) | 0 / 136 / 598 / 2012 / 38758 (n=317) | 0.495 / 0.5 / 0.5 / 0.516 / 1 (n=233) | 0.0212 / 0.357 / 0.655 / 0.912 / 1.78 (n=233) |
| C | 3 / 3 / 3 / 3 / 3 (n=155) | 2 / 204 / 359 / 618 / 37499 (n=155) | 0.0196 / 0.233 / 0.412 / 1.31 / 11 (n=155) | 1 / 284 / 805 / 1550 / 11233 (n=155) | 0 / 174 / 3917 / 20328 / 363496 (n=155) | 0.495 / 0.499 / 0.5 / 0.501 / 1 (n=155) | 0.00648 / 0.14 / 0.228 / 0.41 / 1.78 (n=155) |
| D | 1 / 1 / 1 / 2 / 4 (n=136) | 2 / 51 / 200 / 840 / 7109 (n=136) | 0.624 / 1.85 / 3.38 / 5.2 / 18 (n=136) | 0 / 17 / 68 / 289 / 1192 (n=136) | 0 / 8 / 17 / 75 / 3046 (n=136) | 0.4 / 0.5 / 0.5 / 0.599 / 0.601 (n=49) | 0 / 0.2 / 0.2 / 0.2 / 0.3 (n=49) |
| E (3 template packs) | 1 / 1 / 1 / 1 / 4 (n=18) | 2 / 43 / 252 / 334 / 4781 (n=18) | 0.312 / 1.27 / 1.73 / 2.37 / 5.54 (n=18) | 1 / 17 / 120 / 197 / 9330 (n=18) | 1 / 5 / 49 / 115 / 17318 (n=18) | 0.834 / 0.834 / 0.834 / 0.834 / 0.834 (n=1) | 0.75 / 0.75 / 0.75 / 0.75 / 0.75 (n=1) |
| all | 1 / 1 / 3 / 4 / 6 (n=962) | 2 / 76 / 356 / 1332 / 162448 (n=962) | 0.0196 / 0.698 / 2.09 / 4.79 / 185 (n=962) | 0 / 39 / 229 / 869 / 15409 (n=962) | 0 / 17 / 191 / 1507 / 363496 (n=962) | 0.152 / 0.5 / 0.5 / 0.666 / 1 (n=601) | 0 / 0.142 / 0.22 / 0.658 / 1.78 (n=602) |

Per LOD index, all packs (render LODs of all 962 meshes, Nanite ones included with the fallback as LOD0; of the 169 Nanite meshes 14 have 1 render LOD, 154 have 3 (152 base + 2 generated, 2 with reduced imports) and 1 has 4):

| LOD k | meshes | tris | LOD k / LOD k-1 tris | screen size | tris per m diag | tris per m^2 | generated LODs: percent_triangles setting |
|---|---|---|---|---|---|---|---|
| 0 | 962 | 2 / 76 / 356 / 1332 / 162448 (n=962) | - | 0 / 1 / 2 / 2 / 2 (n=962) | 0 / 39 / 229 / 869 / 15409 (n=962) | 0 / 17 / 191 / 1507 / 363496 (n=962) | - |
| 1 | 602 | 2 / 128 / 288 / 924 / 81223 (n=601) | 0.152 / 0.5 / 0.5 / 0.666 / 1 (n=601) | 0 / 0.142 / 0.22 / 0.658 / 1.78 (n=602) | 1 / 95 / 249 / 659 / 7410 (n=601) | 0 / 43 / 295 / 1729 / 181552 (n=601) | 0.4 / 0.5 / 0.5 / 0.5 / 0.6 (n=437) |
| 2 | 495 | 2 / 64 / 134 / 434 / 40611 (n=495) | 0.149 / 0.5 / 0.5 / 0.665 / 1.5 (n=494) | 0 / 0.0727 / 0.149 / 0.502 / 1.78 (n=495) | 1 / 63 / 154 / 357 / 3545 (n=495) | 0 / 32 / 207 / 1200 / 179181 (n=495) | 0.1 / 0.25 / 0.25 / 0.25 / 0.3 (n=411) |
| 3 | 247 | 20 / 64 / 82 / 278 / 20305 (n=247) | 0.399 / 0.5 / 0.502 / 1 / 1 (n=247) | 0 / 0.0632 / 0.166 / 0.422 / 1.78 (n=247) | 2 / 48 / 87 / 187 / 1514 (n=247) | 2 / 46 / 172 / 503 / 6234 (n=247) | 0.1 / 0.125 / 0.125 / 0.125 / 0.15 (n=242) |
| 4 | 34 | 40 / 216 / 594 / 1151 / 10152 (n=34) | 0.497 / 0.5 / 0.5 / 0.5 / 1 (n=34) | 0.0252 / 0.0686 / 0.133 / 0.311 / 1.36 (n=34) | 2 / 31 / 108 / 199 / 439 (n=34) | 18 / 73 / 419 / 1332 / 5344 (n=34) | 0.0625 / 0.0625 / 0.0625 / 0.0625 / 0.0625 (n=30) |
| 5 | 30 | 64 / 228 / 374 / 600 / 5076 (n=30) | 0.489 / 0.5 / 0.5 / 0.501 / 1 (n=30) | 0.0193 / 0.055 / 0.103 / 0.198 / 1.36 (n=30) | 2 / 16 / 67 / 101 / 237 (n=30) | 18 / 66 / 812 / 1210 / 5083 (n=30) | 0.0312 / 0.0312 / 0.0312 / 0.0312 / 0.0312 (n=30) |

LOD step ratio LOD(k+1)/LOD(k) tris per pack (all steps pooled):

| pack | ratio | screen size of LOD k+1 / LOD k |
|---|---|---|
| A | 0.149 / 0.481 / 0.619 / 0.687 / 1.5 (n=255) | 0 / 0.05 / 0.2 / 0.5 / 1 (n=253) |
| B | 0.489 / 0.5 / 0.5 / 0.842 / 1 (n=759) | 0.0106 / 0.334 / 0.518 / 0.764 / 1 (n=759) |
| C | 0.49 / 0.5 / 0.5 / 0.506 / 1 (n=310) | 0.00324 / 0.114 / 0.375 / 0.472 / 1 (n=310) |
| D | 0.25 / 0.418 / 0.5 / 0.5 / 0.601 (n=79) | 0 / 0.2 / 0.2 / 0.5 / 0.999 (n=77) |
| E (3 template packs) | 0.499 / 0.637 / 0.775 / 0.804 / 0.834 (n=3) | 0.375 / 0.562 / 0.75 / 0.75 / 0.75 (n=3) |
| all | 0.149 / 0.5 / 0.5 / 0.686 / 1.5 (n=1406) | 0 / 0.2 / 0.403 / 0.703 / 1 (n=1402) |

Topology per LOD index (all exported files; `fymesher info`):

| file | n | open (boundary edges > 0) | closed manifold | non-manifold edges > 0 | degenerate > 0 | components | UV-seam split ratio (glTF verts / welded) |
|---|---|---|---|---|---|---|---|
| lod0 | 962 | 74% | 25% | 5% | 0% | 1 / 1 / 3 / 13 / 4964 (n=962) | 1 / 1.28 / 1.68 / 2.19 / 4.65 (n=962) |
| lod1 | 601 | 76% | 22% | 14% | 0% | 1 / 1 / 4 / 16 / 3562 (n=601) | 1 / 1.42 / 1.89 / 2.24 / 5.26 (n=601) |
| lod2 | 495 | 75% | 22% | 23% | 0% | 1 / 1 / 3 / 14 / 3590 (n=495) | 1 / 1.55 / 1.98 / 2.32 / 4.59 (n=495) |
| lod3 | 247 | 67% | 30% | 26% | 0% | 1 / 1 / 4 / 15 / 1979 (n=247) | 1 / 1.43 / 2.03 / 2.35 / 4.77 (n=247) |
| lod4 | 34 | 47% | 0% | 76% | 0% | 1 / 8 / 23 / 78 / 922 (n=34) | 1 / 1.37 / 3.14 / 4.48 / 5.1 (n=34) |
| lod5 | 30 | 33% | 3% | 90% | 0% | 1 / 8 / 30 / 60 / 574 (n=30) | 1.31 / 1.4 / 4.03 / 4.19 / 4.92 (n=30) |
| nanite_source | 169 | 72% | 28% | 3% | 0% | 1 / 1 / 2 / 5 / 10254 (n=169) | 1 / 5.06 / 5.72 / 5.89 / 6 (n=169) |

Per pack, LOD0: open share, multi-component share, non-manifold share:

| pack | open | > 1 component | non-manifold edges > 0 | closed manifold |
|---|---|---|---|---|
| A | 78% | 68% | 5% | 21% |
| B | 77% | 56% | 2% | 23% |
| C | 77% | 58% | 10% | 23% |
| D | 61% | 57% | 8% | 38% |
| E (3 template packs) | 33% | 22% | 17% | 67% |
| all | 74% | 60% | 5% | 25% |

Sample of 150 meshes with >= 2 LODs or Nanite (proportional per pack): feature-edge share at 30 deg and hidden share (`fymesher visibility`, area with score 0):

| file | n | feature-edge share 30 deg | hidden area share | hidden face share |
|---|---|---|---|---|
| lod0 | 150 | 0.0148 / 0.304 / 0.383 / 0.486 / 0.938 (n=150) | 0 / 0 / 0.00247 / 0.0563 / 0.682 (n=150) | 0 / 0 / 0.00592 / 0.0819 / 0.436 (n=150) |
| lod1 | 147 | 0.128 / 0.375 / 0.484 / 0.598 / 0.974 (n=147) | 0 / 0 / 0.00276 / 0.0463 / 0.619 (n=147) | 0 / 0 / 0.0101 / 0.0803 / 0.617 (n=147) |
| lod2 | 124 | 0.19 / 0.432 / 0.564 / 0.643 / 0.985 (n=124) | 0 / 0 / 0.000315 / 0.0378 / 0.535 (n=124) | 0 / 0 / 0.00166 / 0.0694 / 0.457 (n=124) |
| lod3 | 58 | 0.312 / 0.396 / 0.566 / 0.759 / 0.975 (n=58) | 0 / 0 / 0 / 0.00935 / 0.515 (n=58) | 0 / 0 / 0 / 0.0283 / 0.234 (n=58) |
| lod4 | 7 | 0.759 / 0.915 / 0.918 / 0.931 / 0.986 (n=7) | 0 / 0.000161 / 0.00134 / 0.00617 / 0.00855 (n=7) | 0 / 0.000197 / 0.00234 / 0.00714 / 0.0136 (n=7) |
| lod5 | 7 | 0.755 / 0.89 / 0.899 / 0.919 / 0.974 (n=7) | 0 / 0 / 0 / 0.000763 / 0.00752 (n=7) | 0 / 0 / 0 / 0.00175 / 0.0114 (n=7) |
| nanite_source | 41 | 0 / 0.152 / 0.307 / 0.464 / 0.8 (n=41) | 0 / 0 / 0.000987 / 0.0162 / 0.681 (n=41) | 0 / 0 / 0.00328 / 0.0254 / 0.346 (n=41) |

How LOD k differs from LOD0 (all meshes; two-sided `fymesher dist`, relative to LOD0's bbox diagonal):

| LOD k | n | same Euler number | fewer components (islands dropped) | more boundary edges | mean dist / diag | p99 dist / diag | Hausdorff / diag |
|---|---|---|---|---|---|---|---|
| 1 | 601 | 77% | 9% | 1% | 7.47e-18 / 1.14e-05 / 0.000158 / 0.000587 / 0.331 (n=601) | 3.9e-17 / 0.000217 / 0.00154 / 0.00421 / 0.356 (n=601) | 6.75e-17 / 0.0012 / 0.00391 / 0.00885 / 0.533 (n=601) |
| 2 | 495 | 60% | 23% | 0% | 7.47e-18 / 7.74e-05 / 0.000711 / 0.00183 / 0.034 (n=495) | 3.9e-17 / 0.000856 / 0.00423 / 0.01 / 0.182 (n=495) | 6.75e-17 / 0.00281 / 0.01 / 0.0201 / 0.558 (n=495) |
| 3 | 247 | 48% | 40% | 0% | 7.47e-18 / 5.19e-05 / 0.000716 / 0.00195 / 0.0305 (n=247) | 3.9e-17 / 0.000408 / 0.0035 / 0.0113 / 0.191 (n=247) | 6.75e-17 / 0.00136 / 0.00792 / 0.0262 / 0.204 (n=247) |
| 4 | 34 | 3% | 65% | 0% | 1.7e-06 / 0.00114 / 0.00223 / 0.00572 / 0.0238 (n=34) | 1.95e-05 / 0.00848 / 0.0186 / 0.0558 / 0.12 (n=34) | 4.09e-05 / 0.0137 / 0.0284 / 0.0655 / 0.144 (n=34) |
| 5 | 30 | 3% | 60% | 0% | 1.7e-06 / 0.00379 / 0.00822 / 0.0134 / 0.0386 (n=30) | 1.95e-05 / 0.0327 / 0.0556 / 0.0874 / 0.21 (n=30) | 4.09e-05 / 0.0416 / 0.0667 / 0.106 / 0.219 (n=30) |

Hausdorff / diag of LOD1 vs LOD0 by LOD1 kind:

| LOD1 kind | n | ratio LOD1/LOD0 | Hausdorff / diag | mean / diag |
|---|---|---|---|---|
| generated | 437 | 0.4 / 0.5 / 0.5 / 0.501 / 1 (n=437) | 6.75e-17 / 0.000964 / 0.00351 / 0.0091 / 0.533 (n=437) | 7.47e-18 / 6.92e-06 / 0.000158 / 0.000535 / 0.00878 (n=437) |
| imported | 164 | 0.152 / 0.505 / 0.652 / 0.69 / 1 (n=164) | 8.16e-16 / 0.00197 / 0.0044 / 0.00816 / 0.356 (n=164) | 2.19e-17 / 2.2e-05 / 0.000163 / 0.000678 / 0.331 (n=164) |

Nanite meshes (169): source = the imported triangles Nanite builds from, fallback = render LOD0:

| pack | n | source tris | fallback tris | fallback / source | fallback Hausdorff / diag | fallback mean / diag | fallback settings (target, percent) |
|---|---|---|---|---|---|---|---|
| C | 154 | 2 / 207 / 656 / 1734 / 236652 (n=154) | 2 / 207 / 364 / 627 / 37499 (n=154) | 0.0327 / 0.398 / 0.648 / 1 / 1 (n=154) | 4.66e-17 / 2.53e-12 / 0.00271 / 0.00525 / 0.406 (n=154) | 2.41e-18 / 3.93e-15 / 3.54e-05 / 0.000211 / 0.0711 (n=154) | AUTO 1: 152, RELATIVE_ERROR 1: 2 |
| E (3 template packs) | 15 | 2 / 24 / 636 / 4201 / 16033 (n=15) | 2 / 24 / 252 / 308 / 4781 (n=15) | 0.0439 / 0.299 / 0.47 / 1 / 1 (n=15) | 1.43e-16 / 1.77e-13 / 0.000601 / 0.00528 / 0.00738 (n=15) | 1.38e-17 / 1.44e-16 / 2.99e-05 / 0.000223 / 0.000831 (n=15) | AUTO 1: 15 |
| all | 169 | 2 / 204 / 652 / 1946 / 236652 (n=169) | 2 / 204 / 351 / 601 / 37499 (n=169) | 0.0327 / 0.381 / 0.634 / 1 / 1 (n=169) | 4.66e-17 / 2.08e-12 / 0.00269 / 0.00525 / 0.406 (n=169) | 2.41e-18 / 3.02e-15 / 3.37e-05 / 0.000212 / 0.0711 (n=169) | AUTO 1: 167, RELATIVE_ERROR 1: 2 |

Reading: LOD0 budgets span 4 orders of magnitude (median 356 tris, 229 per metre of diagonal); generated
LODs halve the triangle count per step (percent_triangles 0.5 / 0.25 / 0.125 ...) while LOD0 has at least about 300
triangles (723 of 744 within 10 %); on small meshes the reducer stops: 231 of the 1150 generated LODs equal the previous LOD, each
with a previous LOD of at most 64 triangles (231 of the 297 generated LODs whose previous LOD has under 100), imported ones are less
regular (median LOD1/LOD0 0.65). Three quarters of the meshes are open and 60 % have several components even
at LOD0; non-manifold edges are rare at LOD0 (5 %) but appear in coarse LODs (LOD4-5: 76-90 %), where islands
are dropped (60-65 %) and the Euler number changes. Silhouettes hold to about 0.4 % (LOD1), 1 % (LOD2) and 3-7 %
(LOD4-5) of the diagonal (median two-sided Hausdorff). Nanite fallbacks keep a median 63 % of the source triangles.
