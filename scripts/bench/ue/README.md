# Unreal reference meshes (`reference-game-topology` benchmark class)

Scripts to pull professionally optimised game meshes and their LOD chains out of an Unreal Engine project you own,
as a geometry benchmark for fymesher. Marketplace content is usually NOT redistributable: everything these scripts
produce goes under `<dest>/private/` (dest = `$FYMESHER_BENCH_DIR`, else `~/.cache/fymesher-bench`) and is never
committed; no project, pack or asset names go into tracked files.

| file | runs in | does |
|---|---|---|
| `list_static_meshes.py` | the editor (`unreal` module) | inventory CSV: per StaticMesh, LOD count, triangles / vertices per LOD, LOD screen sizes, generated vs imported LODs (reduction settings), Nanite settings and counts, collision primitives, bounds, material slots, source file name |
| `export_lods.py` | the editor | every render LOD of a selection as `<pack>/<slug>/lod<N>.glb`, plus `nanite_source.glb` / `nanite_fallback.glb` for Nanite meshes; geometry only; resumable batches |
| `fbx_to_glb.py` | Blender headless | FBX (loose files or the FBX fallback) to per-LOD GLB; records quads / n-gons before the exporter triangulates |
| `uasset_read.py` | plain Python (stdlib + numpy), **no editor** | reads uncooked `.uasset` StaticMesh packages directly: inventory (LODs, reduction settings, screen sizes, Nanite, material slots) and every stored LOD as `lod<N>.glb` |

Status (FYM-B0e): both editor scripts ran on a UE 5.8.4 source build (Linux) over 962 StaticMeshes: inventory
in 7 runs, 2539 GLBs in 13 runs, 9-234 s per run; peak memory of the editor's cgroup 0.7-2.3 GB per run (3.9 GB
on the very first start, which fills the DDC).

## Editor-free reader: `uasset_read.py` (FYM-B0d)

Reads the editor (uncooked) packages a project or a marketplace download ships with, without starting Unreal.
Written from the package layout (the engine source was read as a format reference only; no engine code is copied).

```
python3 uasset_read.py info   <SM_x.uasset> [--json]
python3 uasset_read.py export <SM_x.uasset> --out <dir> [--hires]
python3 uasset_read.py scan   <Content dir> --csv ~/.cache/fymesher-bench/inventory.csv [--jsonl ~/.cache/fymesher-bench/inventory.jsonl] [--out-root <dir>] [--jobs 4]
```

`export` / `scan --out-root` write `<dir>/lod<N>.glb` per stored LOD plus `uasset_summary.json`
(`scan`: `<out-root>/<pack>/<slug>/`; two meshes whose names slug to the same directory get `-2`, `-3`, ...).
`--out` / `--out-root` may not be inside any git work tree or `.git` / bare repository, this repo, under `/run/media`, `/media`, `/mnt` or a drive root, the home directory itself, or `/` (`scripts/bench/_safety.py`; symlinks and `..` resolved first; one line, exit 2, nothing created); a symlink inside it that leads out is refused and a symlink or hard link at an output name is replaced, not written through. `scan --csv` / `--jsonl` may not be an existing symlink, hard link or non-regular file, and the directory holding it goes through the same check as `--out-root` (so not a git work tree either: write `inventory.csv` to a scratch directory such as `~/.cache/fymesher-bench`, not the repo); a missing directory is created before the scan starts. A `~` that the shell did not expand is expanded by the script, so the file is written where it was checked. The editor-side scripts (`export_lods.py`, `list_static_meshes.py`) run inside Unreal and do not use this check; point `UE_BENCH_OUT*` at `~/.cache/fymesher-bench` or another scratch directory.

Global options go BEFORE the subcommand: `uasset_read.py --oodle-lib <lib> --max-payload-bytes N export ...`.

Hostile or damaged files: this reader is benchmark tooling for your own project files, not a sandbox. It has been
fuzzed in 4 review rounds, which is not a guarantee; read untrusted packages under a memory and time limit, e.g.
`OPENBLAS_NUM_THREADS=1 timeout 30 prlimit --as=1000000000 python3 -I scripts/bench/ue/uasset_read.py ...`.
What it bounds: counts, sizes and offsets read from a package are checked against the bytes
actually present before they unpack or allocate; the element counts of a mesh payload (bit arrays,
index-compressed names) share a budget of one element per payload byte, per-element Python objects (legacy polygons,
attribute entries and chunks, name and transform elements) are capped at min(max(payload bytes / 8, 4096), 4 Mi)
units per payload (fixed-size legacy elements are read as arrays), and more than 8 source models are refused;
decompression is bounded by the declared payload size and a hard cap (`--max-payload-bytes`, default 256 MiB; the
largest real payload measured is 66 MB; zlib streams are inflated with an output limit).
Any failure, including a LOD whose payload cannot be decoded, is one line
`uasset_read: <file>: <reason>` on stderr and exit code 2 (`scan` writes the reason into the csv `error`
column of the row and exits 2 only when no package at all could be read). Failures the reader detects print no traceback.

What it reads:

| saved by | mesh payload | where |
|---|---|---|
| UE 4.18 - 4.23 | `FRawMesh` (triangles, wedges) | legacy bulk data, end of the `.uasset`, optionally zlib |
| UE 4.24 - 4.27 | MeshDescription, legacy layout (sparse element arrays) | legacy bulk data, inline in the StaticMesh or in a `StaticMeshDescriptionBulkData` object |
| UE 5.x | MeshDescription, element-container layout | editor bulk data in the package trailer, compressed buffer (none / LZ4 / Oodle) |

- Oodle: UE5 payloads are Oodle (Kraken) compressed. There is no Oodle decoder in the stdlib. The reader uses,
  in this order: (a) `kraken_decompressor` (pip; wraps the open-source `ooz` decoder, GPL-3.0) when importable;
  (b) an Oodle shared library via ctypes, `--oodle-lib <liboo2core*.so>` or `$UE_OODLE_LIB` (e.g. the one in an
  engine source tree, `Engine/Source/Runtime/OodleDataCompression/Sdks/<ver>/lib/Linux/liboo2corelinux64.so.9`;
  loading it only reads the file). Neither is vendored: install `kraken_decompressor` into your own venv. LZ4 and
  zlib payloads need nothing extra. Both Oodle backends gave byte-identical GLBs on the test project.
- Coordinates: UE is cm, Z-up, left-handed; glTF is m, Y-up, right-handed. Positions and normals map
  `(x, y, z) -> (x, z, y) * 0.01` (one axis swap = the mirror a handedness change needs). The stored index order
  is kept: after the swap the counter-clockwise glTF front face agrees with the authored normals
  (`winding_agreement` in the summary: 1.0 on 906 of the 951 LOD0 meshes of the test project, below 1.0 on 45,
  below 0.999 on 14, minimum 0.924; the 14 are authored data - flipped islands or custom normals in the source -
  because one global transform cannot flip a subset of triangles), and the GLBs match the FBX->Blender
  path within float precision (FYM-B0d hand-back, Q3).
- GLB vertices are split where (vertex, normal, UV0) differ, like an importer; UV1+ (lightmap UVs), tangents and
  colours are not written.
- LODs whose source model has no stored geometry are reported as `generated`: the engine derives them at build
  time from the reduction settings (percent triangles etc.), which are in the summary; the reader does not
  simulate the engine's simplifier.

Not supported: cooked packages (unversioned properties, render data), IoStore (`.utoc/.ucas`), payloads that are
virtualized or in a sidecar file, skeletal meshes, the Nanite hi-res source when one is stored (`--hires` writes
it when present; none of the test packs stores one), UE packages newer than the reader knows (refused with an
error). Tests (synthetic packages only): `python/fymesher_py_tests/test_bench_uasset_read.py`.

## Hard rules

1. Never open the original project. The editor writes `Saved/`, `Intermediate/`, `DerivedDataCache/` into the
   project it opens, and may re-save configs. Work on a copy:
   `rsync -a --exclude Saved --exclude Intermediate --exclude DerivedDataCache <project>/ <dest>/private/ue_project_copy/`
   (check the size first; copy `Binaries/` too when the project has a C++ module, or the editor asks to rebuild it).
2. In the COPY's `.uproject`, enable `PythonScriptPlugin`, `EditorScriptingUtilities` and `GLTFExporter`
   (`{"Name": ..., "Enabled": true}` in `Plugins`); turn off `bRemoteExecution` in its `DefaultEngine.ini` if set.
3. Headless only, ONE editor at a time, inside a hard memory cap and a timeout, DDC redirected to scratch, no
   shader compilation, no Python bytecode cache (see "What the editor writes where").

## The command

```
# wait until MemAvailable >= 30 GB, then (one per pack / per <= 150 meshes):
systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 -- \
  /usr/bin/time -v env PYTHONDONTWRITEBYTECODE=1 UE-LocalDataCachePath=<dest>/private/ue_ddc \
    UE_BENCH_ROOT=/Game/<pack> UE_BENCH_OUT=<dest>/private/ue/editor_export/inventory_parts/<pack>.csv \
  timeout 5400 <engine>/Engine/Binaries/Linux/UnrealEditor-Cmd <copy>/<project>.uproject \
    -run=pythonscript -script=<abs>/list_static_meshes.py \
    -nullrhi -unattended -nosplash -nopause -stdout -NoSound -nop4 -nosourcecontrol -NoShaderCompile \
    -ddc=NoZenLocalFallback -LocalDataCachePath=<dest>/private/ue_ddc \
    -ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False
```
Concatenate the per-pack CSVs into `<dest>/private/ue/editor_export/inventory.csv`, then export with the same
command, `-script=<abs>/export_lods.py` and `UE_BENCH_INVENTORY=<inventory.csv> UE_BENCH_OUT_DIR=<dest>/private/ue/editor_export
UE_BENCH_PACK=<pack> UE_BENCH_OFFSET=<0, 150, 300 ...> UE_BENCH_MAX_MESHES=150` (or `UE_BENCH_ASSETS=<file of asset
paths>`). On a shared box wrap the whole thing in `orch-res run heavy --`.

- Memory cap: the systemd scope puts the editor and every child (UnrealBuildTool, CrashReportClient) in one cgroup
  with a hard 26 GB limit and no swap; read `memory.peak` of the scope while it runs. If a batch is OOM-killed,
  halve it; never raise the cap. Without user systemd: `prlimit --as=40000000000` plus an RSS watchdog.
- `-NoShaderCompile` (engine `AllowShaderCompiling()`, RenderCore ShaderCore.cpp) keeps the editor from compiling
  material shaders it never needs for a mesh export; the exporter then logs "Cannot bake material ... no valid
  resource" only if material baking is on (the scripts turn it off).
- `-ddc=NoZenLocalFallback` keeps the local Zen server out; distance fields are not geometry and only cost time.

## What works in the commandlet (UE 5.8.4)

- `unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)` returns None under `-run=pythonscript`, and the
  deprecated `EditorStaticMeshLibrary` then returns -1 / default structs; a direct `unreal.StaticMeshEditorSubsystem()`
  instance (deprecated since 5.2) works: screen sizes, reduction settings, Nanite settings, collision counts.
- `StaticMesh.source_models` / `hi_res_source_model` are not exposed to Python; generated LODs are recognised by
  `get_static_mesh_description(lod)` returning None.
- `GLTFExporter.export_to_gltf(mesh, path, options, set())` returns `GLTFExportMessages`. Render LOD k:
  `default_level_of_detail = k`, `export_source_model = False`. For a Nanite mesh the render LODs are the fallback
  chain, so render LOD0 is the fallback mesh; `export_source_model = True` at LOD0 writes the Nanite source triangles
  (unwelded: three vertices per triangle).
- `export_source_model = True` on a GENERATED LOD segfaults the editor (null MeshDescription in the exporter's
  `FMeshDescriptionParser`): the script exports source data for LOD0 only.
- The exporter writes metres and Y up (`export_uniform_scale` 0.01): editor LOD0 matched a Blender import of the
  same mesh's loose FBX to within 4.4e-8 of the bbox diagonal, same triangle count (23 meshes).
- One of 2539 exported files was invalid (an imported LOD1 whose primitive indices point past its vertex count);
  validate every file with `fymesher info` (faces must equal the inventory's triangle count for that LOD).

## What the editor writes where

Measured with `find <dir> -newer <stamp>` around every run (source build, Linux):
- the project copy: `Saved/` (logs, config, crash reports), `Intermediate/` (shader autogen, UBT), its DDC under
  `<dest>/private/ue_ddc` (a few MB);
- the engine tree, every run: `Engine/Saved/Config/LinuxEditor/EditorSettings.ini` (per-user editor settings of a
  source build, re-saved at exit), `Engine/Programs/UnrealBuildTool/Trace.uba` and the directory
  `Engine/Intermediate/UbtRuns/` (the editor's SDK check runs `UnrealBuildTool -Mode=ValidatePlatforms`). UBT
  first renames the previous trace to `Trace-backup-<UTC time>.uba` (the rename keeps the old mtime, so a per-run
  `find -newer` misses it: compare against the stamp of the FIRST run) and keeps only the 10 newest backups,
  deleting older ones;
- the engine tree, once, before `PYTHONDONTWRITEBYTECODE` / `sys.dont_write_bytecode`: the embedded Python cached
  a standard-library module's `.pyc` in `Engine/Binaries/ThirdParty/Python3/Linux/lib/python3.11/__pycache__/`
  (the scripts now set `sys.dont_write_bytecode = True` first thing);
- the home directory: `~/.config/Epic/` (editor settings, CrashReportClient state), `~/UnrealEngine/UnrealTrace/`
  (one `Server_<n>.log` per start of the trace server).

If the engine tree must stay byte-identical, run the editor with the engine tree mounted as an overlay so every
write lands in scratch; bubblewrap (>= 0.11) can do this as a normal user (not yet tried with the editor):
```
bwrap --dev-bind / / \
  --overlay-src <engine> --overlay <scratch>/engine_upper <scratch>/engine_work <engine> \
  <the command above>
```

## Outputs

- `<dest>/private/ue/editor_export/inventory.csv`: one row per StaticMesh (columns documented in `list_static_meshes.py`).
- `<dest>/private/ue/editor_export/<pack>/<slug>/lod<N>.glb`, `nanite_source.glb`, `nanite_fallback.glb`
  (hard link to `lod0.glb`), and `export_report.jsonl`.
- Verify with fymesher: `fymesher info <file>` per file, then `features --angle 30`, `visibility`, and
  `dist lod0.glb lod<N>.glb` for the census (docs/BENCH_MODELS.md, section reference-game-topology).
