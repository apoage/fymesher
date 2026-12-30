"""Export every LOD of a selection of StaticMeshes as its own GLB (geometry only), driven by list_static_meshes.py's CSV.

Runs INSIDE the editor (the `unreal` module), headless, on a COPY of the project (see README.md):
  UE_BENCH_INVENTORY=<dest>/private/ue/inventory.csv UE_BENCH_PACK=<pack> UE_BENCH_OFFSET=0 UE_BENCH_MAX_MESHES=150 \
  UnrealEditor-Cmd <copy>/<project>.uproject -run=pythonscript -script=<abs>/export_lods.py -nullrhi -NoShaderCompile ...
Environment:
  UE_BENCH_INVENTORY  inventory CSV (default <dest>/private/ue/inventory.csv; dest = $FYMESHER_BENCH_DIR or
                      ~/.cache/fymesher-bench)
  UE_BENCH_OUT_DIR    export root (default <dest>/private/ue/editor_export); files land in <root>/<pack>/<slug>/
  UE_BENCH_PACK       only meshes of this pack (default: all)
  UE_BENCH_ASSETS     file with one asset path per line: only these, in this order (default: all, ordered below)
  UE_BENCH_OFFSET     skip this many meshes of the ordered selection (default 0)  - batches: one editor run per
  UE_BENCH_MAX_MESHES at most this many meshes (default 150)                       - slice keeps memory bounded
  UE_BENCH_MAX_BYTES  stop when <root> holds this many bytes (default 25 GiB; existing files count)
  UE_BENCH_MAX_SOURCE_TRIS  skip nanite_source.glb above this many Nanite triangles (default 0 = no limit)
  UE_BENCH_FORMAT     gltf (default) | fbx (AssetExportTask + FbxExportOption, all LODs in one FBX LodGroup)
Order (without UE_BENCH_ASSETS): meshes with >= 2 LODs or Nanite first, then single-LOD ones, each by asset path.
Per mesh (existing non-empty files are kept: re-running a batch resumes it):
  lod<N>.glb             render LOD N (GLTFExportOptions.default_level_of_detail = N, export_source_model = False).
  nanite_source.glb      Nanite meshes: export_source_model = True at LOD0 (the imported hi-res source triangles).
  nanite_fallback.glb    Nanite meshes: hard link to lod0.glb (render LOD0 of a Nanite mesh IS the fallback mesh).
Slugs are the lower-case ascii asset name; a name used twice in one pack gets "-" + 6 hex of the asset path's sha1.
No textures, no material baking (bake_material_inputs DISABLED, texture_image_format NONE), no lights / cameras /
animation / vertex colours; positions, normals, tangents and every UV channel are written as stored. The exporter
converts Unreal cm / Z-up to glTF m / Y-up (export_uniform_scale 0.01).
Run and checked in UE 5.8.4. export_source_model = True on a GENERATED LOD (no MeshDescription) segfaults the editor
(GLTFExporter FMeshDescriptionParser null deref), so source export is done for LOD0 only.
Writes <root>/export_report.jsonl: one JSON line per file (asset, lod, path, bytes, ok, expected tris, messages).
"""

import sys

sys.dont_write_bytecode = True  # the editor's embedded Python would cache stdlib .pyc files inside the engine tree

import csv
import hashlib
import json
import os
import re
import time
import traceback

import unreal


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


def dest_dir() -> str:
    return os.environ.get("FYMESHER_BENCH_DIR") or os.path.expanduser("~/.cache/fymesher-bench")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "mesh"


def ints(cell: str) -> list:
    return [int(float(x)) if x else 0 for x in cell.split(";")] if cell else []


def is_nanite(r: dict) -> bool:
    return str(r.get("nanite_enabled")).lower() == "true"


def slugs(rows: list) -> dict:
    """asset -> slug, unique within a pack (deterministic over the whole inventory, so batches agree)."""
    seen: dict = {}
    for r in rows:
        seen.setdefault((r["pack"], slug(r["name"])), []).append(r["asset"])
    out = {}
    for (_, s), assets in seen.items():
        for a in assets:
            out[a] = s if len(assets) == 1 else f"{s}-{hashlib.sha1(a.encode()).hexdigest()[:6]}"
    return out


def select(rows: list) -> list:
    ok = [r for r in rows if r.get("num_lods") and int(r["num_lods"]) > 0 and not r.get("errors", "").startswith("load:")]
    pack = os.environ.get("UE_BENCH_PACK")
    if pack:
        ok = [r for r in ok if r["pack"] == pack]
    lst = os.environ.get("UE_BENCH_ASSETS")
    if lst:
        by = {r["asset"]: r for r in ok}
        with open(lst) as fh:
            want = [ln.strip() for ln in fh if ln.strip()]
        ordered = [by[a] for a in want if a in by]
    else:
        rich = sorted((r for r in ok if int(r["num_lods"]) >= 2 or is_nanite(r)), key=lambda r: r["asset"])
        rest = sorted((r for r in ok if not (int(r["num_lods"]) >= 2 or is_nanite(r))), key=lambda r: r["asset"])
        ordered = rich + rest
    off = env_int("UE_BENCH_OFFSET", 0)
    return ordered[off:off + env_int("UE_BENCH_MAX_MESHES", 150)]


def gltf_options(lod: int, source: bool):
    o = unreal.GLTFExportOptions()
    o.set_editor_property("default_level_of_detail", lod)
    o.set_editor_property("export_source_model", source)
    o.set_editor_property("bake_material_inputs", unreal.GLTFMaterialBakeMode.DISABLED)
    o.set_editor_property("texture_image_format", unreal.GLTFTextureImageFormat.NONE)
    o.set_editor_property("export_material_variants", unreal.GLTFMaterialVariantMode.NONE)
    for k in ("export_lights", "export_cameras", "export_animation_sequences", "export_level_sequences",
              "export_lightmaps", "export_preview_mesh", "export_morph_targets", "export_vertex_skin_weights",
              "use_mesh_quantization", "export_proxy_materials", "export_vertex_colors", "include_copyright_notice"):
        o.set_editor_property(k, False)
    return o


def export_gltf(sm, path: str, lod: int, source: bool):
    msgs = unreal.GLTFExporter.export_to_gltf(sm, path, gltf_options(lod, source), set())
    errs = list(msgs.get_editor_property("errors")) if msgs is not None else ["no messages returned"]
    warns = list(msgs.get_editor_property("warnings")) if msgs is not None else []
    return not errs, "; ".join(str(x) for x in errs + warns)[:500]


def export_fbx(sm, path: str, source: bool):
    o = unreal.FbxExportOption()
    o.set_editor_property("level_of_detail", True)  # all LODs, as an FBX LodGroup
    o.set_editor_property("export_source_mesh", source)
    o.set_editor_property("collision", False)
    o.set_editor_property("vertex_color", False)
    t = unreal.AssetExportTask()
    t.set_editor_property("object", sm)
    t.set_editor_property("filename", path)
    t.set_editor_property("automated", True)
    t.set_editor_property("prompt", False)
    t.set_editor_property("replace_identical", True)
    t.set_editor_property("options", o)
    t.set_editor_property("exporter", unreal.StaticMeshExporterFBX())
    ok = unreal.Exporter.run_asset_export_task(t)
    return bool(ok), "; ".join(str(e) for e in (t.get_editor_property("errors") or []))[:500]


def tree_bytes(root: str) -> int:
    """Bytes on disk under root, hard links counted once."""
    n, seen = 0, set()
    for d, _, fs in os.walk(root):
        for f in fs:
            try:
                st = os.lstat(os.path.join(d, f))
            except OSError:
                continue
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                n += st.st_size
    return n


def main() -> int:
    inv = os.environ.get("UE_BENCH_INVENTORY") or os.path.join(dest_dir(), "private", "ue", "inventory.csv")
    root = os.environ.get("UE_BENCH_OUT_DIR") or os.path.join(dest_dir(), "private", "ue", "editor_export")
    fmt = os.environ.get("UE_BENCH_FORMAT", "gltf")
    max_bytes = env_int("UE_BENCH_MAX_BYTES", 25 * 2**30)
    max_src = env_int("UE_BENCH_MAX_SOURCE_TRIS", 0)
    os.makedirs(root, exist_ok=True)
    with open(inv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    names = slugs(rows)
    sel = select(rows)
    written = tree_bytes(root)
    unreal.log(f"export_lods: {len(sel)} meshes selected of {len(rows)}, format {fmt}, {written / 2**20:.0f} MB present")
    report = open(os.path.join(root, "export_report.jsonl"), "a")
    n_files = n_fail = 0
    for k, r in enumerate(sel):
        if written >= max_bytes:
            unreal.log_warning(f"export_lods: byte cap {max_bytes} reached after {k} meshes")
            break
        d = os.path.join(root, r["pack"], names[r["asset"]])
        os.makedirs(d, exist_ok=True)
        expected = ints(r["lod_tris"])
        nan = is_nanite(r)
        nan_tris = int(float(r.get("nanite_tris") or 0))
        if fmt == "gltf":
            jobs = [(lod, False, f"lod{lod}") for lod in range(int(r["num_lods"]))]
            if nan and (not max_src or nan_tris <= max_src):
                jobs.append((0, True, "nanite_source"))
            elif nan:
                report.write(json.dumps({"asset": r["asset"], "stem": "nanite_source", "ok": False, "skipped":
                                         f"nanite_tris {nan_tris} > UE_BENCH_MAX_SOURCE_TRIS {max_src}"}) + "\n")
        else:
            jobs = [(None, nan, "all_lods")]
        try:
            sm = unreal.load_asset(r["asset"])
        except Exception:  # noqa: BLE001
            report.write(json.dumps({"asset": r["asset"], "ok": False, "messages": traceback.format_exc()[-400:]}) + "\n")
            n_fail += 1
            continue
        for lod, source, stem in jobs:
            path = os.path.join(d, stem + (".glb" if fmt == "gltf" else ".fbx"))
            if os.path.exists(path) and os.path.getsize(path) > 0:
                continue
            rec = {"asset": r["asset"], "pack": r["pack"], "stem": stem, "lod": lod, "source_model": source,
                   "path": os.path.relpath(path, root),
                   "expected_tris": nan_tris if source else (expected[lod] if lod is not None and lod < len(expected)
                                                             else None)}
            t0 = time.time()
            try:
                ok, msgs = export_gltf(sm, path, lod, source) if fmt == "gltf" else export_fbx(sm, path, source)
                rec.update(ok=ok and os.path.exists(path), messages=msgs)
            except Exception:  # noqa: BLE001
                rec.update(ok=False, messages=traceback.format_exc()[-400:])
            rec["seconds"] = round(time.time() - t0, 3)
            rec["bytes"] = os.path.getsize(path) if os.path.exists(path) else 0
            written += rec["bytes"]
            n_files += 1
            n_fail += 0 if rec["ok"] else 1
            report.write(json.dumps(rec) + "\n")
        if fmt == "gltf" and nan:
            lod0, fb = os.path.join(d, "lod0.glb"), os.path.join(d, "nanite_fallback.glb")
            if os.path.exists(lod0) and not os.path.exists(fb):
                os.link(lod0, fb)
        report.flush()
        if k % 25 == 24:
            unreal.SystemLibrary.collect_garbage()
            unreal.log(f"export_lods: {k + 1}/{len(sel)} meshes, {written / 2**20:.0f} MB")
    report.close()
    unreal.log(f"export_lods: done, {n_files} files ({n_fail} failed), {written / 2**20:.0f} MB under {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
