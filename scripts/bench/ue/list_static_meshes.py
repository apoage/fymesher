"""List every StaticMesh of an Unreal project (read-only: loads assets, saves nothing) -> inventory CSV.

Runs INSIDE the editor (the `unreal` module), headless, on a COPY of the project (see README.md):
  UE_BENCH_OUT=<dest>/private/ue/inventory.csv UE_BENCH_ROOT=/Game \
  UnrealEditor-Cmd <copy>/<project>.uproject -run=pythonscript -script=<abs>/list_static_meshes.py \
      -nullrhi -unattended -nosplash -nopause -stdout
Environment:
  UE_BENCH_OUT   output CSV (default $FYMESHER_BENCH_DIR or ~/.cache/fymesher-bench, + /private/ue/inventory.csv)
  UE_BENCH_ROOT  content root to scan, recursive (default /Game: project content only, no /Engine meshes); one run per
                 pack (UE_BENCH_ROOT=/Game/<pack>) keeps each editor process small

One row per mesh; per-LOD values are ';'-joined lists in LOD order. Units are Unreal units (cm).
  lod_tris / lod_verts       render data (what the game draws). For a Nanite mesh LOD0 render data is the FALLBACK mesh;
                             nanite_tris / nanite_verts are the Nanite (hi-res) counts.
  src_tris                   triangles of each LOD's source MeshDescription (0 / empty = no source: generated LOD)
  lod_pct_tris / lod_max_dev reduction settings per LOD (percent_triangles 1.0 and max_deviation 0 = no reduction)
  lod_kind                   imported | generated | reduced-import (source present AND reduction set) | base
  lod_screen_sizes           LOD switch screen sizes (screen_size_auto: engine-computed instead of authored)
  collision_*                simple-collision primitive counts of the BodySetup (box / sphere / capsule / convex)
Run and checked in UE 5.8.4 (-run=pythonscript commandlet, -nullrhi -NoShaderCompile). In the commandlet
unreal.get_editor_subsystem(StaticMeshEditorSubsystem) returns None and the deprecated EditorStaticMeshLibrary then
returns -1 / default structs, so a direct StaticMeshEditorSubsystem() instance is used (deprecated since 5.2, works in
5.8). StaticMesh.source_models / hi_res_source_model are not exposed to Python. Every field is read under try/except: a
missing API leaves the cell empty and is named in `errors` instead of aborting the scan.
"""

import sys

sys.dont_write_bytecode = True  # the editor's embedded Python would cache stdlib .pyc files inside the engine tree

import csv
import os
import traceback
import warnings

import unreal

COLS = ["asset", "pack", "name", "num_lods", "lod_tris", "lod_verts", "src_tris", "lod_pct_tris", "lod_max_dev",
        "lod_kind", "lod_screen_sizes", "screen_size_auto", "lod_uv_channels", "nanite_enabled", "nanite_tris", "nanite_verts",
        "nanite_fallback_target", "nanite_fallback_pct_tris", "nanite_fallback_rel_error", "nanite_keep_pct_tris",
        "nanite_trim_rel_error", "nanite_generate_fallback", "nanite_source_file", "source_file", "lod_group",
        "bounds_extent_cm", "bounds_origin_cm", "sphere_radius_cm", "bbox_min_cm", "bbox_max_cm", "material_slots",
        "collision_box", "collision_sphere", "collision_capsule", "collision_convex", "collision_complexity",
        "lightmap_uv_index", "lightmap_resolution", "errors"]


def dest_dir() -> str:
    return os.environ.get("FYMESHER_BENCH_DIR") or os.path.expanduser("~/.cache/fymesher-bench")


def joined(xs) -> str:
    return ";".join("" if x is None else (f"{x:.6g}" if isinstance(x, float) else str(x)) for x in xs)


def field(errors: list, name: str, fn, default=None):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - report the failing API, keep scanning
        errors.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
        return default


def editor_subsystem():
    """The StaticMeshEditorSubsystem; in a -run=pythonscript commandlet get_editor_subsystem() returns None, but a
    direct instance works (deprecated since UE 5.2, still functional in 5.8)."""
    ses = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    if ses is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ses = unreal.StaticMeshEditorSubsystem()
    return ses


def describe(sm, ses) -> dict:
    errors: list = []
    path = sm.get_path_name().split(".")[0]
    parts = path.strip("/").split("/")
    row = {c: "" for c in COLS}
    row.update(asset=path, pack=parts[1] if len(parts) > 2 else parts[0], name=sm.get_name())
    n = field(errors, "get_num_lods", sm.get_num_lods, 0)
    row["num_lods"] = n
    lods = range(n)
    row["lod_tris"] = joined(field(errors, f"tris{i}", lambda i=i: sm.get_num_triangles(i)) for i in lods)
    row["lod_verts"] = joined(field(errors, f"verts{i}", lambda i=i: sm.get_num_vertices(i)) for i in lods)

    def src_tris(i):
        d = sm.get_static_mesh_description(i)
        return 0 if d is None else d.get_triangle_count()

    src = [field(errors, f"src_tris{i}", lambda i=i: src_tris(i)) for i in lods]
    row["src_tris"] = joined(src)
    red = [field(errors, f"reduction{i}", lambda i=i: ses.get_lod_reduction_settings(sm, i)) for i in lods]
    pct = [None if r is None else r.get_editor_property("percent_triangles") for r in red]
    dev = [None if r is None else r.get_editor_property("max_deviation") for r in red]
    row["lod_pct_tris"], row["lod_max_dev"] = joined(pct), joined(dev)
    kinds = []
    for i in lods:
        reduced = (pct[i] is not None and pct[i] < 1.0) or (dev[i] is not None and dev[i] > 0.0)
        has_src = bool(src[i])
        kinds.append("base" if i == 0 and not reduced else
                     "generated" if not has_src else "reduced-import" if reduced else "imported")
    row["lod_kind"] = ";".join(kinds)
    row["lod_screen_sizes"] = joined(field(errors, "screen_sizes", lambda: list(ses.get_lod_screen_sizes(sm)), []))
    row["screen_size_auto"] = field(errors, "screen_size_auto", sm.is_lod_screen_size_auto_computed)
    row["lod_uv_channels"] = joined(field(errors, f"uv{i}", lambda i=i: ses.get_num_uv_channels(sm, i)) for i in lods)
    ns = field(errors, "nanite_settings", lambda: sm.get_editor_property("nanite_settings"))
    if ns is not None:
        g = ns.get_editor_property
        row["nanite_enabled"] = field(errors, "nanite.enabled", lambda: g("enabled"))
        row["nanite_fallback_target"] = field(errors, "nanite.fallback_target", lambda: str(g("fallback_target")))
        row["nanite_fallback_pct_tris"] = field(errors, "nanite.fallback_pct", lambda: g("fallback_percent_triangles"))
        row["nanite_fallback_rel_error"] = field(errors, "nanite.fallback_err", lambda: g("fallback_relative_error"))
        row["nanite_keep_pct_tris"] = field(errors, "nanite.keep_pct", lambda: g("keep_percent_triangles"))
        row["nanite_trim_rel_error"] = field(errors, "nanite.trim", lambda: g("trim_relative_error"))
        row["nanite_generate_fallback"] = field(errors, "nanite.gen_fallback", lambda: str(g("generate_fallback")))
    row["nanite_tris"] = field(errors, "nanite_tris", sm.get_num_nanite_triangles)
    row["nanite_verts"] = field(errors, "nanite_verts", sm.get_num_nanite_vertices)
    row["nanite_source_file"] = os.path.basename(field(errors, "nanite_src", lambda: ses.get_nanite_source_filename(sm)) or "")
    row["source_file"] = os.path.basename(field(
        errors, "source_file", lambda: sm.get_editor_property("asset_import_data").get_first_filename()) or "")
    row["lod_group"] = field(errors, "lod_group", lambda: str(ses.get_lod_group(sm)))
    b = field(errors, "bounds", sm.get_bounds)
    if b is not None:
        e, o = b.box_extent, b.origin
        row["bounds_extent_cm"] = joined([e.x, e.y, e.z])
        row["bounds_origin_cm"] = joined([o.x, o.y, o.z])
        row["sphere_radius_cm"] = f"{b.sphere_radius:.6g}"
    bb = field(errors, "bbox", sm.get_bounding_box)
    if bb is not None:
        row["bbox_min_cm"] = joined([bb.min.x, bb.min.y, bb.min.z])
        row["bbox_max_cm"] = joined([bb.max.x, bb.max.y, bb.max.z])
    agg = field(errors, "agg_geom", lambda: sm.get_editor_property("body_setup").get_editor_property("agg_geom"))
    if agg is not None:
        for col, prop in (("collision_box", "box_elems"), ("collision_sphere", "sphere_elems"),
                          ("collision_capsule", "sphyl_elems"), ("collision_convex", "convex_elems")):
            row[col] = field(errors, prop, lambda prop=prop: len(agg.get_editor_property(prop)))
    row["collision_complexity"] = field(errors, "collision_complexity",
                                        lambda: str(ses.get_collision_complexity(sm)).split(".")[-1].split(":")[0])
    row["material_slots"] = field(errors, "materials", lambda: len(sm.static_materials))
    row["lightmap_uv_index"] = field(errors, "lightmap_uv", lambda: sm.get_editor_property("light_map_coordinate_index"))
    row["lightmap_resolution"] = field(errors, "lightmap_res", lambda: sm.get_editor_property("light_map_resolution"))
    row["errors"] = " | ".join(errors)
    return row


def main() -> int:
    out = os.environ.get("UE_BENCH_OUT") or os.path.join(dest_dir(), "private", "ue", "inventory.csv")
    root = os.environ.get("UE_BENCH_ROOT", "/Game")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ar = unreal.AssetRegistryHelpers.get_asset_registry()
    try:
        ar.wait_for_completion()
    except AttributeError:
        ar.search_all_assets(True)
    flt = unreal.ARFilter(class_paths=[unreal.TopLevelAssetPath("/Script/Engine", "StaticMesh")],
                          package_paths=[root], recursive_paths=True)
    assets = sorted(ar.get_assets(flt), key=lambda a: str(a.package_name))
    ses = editor_subsystem()
    unreal.log(f"list_static_meshes: {len(assets)} StaticMesh assets under {root}")
    n_err = 0
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        for k, a in enumerate(assets):
            try:
                sm = a.get_asset()
                row = describe(sm, ses)
            except Exception:  # noqa: BLE001
                n_err += 1
                row = {c: "" for c in COLS}
                row.update(asset=str(a.package_name), errors="load: " + traceback.format_exc()[-300:])
            w.writerow(row)
            if k % 50 == 49:
                fh.flush()
                unreal.SystemLibrary.collect_garbage()
                unreal.log(f"list_static_meshes: {k + 1}/{len(assets)}")
    unreal.log(f"list_static_meshes: wrote {out} ({len(assets)} rows, {n_err} load errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
