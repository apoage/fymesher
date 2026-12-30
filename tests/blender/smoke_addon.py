"""fymesher Blender add-on: ONE headless smoke (FYM-G12). Checks, one `SMOKE <name>: PASS|FAIL|SKIP` line each:
  install        zip the package from the repo, install + enable it through bpy.ops.preferences (throw-away user dir)
  classes        every operator / panel / settings / node-tree class registered; every operator and `fym_*` attribute
                 name documented in blender_addon/README.md + docs/blender/NODES.md exists
  remesh_*       `fymesher.remesh` on a generated cube and on one public model vs the CLI run directly on the same
                 input: face count, vertex count, and a SHA-256 over the float32 vertices + faces must match
  recipes        all builtin recipes JSON -> node tree -> JSON (== normalised recipe) -> text -> JSON
  unregister     disable the add-on; its classes, operators and the Object.fymesher property are gone
Run (repo root; CLI path from FYMESHER_BIN, else target/release/fymesher, else `fymesher` on PATH):
  orch-res run blender -- env FYMESHER_BIN=$PWD/target/release/fymesher \\
    timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 -P tests/blender/smoke_addon.py [-- --model X.obj]
Exit 0 = no FAIL (SKIP lines, e.g. no CLI binary, are listed and do not fail). Exit 1 = at least one FAIL.
Not exercised: anything that needs a GUI (panels are only checked as registered classes, never drawn)."""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import bpy

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[2]
PKG = "fymesher_blender"
RESULTS = []  # (name, "PASS" | "FAIL" | "SKIP", info)


def record(name, status, info=""):
    RESULTS.append((name, status, info))
    print(f"SMOKE {name}: {status}" + (f" {info}" if info != "" else ""))


def check(name, ok, info=""):
    record(name, "PASS" if ok else "FAIL", info)
    return bool(ok)


def op_exists(mod, name):
    """hasattr(bpy.ops.x, y) stays True after unregister; the rna lookup is the truthful test."""
    try:
        getattr(getattr(bpy.ops, mod), name).get_rna_type()
        return True
    except Exception:  # noqa: BLE001
        return False


def type_exists(c):
    """A registered non-operator class: found through its first bpy.types base (node/socket classes are not bpy.types attributes)."""
    ident = getattr(c, "bl_idname", None) or c.__name__
    if hasattr(bpy.types, ident):
        return True
    for b in c.__mro__[1:]:
        if b.__module__.lstrip("_").startswith("bpy") and hasattr(b, "bl_rna_get_subclass_py") and b.bl_rna_get_subclass_py(ident) is not None:
            return True
    return False


def guarded(name):
    """Decorator: run a check function, turn an exception into a FAIL line."""
    def deco(fn):
        def run(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:  # noqa: BLE001
                record(name, "FAIL", f"{type(e).__name__}: {e}")
                return None
        return run
    return deco


def find_cli():
    for cand in (os.environ.get("FYMESHER_BIN"), str(ROOT / "target" / "release" / "fymesher"), shutil.which("fymesher")):
        if cand and Path(cand).is_file():
            return cand
    return None


def model_arg():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--model" in argv:
        return Path(argv[argv.index("--model") + 1])
    spot = Path.home() / ".cache" / "fymesher-bench" / "raw" / "crane-spot" / "spot_triangulated.obj"  # public (Keenan Crane)
    return spot if spot.is_file() else ROOT / "examples" / "quickstart" / "icosphere.obj"


WORK = Path(tempfile.mkdtemp(prefix="fym_addon_smoke_"))
CLI = find_cli()
if CLI:
    os.environ["FYMESHER_BIN"] = CLI
print(f"SMOKE env: blender {bpy.app.version_string} python {sys.version.split()[0]} cli {CLI or 'NONE'} work {WORK}")


# ---------------------------------------------------------------- install
@guarded("install")
def do_install():
    res = WORK / "res"
    os.environ["BLENDER_USER_RESOURCES"] = str(res)  # throw-away user dir: the real one is never touched
    zpath = WORK / f"{PKG}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "blender_addon" / PKG).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, Path(PKG) / p.relative_to(ROOT / "blender_addon" / PKG))
    r1 = bpy.ops.preferences.addon_install(filepath=str(zpath))
    r2 = bpy.ops.preferences.addon_enable(module=PKG)
    mod = sys.modules.get(PKG)
    where = getattr(mod, "__file__", "") or ""
    in_res = str(res) in where
    return check("install", r1 == {"FINISHED"} and r2 == {"FINISHED"} and hasattr(bpy.types.Object, "fymesher"),
                 f"install={set(r1)} enable={set(r2)} from={'throw-away user dir' if in_res else where}")


# ---------------------------------------------------------------- classes / documented names
def documented_operators():
    txt = (ROOT / "blender_addon" / "README.md").read_text() + (ROOT / "docs" / "blender" / "NODES.md").read_text()
    return sorted(set(re.findall(r"`fymesher\.([a-z_]+)`", txt)))


def documented_attributes():
    txt = (ROOT / "docs" / "blender" / "NODES.md").read_text()
    rows = re.findall(r"^\| `(fym_[a-z_]+)` \|", txt, re.M)
    return sorted(set(rows))


EXPECTED_SETTINGS_PROPS = (
    "symmetry",
    "symmetry_offset",
    "density_scale",
    "density_radius",
    "preview_budget",
    "live",
    "snap",
    "snap_radius",
    "kind",
)
GN_ONLY_ATTRIBUTES = ("fym_vis_color", "fym_selected")


def panel_referenced_operators(pkg_dir):
    ops = set()
    for fn in ("panels.py", "nodes.py"):
        txt = (pkg_dir / fn).read_text()
        ops |= set(re.findall(r'\.operator\(\s*["\']fymesher\.([a-z_]+)["\']', txt))
    return sorted(ops)


def panel_referenced_settings_props(pkg_dir):
    txt = (pkg_dir / "panels.py").read_text()
    return sorted(set(re.findall(r'\.prop\(\s*s\s*,\s*["\']([a-z_]+)["\']', txt)))


@guarded("classes")
def do_classes():
    import importlib
    ops_m = importlib.import_module(f"{PKG}.operators")
    pan_m = importlib.import_module(f"{PKG}.panels")
    att_m = importlib.import_module(f"{PKG}.attributes")
    nod_m = importlib.import_module(f"{PKG}.nodes")
    pkg_dir = Path(ops_m.__file__).parent
    missing = []
    seen_cls = []
    bpy_bases = (bpy.types.Operator, bpy.types.Panel, bpy.types.Menu, bpy.types.PropertyGroup, bpy.types.NodeTree)
    for m in (ops_m, att_m, nod_m, pan_m):
        for c in getattr(m, "_classes", ()) + getattr(m, "_STATIC_CLASSES", ()):
            if c not in seen_cls:
                seen_cls.append(c)
        for obj in vars(m).values():
            if (isinstance(obj, type) and obj.__module__ == m.__name__ and issubclass(obj, bpy_bases)
                    and not obj.__name__.startswith("_") and not obj.__name__.endswith("Base")):
                if obj not in seen_cls:
                    seen_cls.append(obj)
    for c in seen_cls:
        ident = getattr(c, "bl_idname", None)
        if ident and issubclass(c, bpy.types.Operator):
            mod, name = ident.split(".")
            if not op_exists(mod, name):
                missing.append(ident)
        elif ident and not type_exists(c):
            missing.append(ident)
    for op_name in panel_referenced_operators(pkg_dir):
        if not op_exists("fymesher", op_name) and f"fymesher.{op_name}" not in missing:
            missing.append(f"fymesher.{op_name}")
    check("classes_registered", len(seen_cls) > 30 and not missing, {"classes": len(seen_cls), "missing": missing})
    # panels, settings, node tree
    check("panels", all(hasattr(bpy.types, n) for n in ("FYM_PT_main", "FYM_PT_attributes", "FYM_PT_nodes_sidebar")))
    check("node_classes", all(type_exists(getattr(nod_m, n)) for n in ("FymesherNodeTree", "FymNode_MeshInput", "FymNode_MeshOutput"))
          and len(nod_m._DYNAMIC_NODE_CLASSES) >= 21,
          {"module_nodes": len(nod_m._DYNAMIC_NODE_CLASSES)})
    # documented operators
    miss_ops = [n for n in documented_operators() if not op_exists("fymesher", n)]
    check("documented_operators", len(documented_operators()) >= 10 and not miss_ops,
          {"documented": len(documented_operators()), "missing": miss_ops})
    # documented attribute names: Python-written attributes must match ATTR_* constants in attributes.py;
    # GN-only attributes (fym_vis_color, fym_selected) must be written by geo_groups.py.
    consts = {v for k, v in vars(att_m).items() if k.startswith("ATTR_") and isinstance(v, str)}
    geo_txt = (pkg_dir / "geo_groups.py").read_text()
    for gn_attr in GN_ONLY_ATTRIBUTES:
        if f'"{gn_attr}"' in geo_txt:
            consts.add(gn_attr)
    miss_attr = [a for a in documented_attributes() if a not in consts]
    check("documented_attributes", len(documented_attributes()) >= 8 and not miss_attr,
          {"documented": len(documented_attributes()), "missing": miss_attr})
    # settings properties, on a scratch object (explicit expected + panel-referenced names, never tautological)
    me = bpy.data.meshes.new("cls_probe")
    ob = bpy.data.objects.new("cls_probe", me)
    bpy.context.collection.objects.link(ob)
    want_props = sorted(set(EXPECTED_SETTINGS_PROPS) | set(panel_referenced_settings_props(pkg_dir)))
    miss_p = [p for p in want_props if not hasattr(ob.fymesher, p)]
    check("settings_properties", len(want_props) >= 9 and not miss_p, {"props": want_props, "missing": miss_p})
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)


# ---------------------------------------------------------------- remesh operator vs CLI
def f32(x):
    import numpy as np
    return np.asarray(x, dtype=np.float32)


def mesh_hash(verts, faces):
    h = hashlib.sha256()
    h.update(f32(verts).reshape(-1, 3).tobytes())
    h.update(b"".join(b"%d,%d,%d;" % tuple(int(i) for i in f) for f in faces))
    return h.hexdigest()[:16]


def make_cube():
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    me = bpy.data.meshes.new("smoke_cube")
    bm.to_mesh(me)
    bm.free()
    return me


def load_obj_mesh(path, name):
    from fymesher_blender import guides_io
    v, f = guides_io.read_poly_obj(path)
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def remesh_vs_cli(label, me, target):
    import numpy as np
    from fymesher_blender import guides_io, operators
    name = f"smoke_{label}"
    if not CLI:
        record(f"remesh_{label}", "SKIP", "fymesher CLI binary not found (set FYMESHER_BIN)")
        return
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.view_layer.objects:
        o.select_set(o is ob)
    # the operator
    r = bpy.ops.fymesher.remesh(target_faces=target)
    out = bpy.data.objects.get(name + "_fym")
    if r != {"FINISHED"} or out is None:
        check(f"remesh_{label}", False, f"operator returned {set(r)}, output object {out}")
        return
    op_v = [tuple(v.co) for v in out.data.vertices]
    op_f = [tuple(p.vertices) for p in out.data.polygons]
    # the CLI directly, on the same input (the add-on's own triangulation, same writer), same flags
    v, f = operators._mesh_arrays(ob)
    src, dst = WORK / f"{label}_in.obj", WORK / f"{label}_cli.obj"
    guides_io.write_obj(str(src), v.tolist(), f.tolist())
    import subprocess
    res = subprocess.run([CLI, "remesh", str(src), "-o", str(dst), "--target-faces", str(target), "--feature-angle", "35.0"],
                         capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        check(f"remesh_{label}", False, f"CLI exit {res.returncode}: {(res.stdout + res.stderr)[-300:]}")
        return
    cv, cf = guides_io.read_poly_obj(str(dst))
    cli_v, cli_f = [tuple(x) for x in cv], [tuple(x) for x in cf]
    h_op, h_cli = mesh_hash(op_v, op_f), mesh_hash(cli_v, cli_f)
    ok = len(op_f) == len(cli_f) and len(op_v) == len(cli_v) and h_op == h_cli
    check(f"remesh_{label}", ok, {"input_faces": len(f), "target": target, "faces_addon": len(op_f), "faces_cli": len(cli_f),
                                  "verts_addon": len(op_v), "verts_cli": len(cli_v), "hash_addon": h_op, "hash_cli": h_cli})
    # byte-level claim: same float32 vertices + same face lists -> the OBJ text written from them is identical
    a, b = WORK / f"{label}_addon.obj", WORK / f"{label}_cli_f32.obj"
    guides_io.write_obj(str(a), f32(op_v).astype(np.float64).tolist(), op_f)
    guides_io.write_obj(str(b), f32(cli_v).astype(np.float64).tolist(), cli_f)
    check(f"remesh_{label}_obj_bytes", a.read_bytes() == b.read_bytes(), "OBJ text of add-on result == OBJ text of CLI result (float32 vertices)")


@guarded("remesh")
def do_remesh():
    remesh_vs_cli("cube", make_cube(), 200)
    mp = model_arg()
    remesh_vs_cli("model", load_obj_mesh(str(mp), "smoke_model"), 1500)
    print(f"SMOKE note: model = {mp.name}")


# ---------------------------------------------------------------- recipes
@guarded("recipes")
def do_recipes():
    from fymesher_blender import nodes, schema
    if not CLI:
        record("recipes", "SKIP", "fymesher CLI binary not found: `fymesher recipes --json` is the source of the builtin recipes")
        return
    spec = schema.load_recipes_spec(CLI)
    ids = [r["id"] for r in spec["recipes"]]
    bad = []
    for rid in ids:
        raw = next(r for r in spec["recipes"] if r["id"] == rid)
        nt = nodes.import_recipe_to_tree(raw, tree_name=f"SMK_{rid}")
        back = nodes.export_tree_to_recipe(nt)
        again = json.loads(json.dumps(back))
        if back != schema.normalize_recipe(raw) or again != back:
            bad.append(rid)
        bpy.data.node_groups.remove(nt)
    check("recipes", len(ids) >= 21 and not bad, {"checked": len(ids), "mismatch": bad, "builtin_total": len(ids)})


# ---------------------------------------------------------------- unregister
@guarded("unregister")
def do_unregister():
    r = bpy.ops.preferences.addon_disable(module=PKG)
    gone = (not hasattr(bpy.types.Object, "fymesher") and not op_exists("fymesher", "remesh") and not op_exists("fymesher", "nodes_execute")
            and not hasattr(bpy.types, "FYM_PT_main") and bpy.types.NodeTree.bl_rna_get_subclass_py("FymesherNodeTree") is None)
    check("unregister", r == {"FINISHED"} and gone, f"disable={set(r)}")


if do_install() is not None and hasattr(bpy.types.Object, "fymesher"):
    do_classes()
    do_remesh()
    do_recipes()
    do_unregister()
else:
    for n in ("classes", "remesh", "recipes", "unregister"):
        record(n, "SKIP", "add-on not installed (see install line)")

shutil.rmtree(WORK, ignore_errors=True)
bad = [n for n, s, _ in RESULTS if s == "FAIL"]
skipped = [n for n, s, _ in RESULTS if s == "SKIP"]
print(f"SMOKE RESULT {'FAIL ' + str(bad) if bad else 'PASS'} ({sum(s == 'PASS' for _, s, _ in RESULTS)} pass, {len(bad)} fail, {len(skipped)} skip)")
if bad:
    raise SystemExit(1)
