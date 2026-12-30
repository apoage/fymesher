#!/usr/bin/env python3
"""FYM-K1v pre-registered 30-model resolver and deterministic fixture builder (0 overlap with K1/R7/R7v/DG3).

    python3 scripts/router/k1v_fixtures.py OUT_DIR
"""
from __future__ import annotations

import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (HERE, HERE.parent / "diagnose", REPO / "scripts" / "lod", REPO / "scripts" / "bake"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dg2_fixtures as dgf  # noqa: E402
from dg2_eval import resolve as dg2_resolve  # noqa: E402
import glb_tools  # noqa: E402
import test_bake as tb  # noqa: E402

ARCHIVE_MEMBERS: dict[str, tuple[str, str]] = {
    # Deliberate multi-part CC0 props with closed nested interiors (9)
    "kenney-kart-ooli": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/kart-ooli.glb"),
    "kenney-tractor-shovel": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/tractor-shovel.glb"),
    "kenney-kitchenCoffeeMachine": ("a7a986b4ca_kenney_furniturePack.zip", "Models/kitchenCoffeeMachine.obj"),
    "kenney-bedBunk": ("a7a986b4ca_kenney_furniturePack.zip", "Models/bedBunk.obj"),
    "kenney-bedDouble": ("a7a986b4ca_kenney_furniturePack.zip", "Models/bedDouble.obj"),
    "kenney-bedSingle": ("a7a986b4ca_kenney_furniturePack.zip", "Models/bedSingle.obj"),
    "kenney-cabinetBed": ("a7a986b4ca_kenney_furniturePack.zip", "Models/cabinetBed.obj"),
    "kenney-wallWindow": ("a7a986b4ca_kenney_furniturePack.zip", "Models/wallWindow.obj"),
    "kenney-wallWindowSlide": ("a7a986b4ca_kenney_furniturePack.zip", "Models/wallWindowSlide.obj"),
    # Single-body CC0 models (5 of 8; the other 3 resolve directly from models.json raw cache)
    "kenney-shower": ("a7a986b4ca_kenney_furniturePack.zip", "Models/shower.obj"),
    "kenney-bathtub": ("a7a986b4ca_kenney_furniturePack.zip", "Models/bathtub.obj"),
    "kenney-debris-tire": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/debris-tire.glb"),
    "kenney-space-spaceCraft6": ("0de1e6345c_space-kit-1.0.zip", "Models/spaceCraft6.obj"),
    "kenney-kitchenStove": ("a7a986b4ca_kenney_furniturePack.zip", "Models/kitchenStove.obj"),
}

DELIB_K1V: tuple[str, ...] = (
    "kenney-kart-ooli",
    "kenney-tractor-shovel",
    "kenney-kitchenCoffeeMachine",
    "kenney-bedBunk",
    "kenney-bedDouble",
    "kenney-bedSingle",
    "kenney-cabinetBed",
    "kenney-wallWindow",
    "kenney-wallWindowSlide",
    "k1v-pendant-lamp-bulb",
    "k1v-engine-block-pistons",
    "k1v-housing-core-9bolts",
)

GEN_K1V: tuple[str, ...] = (
    "crate_01__gen",
    "wheel_02__gen",
    "table_00__gen",
    "lumpy_sphere_00__gen",
    "bowl_06__gen",
    "lampshade_03__gen",
    "sack_crate_01__gen",
    "lamp_01__gen",
    "sword_stone_01__gen",
    "signpost_02__gen",
)

SINGLE_K1V: tuple[str, ...] = (
    "gso-threshold-porcelain-teapot-white",
    "ph-dead-tree-trunk",
    "si-lincoln-life-mask",
    "kenney-shower",
    "kenney-bathtub",
    "kenney-debris-tire",
    "kenney-space-spaceCraft6",
    "kenney-kitchenStove",
)

ALL_30: tuple[tuple[str, str], ...] = (
    tuple((m, "deliberate") for m in DELIB_K1V)
    + tuple((m, "generated") for m in GEN_K1V)
    + tuple((m, "single_body") for m in SINGLE_K1V)
)


def _cylinder_x(x0: float, x1: float, yc: float, zc: float, r: float, slices: int = 32, n: int = 8):
    V, F = dgf.cylinder((0.0, 0.0, 0.0), r, x1 - x0, slices=slices, n=n)
    # swap Z -> X so cylinder runs from x0 to x1 centered at (yc, zc)
    Vx = np.column_stack([V[:, 2] + x0, V[:, 1] + yc, -V[:, 0] + zc])
    return dgf.orient(Vx, F, +1)


def _bolt(x: float, y: float, z0: float = 0.14):
    """Closed M3-style fastener: shaft r=0.055 h=0.28 + wider head r=0.10 h=0.08 (area >= 0.15% of housing)."""
    prof = [
        (0.0, z0),
        (0.055, z0),
        (0.055, z0 + 0.28),
        (0.10, z0 + 0.28),
        (0.10, z0 + 0.36),
        (0.0, z0 + 0.36),
    ]
    return dgf.move(dgf.revolve(prof, 24), (x, y, 0.0))


def build_fixtures(out_dir: Path, bench: Path | None = None) -> dict[str, Path]:
    bench = bench or (Path.home() / ".cache" / "fymesher-bench")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # 1. Extract unmodified CC0 archive meshes
    by_zip: dict[str, list[tuple[str, str]]] = {}
    for mid, (zname, member) in ARCHIVE_MEMBERS.items():
        by_zip.setdefault(zname, []).append((mid, member))
    for zname, items in by_zip.items():
        zp = bench / "archives" / zname
        if not zp.is_file():
            continue
        with zipfile.ZipFile(zp) as zf:
            for mid, member in items:
                ext = Path(member).suffix.lower()
                dst = out_dir / f"{mid}{ext}"
                dst.write_bytes(zf.read(member))
                written[mid] = dst

    # 2. k1v-pendant-lamp-bulb: closed glass lantern globe + socket + inner bulb + inner filament (4 closed parts)
    shade = dgf.ellipsoid((0.0, 0.0, 1.1), (0.95, 0.95, 1.1), 32, 64)
    socket = dgf.cylinder((0.0, 0.0, 1.68), 0.18, 0.28, slices=32, n=4)
    bulb = dgf.revolve(
        [(0.0, 0.55), (0.11, 0.55), (0.11, 0.80)]
        + [(0.34 * float(np.sin(t)), 1.12 - 0.34 * float(np.cos(t))) for t in np.linspace(0.35, np.pi, 14)[:-1]]
        + [(0.0, 1.46)],
        48,
    )
    filament = dgf.cylinder((0.0, 0.0, 0.90), 0.035, 0.34, slices=16, n=4)
    p_lamp = out_dir / "k1v-pendant-lamp-bulb.obj"
    dgf.write_obj(p_lamp, [("shade", shade), ("socket", socket), ("bulb", bulb), ("filament", filament)])
    written["k1v-pendant-lamp-bulb"] = p_lamp

    # 3. k1v-engine-block-pistons: hollow V4 block (outer + 1 inward crankcase cavity) + 4 pistons + crankshaft
    eng_parts = [
        ("block_outer", dgf.box((0.0, 0.0, 0.0), (2.4, 1.4, 1.4), 10)),
        ("crankcase_cavity", dgf.inward(dgf.box((0.12, 0.12, 0.12), (2.28, 1.28, 1.28), 8))),
        ("crankshaft", _cylinder_x(0.22, 2.18, 0.70, 0.38, 0.11, slices=32, n=8)),
    ]
    for idx, (px, py) in enumerate(((0.45, 0.46), (0.95, 0.94), (1.45, 0.46), (1.95, 0.94))):
        eng_parts.append((f"piston_{idx}", dgf.cylinder((px, py, 0.62), 0.17, 0.48, slices=28, n=6)))
    p_eng = out_dir / "k1v-engine-block-pistons.obj"
    dgf.write_obj(p_eng, eng_parts)
    written["k1v-engine-block-pistons"] = p_eng

    # 4. k1v-housing-core-9bolts: hollow CAD housing + 1 big transformer core (~92% inner vol) + 9 tiny closed bolts (~8%)
    hous_parts = [
        ("housing_outer", dgf.box((0.0, 0.0, 0.0), (2.4, 1.8, 1.2), 10)),
        ("housing_cavity", dgf.inward(dgf.box((0.10, 0.10, 0.10), (2.30, 1.70, 1.10), 8))),
        ("transformer_core", dgf.box((0.24, 0.24, 0.18), (1.34, 1.54, 0.98), 8)),
    ]
    bi = 0
    for bx in (1.56, 1.82, 2.08):
        for by in (0.38, 0.90, 1.42):
            hous_parts.append((f"bolt_{bi}", _bolt(bx, by, 0.14)))
            bi += 1
    p_hous = out_dir / "k1v-housing-core-9bolts.obj"
    dgf.write_obj(p_hous, hous_parts)
    written["k1v-housing-core-9bolts"] = p_hous

    # 5. Textured PBR lamp-with-bulb GLB for Item 3 make_lods.py chain measurement
    written["k1v-textured-lamp-bulb"] = write_textured_lamp_glb(out_dir / "k1v-textured-lamp-bulb.glb")
    return written


def write_textured_lamp_glb(path: Path) -> Path:
    globe = dgf.ellipsoid((0.0, 0.0, 1.0), (1.0, 1.0, 1.0), 32, 64)
    bulb = dgf.revolve(
        [(0.0, 0.35), (0.12, 0.35), (0.12, 0.60)]
        + [(0.35 * float(np.sin(t)), 0.95 - 0.35 * float(np.cos(t))) for t in np.linspace(0.35, np.pi, 14)[:-1]]
        + [(0.0, 1.30)],
        48,
    )
    filament = dgf.cylinder((0.0, 0.0, 0.75), 0.03, 0.35, 16, 4)
    verts_all, uvs_all, idx_all = [], [], []
    for k, (V, F) in enumerate((globe, bulb, filament)):
        off = len(verts_all)
        lo, span = V.min(axis=0), np.maximum(V.max(axis=0) - V.min(axis=0), 1e-6)
        u0 = 0.03 + 0.32 * k
        for x, y, z in V:
            verts_all.append((float(x), float(y), float(z)))
            uvs_all.append((u0 + 0.28 * float((x - lo[0]) / span[0]), 0.05 + 0.90 * float((z - lo[2]) / span[2])))
        for a, b, c in F:
            idx_all.extend([int(a + off), int(b + off), int(c + off)])
    blob = b"".join(struct.pack("<3f", *v) for v in verts_all)
    uv_off = len(blob)
    blob += b"".join(struct.pack("<2f", *u) for u in uvs_all)
    idx_off = len(blob)
    blob += struct.pack(f"<{len(idx_all)}I", *idx_all)
    png = tb._png_bytes(64, 64, (220, 185, 110))
    png_off = len(blob)
    blob += png
    while len(blob) % 4:
        blob += b"\0"
    vmin = [min(v[i] for v in verts_all) for i in range(3)]
    vmax = [max(v[i] for v in verts_all) for i in range(3)]
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts_all), "type": "VEC3", "min": vmin, "max": vmax},
            {"bufferView": 1, "componentType": 5126, "count": len(verts_all), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": len(idx_all), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": uv_off},
            {"buffer": 0, "byteOffset": uv_off, "byteLength": idx_off - uv_off},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_all) * 4},
            {"buffer": 0, "byteOffset": png_off, "byteLength": len(png)},
        ],
        "buffers": [{"byteLength": len(blob)}],
        "materials": [{"name": "LampGlass", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
    }
    glb_tools.write_glb(path, doc, blob)
    return path


def write_2m_lamp_glb(path: Path) -> Path:
    """~2.0 M-face closed 2-component mesh (1.966 M-face outer sphere + 34k-face inner bulb, binary GLB) for Item 5."""
    shade = dgf.ellipsoid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), stacks=960, slices=1024)
    bulb = dgf.ellipsoid((0.0, 0.0, -0.25), (0.28, 0.28, 0.28), stacks=130, slices=132)
    v_all = np.vstack([shade[0], bulb[0]]).astype(np.float32)
    f_all = np.vstack([shade[1], bulb[1] + len(shade[0])]).astype(np.uint32)
    pos_bytes = v_all.tobytes()
    idx_bytes = f_all.reshape(-1).tobytes()
    blob = pos_bytes + idx_bytes
    while len(blob) % 4:
        blob += b"\0"
    vmin = v_all.min(axis=0).astype(float).tolist()
    vmax = v_all.max(axis=0).astype(float).tolist()
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": int(len(v_all)), "type": "VEC3", "min": vmin, "max": vmax},
            {"bufferView": 1, "componentType": 5125, "count": int(f_all.size), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
        ],
        "buffers": [{"byteLength": len(blob)}],
    }
    glb_tools.write_glb(path, doc, blob)
    return path


def resolve_k1v(mid: str, bench: Path, fixtures_dir: Path) -> Path | None:
    for ext in (".glb", ".obj", ".gltf", ".ply"):
        p = fixtures_dir / f"{mid}{ext}"
        if p.is_file():
            return p
    if mid.endswith("__gen"):
        p = bench / "synthetic" / "meshes" / f"{mid}.glb"
        if p.is_file():
            return p
    return dg2_resolve(mid, bench, fixtures_dir)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    made = build_fixtures(Path(sys.argv[1]))
    print(f"built {len(made)} fixtures in {sys.argv[1]}")
