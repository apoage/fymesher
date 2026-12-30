#!/usr/bin/env python3
"""Read-only inventory of mesh files under one or more roots (for the optional private scan set).

Walks the roots, never writes under them, and for every mesh-like file records path, bytes, format and the
vertex / face counts that a cheap parse can give without converting anything:

  .ply              header (`element vertex N`, `element face N`); point clouds have no face element
  model.zip         Agisoft Metashape/PhotoScan chunk archives: the header of the `mesh.ply` member, read
                    through zipfile (nothing is extracted)
  .obj              streamed count of `v` and `f` lines (faces = polygons, not triangles)
  .dae              regex over the stream: sum of <triangles|polylist|polygons count="N">, positions from
                    <float_array ... count="N"> whose id mentions "position" / 3
  .fbx (binary)     array lengths of `Vertices` (/3) and `PolygonVertexIndex` (faces ~ len/3, marked approx)
  .glb              accessor counts from the JSON chunk (indices / 3 for mode 4)
  .stl              binary: triangle count from the header (checked against the file size); ascii: `facet` count
  .blend .abc .usd* recorded with bytes only (no cheap parse)

The inventory may not be written under a scanned root, in a git work tree or on a mounted drive (/run/media, /media,
/mnt; except FYMESHER_ALLOWED_DRIVES), and a symlinked --out that leaves its directory is refused (exit 2).

Usage: scan_inventory.py ROOT [ROOT ...] --out inventory.csv
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import struct
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_models as fm  # noqa: E402 - stdlib only: the path-safety helpers

EXTS = {".ply", ".obj", ".dae", ".fbx", ".glb", ".gltf", ".stl", ".blend", ".abc", ".usd", ".usdc", ".usda",
        ".usdz", ".zip"}
FIELDS = ["path", "bytes", "format", "vertices", "faces", "has_faces", "approx", "note"]


def ply_header(f) -> dict:
    head = b""
    while b"end_header" not in head:
        chunk = f.read(4096)
        if not chunk:
            break
        head += chunk
        if len(head) > 1 << 20:
            break
    text = head.split(b"end_header", 1)[0].decode("latin-1", "replace")
    if not text.startswith("ply"):
        return {"note": "not a ply header"}
    out = {"vertices": None, "faces": None, "format_line": ""}
    for line in text.splitlines():
        p = line.split()
        if p[:1] == ["format"]:
            out["format_line"] = " ".join(p[1:])
        if len(p) == 3 and p[0] == "element":
            if p[1] == "vertex":
                out["vertices"] = int(p[2])
            elif p[1] == "face":
                out["faces"] = int(p[2])
    return out


def inv_ply(path: Path) -> dict:
    with open(path, "rb") as f:
        h = ply_header(f)
    return {"vertices": h.get("vertices"), "faces": h.get("faces") or 0, "note": h.get("format_line", h.get("note", ""))}


def inv_zip(path: Path) -> dict:
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        return {"note": f"bad zip: {e}"}
    with z:
        plys = [n for n in z.namelist() if n.lower().endswith(".ply")]
        if not plys:
            return {"note": "zip without .ply member", "faces": None}
        info = z.getinfo(plys[0])
        with z.open(plys[0]) as f:
            h = ply_header(f)
        return {"vertices": h.get("vertices"), "faces": h.get("faces") or 0,
                "note": f"member {plys[0]} ({info.file_size} B uncompressed) {h.get('format_line', '')}"}


def inv_obj(path: Path) -> dict:
    v = fc = 0
    with open(path, "rb") as f:
        for line in f:
            if line[:2] == b"v ":
                v += 1
            elif line[:2] == b"f ":
                fc += 1
    return {"vertices": v, "faces": fc, "note": "faces = polygons"}


DAE_PRIM = re.compile(rb"<(triangles|polylist|polygons)[^>]*?count=\"(\d+)\"")
DAE_POS = re.compile(rb"<float_array[^>]*?id=\"([^\"]*)\"[^>]*?count=\"(\d+)\"")


def inv_dae(path: Path) -> dict:
    faces = verts = 0
    kinds = set()
    tail = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            buf = tail + chunk
            # only scan up to the last '<' so a tag split over the boundary is seen once, whole
            cut = buf.rfind(b"<")
            if cut <= 0:
                cut = len(buf)
            for m in DAE_PRIM.finditer(buf, 0, cut):
                faces += int(m.group(2))
                kinds.add(m.group(1).decode())
            for m in DAE_POS.finditer(buf, 0, cut):
                if b"position" in m.group(1).lower():
                    verts += int(m.group(2)) // 3
            tail = buf[cut:]
    return {"vertices": verts, "faces": faces, "note": "primitives: " + ",".join(sorted(kinds))}


def inv_fbx(path: Path) -> dict:
    with open(path, "rb") as f:
        head = f.read(27)
        if not head.startswith(b"Kaydara FBX Binary"):
            return {"note": "ascii fbx (not parsed)"}
        data = f.read()
    verts = idx = 0
    for m in re.finditer(rb"\x08Vertices(d)", data):
        verts += struct.unpack_from("<I", data, m.end())[0] // 3
    for m in re.finditer(rb"\x12PolygonVertexIndex(i)", data):
        idx += struct.unpack_from("<I", data, m.end())[0]
    return {"vertices": verts, "faces": idx // 3, "approx": True,
            "note": f"PolygonVertexIndex total {idx} (faces ~ /3 if triangles)"}


def inv_glb(path: Path) -> dict:
    with open(path, "rb") as f:
        hdr = f.read(20)
        if hdr[:4] != b"glTF":
            return {"note": "not glb"}
        jlen = struct.unpack_from("<I", hdr, 12)[0]
        doc = json.loads(f.read(jlen))
    acc = doc.get("accessors", [])
    faces = verts = 0
    for mesh in doc.get("meshes", []):
        for p in mesh.get("primitives", []):
            if p.get("mode", 4) != 4:
                continue
            n = acc[p["attributes"]["POSITION"]]["count"]
            verts += n
            faces += (acc[p["indices"]]["count"] if "indices" in p else n) // 3
    return {"vertices": verts, "faces": faces, "note": "per mesh (instances not expanded)"}


def inv_stl(path: Path) -> dict:
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(84)
        if len(head) == 84:
            n = struct.unpack_from("<I", head, 80)[0]
            if 84 + 50 * n == size:
                return {"vertices": None, "faces": n, "note": "binary stl"}
        f.seek(0)
        n = sum(1 for line in f if line.lstrip().startswith(b"facet"))
    return {"vertices": None, "faces": n, "note": "ascii stl"}


def inventory(path: Path) -> dict | None:
    ext = path.suffix.lower()
    if ext not in EXTS:
        return None
    if ext == ".zip" and path.name.lower() != "model.zip":
        return None
    row = {"path": str(path), "bytes": path.stat().st_size, "format": ext.lstrip(".") if ext != ".zip" else "metashape-zip",
           "vertices": None, "faces": None, "approx": False, "note": ""}
    fn = {".ply": inv_ply, ".zip": inv_zip, ".obj": inv_obj, ".dae": inv_dae, ".fbx": inv_fbx, ".glb": inv_glb,
          ".stl": inv_stl}.get(ext)
    if fn is None:
        row["note"] = "not parsed"
    else:
        try:
            row.update(fn(path))
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the inventory
            row["note"] = f"parse error: {type(e).__name__}: {e}"
    f = row.get("faces")
    row["has_faces"] = "yes" if f else ("no" if f == 0 else "unknown")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    # FYM-B0r: the inventory may not land under a scanned root, in a git work tree or on a mounted drive, and a
    # symlinked --out that leaves its directory is refused (fetch_models.check_dest / safe_target)
    try:
        out_dir = fm.check_dest(a.out.expanduser().parent, [r.resolve() for r in a.roots], "--out directory")
        out = fm.safe_target(out_dir, a.out.name)
    except fm.FetchError as e:
        print(f"scan_inventory: {e}", file=sys.stderr)
        return 2
    rows = []
    for r in a.roots:
        for dp, dns, fns in os.walk(r):
            dns.sort()
            for fn in sorted(fns):
                row = inventory(Path(dp) / fn)
                if row:
                    rows.append(row)
                    print(f"{row['format']:14} {row['faces']!s:>10} {row['path']}", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"scan_inventory: {len(rows)} files -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
