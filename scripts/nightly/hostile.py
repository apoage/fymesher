#!/usr/bin/env python3
"""G3: every subcommand against a matrix of bad inputs. Each case must give a one-line error (exit 2), no panic, no hang.

usage: hostile.py <fymesher> <empty work dir>      exit 0 = every case behaved; 1 = the list of those that did not.
Stdlib only. A subcommand of `--help` that has no slot below is itself a failure, so a new command cannot slip past."""
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CASE_SECONDS = 20
AS_BYTES = 6_000_000_000
NO_INPUT = {"modules", "recipes", "help"}  # take no file
MESH_EXT = ("obj", "ply", "glb", "gltf")

# name -> argv. {bad} = the file under test (a mesh unless the name is in JSON_SLOTS); {good}/{guides}/{out} are sound.
SLOTS = {
    "info": "info {bad}",
    "diagnose": "diagnose {bad}",
    "features": "features {bad}",
    "field": "field {bad} --out {out}",
    "decimate": "decimate {bad} -o {out}.obj --target-faces 4",
    "remesh": "remesh {bad} -o {out}.obj --target-faces 100",
    "quad": "quad {bad} --out {out} --budgets 100",
    "clean": "clean {bad} -o {out}.obj",
    "visibility": "visibility {bad}",
    "voxel": "voxel {bad} -o {out}.obj --faces 100",
    "uv": "uv {bad} -o {out}.glb",
    "mirror-asym": "mirror-asym {bad}",
    "run": "run builtin:decimate {bad} --out {out}",
    "dist/reference": "dist {bad} {good}",
    "dist/candidate": "dist {good} {bad}",
    "score/reference": "score {bad} {good}",
    "score/candidate": "score {good} {bad}",
    "bench-score/reference": "bench-score {bad} {good}",
    "bench-score/candidate": "bench-score {good} {bad}",
    "guide-check/mesh": "guide-check {bad} --guides {guides} --surface {good} --s0 0.2",
    "guide-check/surface": "guide-check {good} --guides {guides} --surface {bad} --s0 0.2",
    "bake/high": "bake --high {bad} --low {good} -o {out} --size 64",
    "bake/low": "bake --high {good} --low {bad} -o {out} --size 64",
    "validate-guides": "validate-guides {bad}",
    "guide-check/guides": "guide-check {good} --guides {bad} --surface {good} --s0 0.2",
    "remesh/guides": "remesh {good} -o {out}.obj --target-faces 100 --guides {bad}",
    "quad/guides": "quad {good} --out {out} --budgets 100 --guides {bad}",
    "decimate/weights": "decimate {good} -o {out}.obj --target-faces 4 --weights {bad}",
    "bench": "bench {bad} --out {out}",
    "run/recipe": "run {bad} {good} --out {out}",
}
JSON_SLOTS = {"validate-guides", "guide-check/guides", "remesh/guides", "quad/guides", "decimate/weights", "bench", "run/recipe"}

TET_V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
TET_F = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def obj_bytes(v=TET_V) -> bytes:
    return ("".join(f"v {x} {y} {z}\n" for x, y, z in v) + "".join(f"f {a+1} {b+1} {c+1}\n" for a, b, c in TET_F)).encode()


def ply_bytes(v=TET_V, nv=None) -> bytes:
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {nv or len(v)}\nproperty float x\nproperty float y\n"
            f"property float z\nelement face {len(TET_F)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    return head + b"".join(struct.pack("<3f", *p) for p in v) + b"".join(struct.pack("<B3i", 3, *f) for f in TET_F)


def gltf_doc(v=TET_V, count=None) -> tuple[dict, bytes]:
    blob = b"".join(struct.pack("<3f", *p) for p in v) + b"".join(struct.pack("<3I", *f) for f in TET_F)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": count or len(v), "type": "VEC3",
                          "min": [0, 0, 0], "max": [1, 1, 1]},
                         {"bufferView": 1, "componentType": 5125, "count": 3 * len(TET_F), "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12 * len(v)},
                           {"buffer": 0, "byteOffset": 12 * len(v), "byteLength": 12 * len(TET_F)}],
           "buffers": [{"byteLength": len(blob)}]}
    return doc, blob


def glb_bytes(v=TET_V, count=None) -> bytes:
    doc, blob = gltf_doc(v, count)
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(j) + 8 + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j
            + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def gltf_bytes(v=TET_V, count=None, uri="tet.bin") -> bytes:
    doc, _ = gltf_doc(v, count)
    doc["buffers"][0]["uri"] = uri
    return json.dumps(doc).encode()


def mesh_cases() -> dict:
    """{case name: (extension, bytes | 'dir' | None=missing)}"""
    bad_v = {"nan": [(float("nan"), 0.0, 0.0), *TET_V[1:]], "inf": [(float("inf"), 0.0, 0.0), *TET_V[1:]]}
    c: dict = {}
    for ext in MESH_EXT:
        c[f"empty.{ext}"] = (ext, b"")
        c[f"directory.{ext}"] = (ext, "dir")
        c[f"missing.{ext}"] = (ext, None)
    c["wrong-magic.glb"] = ("glb", b"XXXX" + glb_bytes()[4:])
    c["wrong-magic.ply"] = ("ply", b"plx" + ply_bytes()[3:])
    c["wrong-magic.gltf"] = ("gltf", b"\x89PNG\r\n\x1a\n" + bytes(64))
    c["wrong-magic.obj"] = ("obj", b"\x89PNG\r\n\x1a\n" + bytes(range(256)))
    c["truncated.glb"] = ("glb", glb_bytes()[: len(glb_bytes()) // 2])
    c["truncated.ply"] = ("ply", ply_bytes()[:-20])
    c["truncated.gltf"] = ("gltf", gltf_bytes()[: len(gltf_bytes()) // 2])
    c["truncated.obj"] = ("obj", b"v 0 0 0\nv 1 0 0\nf 1 2 3\n")  # the face's third vertex is cut off
    c["huge-count.ply"] = ("ply", ply_bytes(nv=4_000_000_000))
    g = glb_bytes()
    c["huge-count.glb"] = ("glb", glb_bytes(count=4_000_000_000))
    c["huge-length.glb"] = ("glb", g[:12] + struct.pack("<I", 0xFFFFFFF0) + g[16:])
    c["huge-count.gltf"] = ("gltf", gltf_bytes(count=4_000_000_000))
    c["huge-index.obj"] = ("obj", obj_bytes() + b"f 1 2 4000000000\n")
    c["not-utf8.obj"] = ("obj", b"v \xff\xfe 0 0\n" + obj_bytes())
    c["not-utf8.ply"] = ("ply", ply_bytes().replace(b"property float x", b"property float \xff\xfe", 1))
    c["not-utf8.gltf"] = ("gltf", gltf_bytes(uri="tet.bin").replace(b'"2.0"', b'"\xff\xfe"'))
    for tag, v in bad_v.items():
        c[f"{tag}.obj"] = ("obj", obj_bytes(v))
        c[f"{tag}.ply"] = ("ply", ply_bytes(v))
        c[f"{tag}.glb"] = ("glb", glb_bytes(v))
    return c


def json_cases() -> dict:
    return {
        "empty.json": ("json", b""),
        "wrong-magic.json": ("json", b"\x89PNG\r\n\x1a\n" + bytes(32)),
        "truncated.json": ("json", b'{"version": 1, "strokes": [{"kind": "flow", "points": [[0, 0'),
        "not-utf8.json": ("json", b'{"version": 1, "\xff\xfe": 1}'),
        "nan.json": ("json", b'{"version": 1, "symmetry": {"axis": "x", "offset": NaN}}'),
        "inf.json": ("json", b'{"version": 1, "symmetry": {"axis": "x", "offset": 1e999}}'),
        "wrong-type.json": ("json", b"[1, 2, 3]"),
        "directory.json": ("json", "dir"),
        "missing.json": ("json", None),
    }


def judge(slot: str, case: str, rc: int | None, out: str, err: str) -> str | None:
    """None = behaved. rc None = did not finish in time."""
    if rc is None:
        return f"hang (> {CASE_SECONDS} s)"
    lines = [ln for ln in err.splitlines() if ln.strip() and not ln.startswith(("note:", "warning:"))]
    if "panicked" in err or rc == 101:
        return f"panic (exit {rc}): {' | '.join(lines)[:160]}"
    if rc < 0 or rc > 128:
        return f"killed / aborted (exit {rc}): {' | '.join(lines)[:160]}"
    # documented exception (`bench-score --help`): an empty / NaN / zero-area CANDIDATE is a row with that status
    if slot == "bench-score/candidate" and rc == 0:
        status = re.search(r'"status"\s*:\s*"([^"]+)"', out)
        if status and status.group(1) != "ok":
            return None
    if rc == 0:
        return "accepted (exit 0)"
    if rc != 2:
        return f"exit {rc}, not 2: {' | '.join(lines)[:160]}"
    if len(lines) != 1:
        return f"{len(lines)} error lines, not 1: {' | '.join(lines)[:160]}"
    return None


def main(argv: list[str]) -> int:
    binary, work = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    good, guides = work / "good.obj", work / "good_guides.json"
    good.write_bytes(obj_bytes())
    guides.write_text('{"version": 1}')

    help_text = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=CASE_SECONDS).stdout
    listed = set(re.findall(r"^  ([a-z][a-z-]*)\s", help_text.split("Commands:")[1].split("Options:")[0], re.M))
    uncovered = sorted(listed - NO_INPUT - {s.split("/")[0] for s in SLOTS})

    jobs = []
    for slot in SLOTS:
        cases = json_cases() if slot in JSON_SLOTS else mesh_cases()
        for case, (_, data) in cases.items():
            d = work / slot.replace("/", "_") / case.replace(".", "_")
            d.mkdir(parents=True)
            (d / "tet.bin").write_bytes(gltf_doc()[1])
            bad = d / case
            if data == "dir":
                bad.mkdir()
            elif data is not None:
                bad.write_bytes(data)
            sub = {"bad": bad, "good": good, "guides": guides, "out": d / "out"}
            jobs.append((slot, case, d, [str(binary)] + [t.format(**sub) for t in SLOTS[slot].split()]))

    def one(job):
        slot, case, d, cmd = job
        try:
            r = subprocess.run(["prlimit", f"--as={AS_BYTES}", "--", *cmd], cwd=d, capture_output=True, timeout=CASE_SECONDS,
                               stdin=subprocess.DEVNULL)
            why = judge(slot, case, r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace"))
        except subprocess.TimeoutExpired:
            why = judge(slot, case, None, "", "")
        return (slot, case, why)

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(one, jobs))
    bad = [(s, c, w) for s, c, w in results if w]
    for name in uncovered:
        print(f"FAIL {name}: subcommand has no hostile-input slot in scripts/nightly/hostile.py")
    for s, c, w in bad:
        print(f"FAIL {s} {c}: {w}")
    print(f"hostile: {len(results)} cases over {len(SLOTS)} input slots, {len(bad)} misbehaved, {len(uncovered)} uncovered subcommands")
    return 1 if bad or uncovered else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
