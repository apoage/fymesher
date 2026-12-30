"""FYM-FS10 bench model list (public models of ~/.cache/fymesher-bench/raw; one fixed list, no globbing)."""
from __future__ import annotations

from pathlib import Path

RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"

CAD = [
    ("fandisk", "fandisk/fandisk.obj"),
    ("rocker-arm", "rocker-arm/rocker-arm.obj"),
    ("f360-45907", "f360-45907-bfac5634-0000-0002e/45907_bfac5634_0000_0002e.obj"),
    ("f360-49896", "f360-49896-6387ac02-0000-0032e/49896_6387ac02_0000_0032e.obj"),
    ("f360-50784", "f360-50784-bb6b362c-0001-0087e/50784_bb6b362c_0001_0087e.obj"),
    ("abc-00000050", "abc-00000050/00000050_80d90bfdd2e74e709956122a_trimesh_000.obj"),
    ("t10k-violin-bracket", "t10k-136023-violin-bracket/136023.stl"),
    ("t10k-counter-part", "t10k-50738-counter-part/50738.stl"),
    ("t10k-coverslip-holder", "t10k-86593-coverslip-holder/86593.stl"),
    ("t10k-cord-spool", "t10k-42035-cord-spool/42035.stl"),
]
ORGANIC = [
    ("stanford-bunny", "stanford-bunny/bun_zipper.ply"),
    ("crane-spot", "crane-spot/spot_triangulated.obj"),
    ("crane-blub", "crane-blub/blub_triangulated.obj"),
    ("arena-triposg-fox", "arena-triposg-fox/a_fox.glb"),
]
LEVELS = (300, 1500, 6000)


def path(rel: str) -> Path:
    return RAW / rel
