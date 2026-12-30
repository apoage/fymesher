"""FYM-INT301: refresh_cells resumes from its checkpoints and measures every stored arm again."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refresh_cells  # noqa: E402
import route  # noqa: E402


class _Backend:
    def __init__(self):
        self.ran: list[str] = []

    def measure(self, mesh, budget):
        return {"tris": 1000, "budget": budget}, {"mean_vis": 0.0}, []

    def measure_layers(self, mesh):
        return {"inner_parts": 0}, []

    def run(self, arm, mesh, budget, name, extra_set=()):
        self.ran.append(arm)
        if arm == "builtin:work":
            return {"rc": 3, "status": "guard_failed", "candidate": None, "wall_s": 1.0}
        return {"rc": 0, "status": "ok", "candidate": f"/nowhere/{name}.glb", "wall_s": 1.0}

    def score(self, ref, cand, name, samples=None):
        return {**{k: None for k in route.SCORE_COLS}, "status": "ok", "mean_vis": 0.5}, 2.0, []


def test_every_arm_is_measured_again_and_failed_blender_rows_are_kept(tmp_path):
    be = _Backend()
    cell = {"model": "m", "budget": 300, "arms": {
        "builtin:decimate": {"status": "ok", "mean_vis": 9.0}, "builtin:work": {"status": "ok", "mean_vis": 9.0},
        "bl_voxel": {"status": "ok", "mean_vis": 9.0}, "bl_quadriflow": {"status": "timeout", "mean_vis": None}}}
    out, secs = refresh_cells.measure_cell(cell, tmp_path / "m.obj", be, tmp_path)
    assert sorted(be.ran) == ["bl_voxel", "builtin:decimate", "builtin:work"]
    assert out["arms"]["builtin:decimate"]["mean_vis"] == 0.5
    assert (out["arms"]["builtin:work"]["status"], out["arms"]["builtin:work"]["mean_vis"]) == ("guard_failed", None)
    assert out["arms"]["bl_quadriflow"] == cell["arms"]["bl_quadriflow"]
    assert secs == {"bl_voxel": 3.0, "builtin:decimate": 3.0, "builtin:work": 1.0}


def test_a_checkpointed_cell_is_not_measured_again(tmp_path):
    ckpt = tmp_path / "ckpt"
    refresh_cells.write_json(ckpt / "m@300.json", {"cell": {"model": "m", "budget": 300}, "seconds": {}, "wall_s": 1.0})

    def boom(_):
        raise AssertionError("measured a checkpointed cell")

    done = refresh_cells.refresh([{"model": "m", "budget": 300, "arms": {}}], {"m": tmp_path}, "bin", tmp_path, ckpt,
                                 worker=boom)
    assert done[0]["cell"] == {"model": "m", "budget": 300}
