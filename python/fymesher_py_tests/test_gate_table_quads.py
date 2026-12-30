import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.environ.get("GATE_TABLE", "m3_gate_table_v02.py")


def _load():
    spec = importlib.util.spec_from_file_location("gate_table", os.path.join(HERE, "..", "..", "tools", NAME))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_fy_quad_needs_full_quads_and_no_fallback():
    g = _load()
    assert g.passes_quads("fy_quad", {"quad_share": 1.0, "tri_fallback": False})
    assert not g.passes_quads("fy_quad", {"quad_share": 0.293, "tri_fallback": True})
    assert not g.passes_quads("fy_quad", {"quad_share": 0.846, "tri_fallback": True})
    assert not g.passes_quads("fy_quad", {"quad_share": 1.0, "tri_fallback": True})
    assert not g.passes_quads("fy_quad", {"quad_share": None, "tri_fallback": None})
    assert g.passes_quads("fy_quad-dominant", {"quad_share": 0.9, "tri_fallback": True})
    assert not g.passes_quads("fy_quad-dominant", {"quad_share": 0.89, "tri_fallback": False})
