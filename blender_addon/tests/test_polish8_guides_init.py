import pytest

from fymesher_blender import guides_io


@pytest.mark.parametrize("text", ["[]", "3", "null", '"x"', "{bad"])
def test_loads_rejects_non_object_guides_with_valueerror(text):
    with pytest.raises(ValueError):
        guides_io.loads(text)


def test_loads_fills_missing_keys():
    g = guides_io.loads('{"version": 1}')
    assert g["strokes"] == [] and g["poles"] == []


def test_read_poly_obj_negative_indices_are_relative(tmp_path):
    p = tmp_path / "m.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nf 1/1/1 2 3\n")
    vs, fs = guides_io.read_poly_obj(str(p))
    assert len(vs) == 3
    assert fs == [[0, 1, 2], [0, 1, 2]]


def test_read_poly_obj_short_vertex_line_is_valueerror(tmp_path):
    p = tmp_path / "m.obj"
    p.write_text("v 0 0\n")
    with pytest.raises(ValueError):
        guides_io.read_poly_obj(str(p))
