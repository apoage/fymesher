import pytest

from fymesher_blender import guides_io


def _obj(tmp_path, text):
    p = tmp_path / "m.obj"
    p.write_text(text)
    return str(p)


def test_relative_negative_face_indices_resolve(tmp_path):
    p = _obj(tmp_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n")
    vs, fs = guides_io.read_poly_obj(p)
    assert len(vs) == 3 and fs == [[0, 1, 2]]


def test_truncated_vertex_line_rejected(tmp_path):
    with pytest.raises(ValueError):
        guides_io.read_poly_obj(_obj(tmp_path, "v 0 0\n"))


def test_out_of_range_and_zero_face_index_rejected(tmp_path):
    with pytest.raises(ValueError):
        guides_io.read_poly_obj(_obj(tmp_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n"))
    with pytest.raises(ValueError):
        guides_io.read_poly_obj(_obj(tmp_path, "v 0 0 0\nf 0 1 1\n"))
    with pytest.raises(ValueError):
        guides_io.read_poly_obj(_obj(tmp_path, "v 0 0 0\nf -5 1 1\n"))
