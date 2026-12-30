"""Quoted OBJ material libraries: protect Blender inputs before discovery on either side."""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import bake  # noqa: E402

MESH = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl ok\nf 1/1 2/2 3/3\n'


@pytest.mark.parametrize('side', ['high', 'low'])
@pytest.mark.parametrize('operand, library, collision', [
    pytest.param('"alias.mtl"', 'sub/real.mtl', True, id='C1-alias'),
    pytest.param('"my lib.mtl"', 'my lib.mtl', True, id='C5-spaces'),
    pytest.param('"lib.mtl"', 'lib.mtl', True, id='simple'),
    pytest.param('"my lib.mtl"', 'lib.mtl', False, id='not-last-token'),
    pytest.param('"alias.mtl"', 'other.mtl', False, id='unrelated-alias'),
    pytest.param("'lib.mtl'", 'lib.mtl', False, id='single-quotes'),
    pytest.param("O'Neil.mtl", 'ONeil.mtl', False, id='apostrophe'),
    pytest.param('"lib.mtl"', '"lib.mtl"', True, id='retain-literal'),
])
def test_quoted_library(tmp_path, capsys, side, operand, library, collision):
    out = tmp_path / 'Maps'
    out.mkdir()
    target = out / 'basecolor.png'
    target.write_bytes(b'preserve')
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'alias.mtl').symlink_to('sub/real.mtl')
    (tmp_path / 'different').mkdir()
    (tmp_path / 'different/basecolor.png').write_bytes(b'other')
    for name in ('valid.mtl', 'my lib.mtl', 'sub/real.mtl', 'lib.mtl', "O'Neil.mtl"):
        (tmp_path / name).write_text('newmtl ok\nmap_Kd different/basecolor.png\n')
    (tmp_path / library).write_text('newmtl extra\nmap_Kd Maps/basecolor.png\n')
    high, low = tmp_path / 'hi.obj', tmp_path / 'lo.obj'
    for role, obj in [('high', high), ('low', low)]:
        extra = f'mtllib {operand}\n' if role == side else ''
        obj.write_text('mtllib valid.mtl\n' + extra + MESH)

    with patch.object(bake.shutil, 'which', return_value=None) as which:
        rc = bake.main(['--high', str(high), '--low', str(low), '--out', str(out),
                        '--maps', 'basecolor', '--size', '64'])
    assert target.read_bytes() == b'preserve'
    if collision:
        assert rc == 2
        which.assert_not_called()
        assert 'same file as an input' in capsys.readouterr().err
    else:
        assert rc == 1
        which.assert_called_once()
