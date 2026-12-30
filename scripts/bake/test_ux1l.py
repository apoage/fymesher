"""Re-bake next to an OBJ low: the low may reference unchanged outputs of an earlier bake into the same --out."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import bake  # noqa: E402

MESH = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl m\nf 1/1 2/2 3/3\n'
MAPS = 'basecolor,normal'
# Stands in for Blender: writes the requested PNGs, a material-less GLB and the result file.
STUB = r'''
import json, struct, sys
from pathlib import Path
job = json.loads(Path(sys.argv[1]).read_text())
stage = Path(job["stage"])
for m in job["maps"]:
    (stage / (m + ".png")).write_bytes(b"baked " + m.encode())
body = b'{"asset":{"version":"2.0"}} '
(stage / "low_baked.glb").write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(body), len(body), 0x4E4F534A) + body)
Path(job["result"]).write_text(json.dumps({"cage": 0.1, "maps": {m: {"png": m + ".png"} for m in job["maps"]}}))
'''


@pytest.fixture
def scene(tmp_path, monkeypatch):
    stub = tmp_path / 'stub.py'
    stub.write_text(STUB)
    monkeypatch.setattr(bake, 'blender_command', lambda job_file, **_: [sys.executable, str(stub), str(job_file)])
    monkeypatch.setenv('BLENDER_BIN', sys.executable)
    (tmp_path / 'tex.png').write_bytes(b'source')
    (tmp_path / 'high.mtl').write_text('newmtl m\nmap_Kd tex.png\n')
    (tmp_path / 'high.obj').write_text('mtllib high.mtl\n' + MESH)
    (tmp_path / 'low.obj').write_text('mtllib low.mtl\n' + MESH)
    (tmp_path / 'low.mtl').write_text('newmtl m\n')
    return tmp_path


def run(d, capsys, low='low.obj', maps=MAPS):
    rc = bake.main(['--high', str(d / 'high.obj'), '--low', str(d / low), '--out', str(d / 'bake'),
                    '--maps', maps, '--size', '64'])
    return rc, capsys.readouterr().err


@pytest.mark.parametrize('line', ['map_Bump bake/normal.png', 'map_Kd bake/basecolor.png'])
@pytest.mark.parametrize('named', [True, False], ids=['mtllib', 'sibling-only'])
def test_rebake_after_wiring_result(scene, capsys, line, named):
    if not named:
        (scene / 'low.obj').write_text(MESH)
    assert run(scene, capsys)[0] == 0
    (scene / 'low.mtl').write_text(f'newmtl m\n{line}\n')
    assert run(scene, capsys)[0] == 0
    assert run(scene, capsys)[0] == 0


def refused(d, capsys, victim, named_by):
    before = victim.read_bytes()
    rc, err = run(d, capsys)
    assert rc == 2 and 'same file as an input' in err, err
    assert f'(named by {named_by})' in err, err
    assert victim.read_bytes() == before


@pytest.mark.parametrize('report', ['absent', 'garbage', 'other-schema', 'not-listed'])
def test_no_trustworthy_report_stays_protected(scene, capsys, report):
    assert run(scene, capsys)[0] == 0
    (scene / 'low.mtl').write_text('newmtl m\nmap_Bump bake/normal.png\n')
    path = scene / 'bake/bake_report.json'
    doc = json.loads(path.read_text())
    if report == 'absent':
        path.unlink()
    elif report == 'garbage':
        path.write_text('[')
    else:
        if report == 'other-schema':
            doc['schema'] = 'x'
        else:
            del doc['maps']['normal']
        path.write_text(json.dumps(doc))
    refused(scene, capsys, scene / 'bake/normal.png', 'low.mtl: map_Bump')


def test_edited_output_stays_protected(scene, capsys):
    assert run(scene, capsys)[0] == 0
    (scene / 'low.mtl').write_text('newmtl m\nmap_Bump bake/normal.png\n')
    (scene / 'bake/normal.png').write_bytes(b'hand painted')
    refused(scene, capsys, scene / 'bake/normal.png', 'low.mtl: map_Bump')


def test_high_reference_stays_protected(scene, capsys):
    assert run(scene, capsys)[0] == 0
    (scene / 'high.mtl').write_text('newmtl m\nmap_Kd tex.png\nmap_Bump bake/normal.png\n')
    (scene / 'low.mtl').write_text('newmtl m\nmap_Bump bake/normal.png\n')
    refused(scene, capsys, scene / 'bake/normal.png', 'high.mtl: map_Bump')


def test_low_model_file_stays_protected(scene, capsys):
    assert run(scene, capsys)[0] == 0
    glb = scene / 'bake/low_baked.glb'
    before = glb.read_bytes()
    rc, err = run(scene, capsys, low='bake/low_baked.glb')
    assert rc == 2 and 'same file as an input' in err, err
    assert glb.read_bytes() == before
