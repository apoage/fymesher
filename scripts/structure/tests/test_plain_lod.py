"""Budgeted program levels compete with the same-count plain reduction."""
import json
import subprocess

import numpy as np
import pytest

import fym_io
import output_guard as guard
import terms_engine as te
from test_run import BIN, _box, _run, _write, needs_cli, run_mod


@needs_cli
def test_plain_beats_a_fitted_box_with_one_shifted_corner(tmp_path):
    v, f = _box((0, 0, 0), (1, .7, .4))
    v[0, 0] += .04
    # Split each face into three. Decimate can remove the centres exactly;
    # fitting a rectangular box instead moves the surface but passes FS12.
    centres = np.arange(len(f)) + len(v)
    src = _write(tmp_path / 'dent.obj', [(np.vstack([v, v[f].mean(1)]), np.vstack([
        np.column_stack([f[:, i], f[:, (i + 1) % 3], centres]) for i in range(3)]))])
    out = tmp_path / 'out'
    rc, _, err = _run('--in', src, '--out', out, '--levels', '24', '--no-csg-hint', '--fymesher', BIN)
    assert rc == 0, err
    report = json.loads((out / 'program.json').read_text())
    lv = report['levels'][0]
    assert report['decision']['found'] and lv['tris'] == 12
    plain = tmp_path / 'plain.obj'
    subprocess.run([BIN, 'decimate', src, '-o', plain, '--target-faces', '12'], check=True, timeout=60)
    score = json.loads(subprocess.check_output([BIN, 'bench-score', src, plain], timeout=60))
    assert score['tris_out'] == lv['tris']
    assert report['guard'][0]['measured']['mean_vis_rel'] <= round(score['metrics']['mean_vis'], 6)
    assert lv['comparison']['selected'] == 'plain'
    assert (out / 'structure.obj').read_bytes() == plain.read_bytes()
    assert lv['program_tris'] == 0 and not json.loads((out / lv['guides']).read_text())['strokes']


@pytest.mark.parametrize('key,value', [('mean_vis', .02), ('sil_iou_mean', .92), ('back_facing_vis_share', .01)])
def test_one_regression_is_enough_but_only_against_a_passing_plain(key, value):
    plain = {'pass': True, 'quality': dict(mean_vis=.01, sil_iou_mean=.95, back_facing_vis_share=0)}
    program = {'pass': True, 'quality': {**plain['quality'], key: value}}
    take, why = guard.prefer_plain(program, plain)
    assert take and key in why
    assert not guard.prefer_plain(plain, plain)[0]
    assert not guard.prefer_plain(plain, program)[0]
    assert not guard.prefer_plain(program, dict(plain, **{'pass': False, 'why': ['missing part']}))[0]


def test_failed_plain_call_or_wrong_count_never_overwrites_program(tmp_path, monkeypatch, run_mod):
    v, f = _box((0, 0, 0), (1, .7, .4))
    src = _write(tmp_path / 'box.obj', [(v, f)])
    program = {'pass': True}
    for rc in (2, 4):
        def fake(cli, args, timeout):
            if rc == 4:
                _write(tmp_path / 'plain.obj', [(v, f)])
            return rc, '', 'prefix' + 'x' * 150 + 'bad input\n'
        monkeypatch.setattr(fym_io, '_run_fymesher', fake)
        lv = {'tris': 10}
        assert run_mod._compare_plain(None, src, tmp_path, tmp_path, lv, program, v, f, None, 10) is program
        assert lv['comparison']['selected'] == 'program'
        if rc == 2:
            assert 'plain decimate target 10: exit 2' in lv['cook_failures'][0]
            assert lv['cook_failures'][0].endswith('bad input') and 'prefix' not in lv['cook_failures'][0]
        else:
            assert '12 faces, not 10' in lv['comparison']['why']


def test_voxel_retry_does_not_hide_failed_decimate(tmp_path, monkeypatch):
    v, f = _box((0, 0, 0), (1, .7, .4))

    def fake(cli, args, timeout):
        if args[0] == 'decimate':
            return 2, '', 'prefix' + 'x' * 150 + 'invalid residual\n'
        _write(tmp_path / 'residual_lod.voxel.obj', [(v, f)])
        return 0, '', ''

    monkeypatch.setattr(fym_io, '_run_fymesher', fake)
    cook = te._cook(None, v, f, 12, tmp_path, 'lod', 10, True)
    assert cook['ok'] and 'voxel' in cook['recipe'] and 'decimate target 12: exit 2' in cook['failures'][0]
    assert cook['failures'][0].endswith('invalid residual') and 'prefix' not in cook['failures'][0]


def test_plain_retries_unreadable_input_with_welded_copy(tmp_path, monkeypatch, run_mod):
    v, f = _box((0, 0, 0), (1, .7, .4))
    src = tmp_path / 'input.gltf'
    welded = tmp_path / 'input_welded.glb'
    fym_io.write_glb_vf(welded, v, f)
    calls = []

    def fake(cli, args, timeout):
        calls.append(args[:2])
        if args[1] == str(src):
            if args[0] == 'decimate':
                _write(tmp_path / 'plain.obj', [(v, f)])
            return 2, '', 'cannot read input'
        if args[0] == 'decimate':
            assert not (tmp_path / 'plain.obj').exists()
            _write(tmp_path / 'plain.obj', [(v, f)])
            return 0, '', ''
        return 0, json.dumps(dict(status='ok', d=1, metrics=program['quality'])), ''

    monkeypatch.setattr(fym_io, '_run_fymesher', fake)
    program = {'pass': True, 'quality': dict(mean_vis=0, sil_iou_mean=1, back_facing_vis_share=0)}
    lv = {'tris': len(f)}
    assert run_mod._compare_plain(None, src, tmp_path, tmp_path, lv, program, v, f, None, 10) is program
    assert calls == [[cmd, str(path)] for cmd in ('decimate', 'bench-score') for path in (src, welded)]
    assert lv['comparison']['plain'] == program['quality'] and not lv.get('cook_failures')


@pytest.mark.parametrize('metrics', [None, 'invalid', {'mean_vis': 'bad', 'sil_iou_mean': 1},
                                     dict(mean_vis=0, sil_iou_mean=1, back_facing_vis_share='bad')])
def test_incomplete_score_is_not_compared(tmp_path, monkeypatch, metrics):
    v, f = _box((0, 0, 0), (1, .7, .4))
    src = _write(tmp_path / 'box.obj', [(v, f)])
    score = dict(status='ok', d=1)
    if metrics is not None:
        score['metrics'] = metrics
    monkeypatch.setattr(fym_io, '_run_fymesher', lambda *args: (0, json.dumps(score), ''))
    incomplete = guard.check(None, src, src, v, f)
    good = {'pass': True, 'quality': dict(mean_vis=0, sil_iou_mean=1, back_facing_vis_share=0)}
    for program, plain in ((incomplete, good), (good, incomplete), (incomplete, incomplete)):
        take, why = guard.prefer_plain(program, plain)
        assert take is (plain is good) and 'not compared' in why


def test_unscored_program_falls_back_only_to_complete_passing_plain():
    good = {'pass': True, 'quality': dict(mean_vis=0, sil_iou_mean=1, back_facing_vis_share=0)}
    failed = {'pass': False, 'why': ['bench-score exit 1: boom']}
    rejected = {**good, 'pass': False, 'why': ['missing part']}
    for bad in (failed, rejected):
        take, why = guard.prefer_plain(bad, good)
        assert take and bad['why'][0] in why and 'program' in why
        take, why = guard.prefer_plain(good, bad)
        assert not take and bad['why'][0] in why and 'plain' in why
    take, why = guard.prefer_plain(failed, failed)
    assert not take and 'not compared' in why and 'boom' in why


@pytest.mark.parametrize('bad', [None, {}, {'pass': False, 'why': None}, {'pass': True},
                                 {'quality': dict(mean_vis=0, sil_iou_mean=1, back_facing_vis_share=0)}])
def test_incomplete_report_never_wins_against_complete_pass(bad):
    good = {'pass': True, 'quality': dict(mean_vis=0, sil_iou_mean=1, back_facing_vis_share=0)}
    assert guard.prefer_plain(bad, good)[0]
    assert not guard.prefer_plain(good, bad)[0]
    take, why = guard.prefer_plain(bad, bad)
    assert not take and 'not compared' in why
