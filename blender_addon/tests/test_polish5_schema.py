"""FYM-POLISH5: progress_view must survive hostile progress lines (the file is written by wrappers / foreign tools)."""

from __future__ import annotations

import json

import pytest

from fymesher_blender import progress_view as pv

HOSTILE = [
    {"event": "progress", "t": "abc"},
    {"event": "progress", "stage_index": "x", "stage_count": [1]},
    {"event": "progress", "stage_index": 1e999},  # json.loads -> inf
    {"event": "progress", "overall": float("nan"), "fraction": float("inf"), "eta_s": float("nan")},
    {"event": "progress", "t": 10 ** 400, "stage_index": 10 ** 400},
    {"event": "error", "exit_code": float("inf")},
    {"event": "done", "exit_code": "0"},
]


@pytest.mark.parametrize("ev", HOSTILE)
def test_fold_feed_and_view_never_raise_on_hostile_numbers(ev):
    line = json.dumps(ev)  # emits NaN / Infinity, which json.loads accepts
    parsed = pv.parse_line(line)
    assert parsed is not None
    fold = pv.ProgressFold().feed(parsed, now=1.0)
    v = fold.view(now=2.0, elapsed=1.0)
    assert 0.0 <= v["factor"] <= 1.0
    assert v["percent"] is None or v["percent"] == v["percent"]  # never NaN
    assert fold.stage_index >= 0 and fold.stage_count >= 0


def test_nan_overall_does_not_jump_to_100_percent():
    fold = pv.ProgressFold()
    fold.feed({"event": "progress", "overall": 0.25}, now=0.0)
    fold.feed({"event": "progress", "overall": float("nan")}, now=1.0)
    assert fold.overall == 0.25


def test_filetail_buffer_is_bounded_without_newlines(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_bytes(b"x" * 5000)
    tail = pv.FileTail(str(p), max_bytes=100)
    for _ in range(60):
        tail.read_events()
    assert len(tail.buf) <= 4 * 100 + 100


def test_tail_of_an_oversized_record_never_becomes_an_event(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_bytes(b"x" * (5 << 20) + b'{"event":"done","exit_code":0}\n' + b'{"event":"progress","overall":0.5}\n')
    tail = pv.FileTail(str(p))
    got = []
    for _ in range(8):
        got += tail.read_events()
    assert [e["event"] for e in got] == ["progress"]


def test_oversized_record_is_dropped_across_reads_and_buffer_stays_bounded_every_tick(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_bytes(b"x" * 5000 + b'{"event":"done"}\n{"event":"progress"}\n')
    tail = pv.FileTail(str(p), max_bytes=100)
    got = []
    for _ in range(60):
        got += tail.read_events()
        assert len(tail.buf) <= 400
    assert [e["event"] for e in got] == ["progress"]


def test_large_integers_stay_exact():
    big = 9007199254740993  # 2**53 + 1: a float round-trip gives ...992
    fold = pv.ProgressFold().feed({"event": "error", "stage_index": big, "stage_count": big, "exit_code": big}, now=1.0)
    assert (fold.stage_index, fold.stage_count, fold.exit_code) == (big, big, big)
