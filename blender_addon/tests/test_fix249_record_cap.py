"""FYM-FIX249: a valid progress record over 4 MiB is shown; a line that never ends is still bounded and discarded."""

from __future__ import annotations

import json
import tracemalloc

from fymesher_blender import progress_view as pv

MIB = 1 << 20


def _record(note_bytes: int) -> bytes:
    ev = {"event": "progress", "stage": "uv.pack", "detail": {"note": "n" * note_bytes}}
    return json.dumps(ev).encode() + b"\n"


def test_6_mib_record_is_shown_with_stage_and_note_intact(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_bytes(_record(6 * MIB))
    tail = pv.FileTail(str(p))
    got = []
    for _ in range(8):
        got += tail.read_events()
    assert len(got) == 1
    assert got[0]["detail"]["note"] == "n" * (6 * MIB)
    assert pv.ProgressFold().feed(got[0], now=1.0).stage == "uv.pack"


def test_big_record_behind_short_ones_needs_only_two_reads(tmp_path):
    # live.Job.poll() reads twice when the process has ended: nothing may be left behind
    p = tmp_path / "s.jsonl"
    p.write_bytes(b'{"event":"start"}\n' + _record(6 * MIB) + b'{"event":"done","exit_code":0}\n')
    tail = pv.FileTail(str(p))
    got = tail.read_events() + tail.read_events()
    assert [e["event"] for e in got] == ["start", "progress", "done"]


def test_record_split_between_writes_is_completed(tmp_path):
    p = tmp_path / "s.jsonl"
    rec = _record(6 * MIB)
    p.write_bytes(rec[: 3 * MIB])
    tail = pv.FileTail(str(p))
    assert tail.read_events() == []
    with open(p, "ab") as fh:
        fh.write(rec[3 * MIB:])
    assert [e["event"] for e in tail.read_events()] == ["progress"]


def test_endless_line_is_discarded_and_reading_recovers_at_the_next_newline(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_bytes(b"{" * (pv.MAX_RECORD_BYTES + 2 * MIB))
    tail = pv.FileTail(str(p))
    for _ in range(8):
        assert tail.read_events() == []
        assert len(tail.buf) <= pv.MAX_RECORD_BYTES
    assert len(tail.buf) == 0
    with open(p, "ab") as fh:
        fh.write(b'{"event":"done"}\n{"event":"progress"}\n')
    got = []
    for _ in range(4):
        got += tail.read_events()
    assert [e["event"] for e in got] == ["progress"]


def test_memory_stays_bounded_on_a_6_mib_record(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_bytes(_record(6 * MIB))
    tracemalloc.start()
    try:
        tail = pv.FileTail(str(p))
        got = []
        for _ in range(8):
            got += tail.read_events()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"peak {peak / MIB:.1f} MiB")
    assert len(got) == 1 and len(tail.buf) == 0
    assert peak < 40 * MIB
