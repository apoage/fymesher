#!/usr/bin/env python3
"""Tests for scripts/docs/build_status_index.py and the docs/STATUS.md layout (FYM-D9; stdlib unittest)."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("build_status_index", HERE / "build_status_index.py")
bsi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bsi)

STATUS_MAX_LINES = 250


def _frag(d: Path, fid: str, date: str, title: str = "t", body: str = "## x\n") -> None:
    (d / f"{fid}.md").write_text(f"<!-- status-fragment: id={fid}; date={date}; title={title} -->\n{body}", encoding="utf-8")


class TestStatusIndex(unittest.TestCase):
    def test_committed_index_is_current(self) -> None:
        self.assertEqual(bsi.main(["--check"]), 0, "run python3 scripts/docs/build_status_index.py")

    def test_newest_first_then_id(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            _frag(d, "FYM-B", "2026-12-10")
            _frag(d, "FYM-A", "2026-12-10")
            _frag(d, "FYM-C", "2026-12-14")
            (d / "INDEX.md").write_text("ignored", encoding="utf-8")
            ids = [r["id"] for r in bsi.collect(d)]
        self.assertEqual(ids, ["FYM-C", "FYM-A", "FYM-B"])

    def test_malformed_fragments_are_refused(self) -> None:
        cases = {
            "no marker": lambda d: (d / "FYM-X.md").write_text("## FYM-X\n", encoding="utf-8"),
            "id differs from file": lambda d: (d / "FYM-X.md").write_text(
                "<!-- status-fragment: id=FYM-Y; date=2026-12-14; title=t -->\n", encoding="utf-8"),
            "bad date": lambda d: _frag(d, "FYM-X", "2026-13-40"),
            "empty title": lambda d: _frag(d, "FYM-X", "2026-12-14", title=" "),
        }
        for name, make in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as t:
                d = Path(t)
                make(d)
                with self.assertRaises(bsi.FragmentError):
                    bsi.collect(d)

    def test_render_lists_every_fragment_and_escapes_pipes(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            _frag(d, "FYM-A", "2026-12-10", title="a | b")
            text = bsi.render(bsi.collect(d))
        self.assertIn("| 2026-12-10 | [FYM-A](FYM-A.md) | a \\| b |", text)
        self.assertIn("1 fragments.", text)

    def test_every_real_fragment_parses(self) -> None:
        rows = bsi.collect()
        self.assertGreaterEqual(len(rows), 50)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))


class TestStatusLayout(unittest.TestCase):
    def test_status_is_short(self) -> None:
        n = len((REPO / "docs/STATUS.md").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(n, STATUS_MAX_LINES, "docs/STATUS.md says what main does today; history goes to docs/status/")

    def test_status_states_the_fragment_rule(self) -> None:
        text = (REPO / "docs/STATUS.md").read_text(encoding="utf-8")
        for phrase in ("docs/status/<LANE-ID>.md", "never edits"):
            self.assertTrue(phrase in text, f"docs/STATUS.md must state the fragment rule ({phrase!r} missing)")


if __name__ == "__main__":
    unittest.main()
