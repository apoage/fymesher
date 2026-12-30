"""scripts/docs/catalogue.py: the committed catalogue validates, docs/CATALOGUE.md is its current rendering, rendering is
byte-deterministic, and broken catalogues are refused (exit 1, nothing written). Standard library only; no skips."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/docs/catalogue.py"
JSON = REPO / "docs/CATALOGUE.json"
MD = REPO / "docs/CATALOGUE.md"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=REPO)


def test_committed_catalogue_checks():
    r = run("--check")
    assert r.returncode == 0, r.stderr
    assert "120 rows" in r.stdout


def test_render_is_deterministic_and_matches_committed(tmp_path):
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    assert run("--render", "--markdown", str(a)).returncode == 0
    assert run("--render", "--markdown", str(b)).returncode == 0
    assert a.read_bytes() == b.read_bytes() == MD.read_bytes()


def test_stats_counts_add_up():
    r = run("--stats")
    assert r.returncode == 0, r.stderr
    lines = dict(line.split(": ", 1) for line in r.stdout.strip().splitlines())
    total = int(lines["total"])
    for key in ("status", "family", "verified"):
        assert sum(int(part.rsplit(" ", 1)[1]) for part in lines[key].split(", ")) == total


def test_check_fails_on_stale_markdown(tmp_path):
    stale = tmp_path / "CATALOGUE.md"
    stale.write_text(MD.read_text(encoding="utf-8").replace("| implemented |", "| candidate |", 1), encoding="utf-8")
    r = run("--check", "--markdown", str(stale))
    assert r.returncode == 1 and "stale" in r.stderr


def _mutate(data: dict, case: str) -> None:
    rows = data["rows"]
    if case == "missing_field":
        del rows[3]["problem_class"]
    elif case == "bad_status":
        rows[5]["status"] = "done"
    elif case == "duplicate_id":
        rows[7]["id"] = rows[6]["id"]
    elif case == "bad_url":
        rows[0]["paper_url"] = "https:///abs/1234.5678"
    elif case == "implemented_without_cite":
        row = next(r for r in rows if r["status"] == "implemented")
        row["module"] = None
        row["notes"] = "implemented somewhere"
    elif case == "unsorted":
        rows[0], rows[1] = rows[1], rows[0]
    elif case == "cite_missing_file":  # L12a: a cited file must exist
        rows[2]["notes"] = "partial: crates/fymesher-core/src/no_such_file.rs:10 x()"
    elif case == "cite_out_of_range":  # L12a: a cited line must be inside the file
        rows[2]["notes"] = "partial: crates/fymesher-core/src/lib.rs:999999 x()"
    elif case == "repo_anchor":  # L12a: a #fragment on a repo path is not checked by anything: refused
        rows[0]["bench"] = "docs/PAPERS.md#14"
    else:
        raise AssertionError(case)


EXPECT = {
    "missing_field": "missing field(s) problem_class",
    "bad_status": "'status' = 'done' not in",
    "duplicate_id": "duplicate id",
    "bad_url": "'paper_url' not a valid http(s) URL",
    "implemented_without_cite": "'implemented' needs a 'module' or a file:line cite",
    "unsorted": "not sorted by id",
    "cite_missing_file": "cites a file that does not exist: crates/fymesher-core/src/no_such_file.rs",
    "cite_out_of_range": "cites line 999999 of crates/fymesher-core/src/lib.rs",
    "repo_anchor": "'bench' a repo path cannot carry a #fragment",
}


@pytest.mark.parametrize("case", sorted(EXPECT))
def test_broken_schema_is_refused(tmp_path, case):
    data = json.loads(JSON.read_text(encoding="utf-8"))
    _mutate(data, case)
    bad = tmp_path / "CATALOGUE.json"
    bad.write_text(json.dumps(data, indent=1), encoding="utf-8")
    out = tmp_path / "CATALOGUE.md"
    r = run("--check", "--catalogue", str(bad), "--markdown", str(MD))
    assert r.returncode == 1
    assert EXPECT[case] in r.stderr, r.stderr
    r = run("--render", "--catalogue", str(bad), "--markdown", str(out))
    assert r.returncode == 1 and not out.exists()


def test_non_canonical_layout_is_refused_and_format_fixes_it(tmp_path):
    cat = tmp_path / "CATALOGUE.json"
    cat.write_text(json.dumps(json.loads(JSON.read_text(encoding="utf-8")), indent=1), encoding="utf-8")
    r = run("--check", "--catalogue", str(cat))
    assert r.returncode == 1 and "canonical layout" in r.stderr
    assert run("--format", "--catalogue", str(cat)).returncode == 0
    assert cat.read_bytes() == JSON.read_bytes()
    shutil.copy(MD, tmp_path / "md")
    assert run("--check", "--catalogue", str(cat), "--markdown", str(tmp_path / "md")).returncode == 0
