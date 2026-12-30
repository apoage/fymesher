"""scripts/docs/refresh_facts.py (FYM-T22, T22r): README facts are generated, and `--check` fails on a stale README.

One real collection (CLI help, `cargo test -- --list`, `pytest --collect-only`) runs per module, through `--check
--dump-facts`; the mutation tests reuse those facts with `--facts`, so they are cheap and see exactly the same input.
Three more real collections pin the environments that broke T22: CI's CARGO_TERM_COLOR=always, the C locale, and a
stale CLI binary lying in an old lookup location. The parser-validation tests replay synthetic `cargo test -- --list` /
`pytest --collect-only` output through fake `cargo` / Python executables: a listing that does not validate must exit 3
and leave the README untouched, never become a confident number.

The tests that need a real collection skip (with the reason) when cargo, a built CLI or a complete .venv is missing;
CI's no-skip guard keeps CI honest.

FYM-KL2m / KL2mv: without FYMESHER_FACTS every test here that uses the `facts` fixture is deselected by default (the
fixture would run cargo: conftest.py marks them `factsreal`). With FYMESHER_FACTS=<facts.json> (what the merge gate
and CI dump from their `refresh_facts.py --check` anyway) the fixture reuses the file, and only the three tests that
collect for real in their own right stay opt-in.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/docs/refresh_facts.py"
MID_CSV = "m1_mid_devbox_20261204.csv"
REAL_CARGO = shutil.which("cargo")


def _missing_venv() -> str | None:
    for mod in ("fymesher", "jax"):
        if importlib.util.find_spec(mod) is None:
            return (f"this Python cannot import `{mod}` (incomplete .venv: `pytest --collect-only` would report skips "
                    "or errors, so the test counts cannot be collected)")
    return None


def _missing_toolchain() -> str | None:
    """What a REAL collection needs: cargo, a built CLI and a complete .venv."""
    if REAL_CARGO is None:
        return "cargo is not on PATH"
    try:
        from fymesher_mcp import tools
        tools._bin()
    except Exception as e:  # noqa: BLE001 - any failure here means "no CLI built"
        return f"no fymesher CLI is built ({e})"
    return _missing_venv()


MISSING = _missing_toolchain()
needs_toolchain = pytest.mark.skipif(
    MISSING is not None, reason=f"README facts need cargo, a built CLI and a complete .venv: {MISSING}")

# FYM-KL2mw: with FYMESHER_FACTS=<json> the `facts` fixture runs no cargo and needs no built CLI (FYMESHER_BIN or the
# file is all it reads), so the tests that only feed `--facts` must not skip when cargo is off PATH: they skip only
# for an incomplete .venv. What still needs cargo keeps MISSING: the 3 REAL_COLLECTION tests and the fake-cargo
# parser tests (`cargo metadata` for the listing's expected test binaries).
FACTS_PRECOLLECTED = bool(os.environ.get("FYMESHER_FACTS"))
MISSING_FOR_FACTS = _missing_venv() if FACTS_PRECOLLECTED else MISSING
needs_facts = pytest.mark.skipif(
    MISSING_FOR_FACTS is not None,
    reason=("README facts need a facts.json that reproduces the committed README" if FACTS_PRECOLLECTED
            else f"README facts need cargo, a built CLI and a complete .venv: {MISSING}"))
needs_cargo = pytest.mark.skipif(  # `cargo metadata`: the fake-cargo parser tests; cheap, but cargo must be installed
    REAL_CARGO is None or _missing_venv() is not None, reason="README facts need cargo on PATH (cargo metadata)")


def _load():
    spec = importlib.util.spec_from_file_location("refresh_facts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(*args: str, env: dict | None = None, drop: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    e = dict(os.environ, FYMESHER_PYTHON=os.environ.get("FYMESHER_PYTHON", sys.executable))
    e.update(env or {})
    for k in drop:
        e.pop(k, None)
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=REPO, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=e)


@pytest.fixture(scope="module")
def facts(tmp_path_factory) -> Path:
    """`--check` on the committed README with freshly collected facts; the facts are kept for the other tests.

    FYMESHER_FACTS=<json> (FYM-KL2mv): reuse a facts file the caller already collected (`refresh_facts.py --write
    --dump-facts <json>`, which the merge gate and CI run anyway) instead of collecting again. The 44 tests below that
    only feed `--facts <file>` then run without cargo at all; without the variable they collect for real and are
    deselected by default (conftest.py marks them `factsreal`). The file must reproduce the committed README: a stale
    one fails here, not silently in the tests."""
    pre = os.environ.get("FYMESHER_FACTS")
    if pre:
        if MISSING_FOR_FACTS:
            pytest.skip(f"README facts need a complete .venv: {MISSING_FOR_FACTS}")
        out = tmp_path_factory.mktemp("facts") / "facts.json"
        r = _run("--check", "--facts", pre)
        assert r.returncode == 0, f"FYMESHER_FACTS={pre} does not reproduce the committed README:\n{r.stdout}\n{r.stderr}"
        out.write_bytes(Path(pre).read_bytes())
        return out
    if MISSING:
        pytest.skip(f"README facts need cargo, a built CLI and a complete .venv: {MISSING}")
    out = tmp_path_factory.mktemp("facts") / "facts.json"
    r = _run("--check", "--dump-facts", str(out))
    assert r.returncode == 0, f"README.md is stale or the facts cannot be collected:\n{r.stdout}\n{r.stderr}"
    return out


@pytest.fixture()
def readme(tmp_path) -> Path:
    p = tmp_path / "README.md"
    p.write_bytes((REPO / "README.md").read_bytes())
    return p


def _same_facts(a: Path, b: Path) -> None:
    assert json.loads(a.read_text(encoding="utf-8")) == json.loads(b.read_text(encoding="utf-8"))


def test_check_passes_on_committed_readme(facts):
    assert facts.exists()
    r = _run("--check", "--facts", str(facts))
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("block", ["subcommands", "performance", "tests"])
def test_edited_fact_line_fails_check(facts, readme, block):
    text = readme.read_text(encoding="utf-8")
    begin, end = f"<!-- facts:begin {block} -->", f"<!-- facts:end {block} -->"
    i, j = text.index(begin), text.index(end)
    body = text[i:j]
    row = next(ln for ln in body.splitlines() if ln.startswith("| ") and not ln.startswith("| command")
               and not ln.startswith("| mesh") and not ln.startswith("| suite"))
    edited = row.replace(" |", " (edited) |", 1)
    readme.write_text(text[:i] + body.replace(row, edited, 1) + text[j:], encoding="utf-8")
    r = _run("--check", "--facts", str(facts), "--readme", str(readme))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "-" + edited in r.stdout and "+" + row in r.stdout, r.stdout  # a unified diff naming the line
    assert "stale" in r.stderr


def test_edited_prose_outside_markers_passes_check(facts, readme):
    readme.write_text(readme.read_text(encoding="utf-8").replace("## Quickstart", "## Quickstart (edited)", 1),
                      encoding="utf-8")
    assert _run("--check", "--facts", str(facts), "--readme", str(readme)).returncode == 0


@pytest.mark.parametrize("marker", ["<!-- facts:begin tests -->", "<!-- facts:end performance -->",
                                    "<!-- facts:begin subcommands -->", "<!-- facts:end tests -->"])
def test_missing_marker_exits_2(facts, readme, marker):
    text = readme.read_text(encoding="utf-8")
    assert marker in text
    readme.write_text(text.replace(marker + "\n", "", 1), encoding="utf-8")
    for mode in ("--check", "--write"):
        r = _run(mode, "--facts", str(facts), "--readme", str(readme))
        assert r.returncode == 2, (mode, r.stdout, r.stderr)
        assert "facts:" in r.stderr
    assert marker not in readme.read_text(encoding="utf-8")  # --write did not touch it


def test_whole_block_removed_exits_2(facts, readme):
    text = readme.read_text(encoding="utf-8")
    i = text.index("<!-- facts:begin performance -->")
    j = text.index("<!-- facts:end performance -->") + len("<!-- facts:end performance -->\n")
    readme.write_text(text[:i] + text[j:], encoding="utf-8")
    r = _run("--check", "--facts", str(facts), "--readme", str(readme))
    assert r.returncode == 2 and "missing block(s): <!-- facts:begin performance -->" in r.stderr, r.stderr


def test_duplicate_or_unknown_marker_exits_2(facts, readme):
    text = readme.read_text(encoding="utf-8")
    readme.write_text(text + "\n<!-- facts:begin tests -->\n<!-- facts:end tests -->\n", encoding="utf-8")
    assert _run("--check", "--facts", str(facts), "--readme", str(readme)).returncode == 2
    readme.write_text(text + "\n<!-- facts:begin nope -->\n<!-- facts:end nope -->\n", encoding="utf-8")
    assert _run("--check", "--facts", str(facts), "--readme", str(readme)).returncode == 2


def test_write_repairs_a_stale_readme(facts, readme):
    good = readme.read_bytes()
    readme.write_text(good.decode().replace("| `info", "| `infox", 1), encoding="utf-8")
    assert _run("--write", "--facts", str(facts), "--readme", str(readme)).returncode == 0
    assert readme.read_bytes() == good


def test_render_is_deterministic(facts, readme):
    """Same facts -> same bytes, twice in a row and across two processes."""
    mod = _load()
    f = json.loads(facts.read_text(encoding="utf-8"))
    a = mod.render_all(f, REPO / "docs/perf")
    b = mod.render_all(json.loads(facts.read_text(encoding="utf-8")), REPO / "docs/perf")
    assert a == b
    _run("--write", "--facts", str(facts), "--readme", str(readme))
    first = readme.read_bytes()
    _run("--write", "--facts", str(facts), "--readme", str(readme))
    assert readme.read_bytes() == first == (REPO / "README.md").read_bytes()


def _perf_copy(tmp_path: Path) -> Path:
    perf = tmp_path / "perf"
    perf.mkdir()
    for p in (REPO / "docs/perf").glob("*.csv"):
        (perf / p.name).write_bytes(p.read_bytes())
    return perf


def test_perf_numbers_come_from_the_csv(facts, readme, tmp_path):
    """A perf CSV edit changes the rendered table: the README cannot carry a number the CSV does not."""
    perf = _perf_copy(tmp_path)
    mid = perf / MID_CSV
    mid.write_text(mid.read_text(encoding="utf-8").replace("box,clean,xn,0,445,,0.606", "box,clean,xn,0,446,,0.606"),
                   encoding="utf-8")
    r = _run("--check", "--facts", str(facts), "--readme", str(readme), "--perf-dir", str(perf))
    assert r.returncode == 1 and "| box | clean | 735 | 446 |" in r.stdout, r.stdout


@pytest.mark.parametrize("old,new,why", [
    ("box,clean,xn,0,445,,0.606", "box,clean,xn,0,445,,0.706", "ratio"),   # ratio column contradicts the peaks
    ("box,clean,xn,0,445,,0.606", "box,clean,xn,0,,,0.606", "no peak"),     # after arm without a peak
    ("ico,info,x0,0,305,,", "ico,info,x0,0,,,", "no peak"),                 # before arm without a peak
    ("ico,info,x0,0,305,,\n", "", "no peak"),                               # before arm missing entirely
    ("ico,info,x0,0,305,,\n", "ico,info,x0,0,305,,\nico,info,x0,0,306,,\n", "duplicate x0"),  # T22r S2: last row won
    ("ico,info,x0,0,305,,\n", "ico,info,x0,0,305,,\nico,info,x1,0,306,,\n", "unknown arm"),   # T22r S2: was ignored
])
def test_inconsistent_perf_csv_exits_3(facts, readme, tmp_path, old, new, why):
    perf = _perf_copy(tmp_path)
    mid = perf / MID_CSV
    text = mid.read_text(encoding="utf-8")
    assert old in text
    mid.write_text(text.replace(old, new, 1), encoding="utf-8")
    before = readme.read_bytes()
    for mode in ("--check", "--write"):
        r = _run(mode, "--facts", str(facts), "--readme", str(readme), "--perf-dir", str(perf))
        assert r.returncode == 3, (mode, r.stdout, r.stderr)
        assert MID_CSV in r.stderr and why in r.stderr and "Traceback" not in r.stderr, r.stderr
    assert readme.read_bytes() == before


def test_crlf_readme_keeps_its_newlines(facts, readme):
    """--write preserves a CRLF README's newline style (no whole-file LF rewrite); --check accepts a current one."""
    good = readme.read_bytes()
    assert b"\r\n" not in good
    crlf = good.replace(b"\n", b"\r\n")
    readme.write_bytes(crlf)
    assert _run("--check", "--facts", str(facts), "--readme", str(readme)).returncode == 0
    assert _run("--write", "--facts", str(facts), "--readme", str(readme)).returncode == 0
    assert readme.read_bytes() == crlf  # untouched
    readme.write_bytes(crlf.replace(b"| `info", b"| `infox", 1))
    assert _run("--check", "--facts", str(facts), "--readme", str(readme)).returncode == 1
    assert _run("--write", "--facts", str(facts), "--readme", str(readme)).returncode == 0
    assert readme.read_bytes() == crlf  # repaired, and still CRLF everywhere


# ---------------------------------------------------------------------------------------------- real collections

REAL_COLLECTION = pytest.mark.factsreal  # FYM-KL2mv: collects for real even when FYMESHER_FACTS is set


@REAL_COLLECTION
@needs_toolchain
def test_collection_under_ci_color(facts, tmp_path):
    """CI sets CARGO_TERM_COLOR=always: cargo's `Running` lines then carry ANSI escapes. Same facts as without."""
    out = tmp_path / "facts.json"
    r = _run("--check", "--dump-facts", str(out), env={"CARGO_TERM_COLOR": "always"})
    assert r.returncode == 0, r.stdout + r.stderr
    _same_facts(out, facts)


@REAL_COLLECTION
@needs_toolchain
def test_collection_under_c_locale(facts, tmp_path):
    """No UTF-8 locale and no Python UTF-8 mode: the help text's non-ASCII characters still decode as UTF-8."""
    out = tmp_path / "facts.json"
    r = _run("--check", "--dump-facts", str(out),
             env={"LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
             drop=("PYTHONIOENCODING", "LC_CTYPE"))
    assert r.returncode == 0, r.stdout + r.stderr
    _same_facts(out, facts)


STALE_CLI = """#!/bin/sh
case "$1" in
  --version) echo "fymesher 0.0.0-stale" ;;
  *) printf 'A stale build.\\n\\nUsage: fymesher <COMMAND>\\n\\nCommands:\\n  stale  An old command\\n\\nOptions:\\n  -h, --help  Print help\\n' ;;
esac
"""


@REAL_COLLECTION
@needs_toolchain
def test_stale_binary_in_old_lookup_places_is_ignored(facts, tmp_path):
    """Without FYMESHER_BIN the CLI comes from `cargo build --release` (HEAD), never from a binary lying in
    <repo>/target/release or on PATH: a stale one there must not make a stale README pass (or a fresh one fail)."""
    meta = json.loads(subprocess.run([REAL_CARGO, "metadata", "--no-deps", "--format-version", "1", "--locked"],
                                     cwd=REPO, capture_output=True, text=True, check=True).stdout)
    planted = []
    on_path = tmp_path / "bin"
    on_path.mkdir()
    (on_path / "fymesher").write_text(STALE_CLI, encoding="utf-8")
    planted.append(on_path / "fymesher")
    in_tree = REPO / "target/release/fymesher"
    made_dirs = []
    # <repo>/target is cargo's own output only when it is the target dir; never overwrite a real build
    if Path(meta["target_directory"]).resolve() != (REPO / "target").resolve() and not in_tree.exists():
        for d in (REPO / "target", REPO / "target/release"):
            if not d.exists():
                d.mkdir()
                made_dirs.append(d)
        in_tree.write_text(STALE_CLI, encoding="utf-8")
        planted.append(in_tree)
    for p in planted:
        p.chmod(0o755)
    try:
        out = tmp_path / "facts.json"
        r = _run("--check", "--dump-facts", str(out), drop=("FYMESHER_BIN",),
                 env={"PATH": f"{on_path}{os.pathsep}{os.environ['PATH']}"})
    finally:
        if in_tree in planted:
            in_tree.unlink()
        for d in reversed(made_dirs):
            d.rmdir()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "stale" not in json.dumps(json.loads(out.read_text(encoding="utf-8"))["cli"])


# ---------------------------------------------------------------------------------------------- parser validation

def _targets() -> dict:
    """{(test binary, target label): crate} from `cargo metadata` (what `cargo test` must list)."""
    return _load()._workspace()


def _counts(facts: Path, targets: dict) -> tuple[dict, dict]:
    rows = {(r["crate"], r["target"]): r for r in json.loads(facts.read_text(encoding="utf-8"))["cargo"]}
    tests = {k: rows[(c, k[1])]["tests"] for k, c in targets.items()}
    ign = {k: rows[(c, k[1])]["ignored"] for k, c in targets.items()}
    return tests, ign


def _listing(counts: dict, color: bool = False) -> list[str]:
    """`cargo test --locked -- --list` output, one block per target (cargo's stderr merged in, as the script runs it)."""
    word = (lambda w: f"\x1b[1m\x1b[92m{w:>12}\x1b[0m") if color else (lambda w: f"{w:>12}")
    out = [word("Compiling") + " fymesher-core v0.0.1 (/src/crates/fymesher-core)",
           word("Finished") + " `test` profile [optimized + debuginfo] target(s) in 0.10s"]
    for (binary, label), n in counts.items():
        if label == "doc-tests":
            out.append(word("Doc-tests") + f" {binary}")
        else:
            unit = label.startswith("unit ")
            src = label[len("unit "):] if unit else label
            out.append(word("Running") + f" {'unittests ' if unit else ''}{src} "
                       f"(/t/debug/build/x/0123456789abcdef/out/{binary}-0123456789abcdef)")
        out += [f"tests::case_{i}: test" for i in range(n)]
        out += ([""] if n else []) + [f"{n} test{'' if n == 1 else 's'}, 0 benchmarks"]
    return out


def _pytest_listing(facts: Path) -> list[str]:
    py = json.loads(facts.read_text(encoding="utf-8"))["pytest"]
    out = [f"{f}::test_{i}" for f, n in py["files"].items() for i in range(n)]
    n, d = py["collected"], py["deselected"]
    return out + ["", f"{n}/{n + d} tests collected ({d} deselected) in 0.50s" if d else f"{n} tests collected in 0.50s"]


def _drop_one_test(lines):
    i = next(i for i, ln in enumerate(lines) if ln.endswith(": test"))
    return lines[:i] + lines[i + 1:]


def _block_bounds(lines, k=0):
    starts = [i for i, ln in enumerate(lines) if "Running" in ln or "Doc-tests" in ln]
    return starts[k], (starts[k + 1] if k + 1 < len(starts) else len(lines))


def _drop_block(lines):
    a, b = _block_bounds(lines, 0)
    return lines[:a] + lines[b:]


def _dup_block(lines):
    a, b = _block_bounds(lines, 0)
    return lines[:b] + lines[a:b] + lines[b:]


def _extra_block(lines):
    return lines + ["     Running tests/ghost.rs (/t/debug/deps/ghost-0123456789abcdef)", "ghost::a: test", "",
                    "1 test, 0 benchmarks"]


def _truncate(lines):
    return lines[:-1]  # the last binary's summary line is gone (output cut short)


def _hyperlinked_headers(lines):  # an escape the stripper does not know: no header is recognised
    return [ln.replace("Running", "\x1b]8;;file:///x\x1b\\Running\x1b]8;;\x1b\\")
            .replace("Doc-tests", "\x1b]8;;file:///x\x1b\\Doc-tests\x1b]8;;\x1b\\") for ln in lines]


def _summary_format_drift(lines):
    return [ln.replace(" tests, 0 benchmarks", " tests listed").replace(" test, 0 benchmarks", " test listed")
            for ln in lines]


def _only_finished(lines):
    return lines[:2]


CARGO_MUTATIONS = {  # name: (mutation, the message of the check that must catch it)
    "count_differs_from_libtest_summary": (_drop_one_test, "but libtest's summary says"),
    "target_missing": (_drop_block, "does not match cargo metadata's default members: missing"),
    "target_duplicated": (_dup_block, "is listed twice"),
    "unknown_target": (_extra_block, "unexpected tests/ghost.rs (ghost)"),
    "truncated": (_truncate, "no libtest summary"),
    "no_header_recognised": (_hyperlinked_headers, "a `Running` / `Doc-tests`"),  # header or block
    "summary_format_drift": (_summary_format_drift, "no libtest summary"),
    "no_listing_at_all": (_only_finished, "no `Running` / `Doc-tests` header recognised"),
}

def _footer(fn):
    return lambda ls: ls[:-1] + [fn(ls[-1])]


def _footer_plus_one(f):  # one more test than listed, footer self-consistent
    return re.sub(r"^(\d+)(?:/(\d+))?", lambda m: f"{int(m.group(1)) + 1}" + (f"/{int(m.group(2)) + 1}" if m.group(2)
                                                                             else ""), f)


PYTEST_MUTATIONS = {  # name: (mutation, the message of the check that must catch it)
    "footer_count_differs": (_footer(_footer_plus_one), "node ids but its footer says"),
    "footer_missing": (lambda ls: ls[:-2], "is not a 'N tests collected' footer"),
    "footer_reports_errors": (_footer(lambda f: f.replace(" in 0.50s", ", 2 errors in 0.50s")), "reports '2 errors'"),
    "footer_reports_skips": (_footer(lambda f: f.replace(" in 0.50s", ", 1 skipped in 0.50s")), "reports '1 skipped'"),
    "deselected_inconsistent": (_footer(lambda f: re.sub(r"^(\d+)(/\d+)?",
                                                         lambda m: f"{m.group(1)}/{int(m.group(1)) + 7}", f)),
                                "does not add up"),
    "nothing_collected": (lambda ls: ["", "0 tests collected in 0.50s"], "collects 0 tests"),
}


@pytest.fixture(scope="module")
def fake_env(facts, tmp_path_factory):
    """Fake `cargo` (replays a listing for `cargo test`, real cargo otherwise) and a fake pytest Python."""
    d = tmp_path_factory.mktemp("fake")
    (d / "bin").mkdir()
    cargo = d / "bin/cargo"
    cargo.write_text(f"#!{sys.executable}\n" + """import os, sys
a = sys.argv[1:]
if a[:1] == ["test"]:
    if os.environ.get("CARGO_TERM_COLOR") != "never":  # the script must ask cargo for plain text
        sys.exit("fake cargo: CARGO_TERM_COLOR is not 'never'")
    with open(os.environ["FAKE_LIST_IGN" if "--ignored" in a else "FAKE_LIST"], encoding="utf-8") as f:
        sys.stdout.write(f.read())
    sys.exit(0)
os.execv(os.environ["REAL_CARGO"], [os.environ["REAL_CARGO"]] + a)
""", encoding="utf-8")
    py = d / "bin/python"
    py.write_text(f"#!{sys.executable}\n" + """import os, sys
with open(os.environ["FAKE_PYTEST"], encoding="utf-8") as f:
    sys.stdout.write(f.read())
""", encoding="utf-8")
    cargo.chmod(0o755)
    py.chmod(0o755)
    targets = _targets()
    tests, ign = _counts(facts, targets)
    # the CLI the real collection used: FYMESHER_BIN, else the HEAD release build
    cli = os.environ.get("FYMESHER_BIN") or _load().find_cli()
    return {"dir": d, "tests": tests, "ign": ign, "cli": cli,
            "env": {"PATH": f"{d / 'bin'}{os.pathsep}{os.environ['PATH']}", "REAL_CARGO": REAL_CARGO,
                    "FYMESHER_BIN": cli, "FYMESHER_PYTHON": str(py)}}


def _fake_run(fake_env, readme, mode, cargo_lines, ign_lines, pytest_lines, extra_env=None):
    d = fake_env["dir"]
    files = {"FAKE_LIST": cargo_lines, "FAKE_LIST_IGN": ign_lines, "FAKE_PYTEST": pytest_lines}
    env = dict(fake_env["env"], **(extra_env or {}))
    for k, lines in files.items():
        (d / k).write_text("\n".join(lines) + "\n", encoding="utf-8")
        env[k] = str(d / k)
    return _run(mode, "--readme", str(readme), env=env)


@needs_cargo  # `cargo metadata` (fake cargo execv's the real one for everything but `test`)
@pytest.mark.parametrize("color", [False, True])
def test_valid_synthetic_listing_reproduces_the_readme(fake_env, facts, readme, color):
    """Control for the mutation tests below: the synthetic listings, valid, give exactly the committed README
    (colored ones too: escapes are stripped), cargo is asked for CARGO_TERM_COLOR=never even under CI's
    CARGO_TERM_COLOR=always, and an explicit FYMESHER_BIN is announced as unchecked."""
    r = _fake_run(fake_env, readme, "--check", _listing(fake_env["tests"], color), _listing(fake_env["ign"], color),
                  _pytest_listing(facts), extra_env={"CARGO_TERM_COLOR": "always"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "using FYMESHER_BIN, freshness not checked" in r.stderr


@needs_cargo  # `cargo metadata` (fake cargo execv's the real one for everything but `test`)
@pytest.mark.parametrize("name", sorted(CARGO_MUTATIONS))
@pytest.mark.parametrize("which", ["tests", "ignored"])
def test_unvalidated_cargo_listing_exits_3(fake_env, facts, readme, name, which):
    mutate, msg = CARGO_MUTATIONS[name]
    good, ign = _listing(fake_env["tests"]), _listing(fake_env["ign"])
    if which == "tests":
        good = mutate(good)
    else:
        if name == "count_differs_from_libtest_summary" and not any(ln.endswith(": test") for ln in ign):
            pytest.fail("no #[ignore]d test to drop: adjust the fixture")
        ign = mutate(ign)
    before = readme.read_bytes()
    for mode in ("--check", "--write"):
        r = _fake_run(fake_env, readme, mode, good, ign, _pytest_listing(facts))
        assert r.returncode == 3, (mode, r.stdout, r.stderr)
        assert "cannot collect facts" in r.stderr and msg in r.stderr and "Traceback" not in r.stderr, r.stderr
    assert readme.read_bytes() == before


@needs_cargo  # `cargo metadata` (fake cargo execv's the real one for everything but `test`)
@pytest.mark.parametrize("name", sorted(PYTEST_MUTATIONS))
def test_unvalidated_pytest_collection_exits_3(fake_env, facts, readme, name):
    mutate, msg = PYTEST_MUTATIONS[name]
    lines = mutate(_pytest_listing(facts))
    before = readme.read_bytes()
    for mode in ("--check", "--write"):
        r = _fake_run(fake_env, readme, mode, _listing(fake_env["tests"]), _listing(fake_env["ign"]), lines)
        assert r.returncode == 3, (mode, lines[-1], r.stdout, r.stderr)
        assert "cannot collect facts" in r.stderr and msg in r.stderr and "Traceback" not in r.stderr, r.stderr
    assert readme.read_bytes() == before


# ---------------------------------------------------------------------------------------------- PY_COLORS (FYM-T41)

def test_run_forces_plain_pytest_output_even_with_py_colors(monkeypatch):
    """PY_COLORS=1 (CI) beats NO_COLOR in pytest: the child process must still be told not to colour."""
    monkeypatch.setenv("PY_COLORS", "1")
    r = _load()._run([sys.executable, "-c", "import os; print(os.environ.get('PY_COLORS'))"])
    assert r.stdout.strip() == "0", r.stdout


def test_parse_pytest_strips_ansi_colour():
    """A coloured `--collect-only -q` listing (colour on in spite of the env) parses to the same facts."""
    plain = "a/test_x.py::test_one\na/test_x.py::test_two\n\n2 tests collected in 0.01s\n"
    coloured = ("\x1b[32ma/test_x.py::test_one\x1b[0m\n\x1b[32ma/test_x.py::test_two\x1b[0m\n\n"
                "\x1b[1m2 tests collected in 0.01s\x1b[0m\n")
    mod = _load()
    assert mod.parse_pytest(coloured) == mod.parse_pytest(plain)


# ---------------------------------------------------------------------------------------------- the factsreal marker (FYM-KL2mv)

FILE = Path(__file__).resolve().relative_to(REPO).as_posix()
REAL_COLLECTION_TESTS = {  # collect for real whatever the `facts` fixture does: opt-in always
    "test_collection_under_ci_color", "test_collection_under_c_locale",
    "test_stale_binary_in_old_lookup_places_is_ignored",
}


def _collected(facts_env) -> dict:
    """`{"marked": node ids with the factsreal marker, "unmarked": without}` in this file, from two inner
    `pytest --collect-only` runs (nothing runs: no cargo, no collection). `facts_env` sets FYMESHER_FACTS or not."""
    env = dict(os.environ)
    env.pop("FYMESHER_FACTS", None)
    if facts_env:
        env["FYMESHER_FACTS"] = str(facts_env)  # only the variable's presence matters at collection time
    out = {}
    for key, mode in (("marked", "factsreal"), ("unmarked", "not factsreal")):
        r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                            "-m", mode, FILE], cwd=REPO, capture_output=True, text=True, env=env, timeout=300)
        assert r.returncode == 0, r.stdout + r.stderr
        out[key] = {ln[len(FILE + "::"):] for ln in r.stdout.splitlines() if ln.startswith(FILE + "::")}
    return out


def test_without_facts_file_every_facts_test_is_opt_in():
    """No FYMESHER_FACTS: the `facts` fixture would run cargo, so every test that uses it is marked `factsreal`
    (KL2m), and so is the guard that needs the file (KL2mw). Only the two PY_COLORS tests and the two KL2mv marker
    tests stay in the default run."""
    r = _collected(facts_env=None)
    assert len(r["marked"]) == 49, sorted(r["marked"])  # 48 facts tests + test_with_facts_file_cargo_free_tests_do_not_skip
    assert {i.split("[")[0] for i in r["unmarked"]} == {
        "test_run_forces_plain_pytest_output_even_with_py_colors", "test_parse_pytest_strips_ansi_colour",
        "test_without_facts_file_every_facts_test_is_opt_in", "test_with_facts_file_only_the_real_collections_stay_opt_in"}


def test_with_facts_file_only_the_real_collections_stay_opt_in(tmp_path):
    """FYMESHER_FACTS set: the fixture reuses the file, so the tests that only feed `--facts` are unmarked and run in
    the default gate; the three that collect for real keep the marker (it is on the test, not the fixture)."""
    r = _collected(facts_env=tmp_path / "facts.json")
    assert r["marked"] == REAL_COLLECTION_TESTS, sorted(r["marked"])
    assert len(r["unmarked"]) == 50, sorted(r["unmarked"])  # 45 `--facts`-only + 2 PY_COLORS + 2 KL2mv marker tests + 1 KL2mw guard


CARGO_FREE_TESTS = {  # with FYMESHER_FACTS set these need no cargo and no built CLI: they must never skip for that
    "test_check_passes_on_committed_readme", "test_edited_fact_line_fails_check",
    "test_edited_prose_outside_markers_passes_check", "test_missing_marker_exits_2", "test_whole_block_removed_exits_2",
    "test_duplicate_or_unknown_marker_exits_2", "test_write_repairs_a_stale_readme", "test_render_is_deterministic",
    "test_perf_numbers_come_from_the_csv", "test_inconsistent_perf_csv_exits_3", "test_crlf_readme_keeps_its_newlines",
}
MAY_SKIP_WITHOUT_CARGO = {  # need `cargo metadata` (fake cargo execv's the real one) or a real collection
    "test_valid_synthetic_listing_reproduces_the_readme", "test_unvalidated_cargo_listing_exits_3",
    "test_unvalidated_pytest_collection_exits_3",
} | REAL_COLLECTION_TESTS


def _outcomes_without_cargo(facts_file) -> dict:
    """{test name: outcome} of THIS file from one inner pytest run with no `cargo` on PATH and FYMESHER_FACTS=facts_file
    (the gate's configuration on a machine without cargo). Nothing is collected for real: the file is the fixture's."""
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PATH"] = os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if "cargo" not in p.lower()) \
        or "/usr/bin:/bin"
    env["FYMESHER_FACTS"] = str(facts_file)
    env["CARGO_FREE_OUTER"] = "1"  # the inner run must not run this test again (it would recurse)
    env.pop("CARGO_TARGET_DIR", None)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", FILE,
                        "-k", "not test_with_facts_file_cargo_free_tests_do_not_skip"],
                       cwd=REPO, capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    out = {}
    for ln in r.stdout.splitlines():
        m = re.match(r"^(PASSED|SKIPPED|FAILED|ERROR) \S*?(?:%s)::(\w+)" % re.escape(FILE), ln)
        if m:
            out.setdefault(m.group(2), m.group(1))
    return out


@pytest.mark.needs_facts_file
def test_with_facts_file_cargo_free_tests_do_not_skip():
    """FYM-KL2mw: with FYMESHER_FACTS=<json> the fixture runs no cargo, so the tests that only feed `--facts` / the
    README / the CSVs must RUN (pass) when cargo is off PATH. KL2mv skipped all 45 there: `needs_toolchain` and the
    fixture's guard still demanded cargo. The fake-cargo parser tests (`cargo metadata`) and the 3 REAL_COLLECTION
    tests may skip; nothing may fail. Runs this file once more in an inner pytest with no `cargo` on PATH.

    Takes no `facts` fixture on purpose: a mutant that makes that fixture skip would skip this test too and survive.
    `needs_facts_file` (conftest.py) keeps it opt-in like the `facts` tests when the variable is unset."""
    if os.environ.get("CARGO_FREE_OUTER"):
        pytest.skip("inner run of test_with_facts_file_cargo_free_tests_do_not_skip")
    facts_file = os.environ.get("FYMESHER_FACTS")
    if not facts_file:  # only reachable through an explicit `-m factsreal` (conftest.py deselects it otherwise)
        pytest.skip("FYMESHER_FACTS is not set")
    out = _outcomes_without_cargo(facts_file)
    assert out, "no outcomes parsed"
    not_passed = sorted(n for n in CARGO_FREE_TESTS if out.get(n) != "PASSED")
    assert not not_passed, {n: out.get(n) for n in not_passed}
    assert {n for n, o in out.items() if o != "PASSED"} <= MAY_SKIP_WITHOUT_CARGO, {n: o for n, o in out.items() if o != "PASSED"}
