#!/usr/bin/env python3
"""Regenerate the fact blocks of README.md from the code and from committed measurements.

README.md holds blocks between `<!-- facts:begin NAME -->` and `<!-- facts:end NAME -->`. This script owns their
text; everything outside the markers is hand-written prose.

  subcommands  parsed from `fymesher --help` and `fymesher <sub> --help` (the CLI binary)
  performance  rendered from the committed CSVs under docs/perf/ (`#` lines = provenance, printed under the table)
  tests        counted (not run) by `cargo test --locked -- --list` per default workspace member and
               `python -m pytest --collect-only -q`; every count is validated before it is used (see below)

Usage:
  refresh_facts.py --write    rewrite the blocks in README.md
  refresh_facts.py --check    exit 0 when README.md is up to date; 1 (+ unified diff) when a block is stale;
                              2 when a marker is missing, duplicated, unknown or out of order
  --readme PATH               another README (tests)
  --dump-facts FILE           also write the collected CLI + test facts as JSON
  --facts FILE                use CLI + test facts from such a JSON instead of collecting them (tests)
Exit 3: the facts could not be collected or do not validate; the README is then left untouched. Causes: no CLI or
cargo, a failing cargo / pytest run, a listing that does not validate (no `Running` / `Doc-tests` header recognised;
the test binaries differ from what `cargo metadata` says the default members build; a binary's count differs from
libtest's own `N tests, M benchmarks` summary or the summary is missing; total 0; pytest's node ids differ from its
`N tests collected` footer, or the footer reports skips / errors), or a docs/perf CSV row without a peak or with a
`ratio` that contradicts its peaks.

CLI: $FYMESHER_BIN when set (printed as "using FYMESHER_BIN, freshness not checked"); otherwise the `executable` that
`cargo build --locked --release -p fymesher-cli --message-format=json` reports, i.e. always a build of the checked-out
sources (a no-op when it is current). A binary lying in target/release or on PATH is never picked by itself.
cargo runs with CARGO_TERM_COLOR=never (and ANSI escapes are stripped anyway); all output is decoded as UTF-8.
Python for pytest: $FYMESHER_PYTHON, <repo>/.venv/bin/python, else the interpreter running this script.
Newlines: the README's own style (LF or CRLF) is kept by --write and expected by --check.
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BLOCKS = ("subcommands", "performance", "tests")
BEGIN = re.compile(r"^<!-- facts:begin ([A-Za-z0-9_-]+) -->$")
END = re.compile(r"^<!-- facts:end ([A-Za-z0-9_-]+) -->$")
OPTION = re.compile(r"^ {2,6}(?:(-[A-Za-z0-9]), )?(--[A-Za-z0-9][A-Za-z0-9-]*)")
SKIP_FLAGS = {"--help", "--version"}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CARGO_ENV = {"CARGO_TERM_COLOR": "never", "NO_COLOR": "1"}
LIB_KINDS = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}


class MarkerError(Exception):
    pass


class CollectError(Exception):
    """Facts not collectable or not valid: exit 3, README untouched."""


# ---------------------------------------------------------------------------------------------- collection

def find_cli() -> str:
    """$FYMESHER_BIN, else the release CLI built from the checked-out sources (never a binary found lying around)."""
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit:
        if not Path(explicit).is_file():
            raise CollectError(f"FYMESHER_BIN={explicit} does not exist")
        print(f"refresh_facts: using FYMESHER_BIN, freshness not checked ({explicit})", file=sys.stderr)
        return explicit
    cmd = ["cargo", "build", "--locked", "--release", "-p", "fymesher-cli", "--message-format=json"]
    r = _run(cmd, env=CARGO_ENV)
    if r.returncode != 0:
        raise CollectError(f"`{' '.join(cmd)}` exited {r.returncode}:\n{r.stderr[-2000:]}")
    exes = set()
    for ln in r.stdout.splitlines():
        if not ln.startswith("{"):
            continue
        msg = json.loads(ln)
        if msg.get("reason") == "compiler-artifact" and msg.get("executable") and \
                msg.get("target", {}).get("name") == "fymesher":
            exes.add(msg["executable"])
    if len(exes) != 1 or not Path(next(iter(exes))).is_file():
        raise CollectError(f"`{' '.join(cmd)}` reported {len(exes)} fymesher executables ({sorted(exes)}), expected 1")
    return exes.pop()


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    # PY_COLORS=0: pytest prefers PY_COLORS (CI sets 1) over NO_COLOR
    env = dict(os.environ, COLUMNS="10000", NO_COLOR="1", PY_COLORS="0")
    env.pop("PYTEST_ADDOPTS", None)
    # conftest.py moves tests in or out of the default selection on this variable: the README counts are the ones
    # without it (merge gate and CI write them that way), whatever the caller has exported.
    env.pop("FYMESHER_FACTS", None)
    env.update(kw.pop("env", {}))
    try:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", env=env, **kw)
    except OSError as e:
        raise CollectError(f"cannot run {cmd[0]}: {e}") from e
    except UnicodeDecodeError as e:
        raise CollectError(f"`{' '.join(cmd)}` printed output that is not UTF-8: {e}") from e


def _section(lines: list[str], title: str) -> list[str]:
    out, on = [], False
    for ln in lines:
        if ln == title:
            on = True
            continue
        if on and ln and not ln.startswith(" "):
            break
        if on:
            out.append(ln)
    return out


def collect_cli(cli: str) -> dict:
    top = _run([cli, "--help"])
    if top.returncode != 0:
        raise CollectError(f"`fymesher --help` exited {top.returncode}: {top.stderr.strip()}")
    lines = top.stdout.splitlines()
    names = [ln.split()[0] for ln in _section(lines, "Commands:") if ln.strip()]
    names = [n for n in names if n != "help"]
    if not names:
        raise CollectError("`fymesher --help` lists no subcommands")
    intro = []
    for ln in lines:  # the paragraphs before "Usage:"
        if ln.startswith("Usage:"):
            break
        intro.append(ln)
    version = _run([cli, "--version"]).stdout.strip()
    subs = []
    for name in names:
        r = _run([cli, name, "--help"])
        if r.returncode != 0:
            raise CollectError(f"`fymesher {name} --help` exited {r.returncode}")
        sl = r.stdout.splitlines()
        usage = next((ln[len("Usage: "):] for ln in sl if ln.startswith("Usage: ")), "")
        flags = []
        for ln in _section(sl, "Options:"):
            m = OPTION.match(ln)
            if m and m.group(2) not in SKIP_FLAGS:
                flags.append(f"{m.group(1)}/{m.group(2)}" if m.group(1) else m.group(2))
        required = re.findall(r"(--[A-Za-z0-9-]+) <", usage)
        subs.append({"name": name, "about": sl[0].strip() if sl else "", "usage": usage,
                     "flags": flags, "required": required})
    return {"intro": " ".join(p.strip() for p in intro if p.strip()), "version": version, "subcommands": subs}


def _workspace() -> "OrderedDict[tuple[str, str], str]":
    """What `cargo test` over the default workspace members must list: {(test binary, target label): crate}.

    Binary = the target's crate name (`-` -> `_`), as in the test executable's file name; label = `unit <src>` for
    lib / bin targets (cargo's "Running unittests <src>"), `<src>` for tests / examples / benches, `doc-tests` for a
    library with doctests (cargo's "Doc-tests <crate>").
    """
    r = _run(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], env=CARGO_ENV)
    if r.returncode != 0:
        raise CollectError(f"cargo metadata exited {r.returncode}: {r.stderr.strip()[-400:]}")
    meta = json.loads(r.stdout)
    ids = meta.get("workspace_default_members") or meta["workspace_members"]
    expected: "OrderedDict[tuple[str, str], str]" = OrderedDict()
    for p in sorted((p for p in meta["packages"] if p["id"] in ids), key=lambda p: p["name"]):
        root = Path(p["manifest_path"]).parent
        for t in p["targets"]:
            kinds = set(t["kind"])
            binary = t["name"].replace("-", "_")
            src = Path(os.path.relpath(t["src_path"], root)).as_posix()
            if t.get("test", False):
                unit = bool(kinds & (LIB_KINDS | {"bin"}))
                expected[(binary, ("unit " if unit else "") + src)] = p["name"]
            if t.get("doctest", False) and kinds & LIB_KINDS:
                expected[(binary, "doc-tests")] = p["name"]
    if not expected:
        raise CollectError("cargo metadata lists no test targets in the default workspace members")
    return expected


RUNNING = re.compile(r"^Running (unittests )?(\S+) \((.+)\)$")
DOCTESTS = re.compile(r"^Doc-tests (\S+)$")
SUMMARY = re.compile(r"^(\d+) tests?, (\d+) benchmarks?$")


def parse_cargo_list(text: str, expected: dict) -> "OrderedDict[tuple[str, str], int]":
    """{(binary, label): number of tests} from `cargo test -- --list` output (cargo's stderr merged in).

    Validated, or CollectError: every block needs a recognised header and libtest's summary line, whose test count
    must equal the listed tests; the set of blocks must equal `expected` (from cargo metadata), each exactly once.
    """
    counts: "OrderedDict[tuple[str, str], int]" = OrderedDict()
    closed: set = set()
    cur = None

    def close_check(where: str) -> None:
        if cur is not None and cur not in closed:
            raise CollectError(f"cargo test --list: no libtest summary ('N tests, M benchmarks') for {cur[1]} "
                               f"({cur[0]}) before {where}: output truncated or its format changed")

    for ln in text.splitlines():
        s = ANSI.sub("", ln).strip()
        m, d = RUNNING.match(s), DOCTESTS.match(s)
        if m or d:
            close_check(f"'{s}'")
            if m:
                binary = re.sub(r"-[0-9a-f]{16}$", "", Path(m.group(3)).name).replace("-", "_")
                cur = (binary, ("unit " if m.group(1) else "") + m.group(2))
            else:
                cur = (d.group(1).replace("-", "_"), "doc-tests")
            if cur in counts:
                raise CollectError(f"cargo test --list: {cur[1]} ({cur[0]}) is listed twice")
            counts[cur] = 0
            continue
        sm = SUMMARY.match(s)
        if sm:
            if cur is None or cur in closed:
                raise CollectError(f"cargo test --list: summary line '{s}' without a `Running` / `Doc-tests` header "
                                   "before it: a header was not recognised")
            if int(sm.group(1)) != counts[cur]:
                raise CollectError(f"cargo test --list: {cur[1]} ({cur[0]}) lists {counts[cur]} tests but libtest's "
                                   f"summary says '{s}'")
            closed.add(cur)
            continue
        if s.endswith(": test"):
            if cur is None or cur in closed:
                raise CollectError(f"cargo test --list: test line '{s}' outside a `Running` / `Doc-tests` block")
            counts[cur] += 1
    close_check("the end of the output")
    if not counts:
        raise CollectError("cargo test --list: no `Running` / `Doc-tests` header recognised (format changed?)")
    missing = [k for k in expected if k not in counts]
    extra = [k for k in counts if k not in expected]
    if missing or extra:
        fmt = lambda ks: ", ".join(f"{label} ({b})" for b, label in ks) or "none"  # noqa: E731
        raise CollectError(f"cargo test --list does not match cargo metadata's default members: missing {fmt(missing)}; "
                           f"unexpected {fmt(extra)}")
    return counts


def _cargo_list(ignored: bool, expected: dict) -> "OrderedDict[tuple[str, str], int]":
    """Validated {(binary, label): count} from one `cargo test --locked -- --list` over the default members."""
    cmd = ["cargo", "test", "--locked", "--", "--list"] + (["--ignored"] if ignored else [])
    env = dict(os.environ, **CARGO_ENV)
    try:  # one merged stream keeps cargo's "Running" lines (stderr) in order with the listings (stdout)
        r = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           encoding="utf-8", env=env)
    except OSError as e:
        raise CollectError(f"cannot run cargo: {e}") from e
    except UnicodeDecodeError as e:
        raise CollectError(f"`{' '.join(cmd)}` printed output that is not UTF-8: {e}") from e
    if r.returncode != 0:
        raise CollectError(f"`{' '.join(cmd)}` exited {r.returncode}:\n{r.stdout[-2000:]}")
    return parse_cargo_list(r.stdout, expected)


def collect_cargo() -> list[dict]:
    expected = _workspace()
    tests, ign = _cargo_list(False, expected), _cargo_list(True, expected)
    if sum(tests.values()) == 0:
        raise CollectError("cargo test --list lists 0 tests in total")
    over = [k for k in tests if ign[k] > tests[k]]
    if over:
        raise CollectError(f"cargo test --list --ignored lists more tests than --list for {over}")
    rows = [{"crate": expected[k], "target": k[1], "tests": n, "ignored": ign[k]} for k, n in tests.items()]
    rows.sort(key=lambda r: (r["crate"], r["target"]))
    return rows


def _python() -> str:
    env = os.environ.get("FYMESHER_PYTHON")
    if env:
        return env
    venv = REPO / ".venv/bin/python"
    return str(venv) if venv.exists() else sys.executable


PYTEST_FOOTER = re.compile(r"^(\d+)(?:/(\d+))? tests? collected(?: \((\d+) deselected\))?(.*?) in [0-9.]+s(?: \(.*\))?$")


def parse_pytest(stdout: str) -> dict:
    """{"files": {file: n}, "collected": n, "deselected": n} from `pytest --collect-only -q`, validated against
    pytest's own footer ("N tests collected", "N/M tests collected (D deselected)"), or CollectError."""
    lines = [ANSI.sub("", ln) for ln in stdout.splitlines() if ln.strip()]
    files: "OrderedDict[str, int]" = OrderedDict()
    for ln in lines:
        if "::" in ln and not ln.startswith(" "):
            f = ln.split("::", 1)[0]
            files[f] = files.get(f, 0) + 1
    footer = lines[-1].strip() if lines else ""
    m = PYTEST_FOOTER.match(footer)
    if not m:
        raise CollectError(f"pytest --collect-only: last line '{footer}' is not a 'N tests collected' footer "
                           "(output truncated or its format changed)")
    if m.group(4).strip():
        raise CollectError(f"pytest --collect-only reports '{m.group(4).strip(', ')}': the environment is incomplete "
                           "(bindings / dev requirements missing?), so the counts would be wrong")
    collected, listed = int(m.group(1)), sum(files.values())
    deselected = int(m.group(3) or 0)
    if listed != collected:
        raise CollectError(f"pytest --collect-only lists {listed} node ids but its footer says '{footer}'")
    if m.group(2) is not None and int(m.group(2)) != collected + deselected:
        raise CollectError(f"pytest --collect-only footer '{footer}' does not add up")
    if collected == 0:
        raise CollectError("pytest --collect-only collects 0 tests")
    return {"files": dict(sorted(files.items())), "collected": collected, "deselected": deselected}


def collect_pytest() -> dict:
    r = _run([_python(), "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
             env={"FYM_PUBLIC_COLLECTION": "1"})
    if r.returncode != 0:
        raise CollectError(f"pytest --collect-only exited {r.returncode}:\n{(r.stdout + r.stderr)[-2000:]}")
    return parse_pytest(r.stdout)


def collect_facts() -> dict:
    return {"cli": collect_cli(find_cli()), "cargo": collect_cargo(), "pytest": collect_pytest()}


# ---------------------------------------------------------------------------------------------- rendering

def _cell(s: str) -> str:
    """Help text as literal Markdown table text: `<out>` must not become an HTML tag, `|` not a column."""
    return s.replace("\\", "\\\\").replace("<", "\\<").replace("|", "\\|")


def _first_sentence(s: str) -> str:
    m = re.search(r"\. (?=[A-Z])", s)
    return s[: m.start() + 1] if m else s


def render_subcommands(facts: dict) -> str:
    cli = facts["cli"]
    out = [f"From `fymesher --help` ({cli['version']}):", "", f"> {_cell(cli['intro'])}", "",
           "| command | what it does | key flags |", "|---|---|---|"]
    for s in cli["subcommands"]:
        usage = s["usage"]
        pos = " ".join(re.findall(r"<[A-Z0-9_]+>(?=\s|$)", re.sub(r"--[A-Za-z0-9-]+ <[A-Z0-9_]+>", "", usage)))
        cmd = f"`{s['name']} {pos}`" if pos else f"`{s['name']}`"
        req = set(s["required"])
        flags = []
        for f in sorted(s["flags"], key=lambda f: (f.split("/")[-1] not in req)):
            long = f.split("/")[-1]
            flags.append(f"`{f}`" + (" (required)" if long in req else ""))
        out.append(f"| {cmd} | {_cell(_first_sentence(s['about']))} | {', '.join(flags) or '-'} |")
    out += ["", "Generated from the CLI's own help text; `fymesher <command> --help` has every flag, `docs/API.md` the details."]
    return "\n".join(out)


def _read_perf(path: Path) -> tuple[list[tuple[str, str]], list[dict]]:
    meta, body = [], []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            k, _, v = ln[1:].strip().partition(":")
            meta.append((k.strip(), v.strip()))
        elif ln.strip():
            body.append(ln)
    return meta, list(csv.DictReader(body))


def _mb(row: dict) -> tuple[float, bool] | None:
    """(MB, exact): exact when it comes from `peak_kb`; a `peak_mb` value is quantised to whole MB."""
    if row.get("peak_kb"):
        return int(row["peak_kb"]) / 1024, True
    if row.get("peak_mb"):
        return float(row["peak_mb"]), False
    return None


def _ratio_ok(ratio: str, b: tuple[float, bool], a: tuple[float, bool]) -> bool:
    """A recorded after/before ratio agrees with the peaks: within its own rounding of a/b for kB peaks; for MB peaks
    (whole MB, truncated or rounded by the measuring tool) within the range the +-1 MB quantisation allows."""
    r, (bm, bx), (am, ax) = float(ratio), b, a
    dec = len(ratio.partition(".")[2])
    tol = 0.5 * 10 ** -dec + 1e-9
    if bx and ax:
        return abs(r - am / bm) <= tol
    lo, hi = max(am - 1, 0) / (bm + 1), (am + 1) / max(bm - 1, 1e-9)
    return lo - tol <= r <= hi + tol


def render_performance(perf_dir: Path) -> str:
    files = sorted(p for p in perf_dir.glob("*.csv") if not p.name.endswith("_identity.csv"))
    if not files:
        return "No committed measurements under `docs/perf/`."
    out = []
    for path in files:
        meta, rows = _read_perf(path)
        md = dict(meta)
        pairs: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
        for r in rows:
            arms = pairs.setdefault((r["mesh"], r["stage"]), {})
            if r["arm"] not in ("x0", "xn"):
                raise CollectError(f"docs/perf/{path.name}: {r['mesh']} / {r['stage']}: unknown arm '{r['arm']}' "
                                   "(x0 = before, xn = after)")
            if r["arm"] in arms:
                raise CollectError(f"docs/perf/{path.name}: {r['mesh']} / {r['stage']}: duplicate {r['arm']} row")
            arms[r["arm"]] = r
        out += [f"**{md.get('title', path.stem)}** (`docs/perf/{path.name}`)", "",
                "| mesh | stage | before MB | after MB | after/before | before wall | after wall | exit codes |",
                "|---|---|---:|---:|---:|---:|---:|---|"]
        for (mesh, stage), arms in pairs.items():
            b, a = arms.get("x0", {}), arms.get("xn", {})
            bp, ap = _mb(b), _mb(a)
            for arm, peak in (("x0", bp), ("xn", ap)):
                if peak is None:
                    raise CollectError(f"docs/perf/{path.name}: {mesh} / {stage}: the {arm} row is missing or has "
                                       "no peak (peak_kb or peak_mb)")
            if bp[0] <= 0:
                raise CollectError(f"docs/perf/{path.name}: {mesh} / {stage}: the x0 peak is not positive")
            ratio = a.get("ratio") or ""
            try:
                if ratio and not _ratio_ok(ratio, bp, ap):
                    raise CollectError(f"docs/perf/{path.name}: {mesh} / {stage}: ratio column {ratio} contradicts "
                                       f"the peaks ({ap[0]:g} / {bp[0]:g} = {ap[0] / bp[0]:.3f})")
            except ValueError:
                raise CollectError(f"docs/perf/{path.name}: {mesh} / {stage}: ratio column '{ratio}' is not a number")
            ratio = f"{float(ratio or ap[0] / bp[0]):.2f}"
            rcs = "/".join(x.get("rc", "") or "?" for x in (b, a))
            out.append(f"| {mesh} | {stage} | {bp[0]:.0f} | {ap[0]:.0f} | {ratio} | {b.get('wall') or '-'} | "
                       f"{a.get('wall') or '-'} | {rcs} |")
        out.append("")
        for k, v in meta:
            if k != "title":
                out.append(f"- {k}: {v}")
        ident = path.with_name(path.stem + "_identity.csv")
        if ident.exists():
            res = [ln.rsplit(",", 1)[-1] for ln in ident.read_text(encoding="utf-8").splitlines()
                   if ln.strip() and not ln.startswith("#")]
            same = sum(1 for x in res if x == "same")
            out.append(f"- identity (`docs/perf/{ident.name}`): {same} of {len(res)} output comparisons same, "
                       f"{len(res) - same} differ")
        out.append("")
    out.append("MB = MiB: a `peak_kb` column is printed as kB / 1024 rounded to whole MB; a `peak_mb` column is printed "
               "as recorded (its `units` line says how it was derived). after/before = a `ratio` column when present "
               "(cross-checked against the peaks), else computed from the peaks. before = x0, after = xn. A number "
               "without a CSV here is not a claim.")
    return "\n".join(out)


def render_tests(facts: dict) -> str:
    cargo, py = facts["cargo"], facts["pytest"]
    total = sum(r["tests"] for r in cargo)
    ign = sum(r["ignored"] for r in cargo)
    crates = sorted({r["crate"] for r in cargo})
    out = [f"Counted, not run: `cargo test --locked -- --list` over the default workspace members "
           f"({', '.join(crates)}) lists **{total} tests** ({ign} of them `#[ignore]`d, run with `-- --ignored`); "
           f"`python -m pytest --collect-only -q` collects **{py['collected']} tests** "
           f"({py['deselected']} deselected by default without the benchmark cache).", "",
           "| suite | target | tests | ignored |", "|---|---|---:|---:|"]
    for r in cargo:
        if r["tests"] or r["ignored"]:
            out.append(f"| cargo {r['crate']} | {r['target']} | {r['tests']} | {r['ignored']} |")
    for f, n in py["files"].items():
        out.append(f"| pytest | {f} | {n} | - |")
    return "\n".join(out)


def render_all(facts: dict, perf_dir: Path) -> dict:
    return {"subcommands": render_subcommands(facts), "performance": render_performance(perf_dir),
            "tests": render_tests(facts)}


# ---------------------------------------------------------------------------------------------- README splice

def splice(text: str, blocks: dict) -> str:
    lines = text.split("\n")
    out, seen, i = [], [], 0
    while i < len(lines):
        m = BEGIN.match(lines[i])
        if END.match(lines[i]):
            raise MarkerError(f"line {i + 1}: end marker without a begin marker")
        if not m:
            out.append(lines[i])
            i += 1
            continue
        name = m.group(1)
        if name not in blocks:
            raise MarkerError(f"line {i + 1}: unknown block '{name}' (known: {', '.join(BLOCKS)})")
        if name in seen:
            raise MarkerError(f"line {i + 1}: block '{name}' appears twice")
        j = i + 1
        while j < len(lines) and not END.match(lines[j]):
            if BEGIN.match(lines[j]):
                raise MarkerError(f"block '{name}' (line {i + 1}) has no '<!-- facts:end {name} -->' before the "
                                  f"next begin marker (line {j + 1})")
            j += 1
        if j == len(lines) or END.match(lines[j]).group(1) != name:
            raise MarkerError(f"line {i + 1}: block '{name}' has no matching '<!-- facts:end {name} -->'")
        out += [lines[i], "", blocks[name], "", lines[j]]
        seen.append(name)
        i = j + 1
    missing = [b for b in BLOCKS if b not in seen]
    if missing:
        raise MarkerError("missing block(s): " + ", ".join(f"<!-- facts:begin {b} -->" for b in missing))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--readme", type=Path, default=REPO / "README.md")
    ap.add_argument("--perf-dir", type=Path, default=REPO / "docs/perf")
    ap.add_argument("--facts", type=Path, help="read CLI + test facts from this JSON instead of collecting them")
    ap.add_argument("--dump-facts", type=Path, help="write the collected CLI + test facts here")
    a = ap.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):  # a non-UTF-8 locale must not turn a diff into a traceback
        stream.reconfigure(errors="backslashreplace")
    with open(a.readme, encoding="utf-8", newline="") as f:
        raw = f.read()
    crlf = raw.count("\r\n") * 2 > raw.count("\n")  # the file's newline style (majority), kept by --write
    text = raw.replace("\r\n", "\n")
    try:  # validate the markers before the (slow) collection
        splice(text, {b: "" for b in BLOCKS})
    except MarkerError as e:
        print(f"refresh_facts: {a.readme}: {e}", file=sys.stderr)
        return 2
    try:
        facts = json.loads(a.facts.read_text(encoding="utf-8")) if a.facts else collect_facts()
    except CollectError as e:
        print(f"refresh_facts: cannot collect facts: {e}", file=sys.stderr)
        return 3
    if a.dump_facts:
        a.dump_facts.write_text(json.dumps(facts, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    try:
        new = splice(text, render_all(facts, a.perf_dir))
    except CollectError as e:
        print(f"refresh_facts: cannot collect facts: {e}", file=sys.stderr)
        return 3
    new_raw = new.replace("\n", "\r\n") if crlf else new
    if a.write:
        if new_raw != raw:
            with open(a.readme, "w", encoding="utf-8", newline="") as f:
                f.write(new_raw)
            print(f"refresh_facts: {a.readme} updated")
        else:
            print(f"refresh_facts: {a.readme} already up to date")
        return 0
    if new_raw == raw:
        print(f"refresh_facts: {a.readme} is up to date")
        return 0
    if new == text:
        print(f"refresh_facts: {a.readme}: only the line endings differ (mixed LF / CRLF)")
    sys.stdout.writelines(difflib.unified_diff(text.splitlines(True), new.splitlines(True),
                                               "README.md (committed)", "README.md (regenerated)"))
    print(f"\nrefresh_facts: {a.readme} is stale: run `python3 scripts/docs/refresh_facts.py --write` and commit it",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
