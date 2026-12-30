#!/usr/bin/env python3
"""FYM-STR6: run the declared mutants of scripts/mutants/mutants.json against the tests that must kill them.

    orch-res run heavy -- python3 scripts/mutants/run.py --out <dir>     all entries (the nightly command)
    python3 scripts/mutants/run.py --check                               only: does every `search` match once?
    ... --only C01,Q23                                                   a subset

Works in a throwaway `git worktree` of --rev (default HEAD: uncommitted edits are NOT tested) with its own cargo
target directory, both under the scratch directory and both removed at the end. Exit code: 0 only when every selected
entry is KILLED; 1 otherwise; 2 when the harness itself cannot work. See scripts/mutants/README.md. Stdlib only.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

MAX_MUTANTS = 40
MAX_SECONDS = 7200
STEP_SECONDS = 900      # one `cargo test` (build + run)
LEASE_WAIT = 1800       # wait for the machine-wide cargo lease
MIN_STEP = 60           # with less than this left of the total, nothing new starts

KILLED, SURVIVES, MISSING, ERROR, NOT_RUN = "KILLED", "SURVIVES", "KILLER-MISSING", "ERROR", "NOT-RUN"


class SiteError(Exception):
    """The `search` text does not identify exactly one place to change."""


class HarnessError(Exception):
    """The harness cannot vouch for anything any more (e.g. the tree could not be restored)."""


@dataclasses.dataclass
class Outcome:
    """One `cargo test` invocation."""
    rc: int
    stdout: str
    stderr: str
    seconds: float = 0.0


@dataclasses.dataclass
class Result:
    id: str
    verdict: str
    detail: str = ""
    seconds: float = 0.0            # the mutant's own cargo run
    baseline_seconds: float = 0.0   # the baseline run, on the first entry that needed it


# ------------------------------------------------------------------------------------------------ the list

def load_entries(path: Path) -> list[dict]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))["mutants"]
    seen = set()
    for e in entries:
        for key in ("id", "file", "search", "replace", "filter", "killer"):
            if not isinstance(e.get(key), str) or (key != "replace" and not e[key]):
                raise ValueError(f"{e.get('id', '?')}: `{key}` must be a non-empty string")
        cargo = e.get("cargo")
        if not isinstance(cargo, list) or not cargo or not all(isinstance(a, str) for a in cargo):
            raise ValueError(f"{e['id']}: `cargo` must be a list of cargo arguments")
        if "-p" not in cargo or "--workspace" in cargo:
            raise ValueError(f"{e['id']}: `cargo` must name one package with -p (never the whole workspace)")
        if e.get("killer_status", "written") not in ("written", "todo"):
            raise ValueError(f"{e['id']}: killer_status is `todo` or absent")
        if e["id"] in seen:
            raise ValueError(f"duplicate id {e['id']}")
        seen.add(e["id"])
    return entries


def apply_text(source: str, entry: dict) -> str:
    n = source.count(entry["search"])
    if n != 1:
        raise SiteError(f"`search` matches {n} times in {entry['file']} (must be exactly 1)")
    if entry["search"] == entry["replace"]:
        raise SiteError("`replace` equals `search`: the mutant changes nothing")
    return source.replace(entry["search"], entry["replace"], 1)


# ------------------------------------------------------------------------------------------------ the words

_RESULT = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed;", re.M)
# libtest's closing list of failed tests: the one directly above `test result:` (captured output sits higher up)
_FAILED = re.compile(r"^failures:\n((?:    .+\n)+)\ntest result:", re.M)


def parse(o: Outcome) -> tuple[str | None, int, list[str]]:
    """(why this run proves nothing | None, tests run, names of the failed tests)."""
    if o.rc == 75 or o.rc == 76:
        return f"no cargo lease (orch-res exit {o.rc})", 0, []
    if o.rc in (124, 137, -9):
        return f"timeout (exit {o.rc})", 0, []
    if "could not compile" in o.stderr:
        first = next((ln for ln in o.stderr.splitlines() if ln.startswith("error")), "")
        return f"compile error: {first}"[:200], 0, []
    counts = _RESULT.findall(o.stdout)
    if not counts:
        return f"no test result (exit {o.rc}: crash, abort or cargo failure)", 0, []
    passed = sum(int(p) for p, _ in counts)
    failed = sum(int(f) for _, f in counts)
    names = [ln.strip().removesuffix(" - should panic") for block in _FAILED.findall(o.stdout) for ln in block.splitlines()]
    if passed + failed == 0:
        return "zero tests run", 0, []
    if len(names) != failed:
        return f"{failed} failures counted but {len(names)} failed test names read", passed + failed, names
    if (o.rc == 0) != (failed == 0):
        return f"exit {o.rc} with {failed} failed tests", passed + failed, names
    return None, passed + failed, names


def not_rebuilt(entry: dict, o: Outcome) -> str | None:
    """A mutant cargo did not recompile would "survive" without ever having run."""
    parts = Path(entry["file"]).parts
    if parts[0] == "crates" and f"Compiling {parts[1]} v" not in o.stderr:
        return f"the mutated package {parts[1]} was not rebuilt"
    return None


def classify(entry: dict, baseline: Outcome, mutant: Outcome) -> Result:
    def result(verdict, detail):
        return Result(entry["id"], verdict, detail, seconds=mutant.seconds)

    why, _, names = parse(baseline)
    if why or names:
        return result(ERROR, "baseline: " + (why or f"fails without the mutant: {', '.join(names)}"))
    why, ran, names = parse(mutant)
    if why:
        return result(ERROR, why)
    why = not_rebuilt(entry, mutant)
    if why:
        return result(ERROR, why)
    hits = [n for n in names if entry["killer"] in n]
    if hits:
        return result(KILLED, ", ".join(hits))
    if names:
        return result(MISSING, f"failed, none named `{entry['killer']}`: {', '.join(names)}")
    return result(SURVIVES, f"{ran} tests green")


def exit_code(results: list[Result]) -> int:
    return 0 if results and all(r.verdict == KILLED for r in results) else 1


# ------------------------------------------------------------------------------------------------ the loop

def test_exists(tree: Path, name: str) -> bool:
    needle = re.compile(rf"\bfn {re.escape(name)}\s*\(")
    return any(needle.search(p.read_text(encoding="utf-8", errors="replace")) for p in (tree / "crates").rglob("*.rs"))


def write_report(out: Path, results: list[Result], wall: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    counts = {v: sum(r.verdict == v for r in results) for v in (KILLED, SURVIVES, MISSING, ERROR, NOT_RUN)}
    body = {"counts": counts, "wall_seconds": round(wall, 1), "entries": [dataclasses.asdict(r) for r in results]}
    (out / "report.json").write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")


def run_entries(entries: list[dict], tree: Path, cargo, out: Path, *, log=print, max_seconds=MAX_SECONDS, clock=time.monotonic) -> list[Result]:
    """`cargo(args, timeout, wait, log_name) -> Outcome` runs `cargo test --locked <args>` in `tree`.

    All baselines run first, on the unchanged tree (one build of it), then the mutants one by one."""
    start = clock()
    done: dict[str, Result] = {}
    over_cap = entries[MAX_MUTANTS:]
    selected = entries[:MAX_MUTANTS]

    def finish(r: Result):
        done[r.id] = r
        log(f"{r.id}\t{r.verdict}\t{r.seconds:.0f}s\t{r.detail}")
        write_report(out, [done[e["id"]] for e in entries if e["id"] in done], clock() - start)

    def step(args, name):
        """one bounded cargo run, or None when the total cap leaves no room for it (or cut it short)."""
        left = max_seconds - (clock() - start)
        if left < MIN_STEP:
            return None
        o = cargo(args, int(min(STEP_SECONDS, left)), int(min(LEASE_WAIT, left)), name)
        if left < STEP_SECONDS and o.rc in (75, 124, 137, -9):
            return None
        return o

    def cap_result(e):
        return Result(e["id"], NOT_RUN, f"total cap of {max_seconds} s reached")

    for e in over_cap:
        done[e["id"]] = Result(e["id"], NOT_RUN, f"over the cap of {MAX_MUTANTS} mutants per run")

    # which entries can run at all; no cargo for the others
    todo, normal = [], []
    for e in selected:
        try:
            apply_text((tree / e["file"]).read_text(encoding="utf-8"), e)
        except (SiteError, OSError) as err:
            finish(Result(e["id"], ERROR, str(err)))
            continue
        (todo if e.get("killer_status") == "todo" and not test_exists(tree, e["killer"]) else normal).append(e)

    baselines: dict[tuple, Outcome] = {}
    base_seconds: dict[str, float] = {}
    for e in normal:
        key = (*e["cargo"], e["filter"])
        if key in baselines:
            continue
        o = step(list(key), f"{e['id']}-baseline")
        if o is None:
            break
        baselines[key] = o
        base_seconds[e["id"]] = o.seconds
        log(f"{e['id']}\tbaseline\t{o.seconds:.0f}s\t{parse(o)[0] or f'{parse(o)[1]} tests, failed: {parse(o)[2]}'}")

    def mutated_run(e, args):
        path = tree / e["file"]
        original = path.read_bytes()
        try:
            path.write_bytes(apply_text(original.decode("utf-8"), e).encode("utf-8"))
            return step(args, f"{e['id']}-mutant")
        finally:
            path.write_bytes(original)

    for e in normal:
        base = baselines.get((*e["cargo"], e["filter"]))
        if base is None:
            finish(cap_result(e))
            continue
        why, _, names = parse(base)
        if why or names:    # no point in running the mutant
            r = classify(e, base, base)
        else:
            o = mutated_run(e, [*e["cargo"], e["filter"]])
            r = cap_result(e) if o is None else classify(e, base, o)
        r.baseline_seconds = base_seconds.get(e["id"], 0.0)
        finish(r)

    # the killer is not written yet: still prove the mutant applies and compiles, so it cannot rot unseen
    for e in todo:
        o = mutated_run(e, [*e["cargo"], "--no-run"])
        if o is None:
            finish(cap_result(e))
            continue
        why = f"exit {o.rc}" if o.rc else None
        if why:
            why = parse(o)[0] or why
        why = why or not_rebuilt(e, o)
        if why:
            finish(Result(e["id"], ERROR, why, seconds=o.seconds))
        else:
            finish(Result(e["id"], MISSING, f"killer `{e['killer']}` is still to be written (mutant compiles)", seconds=o.seconds))

    results = [done[e["id"]] for e in entries]
    write_report(out, results, clock() - start)
    return results


# ------------------------------------------------------------------------------------------------ the real world

def shared_target_dirs() -> list[Path]:
    """The target directories other people build into: the lanes' shared one and the landing gate's.

    FYMESHER_SHARED_TARGET_DIR / FYMESHER_MERGE_TARGET_DIR replace the defaults. CARGO_TARGET_DIR is not read: it names
    whatever the caller builds into, which in a private lane is not a shared directory."""
    volume = Path(os.environ.get("FYMESHER_TARGET_ROOT") or Path.home() / ".cache/orch-target")
    shared = os.environ.get("FYMESHER_SHARED_TARGET_DIR")
    merge = os.environ.get("FYMESHER_MERGE_TARGET_DIR")
    # the lanes' shared directory is documented in the home cache (project rules); the work volume name is refused too
    dirs = [shared] if shared else [Path.home() / ".cache/orch-target/fymesher-shared", volume / "fymesher-shared"]
    dirs.append(merge or volume / "fymesher-merge")
    return [Path(d).resolve() for d in dirs]


def check_target_dir(target: Path) -> None:
    """A mutant binary in a shared target directory would poison other people's builds."""
    resolved = Path(target).resolve()
    if any(resolved.is_relative_to(d) for d in shared_target_dirs()):
        sys.exit(f"mutants: refusing the shared cargo target directory {target}")


def kill_session(sid: int) -> None:
    """`timeout` moves cargo into its own process group, so kill by session."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        hit = False
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                if int(stat.read_text().rsplit(")", 1)[1].split()[3]) == sid:
                    os.kill(int(stat.parent.name), sig)
                    hit = True
            except (OSError, ValueError, IndexError):
                pass
        if not hit:
            return
        time.sleep(2)


def real_cargo(tree: Path, target: Path, logs: Path, orch_res: str):
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_TERM_COLOR="never")
    env["PATH"] = f"{Path.home()}/.cargo/bin:{env.get('PATH', '')}"

    def cargo(args, timeout, wait, name):
        logs.mkdir(parents=True, exist_ok=True)
        out, err = logs / f"{name}.stdout", logs / f"{name}.stderr"
        cmd = [orch_res, "run", "cargo", "-w", str(wait), "--", "timeout", "-k", "10", str(timeout), "cargo", "test", "--locked", *args]
        t0 = time.monotonic()
        with out.open("wb") as fo, err.open("wb") as fe:
            p = subprocess.Popen(cmd, cwd=tree, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, start_new_session=True)
            try:
                rc = p.wait(timeout=wait + timeout + 60)
            except subprocess.TimeoutExpired:
                rc = 137
            finally:
                if p.poll() is None:
                    kill_session(p.pid)
                    p.wait()
        return Outcome(rc, out.read_text(errors="replace"), err.read_text(errors="replace"), time.monotonic() - t0)

    return cargo


def git(cwd: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise HarnessError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def scratch_dir(arg: Path | None) -> Path:
    d = Path(arg or os.environ.get("TMPDIR") or Path.home() / ".cache/orch-tmp/fymesher-mutants").resolve()
    if d == Path("/tmp") or Path("/tmp") in d.parents:
        sys.exit("mutants: the scratch directory must be disk-backed, not /tmp (--scratch)")
    d.mkdir(parents=True, exist_ok=True)
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, default=HERE / "mutants.json", help="the declared mutants")
    ap.add_argument("--only", help="comma-separated ids")
    ap.add_argument("--check", action="store_true", help="only verify every `search` against this tree; no cargo")
    ap.add_argument("--rev", default="HEAD", help="what to mutate and test")
    ap.add_argument("--out", type=Path, help="report.json and cargo logs (default: under the scratch directory)")
    ap.add_argument("--scratch", type=Path, help="parent of the throwaway worktree and target (default: $TMPDIR)")
    ap.add_argument("--max-seconds", type=int, default=MAX_SECONDS, help=f"total cap, at most {MAX_SECONDS}")
    a = ap.parse_args(argv)

    try:
        entries = load_entries(a.list)
    except (OSError, ValueError, KeyError) as err:
        print(f"mutants: {a.list}: {err}", file=sys.stderr)
        return 2
    if a.only:
        ids = a.only.split(",")
        unknown = [i for i in ids if i not in {e["id"] for e in entries}]
        if unknown:
            print(f"mutants: unknown id(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        entries = [e for e in entries if e["id"] in ids]

    if a.check:
        bad = 0
        for e in entries:
            try:
                apply_text((REPO / e["file"]).read_text(encoding="utf-8"), e)
            except (SiteError, OSError) as err:
                bad += 1
                print(f"{e['id']}: {err}")
        print(f"{len(entries) - bad}/{len(entries)} entries match exactly once")
        return 1 if bad else 0

    orch_res = shutil.which("orch-res")
    if not orch_res:
        print("mutants: `orch-res` (the machine-wide cargo lease) is not on PATH", file=sys.stderr)
        return 2
    scratch = scratch_dir(a.scratch)
    work = Path(tempfile.mkdtemp(prefix="fym-mutants-", dir=scratch))
    tree, target = work / "tree", work / "target"
    out = (a.out or scratch / time.strftime("mutants-report-%Y%m%d-%H%M%S")).resolve()

    def stop(signum, _frame):
        raise KeyboardInterrupt(signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    t0 = time.monotonic()
    try:
        check_target_dir(target)
        git(REPO, "worktree", "add", "--detach", str(tree), a.rev)
        head = git(tree, "rev-parse", "--short", "HEAD").strip()
        print(f"mutants: {len(entries)} entries on {head}; report {out}", flush=True)
        results = run_entries(entries, tree, real_cargo(tree, target, out / "logs", orch_res), out,
                              log=lambda s: print(s, flush=True), max_seconds=min(a.max_seconds, MAX_SECONDS))
        if git(tree, "status", "--porcelain", "--untracked-files=no").strip():
            raise HarnessError("the throwaway tree is not clean after the run: verdicts are not trustworthy")
    except (HarnessError, OSError) as err:
        print(f"mutants: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"mutants: interrupted; partial report in {out}", file=sys.stderr)
        return 2
    finally:
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        if tree.exists():
            subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=REPO, capture_output=True)
        shutil.rmtree(work, ignore_errors=True)
    counts = {v: sum(r.verdict == v for r in results) for v in (KILLED, SURVIVES, MISSING, ERROR, NOT_RUN)}
    print("mutants: " + ", ".join(f"{n} {v}" for v, n in counts.items()) + f"; {time.monotonic() - t0:.0f} s; {out / 'report.json'}")
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
