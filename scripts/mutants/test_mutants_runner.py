"""FYM-STR6: tests of the mutation runner itself (scripts/mutants/run.py). Fake outcomes only: no cargo, no git."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fym_mutants_run", HERE / "run.py")
m = importlib.util.module_from_spec(_spec)
sys.modules["fym_mutants_run"] = m
_spec.loader.exec_module(m)

COMPILING = "   Compiling fymesher-core v0.1.0 (/x/crates/fymesher-core)\n"


def libtest(passed=(), failed=(), ignored=0, noise=""):
    """stdout of one libtest binary."""
    out = [f"\nrunning {len(passed) + len(failed) + ignored} tests"]
    out += [f"test {n} ... ok" for n in passed]
    out += [f"test {n} ... FAILED" for n in failed]
    if failed:
        out += ["", "failures:", ""]
        for n in failed:
            out += [f"---- {n} stdout ----", "thread panicked at src/x.rs:1:1:", noise, ""]
        out += ["", "failures:"] + [f"    {n}" for n in failed]
    state = "FAILED" if failed else "ok"
    out += ["", f"test result: {state}. {len(passed)} passed; {len(failed)} failed; {ignored} ignored; 0 measured; 3 filtered out; finished in 0.01s", ""]
    return "\n".join(out)


def outcome(rc, stdout="", stderr=COMPILING):
    return m.Outcome(rc=rc, stdout=stdout, stderr=stderr, seconds=1.0)


ENTRY = {"id": "E1", "file": "crates/fymesher-core/src/x.rs", "search": "a > b", "replace": "a >= b",
         "cargo": ["-p", "fymesher-core", "--lib"], "filter": "my_killer", "killer": "my_killer"}
GREEN = outcome(0, libtest(passed=["mod::tests::my_killer_case"]))


def verdict(mutant, baseline=GREEN):
    return m.classify(ENTRY, baseline, mutant)


def test_failing_test_with_the_killers_name_is_killed():
    r = verdict(outcome(101, libtest(failed=["mod::tests::my_killer_case"])))
    assert r.verdict == "KILLED"
    assert "mod::tests::my_killer_case" in r.detail


def test_should_panic_failure_keeps_the_test_name():
    r = verdict(outcome(101, libtest(failed=["mod::tests::my_killer - should panic"])))
    assert r.verdict == "KILLED"


def test_failing_test_with_another_name_is_killer_missing():
    r = verdict(outcome(101, libtest(failed=["mod::tests::some_other_test"])))
    assert r.verdict == "KILLER-MISSING"
    assert "some_other_test" in r.detail


def test_captured_output_that_names_the_killer_is_not_a_failure_of_the_killer():
    out = libtest(failed=["other_test"], noise="test my_killer ... FAILED\nfailures:\n    my_killer")
    # the captured text sits above the authoritative list; only the list next to `test result:` counts
    assert verdict(outcome(101, out)).verdict == "KILLER-MISSING"


def test_all_green_mutant_survives():
    assert verdict(GREEN).verdict == "SURVIVES"


def test_compile_error_is_error():
    r = verdict(outcome(101, "", COMPILING + "error[E0308]: mismatched types\nerror: could not compile `fymesher-core` (lib test)\n"))
    assert r.verdict == "ERROR" and "compile" in r.detail


def test_zero_tests_is_error():
    r = verdict(outcome(0, libtest()))
    assert r.verdict == "ERROR" and "zero tests" in r.detail


def test_only_ignored_tests_is_error():
    assert verdict(outcome(0, libtest(ignored=2))).verdict == "ERROR"


@pytest.mark.parametrize("rc", [124, 137])
def test_timeout_is_error_even_with_a_failed_killer_in_the_output(rc):
    r = verdict(outcome(rc, libtest(failed=["my_killer"])))
    assert r.verdict == "ERROR" and "timeout" in r.detail


def test_crash_without_a_test_result_is_error():
    r = verdict(outcome(101, "\nrunning 1 test\n", COMPILING + "error: test failed, to rerun pass `--lib`\n(signal: 6, SIGABRT)\n"))
    assert r.verdict == "ERROR"


def test_nonzero_exit_with_every_test_passing_is_error():
    assert verdict(outcome(101, libtest(passed=["my_killer"]))).verdict == "ERROR"


def test_lease_timeout_is_error():
    r = verdict(outcome(75, "", "res: timed out waiting for cargo\n"))
    assert r.verdict == "ERROR" and "lease" in r.detail


def test_mutant_that_was_not_rebuilt_is_error_not_survives():
    r = verdict(outcome(0, libtest(passed=["my_killer"]), stderr="    Finished `test` profile\n"))
    assert r.verdict == "ERROR" and "rebuilt" in r.detail


@pytest.mark.parametrize("base", [
    outcome(101, libtest(failed=["my_killer"])),
    outcome(0, libtest()),
    outcome(124, ""),
    outcome(101, "", "error: could not compile `fymesher-core`\n"),
])
def test_a_baseline_that_is_not_green_is_error_and_never_killed(base):
    r = verdict(outcome(101, libtest(failed=["my_killer"])), baseline=base)
    assert r.verdict == "ERROR" and r.detail.startswith("baseline:")


def test_search_matching_once_replaces_it():
    assert m.apply_text("if a > b {}", ENTRY) == "if a >= b {}"


@pytest.mark.parametrize("src,count", [("a > b; a > b", 2), ("nothing here", 0)])
def test_search_not_matching_exactly_once_is_an_error(src, count):
    with pytest.raises(m.SiteError, match=f"{count} times"):
        m.apply_text(src, ENTRY)


def test_replace_equal_to_search_is_an_error():
    with pytest.raises(m.SiteError, match="changes nothing"):
        m.apply_text("a > b", dict(ENTRY, replace="a > b"))


# ---------------------------------------------------------------- the run loop, with a fake cargo

class FakeCargo:
    def __init__(self, src: Path, mutant: "m.Outcome"):
        self.src, self.mutant, self.calls = src, mutant, []

    def __call__(self, args, timeout, wait, log):
        mutated = "a >= b" in self.src.read_text()
        self.calls.append(("mutant" if mutated else "baseline", list(args)))
        return self.mutant if mutated else GREEN


def tree(tmp_path, text="fn f() { a > b }\n"):
    src = tmp_path / "crates/fymesher-core/src/x.rs"
    src.parent.mkdir(parents=True)
    src.write_text(text)
    return src


def run(tmp_path, entries, cargo, **kw):
    return m.run_entries(entries, tmp_path, cargo, tmp_path / "out", log=lambda *_: None, **kw)


def test_run_reverts_the_file_and_reuses_the_baseline(tmp_path):
    src = tree(tmp_path)
    cargo = FakeCargo(src, outcome(101, libtest(failed=["my_killer"])))
    res = run(tmp_path, [ENTRY, dict(ENTRY, id="E2")], cargo)
    assert [r.verdict for r in res] == ["KILLED", "KILLED"]
    assert [c[0] for c in cargo.calls] == ["baseline", "mutant", "mutant"]
    assert src.read_text() == "fn f() { a > b }\n"
    assert m.exit_code(res) == 0
    saved = json.loads((tmp_path / "out/report.json").read_text())
    assert [e["verdict"] for e in saved["entries"]] == ["KILLED", "KILLED"]


def test_run_reverts_the_file_when_cargo_raises(tmp_path):
    src = tree(tmp_path)

    def boom(args, timeout, wait, log):
        if "a >= b" in src.read_text():
            raise KeyboardInterrupt
        return GREEN

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, [ENTRY], boom)
    assert src.read_text() == "fn f() { a > b }\n"


def test_run_reports_a_bad_site_as_error_without_cargo(tmp_path):
    cargo = FakeCargo(tree(tmp_path, "a > b a > b"), GREEN)
    res = run(tmp_path, [ENTRY], cargo)
    assert res[0].verdict == "ERROR" and "2 times" in res[0].detail
    assert cargo.calls == [] and m.exit_code(res) == 1


def test_todo_killer_not_yet_written_is_killer_missing_after_a_compile_check(tmp_path):
    cargo = FakeCargo(tree(tmp_path), outcome(0, "", COMPILING))
    res = run(tmp_path, [dict(ENTRY, killer_status="todo")], cargo)
    assert res[0].verdict == "KILLER-MISSING"
    assert cargo.calls == [("mutant", ["-p", "fymesher-core", "--lib", "--no-run"])]
    assert m.exit_code(res) == 1


def test_todo_mutant_that_does_not_compile_is_error(tmp_path):
    bad = outcome(101, "", "error: could not compile `fymesher-core`\n")
    res = run(tmp_path, [dict(ENTRY, killer_status="todo")], FakeCargo(tree(tmp_path), bad))
    assert res[0].verdict == "ERROR"


def test_todo_entry_whose_test_now_exists_runs_like_any_other(tmp_path):
    src = tree(tmp_path)
    (src.parent / "t.rs").write_text("#[test]\nfn my_killer() {}\n")
    cargo = FakeCargo(src, outcome(101, libtest(failed=["my_killer"])))
    res = run(tmp_path, [dict(ENTRY, killer_status="todo")], cargo)
    assert res[0].verdict == "KILLED" and [c[0] for c in cargo.calls] == ["baseline", "mutant"]


def test_total_cap_stops_with_a_partial_report(tmp_path):
    src = tree(tmp_path)
    now = [0.0]

    def slow(args, timeout, wait, log):
        now[0] += 40.0
        return outcome(101, libtest(failed=["my_killer"])) if "a >= b" in src.read_text() else GREEN

    res = run(tmp_path, [ENTRY, dict(ENTRY, id="E2")], slow, max_seconds=100, clock=lambda: now[0])
    assert [r.verdict for r in res] == ["KILLED", "NOT-RUN"]
    assert m.exit_code(res) == 1


def test_more_than_forty_entries_runs_forty(tmp_path):
    cargo = FakeCargo(tree(tmp_path), outcome(101, libtest(failed=["my_killer"])))
    res = run(tmp_path, [dict(ENTRY, id=f"E{i}") for i in range(41)], cargo)
    assert [r.verdict for r in res].count("KILLED") == 40 and res[40].verdict == "NOT-RUN"
    assert m.exit_code(res) == 1


def test_own_target_dir_is_never_a_shared_one(tmp_path, monkeypatch):
    # the defaults (only resolved, never touched)
    for var in ("FYMESHER_SHARED_TARGET_DIR", "FYMESHER_MERGE_TARGET_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("FYMESHER_TARGET_ROOT", raising=False)
    for kind in ("shared", "merge"):
        with pytest.raises(SystemExit):
            m.check_target_dir(Path.home() / ".cache/orch-target" / f"fymesher-{kind}")
    defaults = m.shared_target_dirs()
    monkeypatch.setenv("FYMESHER_TARGET_ROOT", "")
    assert m.shared_target_dirs() == defaults
    volume = tmp_path / "volume/orch-target"
    monkeypatch.setenv("FYMESHER_TARGET_ROOT", str(volume))
    for d in (Path.home() / ".cache/orch-target/fymesher-shared", volume / "fymesher-shared", volume / "fymesher-merge"):
        for target in (d, d / "inside"):
            with pytest.raises(SystemExit):
                m.check_target_dir(target)
    # the overrides: each directory, anything inside it, and a link into it
    shared, merge = tmp_path / "orch-target/fymesher-shared", tmp_path / "orch-target/fymesher-merge"
    monkeypatch.setenv("FYMESHER_SHARED_TARGET_DIR", str(shared))
    monkeypatch.setenv("FYMESHER_MERGE_TARGET_DIR", str(merge))
    merge.mkdir(parents=True)
    (tmp_path / "link").symlink_to(merge)
    for target in (shared, shared / "a/b", merge, merge / "debug", tmp_path / "link/x", shared / "x/../y"):
        with pytest.raises(SystemExit):
            m.check_target_dir(target)
    # private: an ancestor or a sibling that is only NAMED like them (the gate's scratch is orch-tmp/fymesher-merge/...)
    for target in (tmp_path / "mutants-target", tmp_path / "orch-tmp/fymesher-merge/merge_x/target",
                   tmp_path / "orch-tmp/fymesher-shared/target", tmp_path / "orch-target/fymesher-merge-private"):
        m.check_target_dir(target)


def test_declared_list_is_well_formed():
    entries = m.load_entries(HERE / "mutants.json")
    assert 0 < len(entries) <= m.MAX_MUTANTS
    assert all(e["killer"] and e["filter"] and e["search"] != e["replace"] for e in entries)


@pytest.mark.parametrize("broken", [{"killer": ""}, {"cargo": "--lib"}, {"killer_status": "later"}, {"search": ""}])
def test_malformed_entry_is_refused(tmp_path, broken):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"mutants": [dict(ENTRY, **broken)]}))
    with pytest.raises(ValueError):
        m.load_entries(p)


def test_duplicate_id_is_refused(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"mutants": [ENTRY, ENTRY]}))
    with pytest.raises(ValueError, match="duplicate"):
        m.load_entries(p)


# ------------------------------------------------------------------- the declared list against this tree (no cargo)

REPO = HERE.parent.parent
DECLARED = m.load_entries(HERE / "mutants.json")


def test_every_declared_search_matches_exactly_once():
    """A lane that rewrites a mutated line sees it here, not in the nightly (FYM-STR12)."""
    bad = []
    for e in DECLARED:
        try:
            m.apply_text((REPO / e["file"]).read_text(encoding="utf-8"), e)
        except (m.SiteError, OSError) as err:
            bad.append(f"{e['id']}: {err}")
    assert not bad, "\n".join(bad)


def test_every_declared_killer_and_filter_names_a_test_of_its_cargo_target():
    """`filter` and `killer` are parts of a test name: a renamed or moved test would leave the mutant unproven."""
    names: dict[tuple, list[str]] = {}
    bad = []
    for e in DECLARED:
        if e.get("killer_status") == "todo":
            continue
        cargo = e["cargo"]
        crate = REPO / "crates" / cargo[cargo.index("-p") + 1]
        key = (crate, cargo[cargo.index("--test") + 1] if "--test" in cargo else None)
        if key not in names:
            files = [crate / "tests" / f"{key[1]}.rs"] if key[1] else sorted((crate / "src").rglob("*.rs"))
            names[key] = [n for f in files if f.is_file()
                          for n in re.findall(r"#\[test\]\s*(?:(?:#\[[^\n]*\]|//[^\n]*)\s*)*fn (\w+)", f.read_text(encoding="utf-8"))]
        for word in ("filter", "killer"):
            if not any(e[word] in n for n in names[key]):
                bad.append(f"{e['id']}: no test `{e[word]}` ({word}) in {' '.join(cargo)}")
    assert not bad, "\n".join(bad)
