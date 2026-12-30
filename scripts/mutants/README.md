# Mutants (FYM-STR6)

Does the test suite turn red when the algorithm is wrong? Each entry of `mutants.json` damages one place in the core and
names the test that must catch it.

Nightly command (not part of the merge gate yet):

```sh
orch-res run heavy -- python3 scripts/mutants/run.py --out <report dir>
```

`run.py --check` only verifies that every `search` still matches once (no cargo); `--only M01,M23` runs a subset. It
tests the committed `HEAD` (or `--rev`), in a throwaway worktree with its own cargo target directory, both removed at
the end, so every run is a cold build. Cargo runs under `orch-res run cargo`.

The run is refused when that target directory is, or lies inside, `~/.cache/orch-target/fymesher-shared` or
`fymesher-shared` / `fymesher-merge` under `$FYMESHER_TARGET_ROOT` (default `~/.cache/orch-target`; override:
`FYMESHER_SHARED_TARGET_DIR`, `FYMESHER_MERGE_TARGET_DIR`).

## Declaring a mutant

```json
{"id": "M31", "file": "crates/fymesher-core/src/clean.rs", "search": "a > b", "replace": "a >= b",
 "cargo": ["-p", "fymesher-core", "--test", "clean_g9"], "filter": "my_test", "killer": "my_test"}
```

`search` must match exactly once in the file (include neighbouring text until it does). `cargo` names one package with
`-p` and one target; `filter` is passed to `cargo test`; `killer` is part of the name of the test that must fail.
`"killer_status": "todo"` declares a mutant whose test is not written yet: it is only compiled, and reports
KILLER-MISSING. Once a `fn <killer>` exists under `crates/`, the entry runs like any other; drop the marker then, and
correct `cargo` if the test landed in another target.

A new test in the core modules (`clean`, `decimate`, `quad`) should come with a mutant that it alone kills.

## What the words mean

| verdict | meaning |
|---|---|
| KILLED | the same target and filter pass without the mutant (at least one test run), and with it a test whose name contains `killer` fails |
| SURVIVES | green without the mutant, green with it |
| KILLER-MISSING | tests fail but none named `killer` (the declared pairing is wrong), or the killer is still `todo` |
| ERROR | baseline not green, compile error, zero tests, timeout, no lease, crash without a failed test, package not rebuilt, or `search` not matching exactly once. Never counts as killed |
| NOT-RUN | a cap was reached |

Exit code 0 only when every selected entry is KILLED; 1 otherwise; 2 when the harness itself could not work.

## Caps

40 mutants and 2 hours per run (partial `report.json` on the cap; it is rewritten after every entry); 900 s per
`cargo test`; 1800 s waiting for the cargo lease.
