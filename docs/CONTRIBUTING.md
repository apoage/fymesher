# Contributing: patch -> gates -> README facts -> review -> merge -> release

The README is descriptions plus **generated facts**. The command table, the test counts and the "Verified performance"
tables sit between `<!-- facts:begin NAME -->` / `<!-- facts:end NAME -->` markers and are written by
`scripts/docs/refresh_facts.py`, never by hand. CI fails when they are stale, so a change of behaviour cannot merge with
an old README.

## Status: one fragment per lane, never `docs/STATUS.md` (FYM-D9)

`docs/STATUS.md` is a short statement of what `main` does today; its tables are edited only by a docs lane. A lane
documents its own work in a NEW file `docs/status/<LANE-ID>.md` whose first line is

    <!-- status-fragment: id=<LANE-ID>; date=<YYYY-MM-DD>; title=<one line> -->

and never edits `docs/STATUS.md` (two lanes never touch the same file, so this cannot conflict). Then
`python3 scripts/docs/build_status_index.py` regenerates `docs/status/INDEX.md` (newest first); `--check` exits 1 when
it is stale, 2 when a fragment's marker is malformed; `python3 -m unittest scripts/docs/test_status_index.py` runs in CI.
Sentences a lane would add to `docs/STATUS.md` go into its hand-back for the next docs lane.

## The loop

1. **Patch** on a branch. Add a failing test first where one applies.
2. **Gates** (all must exit 0; run them unpiped so the exit code is the tool's):

   ```bash
   cargo clippy --locked --workspace --all-targets -- -D warnings   # prints warnings; any warning fails
   cargo test --locked                                              # default workspace members (mikk, core, quadwild, quadriflow, CLI); "test result: ok" per target
   cargo build --locked --release -p fymesher-cli                   # target/release/fymesher (the MCP tests and the facts use it)
   maturin develop --locked --release -m crates/fymesher-py/Cargo.toml   # PyO3 module `fymesher` into the venv (as CI does) before pytest
   .venv/bin/python -m pytest -rs                                   # bindings, JAX, add-on, MCP; CI fails on any skip
   ```

   `crates/fymesher-py` is a Python extension module and not a default workspace member: build it with `maturin`, never
   with `cargo test`. `cargo clippy --workspace` does include it (CI's clippy job does the same).

3. **README facts.** If the change touches CLI commands, flags or help text, adds or removes tests, or adds a
   measurement, regenerate and commit the README in the same branch:

   ```bash
   .venv/bin/python scripts/docs/refresh_facts.py --write   # rewrites the blocks; prints "updated" or "already up to date"
   .venv/bin/python scripts/docs/refresh_facts.py --check   # exit 0 = current; 1 = stale (prints a unified diff); 2 = marker broken; 3 = facts not collectable or not valid
   ```

   The script needs the project venv (`.venv`, with numpy and jax; see "Build" in the README) to count the pytest tests. In a clone
   without `.venv`, `python3 scripts/docs/refresh_facts.py --check` exits 3 with a wall of `!!!` from pytest's collection
   errors (system python has no numpy / jax): that is "no venv", not a stale README. With `.venv` present both forms exit 0
   (the script picks `.venv/bin/python` for pytest itself). Create the venv first, or point
   `$FYMESHER_PYTHON` at a python that has the dependencies.

   Where the facts come from:

   - **CLI**: `$FYMESHER_BIN` when set (the script then prints `using FYMESHER_BIN, freshness not checked`: you vouch
     that it is a build of this tree). Otherwise it runs `cargo build --locked --release -p fymesher-cli
     --message-format=json` and uses the `executable` cargo reports: always a build of the checked-out sources, and a
     no-op when that build is current. A binary lying in `target/release` or on PATH is never picked by itself, so
     an old build cannot make a stale README pass (with a shared `CARGO_TARGET_DIR` the in-tree `target/release` is
     not rebuilt and can be days old).
   - **Tests**: `cargo test --locked -- --list` and `--list --ignored` (lists, does not run; builds the test targets
     if needed) and `pytest --collect-only -q` with `$FYMESHER_PYTHON`, else `.venv/bin/python`, else the running
     interpreter. cargo runs with `CARGO_TERM_COLOR=never` (CI sets `always`) and escapes are stripped anyway.
   - **Validation**: a count is used only when it checks out, else exit 3 and the README is not touched: every test
     binary needs a recognised `Running` / `Doc-tests` header and libtest's own `N tests, M benchmarks` line, whose N
     must equal the listed tests; the binaries must be exactly those `cargo metadata` says the default members build;
     the total must not be 0; pytest's node ids must add up to its `N tests collected` footer, which must not report
     skips or errors.

   The README keeps its line endings (LF or CRLF) on `--write`. The prose outside the markers is yours to edit; keep it
   free of numbers the generator owns (counts, timings, memory). `python/fymesher_py_tests/test_refresh_facts.py`
   skips (with the reason) when cargo, a built CLI or a complete `.venv` is missing; CI fails on any skip. Its `facts`
   fixture runs `--check` for real (`cargo build --release`, two `cargo test -- --list`), so without
   `FYMESHER_FACTS=<facts.json>` (a `refresh_facts.py --dump-facts` file; the merge gate and CI set it) every test
   that uses the fixture is deselected as `factsreal`; the three tests that collect for real in their own right
   (`test_collection_under_*`, `test_stale_binary_*`) are opt-in either way (`pytest -m factsreal`). With
   `FYMESHER_FACTS` set but cargo not on PATH, the 24 fake-cargo parser tests skip (they call `cargo metadata`), the
   other 21 facts tests run (FYM-KL2mw). `refresh_facts.py --dump-facts` writes that file; the merge gate feeds it
   to pytest (FYM-KL2m / KL2mv / KL2mw).
4. **Review**: the reviewer re-runs the gates and `refresh_facts.py --check`.
5. **Merge** after a PASS review.
6. **Release** = a tag on main, only after the gates and `--check` are green on that commit.

## Adding a performance measurement

A performance number is a claim only if a CSV under `docs/perf/` backs it. To add one:

- Name it `<topic>_<host>_<yyyymmdd>.csv`, e.g. `m1_mid_devbox_20261204.csv`. An optional `<same name>_identity.csv`
  holds output-identity checks; its last column is `same` or something else, and the table gets a "N of M same" line.
- Start it with `# key: value` lines: at least `title`, `measured` (what and how), `before` / `after` (commit hashes),
  `host` (machine, cores, RAM), `date`, `reproduce` (the command, or why it cannot be reproduced from this repo yet).
  Every line except `title` is printed under the table.
- Then a CSV header and rows, one row per mesh, stage and arm: `mesh,stage,arm,rc,peak_kb,wall` (`arm` is `x0` = before,
  `xn` = after; `peak_mb` may replace `peak_kb`; `wall` may be empty; an optional `ratio` on the `xn` row replaces the
  ratio computed from the two peaks). Each mesh / stage needs both rows with a peak. A `ratio` must agree with the peaks
  (within its own rounding for `peak_kb`; within the +-1 MB quantisation for `peak_mb`); otherwise exit 3.
- MB in the table: `peak_kb` / 1024 rounded to whole MB; `peak_mb` printed as recorded. When `peak_mb` was truncated or
  rounded by the measuring tool, say so in a `# units:` line.
- Copy raw tool output verbatim; do not round or re-type numbers. Then run `--write` and commit CSV + README together.
