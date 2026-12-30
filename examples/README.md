# examples/

| dir | what it is | runnable here? |
|---|---|---|
| [`quickstart/`](quickstart/) | a 1280-triangle icosphere (`icosphere.obj`) and the exact `fymesher info` output for it (`expected_info.json`) | yes, any build of the CLI |
| [`guides/`](guides/README.md) | guide files (the "topology drawing" layer: strokes, loops, density, symmetry, poles) plus a stand-in mesh generator | yes: `validate-guides` on every file, `remesh --guides` on a generated cylinder |
| [`bench/`](bench/) | `m6_game_props_5props_v01.json`, the spec of the M6 benchmark run | only `--dry-run`; the props it names are not in this repo |

All commands below are run from the repo root after `cargo build --release -p fymesher-cli`
(binary `target/release/fymesher`). Every command prints one JSON object on stdout. Every error
exits 2; what it prints (a `fymesher: ...` line on stderr, plus `{"error": ...}` on stdout only for errors found after
argument parsing) is spelled out in [docs/API.md §2](../docs/API.md#2-cli-fymesher).

## quickstart

```bash
target/release/fymesher info examples/quickstart/icosphere.obj > info.json; echo $?
diff info.json examples/quickstart/expected_info.json && echo SAME
```

Output (checked 2026-12-04): exit `0`, `SAME`. The diff is exact only because the path is given as shown (the `input`
field echoes the argument). For a walk-through with `remesh` and `score` see the Quickstart section of the top-level
`README.md`. `remesh ... --target-faces 320` on this mesh gave `"output_faces": 292`, `closed_manifold: true`,
Hausdorff `0.02517`.

## guides

See [`guides/README.md`](guides/README.md). One command:

```bash
target/release/fymesher validate-guides examples/guides/barrel_v01.json
```

```json
{ "density": 2, "guides": "examples/guides/barrel_v01.json", "loops": 2, "poles": 1, "strokes": 3, "symmetry": true, "valid": true }
```

(keys are printed one per line; exit `0`).

## bench

`examples/bench/m6_game_props_5props_v01.json` is the spec that produced the M6 table (`docs/STATUS.md` §M6, `docs/m6/BENCH_v01.md`).
It now uses repo-relative input and output paths. The game props (`clean_v01.glb`) aren't distributed, so it
cannot be run on a clean clone, and the project is parked for those props (`docs/STATUS.md`, LEAD DECISION). What you can run is the plan printout, with
`--out` pointing at a scratch directory so nothing in the author's tree is read as "already done":

```bash
target/release/fymesher bench examples/bench/m6_game_props_5props_v01.json --dry-run --out out/bench_dry
```

Exit `0`; the JSON has `"dry_run": true`, `"out_dir": "out/bench_dry"` and a `plan` entry per prop (`oil_barrel`, budgets
`[508, 380, 124]`, five arms, each `"already_done": false`). It does not check that the input meshes exist and writes nothing.
