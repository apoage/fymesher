# fymesher MCP server

Stdio MCP server that lets an LLM agent drive the `fymesher` remesher. Every tool shells out to the `fymesher`
CLI and returns **one JSON object**; on any failure the object has an `error` string (CLI missing, timeout,
missing file, bad arguments, ...) — tools never raise a traceback to the client.

**Hostile arguments (FYM-T21).** One rule for every path argument of every CLI-backed tool (`input_path`, `output_path`, `out_dir`, `guides_path`, `reference_path`, `candidate_path`, `scores_path`, `glb_path`): a non-string or a string with an embedded NUL byte returns `{"error": "invalid argument: ..."}` without calling the CLI; a path starting with `-` is sent as `./-name` (the same file), so it can never be parsed as a CLI flag (`info {"input_path": "-h"}` -> `input file './-h' not found`). An OUTPUT path (`output_path`, `out_dir`, `scores_path`, `glb_path`) with a `..` component (`qd/..`, `a/../b`) is refused the same way before the CLI is called (`invalid argument: output_path: an output path cannot contain a '..' component`; names such as `a..b` are fine). A directory, an empty or a 10 000-character path comes back as the CLI's one-line `error`. In a direct call a lone surrogate that cannot be encoded (e.g. `\ud800`) returns `invalid argument for the fymesher CLI: ...`. Over stdio, a request containing a lone surrogate gets no response: the MCP SDK drops it before the tool runs. Missing arguments and wrong JSON types are refused by the MCP SDK (`isError`), except that its lax validation coerces `true`/`false` and numeric strings in number arguments (`weld: true` runs as `--weld=1.0`, `target_faces: "200"` as `--target-faces=200`, `budgets: [true]` as `[1]`, `budgets: ["100"]` as `[100]`; direct Python calls to `tools.quad` reject bool/str budgets). Non-finite numbers (NaN, Infinity, 1e400) in float arguments (`weld`, `ground_z`, `feature_angle`, `target_edge`) reach the CLI, which refuses them with a one-line `error`; in integer arguments (`target_faces`, `dirs`, `views`, `budgets`) the MCP SDK refuses fractional or non-finite values (`isError`). Numeric, `mode` and `cone` values are sent as `--flag=value`, so a value that starts with `-` (`cone="-x,30"`, `ground_z=-0.5`) is never read as a flag; the CLI validates them.

## Run

```bash
cargo build --release -p fymesher-cli          # the CLI the tools call
pip install mcp                                # MCP Python SDK >= 2 (MIT)
PYTHONPATH=mcp python -m fymesher_mcp.server   # speaks MCP over stdio
```

CLI lookup order: `$FYMESHER_BIN` → `<repo>/target/release/fymesher` → `$CARGO_TARGET_DIR/{release,debug}/fymesher` → `fymesher` on `PATH`. If none exists every CLI-backed tool returns `{"error": "fymesher CLI not found (searched: …)"}`.

Note: a shared `$CARGO_TARGET_DIR` can silently serve a stale CLI built from another checkout; set `$FYMESHER_BIN` to choose a build explicitly.

## Timeouts and keepalive

**Rule:** each command may run for three times its slowest measured run, scaled linearly from the 2.6 M-face test mesh to 31 M faces (x12), rounded up to a multiple of 300 s and never above 3600 s: `info` 300 s, `validate_guides` 300 s, `score` 1200 s, `visibility` 2400 s, `remesh` and `quad` 3600 s (slowest measured, 4-CPU worker on a loaded machine: `info` 3.9 s, `score` 28 s, `visibility` 62 s; some `remesh` / `quad` runs on a 0.73 M-face scene took minutes, so they get the ceiling). Set `FYMESHER_MCP_TIMEOUT` (seconds, positive, at most 1000000; read once when the server starts) to use one value for every tool instead; anything else is reported on stderr at start and every CLI-backed tool returns an `error` naming the variable, without running the CLI. On a timeout the server kills the CLI's whole process group (POSIX; only the CLI process elsewhere) and returns `{"error": "fymesher CLI timed out after ...s (...)"}`; output files may be missing or partial. While a call runs longer than 10 s the server sends an MCP `notifications/progress` every 10 s (progress = elapsed seconds, no total), only if the request carried a `progressToken`. Whether that keeps a call alive is the client's decision: a client with its own idle timeout must reset it on progress, and a hard per-call limit in the client is not extended. A client that gives up and cancels does not stop the CLI, which runs on until it finishes or reaches the timeout above.

## Tools

| tool | args (default) | result |
|---|---|---|
| `remesh` | `input_path`, `output_path`, `target_faces?`, `target_edge?` (`tri` only, wins over faces; quad modes ignore it and **require** `target_faces`: without it the tool returns an `error` naming `target_faces`, before the CLI is called), `guides_path?`, `feature_angle=35.0`, `mode="tri"` (`tri`\|`quad`\|`quad-dominant`), `weld=0.0` | CLI report: `stats`, `quality`, `distance_to_input`, ... ; `tri`: writes the file `output_path` (.obj/.glb, its directory must exist). `quad`/`quad-dominant`: `output_path` is a **directory path without an extension** (e.g. `qout`; a `.obj` path is refused with an `error`); the CLI's own JSON (`out`, `lods`, ...) is returned unchanged and `quad_report.json` is written inside; `feature_angle`/`weld` are not sent in quad modes. Non-manifold input is refused in `tri` mode (`error` says to run `fymesher clean` first); the MCP has **no `clean` tool**, so run `fymesher clean` on the CLI |
| `quad` | `input_path`, `out_dir`, `budgets` (non-empty list of triangle budgets, each an integer >= 1, at most the CLI's LOD cap), `mode="quad-dominant"` (`quad`\|`quad-dominant`), `integer_solver="greedy"` (`greedy` legacy default \|`flow` QuadriFlow-style max-flow solver; sent as `--params={"integer_solver": ...}`), `guides_path?` (M4 guide file) | `fymesher quad` (route A) with one LOD per budget: the CLI's JSON (`out`, `mode`, `backend`, `lods`, ...) unchanged, and `lod<k>_v01.glb`, `lod<k>_quads_v01.obj`, `quad_report.json` written inside `out_dir`. A bad `mode` / `integer_solver` / `budgets` returns an `error` before the CLI is called; paths follow the same rule as every tool. Route B and the CLI's `--work` / `--rb-params` are not exposed |
| `info` | `input_path`, `weld=0.0` | topology / quality / bbox report |
| `score` | `reference_path`, `candidate_path`, `weld=0.0` | `distance` (hausdorff, means) + quality of candidate |
| `validate_guides` | `guides_path` | `{"valid": true, ...}` or `{"error": ...}` |
| `visibility` | `input_path`, `dirs=64` (full sphere: even, at most 4096), `cone?` (`"AXIS,DEG"`, e.g. `"z,60"` = cameras above), `ground_z?` (faces on z = Z score 0), `weld=0.0` (component breakdown only), `scores_path?` (.json), `glb_path?` (.glb) | the CLI's `fymesher visibility` JSON unchanged: `hidden_share` (`hidden` rows `score == 0` / `< 0.05` / `< 0.25` with `count_share` + `area_share`, `inner_only`, `mean_score`, `components`, `components_fully_hidden`), `directions`, `params`, `scores` / `glb` paths. Never changes the mesh; any topology is accepted. Output paths must differ from the input and from each other and their directory must exist (the CLI refuses with an `error`); see `docs/API.md` section 2 |
| `render_views` | `input_path`, `out_dir`, `views=6` | M5 stub: `{"error": "not implemented (M5)", "planned": ...}` |
| `propose_guides` | `input_path`, `views_dir`, `model="local"`, `brief=""` | M5 stub, same shape; never calls an online service |

## Example stdio session (actually run, tetrahedron input, output trimmed)

```python
p = StdioServerParameters(command="python", args=["-m", "fymesher_mcp.server"],
                          env={**os.environ, "PYTHONPATH": "mcp"})
async with stdio_client(p) as (r, w), ClientSession(r, w) as s:
    await s.initialize()
    (await s.list_tools()).tools          # remesh, quad, info, score, validate_guides, visibility, render_views, propose_guides
    await s.call_tool("info", {"input_path": "tet.obj"})
    await s.call_tool("remesh", {"input_path": "tet.obj", "output_path": "tet_out.obj", "target_faces": 200})
    await s.call_tool("info", {"input_path": "missing.obj"})
```

```text
['remesh', 'quad', 'info', 'score', 'validate_guides', 'visibility', 'render_views', 'propose_guides']
info   -> {"area": 2.366..., "quality": {"closed_manifold": true, "faces": 4, ...}, ...}
remesh -> {"budget_runs": [[0.165, 200]], "distance_to_input": {"hausdorff": 1.9e-16, ...}, ...}
info (missing.obj) -> {"error": "input file 'missing.obj' not found"}
```

`visibility` in the same kind of session (actually run, FYM-T16u; `ds_ico3.obj` = `python3 scripts/perf/double_shell_ico.py ds_ico3.obj 3`,
an icosphere with a 0.97-scaled copy inside it):

```python
    await s.call_tool("visibility", {"input_path": "examples/quickstart/icosphere.obj"})
    await s.call_tool("visibility", {"input_path": "ds_ico3.obj", "scores_path": "ds_scores.json"})
    await s.call_tool("visibility", {"input_path": "ds_ico3.obj", "dirs": 7})
```

```text
icosphere -> {"faces": 1280, "directions": 64, "hidden_share": {"mean_score": 1.0, "hidden": [{"rule": "score == 0", "faces": 0, ...}, ...], ...}, "scores": null, ...}
ds_ico3   -> {"faces": 2560, "hidden_share": {"mean_score": 0.515, "hidden": [{"rule": "score == 0", "faces": 1280, "count_share": 0.5, "area_share": 0.4848, ...}, ...], ...}, "scores": "ds_scores.json", ...}
dirs=7    -> {"error": "--dirs 7: the full sphere needs an even number of directions, at most 4096 (antipodal pairs)"}
```

`quad` in the same kind of session (actually run, FYM-G11; `examples/quickstart/icosphere.obj`, output trimmed):

```python
    await s.call_tool("quad", {"input_path": "examples/quickstart/icosphere.obj", "out_dir": "qd", "budgets": [300], "integer_solver": "flow"})
    await s.call_tool("quad", {"input_path": "examples/quickstart/icosphere.obj", "out_dir": "qd2", "budgets": [300], "mode": "tri"})
    await s.call_tool("quad", {"input_path": "examples/quickstart/icosphere.obj", "out_dir": "qd3", "budgets": [0]})
```

```text
flow    -> {"backend": "route-a-im-flow", "lods": [{"budget": 300, "quads": 150, "quad_share": 1.0, "tris": 300, ...}], "mode": "quad-dominant", "out": "qd", ...}   (qd/ holds lod0_v01.glb, lod0_quads_v01.obj, quad_report.json, work_v01.glb)
mode=tri -> {"error": "mode 'tri': quad | quad-dominant"}
budgets=[0] -> {"error": "budgets: expected a non-empty list of triangle budgets, each an integer >= 1, e.g. [5000, 2000]"}
```

## Tests and what they exercise

`python -m pytest mcp/tests` (pytest.ini puts `mcp/` on `sys.path`, so `fymesher_mcp` is always the **source tree**).
CLI-backed tests skip only if no CLI is found by the lookup above (the skip reason lists the searched paths); tests that need the `mcp` package fail if it is not installed (it is pinned in `requirements-dev.txt`; the check imports `mcp.server.mcpserver`, because plain `mcp` would also match this repo's own `mcp/` directory). A `FYMESHER_BIN` that is set but points to a missing file is a test failure, not a skip. CI (`.github/workflows/ci.yml`, python job) sets `FYMESHER_BIN` to the release CLI it builds, so no CLI-backed test can skip there.
The PyO3 `fymesher` module used by `python/fymesher_py_tests` is the **installed wheel** — see
`python/fymesher_py_tests/test_wheel_provenance.py`.
