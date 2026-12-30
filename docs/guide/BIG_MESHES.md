# Big meshes: 5 to 50 million triangles

This page is for one job: you have a photogrammetry scan with millions of triangles and you want game meshes
out of it. Each step gives the command, what it prints, how long it takes, how much memory it needs, and what can
go wrong.

File names in the commands: `scan.glb` is your big scan. Every other file is made by an earlier step.
`fymesher` is the binary you built (`cargo build --release -p fymesher-cli`, then `target/release/fymesher`).
Put it on your `PATH` or use the full path.

## How to read the time and memory numbers

- **measured**: a command was run and timed. The source is named in the footnote of each section.
- **extrapolated**: scaled up from the 17.4 M or 20 M runs, mostly by x2.88 (50 / 17.4). Nobody ran them. After the
  2026-12-16 measurements only four 50 M figures are still extrapolated: `info`, `diagnose`, `clean` and `quad`. The
  50 M figures of the three commands with the fast first stage are measured (see the 50 M table below).
- 2 / 8 / 20 M rows are synthetic meshes (a public mesh split into small triangles plus noise). "17 M scan" is a
  real 17.4 M-triangle photogrammetry scan.
- Reference machine: one desktop with an AMD Ryzen 7 5800X (8 cores, 16 threads) and about 56 GB of RAM. It was
  shared with other jobs (load 7 to 19) and the runs used 4 worker threads. On an idle machine, times are usually
  shorter. Memory is peak resident memory (RSS).
- The rows marked **this guide** were run for this page on a 1.11 M-triangle synthetic scan (a public bunny split and
  roughened, with holes). They used the build of `main` at commit 770254b.

## The short version

```bash
fymesher info scan.glb
fymesher diagnose scan.glb --json diag.json --mark defects.glb
fymesher clean scan.glb -o clean.glb --params '{"close":"outer"}' --report clean_report.json
fymesher decimate clean.glb -o work.glb --target-faces 1000000 --prepass on
fymesher decimate work.glb -o lod0.glb --target-faces 100000
fymesher decimate work.glb -o lod1.glb --target-faces 25000
fymesher voxel work.glb -o voxel.glb --faces 50000
```

Look first, clean, reduce once with the fast first stage, then make every LOD from that reduced mesh. Never make
each LOD from the full scan: you would pay for the big load every time.

Use `.glb` if your scanning tool can write it. At 20 M triangles an `.obj` takes 1.6 times as long to load and
needs about 0.8 GB more memory. `.ply` loads too.

## Step 1: look first (`info`, `diagnose`)

```bash
fymesher info scan.glb
fymesher diagnose scan.glb --json diag.json --mark defects.glb
```

`info` prints one JSON object: face and vertex counts, `boundary_edges` (open edges), `nonmanifold_edges`,
`components`, `dropped_degenerate_faces` (only when the weld dropped triangles) and a `watertight` block. `diagnose` says what is wrong, where, and **which command to run first**. It
never changes the input.

What `diagnose` tells you:

- **The body.** The largest part by area is the body when it holds at least half of the area (or of the faces). It is
  named `body` whatever is wrong with it. Every other part is a `part`, a `sheet` (an open piece) or `debris`
  (a closed part under 0.1 % of the area). Each part carries flags: `open`, `inverted` (inside out), `flat`,
  `non_manifold`, `hidden`, `small`. So an open scan with one hole is "a body, flag `open`", not an "open sheet".
- **Findings**, each with the commands that address it (`verdict.findings`).
- **A plan** (`verdict.plan`): the commands in the order to run them, with a rough time class. The order comes from a
  fixed table: a multi-layer open shell gets `clean` with `close: outer`; a generated double shell of two or more
  parts gets the consolidation recipe; a closed but noisy mesh of one body gets `clean` with `close: outer`, of
  several bodies plain `clean`; ten or more open loops get `clean` with `fill: fair`; fewer get plain `clean`;
  flipped or overlapping UVs get `uv`. A rule is skipped when an earlier step already addresses its findings. The plan
  never names a step that would delete a deliberate inner part, and never a step that changes nothing: it carries a
  `caution` line instead, or leaves the finding in `verdict.unaddressed`. `verdict.unaddressed` lists findings that no command of this tool fixes
  (T-junctions, self-intersections, and a double shell that is one single part, such as a thin generated bowl).
- **Layers** (`layers`, `route_signals`): for a mesh with several parts or shells, whether the second layer is a
  **double shell** (a copy of the skin a hair below it, which a generator makes by mistake) or a **deliberate inner
  part** (eyeballs in a head, a bulb in a lamp) or a **cavity** (a closed part facing inward). `route_signals` is the
  short version the router reads: `offset_shells`, `inner_parts`, `cavities`, `double_shell_area_share`. If
  `inner_parts` is above 0, do not run the generated-mesh recipe on it.
- **The mark file.** `--mark defects.glb` writes only the problem areas: the bad faces plus two rings around them, one
  colour per kind of problem. It holds at most 300,000 faces by default (`--mark-max-faces N`, up to 50 M): half for
  the defect faces, spread over all clusters, the rest for the rings. `mark.truncated` in the JSON says how many of
  each kind are shown. Import `defects.glb` into Blender next to your scan, or press **Diagnose** in the panel.

For example, on the test scan of this guide the plan is one step:

```text
findings:  boundary_loops (5)  -> fymesher clean <in> -o clean.glb   (or --params '{"fill": "fair"}', or voxel)
           double_walls (23)   -> fymesher clean <in> -o clean.glb   (or voxel)
plan:      1. clean <in> -o clean.glb   (few open loops; estimated 81 s, measured 17 s)
```

The time estimate is a rough rate per million faces: on this 1.1 M-face scan it said 81 s and the run took 17 s.

How sure is the layers verdict? It was set on a pre-registered set of 46 models. The rule "no inner part and a double
shell" fired on 0 of 23 deliberate multi-part props and on 11 of 17 generated models with layers. A thin deliberate
wall (a bowl, a flange, glass) can read as a double shell. See [KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md) 3 for the plan's history on inner parts.

Slower checks are off by default: `--self-intersections` (about 2x the time of `info`), `--visibility` and
`--uv-overlaps`.

| step | 2 M | 8 M | 20 M | 17 M scan | 50 M |
|---|---|---|---|---|---|
| `info` (.glb) | 2.2 s, 205 MB | 11.8 s, 757 MB | 24.7 s, 2.2 GB | 32 s, 1.6 GB | ~1.5 min, ~4.6 GB (extrapolated) |
| `diagnose` | 4.8 s, 454 MB (1.7 M) | - | 35 s, 2.2 GB | - | ~90-95 s, ~5.5 GB (extrapolated) |
| this guide, 1.11 M | `info` 1.7 s, 141 MB; `diagnose --mark` 4.2 s, 155 MB | | | | |

## Step 2: clean

`clean` removes the hidden inner side of double shells, repairs and fills holes. There are two ways to run it.
Deliberate inner parts (a bulb in a lamp, liquid in a bottle) are kept by default; `--params '{"inner_parts":"drop"}'`
removes them too (see [EVERYDAY.md](EVERYDAY.md#clean-and-hole-fill), "Inner parts").

```bash
fymesher clean scan.glb -o clean_plain.glb --report clean_plain_report.json
fymesher clean scan.glb -o clean.glb --params '{"close":"outer"}' --report clean_report.json
```

**Plain `clean`** (the default) fills the holes it can fill safely. Large holes whose fill would cross other faces
are left open. On the 17 M scan it ended with 12,336 open edges. Use it when an open result is fine. Examples: a
rock with an open base, or a mesh you will voxel-remesh anyway.

**`close: outer`** keeps going until the mesh is closed:

1. up to 6 rounds: the faces that block a fill are removed, then the bigger hole is filled again;
2. a last forced fill that closes whatever is still open;
3. the closed parts are joined into one outer skin, and parts buried inside it are dropped.

The vertices of the surface you keep never move. Only the filled patches and the removed bands are new. On the
17 M scan, 99.99 % of the output vertices are input vertices.

"Ends closed" means the WATERTIGHT rule: 0 open edges, 0 edges shared by more than two faces, all faces wound the
same way, the total signed volume is positive, and every part with a negative volume (an inward-facing shell) is a
cavity enclosed by another part: a hollow ball counts, an inside-out part on its own does not. The command checks it
and says so in `watertight_check` in its JSON. Use `close: outer` when the next step needs a closed mesh: baking
cages, 3D printing, voxel or quad steps that keep the volume, or LODs that must not show holes.

What it prints: the stderr log ends with lines such as

```text
[    23.5s] close round 1: 9 loops, 9 sealed, 0 refused, 0 forced (0 pierced fill faces); boundary edges 194 -> 0; eroded 0 faces
[    28.1s] close skin.outer: 1 components in, 0 merged, 0 buried dropped, 0 failed pairs
```

and the JSON on stdout has `"watertight": true` in `watertight_check`.

**Leftovers after `close: outer` (stated honestly).** On the 17 M scan the result is closed, but it is 8 or 9
separate closed parts, not one. Some crossing pairs (thin folded flaps of 110 to 202 faces) could not be joined. 157
of the forced fill faces still cross other faces. Two opt-in keys (`close_skin_arrangement`, `close_resolve_fill_crossings`)
bring it to 7 parts at 3.9 GB peak; they are off by default so `close: outer` gives the same bytes as before. See
[KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md).

**Closed input in, closed output out.** If your input is already closed and the plain clean would open it, `clean`
now runs once more and keeps the closed result. This costs time: +27 % to +99 % on the closed public models where it
fired, and about +25 min on a closed 17 M input (estimated, not measured). Inputs that are already handled are not
touched.

### Hole fill: `minimal`, `refine`, `fair`

```bash
fymesher clean scan.glb -o clean_fair.glb --params '{"fill":"fair"}'
```

- `minimal` (default): the smallest triangulation that closes the hole. It is flat and coarse.
- `refine`: the same patch split to the density of the surrounding mesh.
- `fair`: refined, then smoothed into the surrounding curvature. It is good for curved organic scans (bunny: 2.05 dB
  better downstream). On `main` it also keeps creases that cross the hole: on CAD-like test holes it now beats
  `minimal`. But it still loses more than 1 dB on four scan or generated meshes without creases (a coastal rock
  scan: +6.78 dB worse). That is why `minimal` stays the default.
- For rock and terrain scans, keep `minimal`. Try `fair` on smooth organic shapes and compare.

You can combine keys: `--params '{"close":"outer","fill":"fair"}'`.

| step | 2 M | 8 M | 20 M | 17 M scan | 50 M |
|---|---|---|---|---|---|
| plain `clean` | 51 s (1.9 M: 87-90 s) | 482 s | killed after 900 s (noisy synthetic) | 20.5-21 min, 2.5 GB | ~1-1.5 h, ~7.1 GB (extrapolated) |
| `close: outer` | - | - | - | 33.5-38.2 min (two logged runs), 3.6 GB | ~1.5-1.9 h, ~10.5 GB (extrapolated) |
| `fill: fair` | 32 s (1.5 M) | - | - | 22 min, 2.5 GB | ~1.1 h, ~7.1 GB (extrapolated) |
| `keep_closed` | - | - | - | 28.3 min, 5.8 GB | ~1.4 h, ~16.8 GB (extrapolated) |
| this guide, 1.11 M | plain 16.6 s, 233 MB (ends with 66 open edges); `close: outer` 24.8 s, 570 MB (ends watertight) | | | | |

Most of the time is the first pass's visibility test (about 470 to 585 s of the 17 M clean). The 20 M synthetic
row is an extreme noisy surface. The real 17 M scan finished in about 21 min.

## Step 3: reduce

### `decimate`: direct or with the fast first stage

```bash
fymesher decimate clean.glb -o work.glb --target-faces 1000000 --prepass on
fymesher decimate work.glb -o lod0.glb --target-faces 100000
```

Plain `decimate` uses an error-driven edge collapse that keeps creases. It is the quality path. It got about twice as
fast on 2026-12-15: a 4-ary queue that drops stale entries in place, and the input's buffers are reused instead of
copied. The output bytes did not change from this part. On 20 M triangles it now needs about 2 min and 2.8 GB (before:
4.5 min and 3.6 GB).

**Noise-free meshes no longer stall.** A dense mesh that is exactly flat in places (a CAD export split into small
triangles, a scan with a flat cut) used to crawl: every collapse in a flat region costs exactly zero, and the old order
let one vertex swallow its neighbours over and over, making fans of hundreds of faces. A 2 M-face noise-free mesh took
886 to 1,248 s to reach 100k. Now exact-zero-cost collapses go shortest edge first, and the same job takes 6 to 11 s.
The honest side: this tie order applies to inputs of 20,000 faces or more, and on those that have exactly flat regions
the output is a different (equally valid) mesh than older builds made. On inputs without exact ties (every scan with
noise) the output is byte-identical to before. The same order now also runs in `decimate.qem_vis` and in `remesh`'s
pre-decimation; `quad`, keep-UV and multi-part decimation keep the old order. `FYMESHER_DECIMATE_TIES=key|length`
forces one order everywhere and is recorded in the report. On a held-out set of 16 models, `decimate.qem_vis` had 4
wins, 28 ties, 0 losses against the old order, and a noise-free 207 k-face CAD input that used to crash the hard-surface
quad recipe (exit 101) now runs (exit 0, 20 s). In a 72-cell check on 24 public models, no cell lost more than 1 dB,
and 36 of 36 closed inputs stayed watertight. The effect shows only on exactly flat inputs: on real CAD models it
was small (a gearbox and an engine model got a lower maximum valence, 26 to 19 and 28 to 21; a tractor model got a higher
one, 30 to 41), and on scans there was none.

`--prepass on` adds a fast first stage. The mesh is snapped to a grid of cells, each cell's vertices become one
well-placed vertex, and the normal decimation runs on that smaller mesh (Lindstrom 2000). At 20 M it takes 71 to
78 s against 120 s direct (1.6x; before the faster queue the gap was 3.8x), and it needs 1.7 GB against 2.8 GB. The
gap grows with size. The price:

- it is coarser on sharp hard-surface edges: the error doubled on hard-surface test meshes;
- one hard-surface 20 M test ended with one bad edge and exit 3;
- thin parts thinner than a cell can disappear;
- it carries positions only. It is refused together with `--weights`, `--controls` and `--work`, and it has no
  keep-UV mode.

So: use `--prepass on` for the first big cut of a scan (to about 1 M). Then decimate that result without it to your
LOD budgets. More about the pre-pass, and its default on each command, in the next section.

| step | 2 M | 8 M | 20 M | 17 M scan | 50 M |
|---|---|---|---|---|---|
| `decimate` to 100k, direct | 9.0 s, 325 MB | 54 s, 1.14 GB | 120 s, 2.77 GB | 4.0 min, 3.3 GB (older build, before the faster queue) | not measured since the speed-up; ~12 min, ~9.6 GB before (extrapolated) |
| `decimate` to 100k, noise-free flat input, direct | 6.5 s, 328 MB (1.86 M) | 34 s, 1.31 GB | 72 s, 3.17 GB | - | - |
| `decimate` to 100k, `--prepass on` | 12.3-18.5 s, 285 MB | 25 s, 0.73 GB | 71-78 s, 1.7 GB (older build) | - | 365 s, 4.26 GB (loaded machine; 233 s on a quieter run) |
| LODs 200k / 50k / 12.5k from the pre-passed 20 M | | | 12-13 s each, 0.30 GB | | |
| this guide, 1.11 M to 100k | direct 7.3 s, 204 MB; `--prepass on --prepass-faces 500000` 5.3 s, 132 MB | | | | |

The 2 / 8 / 20 M rows are synthetic: a public mesh split into small triangles plus noise (the "noise-free" row has
no noise). The pre-pass rows were measured before the faster queue, so today they are probably a little faster.

### Keep the textures (keep-UV decimation)

```bash
fymesher run builtin:decimate scan.glb -o keepuv_out --attributes --set decimate.target_faces=200000
```

This keeps UVs, normals, colours and materials, so the existing texture still fits. A scan atlas has many small
UV islands, and each island needs a minimum number of triangles. If the budget is below that floor, the run stops
early, keeps the result, and prints one line that names the floor:

```text
decimate: keep-UV floor: stopped at 23944 faces (target 2902), cause error_bound; UV layout floor 20929 faces (5453 charts, 28345 chart corners): below it only a re-bake (new UV layout) reaches the target
```

Below the floor you need a new UV layout plus a texture bake (see [EVERYDAY.md](EVERYDAY.md#lod-chain)). On the
17 M scan, keep-UV decimation took 4.9 min and 6.1 GB and stopped at 169,515 faces for the 100k and 10k targets.

### `voxel`: always closed, ignores the inside

```bash
fymesher voxel work.glb -o voxel.glb --faces 50000
fymesher voxel work.glb -o voxel_lods --budgets 50000,12000,3000
```

The surface is rebuilt on a voxel grid from the outer visible shell, then reduced to the face count. The result is
always closed and manifold. Inner parts and small holes are gone. Detail smaller than a voxel is lost. `--budgets`
writes one `lod<i>.glb` per budget from one voxel pass.

| step | 2 M | 8 M | 20 M | 17 M scan | 50 M |
|---|---|---|---|---|---|
| `voxel` to 100k | 17.9 s, 414 MB | 51 s, 1.3 GB | 136 s, 3.1 GB | 2.1-2.3 min, 2.4 GB | ~7 min, ~7 GB (extrapolated); with `--prepass on`: 489 s, 4.26 GB (measured, loaded machine; 170 s on a quieter run) |
| `voxel` to 100k, `--prepass on` | | | 85 s, 1.7 GB (130 s, 3.0 GB without) | | |
| this guide, 1.11 M to 50k | 13.5 s, 243 MB | | | | |

### `quad`: on the reduced mesh, not on the scan

```bash
fymesher quad lod0.glb --out quads --budgets 10000,4000
```

It works on the full scan, but slowly (20 M: 332 s, 4.1 GB). Run it on a reduced mesh: from the pre-passed 20 M
mesh, `quad` at 10k took 53 s and 0.34 GB. It writes `lod<k>_quads_v01.obj` (the quads), `lod<k>_v01.glb`,
`quad_report.json` and `work_v01.glb` (the working copy).
Budgets count triangles: a quad counts as 2. Any order works; large budgets (16,000 and 32,000) take about a minute
and two minutes on 44 k to 346 k-face inputs; above about 64,000 the pairing walk dominates.

| step | 2 M | 8 M | 20 M | 17 M scan | 50 M |
|---|---|---|---|---|---|
| `quad` 10k on the full mesh | 104 s, 426 MB | 170 s, 1.7 GB | 332 s, 4.1 GB | 4.2 min, 3.7 GB | ~12 min, ~10.8 GB (extrapolated) |
| `quad` 10k on the pre-passed mesh | | | 53 s, 0.34 GB | | |

### UVs for the reduced mesh

```bash
fymesher uv lod0.glb -o lod0_uv.glb
```

On the 100k reduction of the 17 M scan this took 5.8 min and 0.13 GB. Scan reductions have many charts. On a
synthetic 100k it took 3.5 to 7.2 s.

### The fast first stage: the pre-pass

The pre-pass (`--prepass off|on|auto`) clusters the vertices on a grid before the command runs, to about
`--prepass-faces` faces (default 1.5 M, never below the command's own target). Every command that can take a huge
input has it: `decimate`, `voxel`, `quad`, `clean`, `visibility` and `run`. It prints one line on stderr when it ran
(`note: pre-pass reduced <in> -> <out> faces ...`) and the JSON has a `prepass` object with the error bound. The
default is **off, except on `visibility`**:

| command | default | why (measured) |
|---|---|---|
| `visibility` (summary only) | `auto`: runs above 4 M faces (`--prepass-threshold`) | on 7 held-out multi-layer, debris and scan meshes of 5 to 6 M faces the hidden-area share moved by at most 0.0011, in 0.21 to 0.62x the time. With `--scores`, `--glb` or `-o` the default is off, because per-face scores would refer to the reduced mesh |
| `voxel` | off | on three of seven 5 M test cells it lost thin parts: 7 wire / strut parts of a flyer model (largest gap 2.2 % of the model's size), 16 parts of a double-walled garment model, one part split in two. A silent loss, so it stays opt-in |
| `decimate` | off | doubles the error on hard-surface edges; small gain below 4 M |
| `quad` | off | the quads lose detail (Hausdorff error x3.5 on an 8 M test) |
| `clean` | off | the numbers in the report (open edges, passes) are those of the reduced mesh; the closed-input rule still compares with the original |
| `run` | off | refused with `--attributes`: positions only, no UVs or materials |

```bash
fymesher decimate clean.glb -o pre_on.glb --target-faces 100000 --prepass on --prepass-faces 500000
fymesher decimate clean.glb -o pre_auto.glb --target-faces 100000 --prepass auto   # below 4 M faces it does not run
fymesher visibility clean.glb --dirs 64
fymesher clean scan.glb -o clean_pre.glb --prepass on --prepass-faces 500000
```

Turn it on when the input is above about 4 M faces and you can accept the price in the list above. It is deterministic:
the same bytes at 1, 4 and 16 threads, on all six commands. It handles a model far from the origin (+10,000 units)
correctly since 2026-12-15 (before, it welded distinct vertices and the result was no longer watertight).

### 50 M triangles, measured

A synthetic 49.6 M-face organic mesh (a public mesh split and roughened), build 81beeaf, one run each, on the
reference machine at a load of 9 to 32 (so the times are upper bounds). Exit code 0 on each; the `voxel` and
`decimate` results were watertight. The stored logs (`time -v` and JSON per run) are in the performance study (`docs/perf/study/f1_50m_20261216*`) and reach `main` with it:

| command | wall | peak memory |
|---|---|---|
| `voxel --faces 100000 --prepass on` | 489 s (8.2 min) | 4.26 GB |
| `decimate --target-faces 100000 --prepass on` | 365 s (6.1 min) | 4.26 GB |
| `visibility` (summary, the default `auto`) | 626 s (10.4 min) | 4.26 GB |

A second, quieter run on a 50.6 M-face mesh took 170 s, 233 s and 280 s for the same three commands (4.35 GB). The
same three commands on 19.7 M faces, without and with the pre-pass: `voxel` 130 -> 85 s, 3.0 -> 1.7 GB; `decimate`
304 -> 78 s, 3.5 -> 1.7 GB; `visibility` 367 -> 139 s, 2.5 -> 1.7 GB (the `decimate` direct number is from before the
faster queue; today direct takes about 120 s). Not measured at 50 M: `info`, `diagnose`, `clean`, `quad` (see the
extrapolated cells above), and every command without the pre-pass.

## Step 4: progress and cancel

Every command takes `--progress`:

```bash
fymesher decimate scan.glb -o work.glb --target-faces 1000000 --prepass on --progress progress.jsonl
python3 scripts/progress/reader.py progress.jsonl
```

`--progress stderr`, `--progress fd:3`, `--progress append:FILE` and `--progress FILE` all work, and so does the
environment variable `FYMESHER_PROGRESS`. Each line is one JSON event: stage, stage number, fraction of the stage,
overall fraction and ETA. At most 10 lines per second, and a `heartbeat` every second when nothing changes. The
last line is always `done` or `error` with the exit code. `scripts/progress/reader.py` turns a stream into a
terminal bar:

```text
[#######.......................]  25%  prepass (2/4) 3% of stage  ETA 2s
[##################............]  60%  decimate (3/4) 29% of stage  ETA 3s
[##############################] 100%  done
```

Where a stage has no known fraction (loading, some solvers), the bar says `working`, not a made-up percent. ETAs
are good for `decimate`, `uv` and `quad`, and poor for `remesh` and `voxel`. `clean` gives no ETA at all: it names
the running stage and that stage's fraction, but how long the whole run takes is not known in advance.

**Ctrl-C** (or `kill -TERM`) stops the run within about 0.1 to 0.7 s. It deletes every file the run created and
keeps a file that existed before byte for byte. The exit code is 130. To try it:

```bash
timeout --preserve-status -s INT 3 fymesher clean scan.glb -o cancelled.glb  # exit 130
```

Only `kill -9` can leave a `.fymesher-tmp-*` file behind.
`scripts/lod/make_lods.py`, `scripts/router/route.py` and `scripts/structure/run.py` take the same `--progress` and
also stop cleanly.

Exit codes: 0 ok, 2 error (one line on stderr), 3 written but the WATERTIGHT rule is broken (a closed input gave an
open output; `--allow-open` turns this into 0), 130 cancelled, 101 internal error.

## What does NOT work at this size (limits)

| what | status at 5-50 M | do instead |
|---|---|---|
| generated-mesh consolidation (`recipes/gallery/generated_consolidate.json`) | killed after 30 min at 8.5 GB on the 17 M scan; it is meant for AI-generated meshes anyway | `clean --params '{"close":"outer"}'` |
| LOD chain script `make_lods.py` on the full scan | killed after 30 min on the 17 M scan | reduce to ~1 M first, then run it on the result |
| `clean` at 50 M | not measured; extrapolated ~1-1.5 h plain, ~1.5-1.9 h with `close: outer`, up to ~10.5 GB | run it overnight, or `voxel` if inner detail does not matter |
| `clean` `keep_closed`, keep-UV decimation at 50 M | extrapolated ~16.8 GB and ~17.5 GB: tight on a 16-18 GB machine | reduce first, or use a machine with 32 GB+ |
| `--prepass` with textures | positions only; refused with `--weights`, `--controls`, `--work`; no keep-UV mode | keep-UV decimation without it (slower) |
| `--prepass` on hard-surface scans | 2x the error on sharp edges; one 20 M case ended with exit 3 | direct `decimate` |
| `--prepass` on meshes with thin wires, struts or sheets | parts narrower than a cell can vanish or split (that is why `voxel` has it off) | check the part count in `info` before and after |
| the router `route.py` | runs several full candidates one after another; no measurement at this size | reduce first, then route the reduced mesh |
| `quad` with budgets above ~64,000 triangles | the pairing walk dominates and is not linear | ask for 32,000 or fewer, or quad a reduced mesh ([KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md) 14) |
| function search (`scripts/structure/run.py`) | for CAD-like or simple shapes; declines organic scans; scene mode took over 900 s even on 10k and 325k test meshes | not for scans |
| `uv` on the full scan | measured up to 1.5 M (95 s, 0.9 GB) | unwrap the reduced mesh |
| Blender panel on a big scan | the panel can work on a file without importing it (**Mesh from FILE**) and shows progress, but its default 900 s timeout is too short for a 17 M clean, and it was never driven through a real window | set **Timeout (s)** to 7200; see [BLENDER.md](BLENDER.md#a-big-mesh-in-blender) |
