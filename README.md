# fymesher

**Early 0.1 preview** (the binary still reports `0.0.1`). fymesher is a Rust command-line tool for cleaning, simplifying and remeshing 3D models.
It reads OBJ, GLB, glTF and PLY. Use it to inspect a scan, reduce a game asset to a triangle budget, or build
triangle and quad meshes. The [user guide](docs/guide/README.md) covers large inputs, Blender and known limits.

At low triangle budgets, `decimate` can fold a surface so visible faces point backwards. Check the result and try a higher budget if this happens.
Different system math libraries can slightly change `field` directions and `quad` vertex positions. Vertex and face order can also differ.

AI models wrote and reviewed code in this project.

From the repository root with [Rust](https://rustup.rs) and a C linker installed:

```bash
cargo build --locked --release -p fymesher-cli
target/release/fymesher info examples/quickstart/icosphere.obj
```

The JSON report should show one closed component with 1,280 faces and no boundary edges.
See [Build](#build) for optional Python bindings and [Quickstart](#quickstart) to remesh and score the example.

**Licence:** the default CLI binary and Blender extension are GPL-3.0-or-later. Most source files are
MIT OR Apache-2.0; see [Licence](#licence) for the backend exception and permissive build.

## Commands

<!-- facts:begin subcommands -->

From `fymesher --help` (fymesher 0.0.1):

> fymesher: feature-preserving remeshing (isotropic triangles, quad-dominant) for AI-generated meshes. Inputs: .obj, .glb, .gltf, .ply. Every command prints one JSON object on stdout; human notes and errors go to stderr (errors exit with code 2; exit 3 = watertight rule or orientation check failed, output written; exit 4 = budget missed, output written; 3 wins over 4).

| command | what it does | key flags |
|---|---|---|
| `info <INPUT>` | Topology report + quality metrics of a mesh | `--progress`, `--weld` |
| `diagnose <INPUT>` | Read-only defect report: components (all, classified), non-manifold edges (faces per edge, clusters), boundary loops, duplicate / degenerate faces, T-junctions, orientation, double walls, self-intersections (opt-in), attributes and a verdict with the cleanup commands that address each finding | `--json`, `--progress`, `--mark`, `--mark-max-faces`, `--max-list`, `--weld`, `--debris-area`, `--self-intersections`, `--visibility`, `--uv-overlaps` |
| `features <INPUT>` | Sharp-feature detection summary | `--angle`, `--progress`, `--weld`, `--mode`, `--params`, `--dump`, `--guides`, `--length-per-area` |
| `field <INPUT>` | S4 cross-field (M2): [pre-decimate] -> features -> 4-RoSy field solve; writes \<out>/field_report.json, \<out>/features.json, \<out>/field_dirs.f32 (per face x,y,z of one cross direction), \<out>/singularities.json and, when pre-decimated, \<out>/work.glb | `-o/--out` (required), `--progress`, `--predecimate`, `--weld`, `--features`, `--feature-angle`, `--feature-params`, `--params`, `--guides`, `--thin-bands`, `--thin-min-edges`, `--parallel-nms`, `--allow-open` |
| `decimate <INPUT>` | S1b working copy: pinch-vertex split + crease-aware QEM decimation to N faces | `-o/--output` (required), `--target-faces` (required), `--progress`, `--crease-deg`, `--crease-weight`, `--max-normal-turn-deg`, `--stall-recovery`, `--guard-folds`, `--keep-components`, `--work`, `--weights`, `--controls`, `--allow-open`, `--allow-over-budget`, `--allow-volume-loss`, `--prepass`, `--prepass-faces`, `--prepass-threshold`, `--prepass-crease-deg` |
| `remesh <INPUT>` | Remesh to one output: feature-preserving isotropic triangles (--mode tri, the default) or one quad LOD (--mode quad\|quad-dominant) | `-o/--output` (required), `--progress`, `--target-edge`, `--target-faces`, `--target-rel`, `--iterations`, `--feature-angle`, `--guides`, `--weld`, `--mode`, `--features`, `--predecimate`, `--budget-iterations`, `--guarded`, `--no-repair`, `--backend`, `--allow-open`, `--allow-over-budget` |
| `quad <INPUT>` | M3 quads: working copy -> cross-field -> backend extraction -> cleanup -> ring-collapse LODs at the budgets -> Hoppe refit to the input (the cleaned HIGH). | `-o/--out` (required), `--budgets` (required), `--progress`, `--mode`, `--backend`, `--params`, `--rb-params`, `--work`, `--guides`, `--allow-open`, `--allow-over-budget`, `--prepass`, `--prepass-faces`, `--prepass-threshold`, `--prepass-crease-deg` |
| `guide-check <MESH>` | M4 gate check of one output against a guide file: exact loops exist, flow-stroke alignment, poles, mirror identity | `--guides` (required), `--surface` (required), `--s0` (required), `--progress`, `--params`, `--report`, `--lod` |
| `dist <REFERENCE> <CANDIDATE>` | Dense distance between two surfaces (area samples of both + their vertices): Hausdorff, mean, p99 both ways | `--progress`, `--samples`, `--cand-bench-frame` |
| `score <REFERENCE> <CANDIDATE>` | Compare two meshes: Hausdorff / mean distance + quality of the second | `--progress`, `--weld` |
| `clean <INPUT>` | S1 clean of a raw double-shell HIGH (T210 method): visibility drop, strip, repairs, manifold fix, seal, passes. | `-o/--output` (required), `--progress`, `--report`, `--params`, `--allow-open`, `--prepass`, `--prepass-faces`, `--prepass-threshold`, `--prepass-crease-deg` |
| `visibility <INPUT>` | Per-face visibility score (ray escapes towards a set of view directions) and the mesh's hidden share. | `--dirs`, `--progress`, `--seed`, `--cone`, `--views`, `--ground-z`, `--eps`, `--weld`, `--scores`, `--glb`, `-o/--output`, `--allow-open`, `--prepass`, `--prepass-faces`, `--prepass-threshold`, `--prepass-crease-deg` |
| `validate-guides <GUIDES>` | Validate a guide file | `--progress` |
| `mirror-asym <MESH>` | Mirror asymmetry of a surface at a plane: dense two-way distance between the mesh and its mirror image | `--axis`, `--progress`, `--offset`, `--samples` |
| `voxel <INPUT>` | Voxel remesh of the outer visible shell (closed, manifold), or the voxel + QEM ladder (--budgets) | `-o/--output` (required), `--progress`, `--faces`, `--cell`, `--budgets`, `--no-project`, `--sharp`, `--solid`, `--weld`, `--allow-open`, `--allow-over-budget`, `--prepass`, `--prepass-faces`, `--prepass-threshold`, `--prepass-crease-deg` |
| `uv <INPUT>` | Automatic UV unwrap (charts + LSCM / ARAP + bitmap packing): 0 flipped and 0 overlapping UV triangles, every UV in [0, 1]; positions, other UV sets, normals and materials pass through. | `-o/--output` (required), `--progress`, `--set`, `--texture-size`, `--margin-px`, `--max-stretch`, `--max-stretch-linf`, `--max-charts`, `--params`, `--developable`, `--quad-loops`, `--upright`, `--up-axis`, `--stack-symmetric`, `--wrap`, `--link-images`, `--allow-open` |
| `bake` | Native high-to-low surface baker (MikkTSpace tangents, uniform or surveyed BVH cage, CPU + vendor-neutral WebGPU stage): writes PNG maps (8 / 16 bit), low_baked.glb and bake_report.json into --out | `--high` (required), `--low` (required), `--progress`, `-o/--out`, `--maps`, `--size`, `--tile-size`, `--margin-px`, `--supersample`, `--rays`, `--seed`, `--normal-y`, `--bit-depth`, `--cage`, `--max-distance`, `--ao-distance`, `--thickness-distance`, `--backface-cos`, `--no-closest-fallback`, `--auto-unwrap`, `--orm`, `--force-textures`, `--double-sided`, `--no-glb`, `--match-by-name`, `--udim`, `--height-range`, `--probe-only`, `--backend`, `--params`, `--allow-open` |
| `bench-score <REFERENCE> <CANDIDATE>` | Benchmark metrics of a candidate against a reference (ROUTER_v02 5.3): visible-weighted two-sided distances, normal deviation, 32-view silhouettes, a bake proxy, topology. | `--design`, `--progress`, `--unreg`, `--delta-inj`, `--degrader-calibrated`, `--generated-no-truth`, `--samples`, `--seed`, `--json` |
| `bench <CONFIG>` | M6 bench: run a benchmark spec JSON across props and arms (tri_iso, tri_qem, quad_a, quad_guides, route_b_lod0), writing resumable per-arm outputs and dense distances | `--dry-run`, `--progress`, `--only`, `--out` |
| `modules` | List registered router modules, their contracts, inputs, outputs and parameter docs | `--json`, `--progress`, `--kind`, `--class` |
| `recipes` | List embedded builtin router recipes (`builtin:\<NAME>`) | `--json`, `--progress` |
| `run <RECIPE> <INPUT>` | Execute a linear router recipe JSON file or `builtin:\<NAME>` on an input mesh, writing `run.json` and saved outputs to `--out` | `-o/--out` (required), `--progress`, `--candidate`, `--set`, `--save`, `--weld`, `--provenance`, `--explain`, `--attributes`, `--embed-images`, `--link-images`, `--allow-open`, `--allow-over-budget`, `--prepass`, `--prepass-faces`, `--prepass-threshold`, `--prepass-crease-deg` |

Generated from the CLI's own help text; `fymesher <command> --help` has every flag, `docs/API.md` the details.

<!-- facts:end subcommands -->

## Where we are

Start with `diagnose` for a defect report or `decimate` for a smaller mesh. `clean` can remove hidden geometry,
including intentional inner parts. Keep the original and inspect the output. A closed input that fails the
watertight check can still produce a file (exit 3); a missed budget can also produce a file (exit 4).
See [known problems](docs/guide/KNOWN_PROBLEMS.md) before relying on a result.

- **Recipes:** `modules` lists available stages and writers. `recipes` lists built-in pipelines; `run` accepts
  a recipe name or JSON file. Use `--attributes` with compatible stages to keep UVs, textures and other attributes.
- **Levels of detail:** [make_lods.py](scripts/lod/README.md) can keep existing UVs or bake new maps.
  The [router](scripts/router/README.md) can try several methods and score their results. No method wins on
  every input: in the [original five-prop benchmark](docs/m6/BENCH_v02.md), none beat the voxel baseline overall.
- **Thin separate bush leaves** (opt-in): replace `bush.glb` with your own bush mesh in `fymesher run builtin:decimate bush.glb -o lod --attributes --set decimate.target_faces=1000 --set 'decimate.thin_leaves={"uv":[0.5,0,1,1],"seed":17}'`. Replace the example UV0 rectangle `[min_u,min_v,max_u,max_v]` with one containing only whole leaf islands, clear of all support UVs. No automatic detection: at least two separate leaf components and some support are required; partial triangles, mixed welded components and vertex controls are refused. Each vertex-connected leaf group is one unit. From the same input and seed, smaller targets keep prefixes of the same order within the leaves' input face share. Survivors grow by the square root of the total-to-kept leaf area ratio (at most 2×) about their vertex nearest the original support. Attribute QEM gets the remaining budget; it can stall or move branches away from those pivots. See `decimate[].thin_leaves` and `decimate[].support` in the report. Not designed for individual leaflets on palm fronds.
- **Quads:** the default backend uses a cross-field. The alternative QuadWild-style backend is GPL.
  The optional `quadriflow` feature needs a separately installed QuadriFlow executable.
- **Tools:** the [Blender extension](blender_addon/README.md) calls the CLI. The [MCP server](mcp/README.md)
  exposes a subset of commands; `render_views` and `propose_guides` are stubs. The Python bindings accept NumPy
  arrays. `python/jax_fields` contains experimental direction-field energies.

See [project status](docs/STATUS.md) for measured results and [the roadmap](docs/ROADMAP.md) for proposed work.

## Build

Needs a Rust toolchain (stable, via [rustup](https://rustup.rs)) and a C toolchain (`cc`, e.g. `build-essential`) for
linking and the `psm` assembly shim; there are no C++ dependencies or submodules. The Python steps additionally need
[uv](https://docs.astral.sh/uv/).

```bash
# From the root of your checkout:
export PATH=$HOME/.cargo/bin:$PATH          # rustup toolchain in user space (skip if cargo is already on PATH)
cargo test --locked                          # default workspace members
cargo build --locked --release -p fymesher-cli   # -> target/release/fymesher (a few minutes cold, machine-dependent; 1m14s, 1m44s and 3m22s measured)
```

Python (optional: JAX field prototypes, bindings, Blender add-on and MCP tests). jax 0.12 needs Python >= 3.12:

```bash
uv venv --python 3.12 --python-preference only-managed .venv     # downloads CPython 3.12 if missing
uv pip install --python .venv/bin/python -r requirements-dev.txt  # pinned deps + jax_fields (editable), ~0.5 GB installed
source .venv/bin/activate
maturin develop --locked --release -m crates/fymesher-py/Cargo.toml  # builds + installs the PyO3 module `fymesher`
python -m pytest                                                  # tests that run the CLI skip (reason printed) when none is built
```

`--python-preference only-managed` keeps uv from picking another `python3.12` from PATH. The dev install includes `manifold3d` (Apache-2.0) for the exact boolean unions of
the function search (`scripts/structure`). Plain
`python3.12 -m venv .venv` + `pip install -r requirements-dev.txt` works too; CI does that (`.github/workflows/ci.yml`).
`fymesher-py` is not a default workspace member (it is a Python extension module): build it with maturin, not `cargo test`.
How a change gets in (gates, regenerating this README, review): `docs/CONTRIBUTING.md`.

## Quickstart

`examples/quickstart/icosphere.obj` is a 37 KB closed icosphere (642 vertices, 1280 triangles). From the repo root,
after `cargo build --locked --release -p fymesher-cli`:

```bash
target/release/fymesher info examples/quickstart/icosphere.obj
```

`info` prints one JSON object. Expected output (abridged; the full text is `examples/quickstart/expected_info.json`):

```json
{
  "area": 12.506491346533249,
  "bbox_diag": 3.4641016151377544,
  "input": "examples/quickstart/icosphere.obj",
  "quality": { "closed_manifold": true, "components": 1, "faces": 1280, "vertices": 642, "min_angle_deg": 54.099321946378346, "...": "..." },
  "topology": { "boundary_edges": 0, "closed_manifold": true, "components": 1, "edges": 1920, "euler": 2, "faces": 1280, "vertices": 642, "...": "..." }
}
```

Remesh it to about 320 faces and score the result against the input:

```bash
mkdir -p out
target/release/fymesher remesh examples/quickstart/icosphere.obj -o out/sphere320.obj --target-faces 320
target/release/fymesher score examples/quickstart/icosphere.obj out/sphere320.obj
```

`remesh` reports `"output_faces": 292`, `"closed_manifold": true`, `"components": 1` and a Hausdorff distance of about
0.025 (unit sphere); `score` repeats the distance and quality blocks. `out/` is git-ignored.

More (replace `prop.glb` / `prop.obj` with your own mesh; see `docs/API.md`):

```bash
target/release/fymesher info prop.glb
target/release/fymesher remesh prop.obj -o out.obj --target-faces 3200 --guides examples/guides/barrel_v01.json
PYTHONPATH=mcp python -m fymesher_mcp.server   # MCP over stdio (mcp/README.md)
```

## Verified performance

Generated from the committed measurement files in `docs/perf/` (provenance under each table). Before = the commit before
the M1 memory work, after = main when measured.

<!-- facts:begin performance -->

**M1 memory work, large synthetic meshes (21-31 M triangles), peak RSS before vs after** (`docs/perf/m1_large_server_20261204.csv`)

| mesh | stage | before MB | after MB | after/before | before wall | after wall | exit codes |
|---|---|---:|---:|---:|---:|---:|---|
| ico10 | clean | 6949 | 4298 | 0.62 | 4:21.62 | 4:12.43 | 0/0 |
| ico10 | info | 3972 | 2267 | 0.57 | 1:12.80 | 0:38.91 | 0/0 |
| ico10 | featdih | 4037 | 1845 | 0.46 | 1:01.12 | 0:09.06 | 0/0 |
| ico10 | featvote | 4007 | 2556 | 0.64 | 0:43.49 | 0:19.23 | 0/0 |
| ico10 | decimate | 5665 | 3944 | 0.70 | 4:07.94 | 3:18.80 | 0/0 |
| ico10 | remesh | 5696 | 3945 | 0.69 | 5:29.92 | 4:41.33 | 0/0 |
| box_31 | clean | 9881 | 6014 | 0.61 | 3:43.55 | 2:58.56 | 0/0 |
| box_31 | info | 4677 | 2745 | 0.59 | 1:47.84 | 0:42.89 | 0/0 |
| box_31 | featdih | 5181 | 2701 | 0.52 | 1:40.78 | 0:16.43 | 0/0 |
| box_31 | featvote | 5211 | 4041 | 0.78 | 3:53.32 | 3:03.10 | 0/0 |
| box_31 | decimate | 7283 | 5731 | 0.79 | 7:45.60 | 6:21.30 | 0/0 |
| box_31 | remesh | 7381 | 5732 | 0.78 | 8:40.40 | 7:10.76 | 0/0 |

- measured: peak RSS (/usr/bin/time -v "Maximum resident set size", kB) and wall time (m:ss) of six CLI stages, one run each, run one after another
- stages: clean = fymesher clean; info = fymesher info; featdih / featvote = fymesher features --mode dihedral / voting; decimate = fymesher decimate --target-faces 20000; remesh = fymesher remesh --target-faces 3200 (tri); all but clean read the before-arm clean output
- meshes: ico10 = icosphere, 10 subdivisions, 20,971,520 triangles (seed 1); box_31 = cube, 1600 x 1600 grid per side, noise 0.0005, seed 7, 30,720,000 triangles
- before: x0 = commit 82e0955 (the parent of fb8f167, the first M1 memory commit)
- after: xn = commit 466da03 (main on 2026-12-04)
- host: benchmark server, 64 cores, 503 GB RAM (shared machine: wall times are indicative only)
- date: 2026-12-04
- reproduce: meshes from scripts/memory/gen_mesh.py (ico 10 --seed 1; box 1600 --noise 0.0005 --seed 7), then each accept.sh stage command through scripts/memory/measure.sh for both binaries, one after another (docs/status/FYM-M1h.md §M1.8); the one-off wrapper that sequenced the run is not committed
- identity (`docs/perf/m1_large_server_20261204_identity.csv`): 34 of 34 output comparisons same, 0 differ

**M1 memory work, mid synthetic meshes (2.2-2.6 M triangles), peak RSS before vs after** (`docs/perf/m1_mid_devbox_20261204.csv`)

| mesh | stage | before MB | after MB | after/before | before wall | after wall | exit codes |
|---|---|---:|---:|---:|---:|---:|---|
| box | clean | 735 | 445 | 0.61 | - | - | 0/0 |
| box | info | 236 | 132 | 0.56 | - | - | 0/0 |
| box | featdih | 171 | 101 | 0.60 | - | - | 0/0 |
| box | featvote | 220 | 139 | 0.63 | - | - | 0/0 |
| box | decimate | 329 | 237 | 0.72 | - | - | 0/0 |
| box | remesh | 365 | 226 | 0.62 | - | - | 0/0 |
| ico | clean | 875 | 545 | 0.62 | - | - | 0/0 |
| ico | info | 305 | 178 | 0.58 | - | - | 0/0 |
| ico | featdih | 257 | 121 | 0.47 | - | - | 0/0 |
| ico | featvote | 261 | 166 | 0.63 | - | - | 0/0 |
| ico | decimate | 388 | 284 | 0.73 | - | - | 0/0 |
| ico | remesh | 425 | 269 | 0.63 | - | - | 0/0 |

- measured: peak RSS (/usr/bin/time -v "Maximum resident set size") of six CLI stages, one run each; wall time not recorded; ratio = after/before from the kB values
- units: peak_mb = the measuring script's integer kB / 1024, i.e. truncated to whole MB (not rounded)
- stages: clean = fymesher clean; info = fymesher info; featdih / featvote = fymesher features --mode dihedral / voting; decimate = fymesher decimate --target-faces 20000; remesh = fymesher remesh --target-faces 3200 (tri); all but clean read the before-arm clean output
- meshes: box = double-shell cube (300 x 300 grid per side, inner copy at 0.97, 0.2 % holes, noise 0.0005, seed 7), 2,155,610 triangles; ico = double-shell icosphere (8 subdivisions, inner copy at 0.97, 0.1 % holes, seed 3), 2,618,894 triangles
- before: x0 = commit 82e0955 (the parent of fb8f167, the first M1 memory commit)
- after: xn = commit 466da03 (main on 2026-12-04)
- host: dev box, AMD Ryzen 7 5800X, 16 threads, 54 GB RAM
- date: 2026-12-04
- noise: box info before-arm peak RSS varies about 7 % run to run (5 repeats: 244-253 MB)
- outputs: all 12 outputs per mesh of the after arm equal the before arm
- reproduce: `scripts/memory/accept.sh X0_CLI XN_CLI OUTDIR mid` (harness: scripts/memory/README.md; docs/status/FYM-M1h.md §M1.8)

**Router builtin recipes vs legacy CLI, 2.6 M-triangle double-shell peak RSS** (`docs/perf/router_rss_20261207.csv`)

| mesh | stage | before MB | after MB | after/before | before wall | after wall | exit codes |
|---|---|---:|---:|---:|---:|---:|---|
| ds_ico8 | clean | 541 | 542 | 1.00 | 0:54.97 | 0:53.99 | 0/0 |
| ds_ico8 | decimate | 562 | 563 | 1.00 | 0:11.13 | 0:10.49 | 0/0 |
| ds_ico8 | visibility | 381 | 382 | 1.00 | 0:26.94 | 0:38.39 | 0/0 |

- measured: median peak RSS (/usr/bin/time -v "Maximum resident set size", kB) and wall time (m:ss) of 3 interleaved runs per arm, release CLI, RAYON_NUM_THREADS=8
- stages: clean = clean vs run builtin:clean; decimate = decimate --target-faces 100000 vs run builtin:decimate --set decimate.target_faces=100000; visibility = visibility vs run builtin:visibility
- meshes: ds_ico8 = double-shell icosphere, 8 subdivisions, 2,621,440 triangles (scripts/perf/double_shell_ico.py <tmp>/ds8.glb 8, FNV-1a 64 28ab6671ce6e7647)
- before: x0 = legacy CLI subcommands (fymesher clean / decimate / visibility) on commit cc48245
- after: xn = linear router subcommand (fymesher run builtin:{clean,decimate,visibility}) on commit cc48245
- host: Linux 7.0.0-44-generic, 16 logical CPUs (shared dev box: wall times indicative)
- date: 2026-12-07
- reproduce: python3 scripts/perf/double_shell_ico.py <tmp>/ds8.glb 8, then 3 interleaved /usr/bin/time -v runs per stage at RAYON_NUM_THREADS=8 under prlimit --as=8000000000

**Router remesh, quad, and field-predec builtin recipes vs legacy CLI, 2.6 M-triangle double-shell peak RSS** (`docs/perf/router_rss_l1b4_20261208.csv`)

| mesh | stage | before MB | after MB | after/before | before wall | after wall | exit codes |
|---|---|---:|---:|---:|---:|---:|---|
| ds_ico8 | remesh | 534 | 534 | 1.00 | 0:16.50 | 0:16.49 | 0/0 |
| ds_ico8 | quad | 624 | 624 | 1.00 | 0:18.21 | 0:18.18 | 0/0 |
| ds_ico8 | field-predec | 564 | 564 | 1.00 | 0:11.39 | 0:11.90 | 0/0 |

- measured: median peak RSS (/usr/bin/time -v "Maximum resident set size", kB) and wall time (m:ss) of 3 interleaved runs per arm, release CLI, RAYON_NUM_THREADS=8
- stages: remesh = remesh --target-faces 20000 vs run builtin:remesh --set remesh.target_faces=20000; quad = quad --budgets 800 vs run builtin:quad --set quad.budgets=[800]; field-predec = field --predecimate 20000 vs run builtin:field-predec --set budget.tris=20000
- meshes: ds_ico8 = double-shell icosphere, 8 subdivisions, 2,621,440 triangles (scripts/perf/double_shell_ico.py <tmp>/ds8.glb 8, FNV-1a 64 28ab6671ce6e7647)
- before: x0 = legacy CLI subcommands (fymesher remesh / quad / field)
- after: xn = linear router subcommand (fymesher run builtin:{remesh,quad,field-predec})
- host: Linux 7.0.0-44-generic, 16 logical CPUs (shared dev box: wall times indicative)
- date: 2026-12-08
- reproduce: python3 scripts/perf/double_shell_ico.py <tmp>/ds8.glb 8, then 3 interleaved /usr/bin/time -v runs per stage at RAYON_NUM_THREADS=8 under prlimit --as=8000000000

**V1 visibility: peak RSS and wall of `fymesher visibility` (after = xn) against `fymesher clean` on the same mesh (before = x0, the memory budget the brief set); hidden share of each mesh** (`docs/perf/visibility_devbox_20261205.csv`)

| mesh | stage | before MB | after MB | after/before | before wall | after wall | exit codes |
|---|---|---:|---:|---:|---:|---:|---|
| ico | visibility | 8 | 8 | 0.99 | 0:00.01 | 0:00.01 | 0/0 |
| cyl | visibility | 8 | 8 | 1.01 | 0:00.01 | 0:00.01 | 0/0 |
| crate | visibility | 37 | 18 | 0.48 | 0:14.44 | 0:00.36 | 0/0 |
| ds_ico6 | visibility | 42 | 32 | 0.77 | 0:01.62 | 0:01.20 | 0/0 |
| ds_ico8 | visibility | 541 | 380 | 0.70 | 0:55.58 | 0:28.57 | 0/0 |

- measured: /usr/bin/time -v (Maximum resident set size, kB; Elapsed wall m:ss) of one run each, run one after another under timeout 300 + prlimit --as=8 GB; x0 = `fymesher clean <mesh> -o out.glb`, xn = `fymesher visibility <mesh> --scores s.json` (defaults: 64 directions, full sphere, weld 0)
- columns after wall (xn rows only, from the visibility JSON): faces; never_seen = score == 0 (faces, count share, area share); area shares of score < 0.05 and < 0.25; inner_only_area_share = seen only from the inner side; components (edge-connected, welded) and how many are never seen at all; mean_score = area-weighted
- meshes: ico = examples/quickstart/icosphere.obj (1,280 tris); cyl = examples/guides/make_cylinder.py default (2,400 tris); crate = out/m1_v02/crate/eq_voting_66998_v01.glb of the main checkout (untracked local M1 artefact, 73,325 tris); ds_ico6 / ds_ico8 = double-shell icosphere (outer radius 1 + inner copy at 0.97, f32 GLB), 6 / 8 subdivisions per shell: 163,840 / 2,621,440 tris (generator: `python3 scripts/perf/double_shell_ico.py ds_ico6.glb 6`, resp. `... 8`)
- expected: ds_ico6 / ds_ico8 never_seen = exactly the inner shell (count share 0.5, area share 0.97^2 / (1 + 0.97^2) = 0.4848)
- commit: 3e4d4d9 (main; measured on its pre-merge tree, crates/ identical); release build. Re-run with revised tolerances (default eps 1e-4 x bbox diagonal, recentred ray test, world-space slack): ico, cyl, ds_ico6, ds_ico8 hidden-share columns identical, peaks within 1%; crate never_seen 27,777 faces (0.3788 / 0.0645; the eps default alone: with --eps 2e-4 it is 27,733 again)
- host: dev box, AMD Ryzen 7 5800X, 16 threads, 54 GB RAM (shared with other jobs: wall times are indicative only)
- date: 2026-12-05

MB = MiB: a `peak_kb` column is printed as kB / 1024 rounded to whole MB; a `peak_mb` column is printed as recorded (its `units` line says how it was derived). after/before = a `ratio` column when present (cross-checked against the peaks), else computed from the peaks. before = x0, after = xn. A number without a CSV here is not a claim.

<!-- facts:end performance -->

## Tests

<!-- facts:begin tests -->

Counted, not run: `cargo test --locked -- --list` over the default workspace members (fymesher-cli, fymesher-core, fymesher-mikk, fymesher-quadriflow, fymesher-quadwild) lists **2170 tests** (20 of them `#[ignore]`d, run with `-- --ignored`); `python -m pytest --collect-only -q` collects **2206 tests** (514 deselected by default without the benchmark cache).

| suite | target | tests | ignored |
|---|---|---:|---:|
| cargo fymesher-cli | tests/a11_attr_nonmanifold.rs | 2 | 0 |
| cargo fymesher-cli | tests/a12_multipart_attrs_cli.rs | 5 | 0 |
| cargo fymesher-cli | tests/a13_sheets_cli.rs | 2 | 0 |
| cargo fymesher-cli | tests/a14_outer_skin_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/a14v_hostile_cli.rs | 2 | 0 |
| cargo fymesher-cli | tests/a15_floor_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/a4_attributes_sidecar_overwrite.rs | 7 | 0 |
| cargo fymesher-cli | tests/a6_sidecar_names.rs | 14 | 0 |
| cargo fymesher-cli | tests/attributes_cli.rs | 4 | 0 |
| cargo fymesher-cli | tests/attributes_cli_step2.rs | 4 | 0 |
| cargo fymesher-cli | tests/attributes_cli_step3.rs | 8 | 0 |
| cargo fymesher-cli | tests/attributes_remesh_cli.rs | 8 | 0 |
| cargo fymesher-cli | tests/attributes_voxel_cli.rs | 7 | 0 |
| cargo fymesher-cli | tests/bench_score_cli.rs | 12 | 0 |
| cargo fymesher-cli | tests/bh1_budget_cli.rs | 19 | 1 |
| cargo fymesher-cli | tests/bk3_bake_cli.rs | 4 | 0 |
| cargo fymesher-cli | tests/bk6_bake_same_file.rs | 2 | 0 |
| cargo fymesher-cli | tests/c2_attrs_close_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/c3_ray_speed_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/cli.rs | 87 | 2 |
| cargo fymesher-cli | tests/cli_flag_gaps.rs | 19 | 0 |
| cargo fymesher-cli | tests/d4_tie_env_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/d4v_cli_fuzz.rs | 3 | 0 |
| cargo fymesher-cli | tests/dc1_decimate_default.rs | 5 | 0 |
| cargo fymesher-cli | tests/dc3_keep_components_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/dc3f_fail_closed_cli.rs | 5 | 0 |
| cargo fymesher-cli | tests/dc3g_guarded_lineage_cli.rs | 8 | 0 |
| cargo fymesher-cli | tests/dc3tri_cli.rs | 2 | 0 |
| cargo fymesher-cli | tests/dg1_diagnose_cli.rs | 6 | 0 |
| cargo fymesher-cli | tests/dg2_diagnose_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/dg3_plan_cli.rs | 8 | 0 |
| cargo fymesher-cli | tests/doc_bake_recipe.rs | 1 | 0 |
| cargo fymesher-cli | tests/f1_findings.rs | 6 | 0 |
| cargo fymesher-cli | tests/fix211_clean_and_bake_failopen.rs | 3 | 0 |
| cargo fymesher-cli | tests/fix222_adv_shouldfix.rs | 9 | 0 |
| cargo fymesher-cli | tests/fix281_silent_texture_drop.rs | 3 | 0 |
| cargo fymesher-cli | tests/fix295_recovery_drift_cli.rs | 7 | 1 |
| cargo fymesher-cli | tests/fix303_decimate_volume_note_cli.rs | 6 | 1 |
| cargo fymesher-cli | tests/fix318c_scratch_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/fix319_decimate_volume_stop_cli.rs | 9 | 3 |
| cargo fymesher-cli | tests/fix328_report.rs | 15 | 0 |
| cargo fymesher-cli | tests/fix329_report.rs | 12 | 0 |
| cargo fymesher-cli | tests/fix333_decimate_floor_per_part_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/fix340_close_outer.rs | 4 | 0 |
| cargo fymesher-cli | tests/fix342_guide_check_hostile.rs | 5 | 0 |
| cargo fymesher-cli | tests/fix345_floor_freeze_cli.rs | 6 | 0 |
| cargo fymesher-cli | tests/fix347_bake_honest.rs | 4 | 0 |
| cargo fymesher-cli | tests/fix365_decimate_folds.rs | 3 | 0 |
| cargo fymesher-cli | tests/gm1_consolidate_cli.rs | 5 | 1 |
| cargo fymesher-cli | tests/gm1v_cli.rs | 2 | 0 |
| cargo fymesher-cli | tests/gm4_recipe_closed_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/help_snapshot.rs | 2 | 0 |
| cargo fymesher-cli | tests/i14_progress_stages.rs | 5 | 0 |
| cargo fymesher-cli | tests/io1_formats_cli.rs | 4 | 0 |
| cargo fymesher-cli | tests/io1v_validation_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/leaf_thinning.rs | 1 | 0 |
| cargo fymesher-cli | tests/legacy_golden.rs | 7 | 2 |
| cargo fymesher-cli | tests/multipart_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/p1_progress.rs | 15 | 0 |
| cargo fymesher-cli | tests/p3_prepass_cli.rs | 5 | 1 |
| cargo fymesher-cli | tests/p5_prepass_every_command.rs | 9 | 0 |
| cargo fymesher-cli | tests/progress_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/q3_flow_tears.rs | 2 | 0 |
| cargo fymesher-cli | tests/q3_quad_timing.rs | 4 | 0 |
| cargo fymesher-cli | tests/qem_vis_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/quad_empty_lod.rs | 3 | 0 |
| cargo fymesher-cli | tests/quad_empty_lod_guided.rs | 3 | 0 |
| cargo fymesher-cli | tests/quad_halfmode.rs | 2 | 0 |
| cargo fymesher-cli | tests/rm1f_orientation_cli.rs | 11 | 0 |
| cargo fymesher-cli | tests/router_cli.rs | 13 | 0 |
| cargo fymesher-cli | tests/sentinels.rs | 8 | 0 |
| cargo fymesher-cli | tests/sk1_skin_passthrough.rs | 18 | 0 |
| cargo fymesher-cli | tests/str7_bench_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/str7_outputs_cli.rs | 2 | 0 |
| cargo fymesher-cli | tests/str7_remesh_uv_cli.rs | 12 | 0 |
| cargo fymesher-cli | tests/str7_scale_quad_cli.rs | 7 | 0 |
| cargo fymesher-cli | tests/t34_findings.rs | 4 | 0 |
| cargo fymesher-cli | tests/t37_controls_cli.rs | 1 | 0 |
| cargo fymesher-cli | tests/t37_findings.rs | 2 | 0 |
| cargo fymesher-cli | tests/t37_legacy_params.rs | 2 | 0 |
| cargo fymesher-cli | tests/t38_p3_controls_ids.rs | 3 | 0 |
| cargo fymesher-cli | tests/t38_p3_messages.rs | 3 | 0 |
| cargo fymesher-cli | tests/t38_p3_symlink_outputs.rs | 4 | 0 |
| cargo fymesher-cli | tests/t39_unknown_params.rs | 4 | 0 |
| cargo fymesher-cli | tests/t41_backlog_sweep.rs | 4 | 0 |
| cargo fymesher-cli | tests/t43_determinism_sweep.rs | 2 | 0 |
| cargo fymesher-cli | tests/thread_pool_cli.rs | 3 | 0 |
| cargo fymesher-cli | tests/uv1_cli.rs | 6 | 0 |
| cargo fymesher-cli | tests/uv3_never_silent.rs | 5 | 0 |
| cargo fymesher-cli | tests/uv4_keep_used_set.rs | 7 | 0 |
| cargo fymesher-cli | tests/voxel_cli.rs | 17 | 0 |
| cargo fymesher-cli | tests/w1_material_passthrough.rs | 20 | 0 |
| cargo fymesher-cli | tests/wt1_watertight.rs | 9 | 0 |
| cargo fymesher-cli | unit src/main.rs | 23 | 0 |
| cargo fymesher-core | tests/a11_nonmanifold_cut.rs | 9 | 0 |
| cargo fymesher-core | tests/a12_multipart_attrs.rs | 7 | 0 |
| cargo fymesher-core | tests/a13_floor.rs | 5 | 0 |
| cargo fymesher-core | tests/a13_remedies.rs | 6 | 0 |
| cargo fymesher-core | tests/a14_outer_skin_attrs.rs | 7 | 0 |
| cargo fymesher-core | tests/a14v_validate_stack.rs | 9 | 0 |
| cargo fymesher-core | tests/a15_keep_uv_floor.rs | 4 | 0 |
| cargo fymesher-core | tests/a6_decimate_normals.rs | 5 | 0 |
| cargo fymesher-core | tests/a6_decimate_normals_mutant.rs | 1 | 0 |
| cargo fymesher-core | tests/a6_mtllib_readings.rs | 6 | 0 |
| cargo fymesher-core | tests/a7_normal_creases.rs | 7 | 0 |
| cargo fymesher-core | tests/a8_normal_repair.rs | 18 | 0 |
| cargo fymesher-core | tests/a9_normal_quadric.rs | 10 | 0 |
| cargo fymesher-core | tests/attributes_slide.rs | 16 | 0 |
| cargo fymesher-core | tests/attributes_step1.rs | 2 | 0 |
| cargo fymesher-core | tests/attributes_step1_extra.rs | 23 | 0 |
| cargo fymesher-core | tests/attributes_step2.rs | 10 | 0 |
| cargo fymesher-core | tests/attributes_step2_validate.rs | 4 | 0 |
| cargo fymesher-core | tests/attributes_step3.rs | 20 | 0 |
| cargo fymesher-core | tests/b1_modules.rs | 4 | 0 |
| cargo fymesher-core | tests/bench_metrics.rs | 46 | 0 |
| cargo fymesher-core | tests/bk3_bake_s1_s3.rs | 19 | 0 |
| cargo fymesher-core | tests/bk3_bake_s5_s6.rs | 3 | 0 |
| cargo fymesher-core | tests/bk3v_validation.rs | 5 | 0 |
| cargo fymesher-core | tests/bk5_known_gaps.rs | 11 | 0 |
| cargo fymesher-core | tests/bk7_bake_fast.rs | 3 | 0 |
| cargo fymesher-core | tests/bvh_nocopy_g7v.rs | 9 | 0 |
| cargo fymesher-core | tests/c1_close_outer.rs | 8 | 0 |
| cargo fymesher-core | tests/c2_closed_input.rs | 11 | 1 |
| cargo fymesher-core | tests/c2_decimate_coincident.rs | 7 | 0 |
| cargo fymesher-core | tests/c3_one_skin.rs | 7 | 0 |
| cargo fymesher-core | tests/c3b_close_switches.rs | 2 | 0 |
| cargo fymesher-core | tests/c3bm_interaction.rs | 1 | 0 |
| cargo fymesher-core | tests/clean_edge_cases.rs | 9 | 0 |
| cargo fymesher-core | tests/clean_g9.rs | 4 | 0 |
| cargo fymesher-core | tests/clean_pins.rs | 3 | 0 |
| cargo fymesher-core | tests/close_g9.rs | 1 | 0 |
| cargo fymesher-core | tests/d3_flat_dense.rs | 2 | 0 |
| cargo fymesher-core | tests/d3_legacy_ties.rs | 1 | 0 |
| cargo fymesher-core | tests/d4_tie_env.rs | 1 | 0 |
| cargo fymesher-core | tests/d4_tie_order_internal.rs | 8 | 0 |
| cargo fymesher-core | tests/d4v_bugfixes.rs | 5 | 0 |
| cargo fymesher-core | tests/dc3_keep_components.rs | 6 | 0 |
| cargo fymesher-core | tests/dc3f_fail_closed.rs | 6 | 0 |
| cargo fymesher-core | tests/dc3g_guarded_lineage.rs | 12 | 0 |
| cargo fymesher-core | tests/decimate_controls.rs | 14 | 0 |
| cargo fymesher-core | tests/decimate_controls_modules.rs | 6 | 0 |
| cargo fymesher-core | tests/determinism.rs | 9 | 1 |
| cargo fymesher-core | tests/dg1_diagnose.rs | 17 | 0 |
| cargo fymesher-core | tests/dg2_diagnose.rs | 19 | 0 |
| cargo fymesher-core | tests/dg3_keep_inner_parts.rs | 5 | 0 |
| cargo fymesher-core | tests/drivers.rs | 18 | 0 |
| cargo fymesher-core | tests/e1_stall_guard.rs | 12 | 0 |
| cargo fymesher-core | tests/edges_g9.rs | 2 | 0 |
| cargo fymesher-core | tests/fix294_seal_zip.rs | 3 | 0 |
| cargo fymesher-core | tests/fix318_memory.rs | 3 | 0 |
| cargo fymesher-core | tests/fix345_floor_freeze.rs | 2 | 0 |
| cargo fymesher-core | tests/framework_asset.rs | 20 | 0 |
| cargo fymesher-core | tests/framework_memory.rs | 1 | 1 |
| cargo fymesher-core | tests/framework_modules.rs | 25 | 0 |
| cargo fymesher-core | tests/framework_sketches.rs | 2 | 0 |
| cargo fymesher-core | tests/gm1_weld_components.rs | 5 | 0 |
| cargo fymesher-core | tests/gm1b_keep_closed.rs | 5 | 0 |
| cargo fymesher-core | tests/gm1b_outer_skin.rs | 8 | 0 |
| cargo fymesher-core | tests/gm1b_zip_overlap.rs | 3 | 0 |
| cargo fymesher-core | tests/gm1v_validate.rs | 11 | 0 |
| cargo fymesher-core | tests/gm3_self_shell.rs | 11 | 0 |
| cargo fymesher-core | tests/gm4_default_parity.rs | 1 | 0 |
| cargo fymesher-core | tests/gm4_recipe_closed.rs | 4 | 0 |
| cargo fymesher-core | tests/gm4_self_shell_regions.rs | 17 | 0 |
| cargo fymesher-core | tests/halfedge_edges.rs | 9 | 0 |
| cargo fymesher-core | tests/halfedge_g9.rs | 1 | 0 |
| cargo fymesher-core | tests/i13_close_param.rs | 2 | 0 |
| cargo fymesher-core | tests/io1_formats.rs | 7 | 0 |
| cargo fymesher-core | tests/io1v_validation.rs | 5 | 0 |
| cargo fymesher-core | tests/io_concave_ngon.rs | 8 | 0 |
| cargo fymesher-core | tests/io_g9.rs | 4 | 0 |
| cargo fymesher-core | tests/io_malformed.rs | 20 | 0 |
| cargo fymesher-core | tests/io_roundtrip.rs | 16 | 0 |
| cargo fymesher-core | tests/k1_inner_parts.rs | 7 | 0 |
| cargo fymesher-core | tests/multipart_decimate.rs | 12 | 0 |
| cargo fymesher-core | tests/p2_quad_ladder.rs | 1 | 0 |
| cargo fymesher-core | tests/param_effects.rs | 31 | 0 |
| cargo fymesher-core | tests/part_proxy_hull.rs | 2 | 0 |
| cargo fymesher-core | tests/q3v_validate.rs | 4 | 0 |
| cargo fymesher-core | tests/q5_budget_miss.rs | 5 | 0 |
| cargo fymesher-core | tests/q5_budget_order.rs | 2 | 0 |
| cargo fymesher-core | tests/q6_ring_work.rs | 1 | 0 |
| cargo fymesher-core | tests/q6_walk_work.rs | 1 | 0 |
| cargo fymesher-core | tests/q7_thin_wall_quads.rs | 11 | 1 |
| cargo fymesher-core | tests/q7b_quad_fixes.rs | 4 | 0 |
| cargo fymesher-core | tests/q7bv_validate.rs | 8 | 0 |
| cargo fymesher-core | tests/q8_close_skin.rs | 3 | 0 |
| cargo fymesher-core | tests/qem_visibility.rs | 13 | 0 |
| cargo fymesher-core | tests/quad.rs | 37 | 2 |
| cargo fymesher-core | tests/remesh.rs | 19 | 0 |
| cargo fymesher-core | tests/router_linear.rs | 28 | 0 |
| cargo fymesher-core | tests/router_recipe_builtins.rs | 5 | 0 |
| cargo fymesher-core | tests/router_rev_mutants.rs | 3 | 0 |
| cargo fymesher-core | tests/t34_bind_builtin.rs | 3 | 0 |
| cargo fymesher-core | tests/t37_controls.rs | 6 | 0 |
| cargo fymesher-core | tests/t37_panics_and_clean.rs | 4 | 0 |
| cargo fymesher-core | tests/t37_poly.rs | 1 | 0 |
| cargo fymesher-core | tests/t38_obj_material_renames.rs | 2 | 0 |
| cargo fymesher-core | tests/t40_mutation_gaps.rs | 5 | 0 |
| cargo fymesher-core | tests/t42_multipart_stall_guard.rs | 3 | 0 |
| cargo fymesher-core | tests/t42_snap_determinism.rs | 1 | 0 |
| cargo fymesher-core | tests/t42_written_materials.rs | 2 | 0 |
| cargo fymesher-core | tests/t43_voxel_determinism.rs | 1 | 0 |
| cargo fymesher-core | tests/visibility.rs | 23 | 0 |
| cargo fymesher-core | tests/voxel.rs | 38 | 0 |
| cargo fymesher-core | tests/x3b_seam_free.rs | 9 | 0 |
| cargo fymesher-core | unit src/lib.rs | 567 | 2 |
| cargo fymesher-mikk | unit src/lib.rs | 1 | 0 |
| cargo fymesher-quadriflow | tests/module.rs | 12 | 0 |
| cargo fymesher-quadriflow | tests/timeout_echild.rs | 1 | 0 |
| cargo fymesher-quadwild | tests/no_special_cases.rs | 2 | 0 |
| cargo fymesher-quadwild | unit src/lib.rs | 10 | 0 |
| pytest | blender_addon/tests/test_bake_bk3.py | 7 | - |
| pytest | blender_addon/tests/test_blender_smoke.py | 1 | - |
| pytest | blender_addon/tests/test_commands_v03.py | 17 | - |
| pytest | blender_addon/tests/test_deselect_hint.py | 5 | - |
| pytest | blender_addon/tests/test_fast_io_b6.py | 15 | - |
| pytest | blender_addon/tests/test_fix221_adv.py | 5 | - |
| pytest | blender_addon/tests/test_fix249_record_cap.py | 5 | - |
| pytest | blender_addon/tests/test_guides_io.py | 10 | - |
| pytest | blender_addon/tests/test_inner_parts_k1.py | 4 | - |
| pytest | blender_addon/tests/test_live_b4.py | 11 | - |
| pytest | blender_addon/tests/test_live_import_transaction.py | 24 | - |
| pytest | blender_addon/tests/test_manifest.py | 1 | - |
| pytest | blender_addon/tests/test_meshing_b4.py | 12 | - |
| pytest | blender_addon/tests/test_nodes_schema.py | 14 | - |
| pytest | blender_addon/tests/test_polish2_panel.py | 4 | - |
| pytest | blender_addon/tests/test_polish3_fast_io.py | 8 | - |
| pytest | blender_addon/tests/test_polish4_geo_ops.py | 3 | - |
| pytest | blender_addon/tests/test_polish4_mesh_bridge.py | 6 | - |
| pytest | blender_addon/tests/test_polish4_meshing.py | 16 | - |
| pytest | blender_addon/tests/test_polish5_schema.py | 12 | - |
| pytest | blender_addon/tests/test_polish6_attribute_guards.py | 15 | - |
| pytest | blender_addon/tests/test_polish6_fast_mesh.py | 6 | - |
| pytest | blender_addon/tests/test_polish6_live_cancel.py | 14 | - |
| pytest | blender_addon/tests/test_polish6_node_ownership.py | 10 | - |
| pytest | blender_addon/tests/test_polish7_cli_ops.py | 4 | - |
| pytest | blender_addon/tests/test_polish7_commands.py | 2 | - |
| pytest | blender_addon/tests/test_polish7_geo_groups.py | 4 | - |
| pytest | blender_addon/tests/test_polish7_operators.py | 1 | - |
| pytest | blender_addon/tests/test_polish8_guides_init.py | 8 | - |
| pytest | blender_addon/tests/test_progress_b5.py | 24 | - |
| pytest | blender_addon/tests/test_safety_fix322.py | 51 | - |
| pytest | blender_addon/tests/test_source_kl2.py | 4 | - |
| pytest | blender_addon/tests/test_volume_loss_fix327.py | 13 | - |
| pytest | mcp/tests/test_mcp_timeout.py | 28 | - |
| pytest | mcp/tests/test_mcp_tools.py | 312 | - |
| pytest | python/fymesher_py_tests/test_bench_fetch_safety.py | 65 | - |
| pytest | python/fymesher_py_tests/test_bench_ply_to_obj.py | 14 | - |
| pytest | python/fymesher_py_tests/test_bench_synthetic.py | 21 | - |
| pytest | python/fymesher_py_tests/test_bench_uasset_read.py | 53 | - |
| pytest | python/fymesher_py_tests/test_bench_write_safety.py | 38 | - |
| pytest | python/fymesher_py_tests/test_bindings_and_exchange.py | 7 | - |
| pytest | python/fymesher_py_tests/test_catalogue.py | 14 | - |
| pytest | python/fymesher_py_tests/test_cli_sentinels.py | 8 | - |
| pytest | python/fymesher_py_tests/test_diagnose_schema.py | 4 | - |
| pytest | python/fymesher_py_tests/test_double_shell_generator.py | 5 | - |
| pytest | python/fymesher_py_tests/test_drive_allow.py | 72 | - |
| pytest | python/fymesher_py_tests/test_example_make_cylinder.py | 3 | - |
| pytest | python/fymesher_py_tests/test_fs13_fans_oracle.py | 2 | - |
| pytest | python/fymesher_py_tests/test_gate_table_quads.py | 1 | - |
| pytest | python/fymesher_py_tests/test_m7_bench_tools.py | 19 | - |
| pytest | python/fymesher_py_tests/test_public_export.py | 2 | - |
| pytest | python/fymesher_py_tests/test_refresh_facts.py | 4 | - |
| pytest | python/fymesher_py_tests/test_spec_recipes.py | 1 | - |
| pytest | python/fymesher_py_tests/test_structure_tier2.py | 5 | - |
| pytest | python/fymesher_py_tests/test_t43_edge_list_determinism.py | 1 | - |
| pytest | python/fymesher_py_tests/test_visibility_binding.py | 15 | - |
| pytest | python/fymesher_py_tests/test_visibility_glb.py | 1 | - |
| pytest | python/fymesher_py_tests/test_wheel_provenance.py | 3 | - |
| pytest | python/jax_fields/tests/test_crossfield.py | 3 | - |
| pytest | python/jax_fields/tests/test_field_m2_crosscheck.py | 4 | - |
| pytest | python/jax_fields/tests/test_field_m2_degenerate.py | 2 | - |
| pytest | python/jax_fields/tests/test_field_m2_weights.py | 1 | - |
| pytest | scripts/bake/study/test_study_table.py | 16 | - |
| pytest | scripts/bake/test_bake.py | 82 | - |
| pytest | scripts/bake/test_bake_bk4.py | 3 | - |
| pytest | scripts/bake/test_bake_kl2.py | 1 | - |
| pytest | scripts/bake/test_bake_mem.py | 45 | - |
| pytest | scripts/bake/test_bake_pbr.py | 15 | - |
| pytest | scripts/bake/test_fix222.py | 45 | - |
| pytest | scripts/bake/test_ux1g.py | 13 | - |
| pytest | scripts/bake/test_ux1j.py | 2 | - |
| pytest | scripts/bake/test_ux1k.py | 16 | - |
| pytest | scripts/bake/test_ux1l.py | 11 | - |
| pytest | scripts/bench/tests/test_arms_sigterm_grace.py | 13 | - |
| pytest | scripts/bench/tests/test_bh1_written_over_budget.py | 2 | - |
| pytest | scripts/bench/tests/test_bh1v_longshot_exit4.py | 3 | - |
| pytest | scripts/bench/tests/test_blender_arms.py | 3 | - |
| pytest | scripts/bench/tests/test_calibrate.py | 10 | - |
| pytest | scripts/bench/tests/test_class_win_rule.py | 17 | - |
| pytest | scripts/bench/tests/test_harness_output_safety.py | 20 | - |
| pytest | scripts/bench/tests/test_harness_run.py | 47 | - |
| pytest | scripts/bench/tests/test_uv_score.py | 16 | - |
| pytest | scripts/bench/tests/test_vclust.py | 3 | - |
| pytest | scripts/bench/tests/test_win_rule.py | 112 | - |
| pytest | scripts/docs/test_build_map.py | 19 | - |
| pytest | scripts/docs/test_recipe_counts.py | 4 | - |
| pytest | scripts/docs/test_status_index.py | 7 | - |
| pytest | scripts/guides_quads/test_loops.py | 2 | - |
| pytest | scripts/lod/test_fit_check.py | 11 | - |
| pytest | scripts/lod/test_frond_cards.py | 3 | - |
| pytest | scripts/lod/test_kl2_source.py | 35 | - |
| pytest | scripts/lod/test_make_lods.py | 170 | - |
| pytest | scripts/mutants/test_mutants_runner.py | 39 | - |
| pytest | scripts/progress/test_reader.py | 100 | - |
| pytest | scripts/quads_after_consolidation/test_gm2_recipe.py | 1 | - |
| pytest | scripts/quads_bench/test_quads_bench.py | 10 | - |
| pytest | scripts/rd/test_rd.py | 12 | - |
| pytest | scripts/rd/test_rd2.py | 7 | - |
| pytest | scripts/router/test_f2_constant_drift.py | 3 | - |
| pytest | scripts/router/test_fix281_dropped_warning.py | 3 | - |
| pytest | scripts/router/test_fix299_replay.py | 9 | - |
| pytest | scripts/router/test_fix306_crease.py | 1 | - |
| pytest | scripts/router/test_k1_inner_parts.py | 18 | - |
| pytest | scripts/router/test_purpose.py | 17 | - |
| pytest | scripts/router/test_r5_consolidate.py | 20 | - |
| pytest | scripts/router/test_r6_layers_rule.py | 20 | - |
| pytest | scripts/router/test_r7_preferences.py | 21 | - |
| pytest | scripts/router/test_r7v_defaults.py | 5 | - |
| pytest | scripts/router/test_refresh_cells.py | 2 | - |
| pytest | scripts/router/test_route.py | 91 | - |
| pytest | scripts/router/test_route_kl2_source.py | 7 | - |
| pytest | scripts/structure_uv/test_structure_uv.py | 13 | - |
| pytest | scripts/topo_purpose/test_silhouette_budget.py | 4 | - |
| pytest | scripts/uv/test_unwrap.py | 6 | - |
| pytest | scripts/uv/test_uv_metrics.py | 7 | - |

<!-- facts:end tests -->

## Docs

| file | what |
|---|---|
| `docs/guide/` | **the user guide**: what works today, big meshes first; everyday commands, Blender, opt-in switches and why, where the bits go (mesh vs maps), baking, generated meshes, known problems |
| `docs/API.md` | Rust / CLI / guide file / Python / JAX exchange / MCP / Blender add-on |
| `docs/DESIGN.md` | the pipeline, the topology-drawing tricks, the VLM painter, metrics and bench |
| `docs/PAPERS.md` | every paper: idea, our use, reference code + verified licence, port / reimplement / skip |
| `docs/LICENSE_DECISION.md` | source licences and GPL distribution policy (option D) |
| `docs/ROADMAP.md` | M0-M6, each with a measurable gate, and the router design |
| `docs/design/` | the router design (v03, 2026-12-10: one readable search tree, measured best-of-N selection, function-search branches; the Python router `scripts/router/` + `recipes/tree/router_v1.json` runs it over the CLI; deep executor spec v02.1: the linear recipe executor and the 26 default stage modules (21 + `skin.outer`, `weld.components`, `uv.unwrap`, `bake.maps`, `skin.self_shell`) are built, plus opt-in `quad.quadriflow` behind `--features quadriflow`; Rust conditional / per-region routing and Rust templates are not) + summaries; v01 and v02 are superseded |
| `scripts/lod/README.md` | the game-ready LOD chain `make_lods.py` (keep-UV vs PBR bake per LOD, rule file `recipes/tree/lod_tree.json`, measured fit / check tables) |
| `scripts/router/README.md` | the Python explicit-tree router + measured best-of-*k* arbiter (`scripts/router/{route,fit_tree,evaluate}.py`, `recipes/tree/router_v1.json`) |
| `docs/BENCH_MODELS.md` | the class-labelled public benchmark model set: classes, sources, how to fetch it; the Unreal-package census |
| `docs/BENCH_SYNTHETIC.md` | the synthetic benchmark set: 551 designs with exact programs, generated-like twins, labels |
| `scripts/bench/README.md` | the benchmark harness: `run.py`, `score.py`, baselines, the per-item win rule, write safety |
| `docs/CATALOGUE.md` | every algorithm / paper considered, one row each, with status (generated) |
| `docs/STATUS.md` | what `main` does today: pillars, defaults vs opt-in, known failures and gaps, open decisions |
| `docs/status/` | history: development records (commands as run, their output), newest first in `docs/status/INDEX.md` |
| `docs/design/UV_UNWRAP_v01.md` | the UV unwrapper `fymesher uv`: methods, sources, measurements |
| `scripts/structure/README.md` | the function search (opt-in): term library, common loss, levels, router family `structure`, scene mode |
| `docs/CONTRIBUTING.md` | patch -> gates -> regenerate README facts -> review -> merge -> release |
| `docs/perf/` | committed measurements behind "Verified performance" |
| `docs/BEAT_BLENDER.md` | beat-Blender benchmark, game recipes (`recipes/game/*.json`, `routing_v0.json`), and comparison sheets (`docs/beat_blender/`) |
| `docs/QUADS.md` | chained quad-recipe benchmark, promoted recipes (`recipes/gallery/*.json`), opt-in external upstream `quad.quadriflow` (`crates/fymesher-quadriflow`), standing vs QuadriFlow, and comparison sheets (`docs/quads/`) |
| `docs/QUADS_VS_BLENDER_v01.md` | head-to-head quad measurement vs Blender 5.3.0 QuadriFlow and voxel + quads on 10 public models x 3 budgets (`docs/perf/study/quads_vs_blender_v01.csv`, `scripts/quads_bench/`) |
| `docs/RECIPE_TREE_longshot.md` | long-shot prototype tree (`recipes/tree/longshot_tree.json`, `recipes/longshot/*.json`, `scripts/longshot/`) |
| `docs/SPINE.md` | the project spine: published methods + a tuned pipeline, six pillars with status, evidence and next steps |
| `docs/map/fymesher_map.html` | interactive offline architecture & decision map (pipeline, routing tree, search/MCTS, function search, templates, modules/recipes, plan overlay; generated by `scripts/docs/build_map.py`) |
| `docs/research/UV_PROBLEM_v02.md` | the UV problem reuse survey (12 mechanisms vs existing tools/crates, unwrapper shortlist, 5 ranked experiments) and 175-entry annotated bibliography (`docs/research/UV_PROBLEM_v02_SOURCES.md`) |
| `docs/research/` | the literature + licence sweep and notes on game asset pipelines; what commercial LOD / retopology tools document (`COMMERCIAL_PIPELINES_2026-12.md`); UV mapping and baking vs Blender (`UV_AND_BAKE_SOTA_2026-12.md`); what should decide "good topology" and the pairwise preference labelling tool (`TOPOLOGY_PREFERENCE_DESIGN_v01.md`, §6 "pair tool as built") |
| `mcp/README.md`, `blender_addon/README.md` | the MCP server and the Blender add-on |

## Licence

Project CLI binaries and the Blender extension ship under **GPL-3.0-or-later** (`LICENSE-GPL`).
Our own sources remain **MIT OR Apache-2.0** except `crates/fymesher-quadwild` (GPL-3.0-or-later).
The default CLI links that crate even when running route A; `cargo build -p fymesher-cli --no-default-features`
omits it for independent permissive builds. The extension bundles neither CLI nor wheel. The current Python
wheel links core only and remains MIT OR Apache-2.0; a wheel linking the GPL backend would ship under
GPL-3.0-or-later. See `LICENSE`, `THIRD_PARTY.md`, `crates/fymesher-quadwild/THIRD_PARTY.md` and
`docs/LICENSE_DECISION.md` for notices, mesh data terms and distribution requirements.
