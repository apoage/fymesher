# Everyday commands (small and medium meshes)

These commands are solid on meshes up to about a million triangles. For bigger inputs, read
[BIG_MESHES.md](BIG_MESHES.md) first.

Use your own files in the commands: `model.glb` is a small textured model, `generated.glb` is a mesh from an AI
generator, `prop.glb` is a textured generated prop with UVs and a base-colour texture, and `in.glb` is any mesh.
For the specialised examples, use a nested mesh (`nested.glb`), a symmetric mesh (`symmetric.glb`), a part
(`part.glb` or `part.obj`) or a quad mesh (`quads.obj`). Python scripts run from the repository root with numpy and scipy
(the repository's `.venv`). Set `FYMESHER_BIN` to your binary, or pass `--fymesher <path>`.

## Output, errors and exit codes

**The `fymesher` binary.** Notes and errors go to stderr. What reaches stdout and the exit code depend on where the
run stops:

- **It finishes.** One JSON report goes to stdout. The exit code is 3 when a written mesh breaks the WATERTIGHT rule
  (a closed input came out open) or when `remesh --guarded`'s closed-shell orientation check fails, else 4 when a
  written mesh has more faces than its budget allows (see "Budgets" below), else 0. In both the 3 and 4 cases the files
  are written and one stderr line names the problem. The two opt-outs are independent and each removes only its own
  code: `--allow-open` turns the watertight-rule 3 into a `warning:` line (it does not clear an orientation-check exit
  3; no flag accepts that), and `--allow-over-budget` turns the 4 into one. With both a watertight fault and a budget
  miss and only `--allow-over-budget`, the run still exits 3; with both and only `--allow-open`, it exits 4. If stdout
  is a closed pipe, the exit code stays the same. Any other failure to write the report prints
  `fymesher: cannot write stdout: ...` and exits 2.
- **The command fails while it runs.** stdout gets `{"error": "..."}` (written on a best-effort basis), stderr gets
  `fymesher: ...`, exit 2. This includes value checks the command itself makes after the arguments have parsed.
  Examples: `bake --backface-cos 2` (the flag only checks for a finite number; the range -1..=1 is checked later),
  malformed `--params` / `--work` JSON, and a bad `--progress` target. (`bake` without `-o` and without
  `--probe-only` is refused by the argument parser instead: exit 2, no JSON.)
- **The argument parser rejects the command line** (an unknown flag or subcommand, a missing argument, a value its
  parser refuses, or a numeric flag directly followed by another flag): a message on stderr and exit 2, with no JSON
  on stdout. `--help` and `--version` print and exit 0.
- **Internal error (a bug):** one `fymesher: internal error ...` line, exit 101.
- **SIGINT / SIGTERM:** the run stops at its next cancel checkpoint, or through a watchdog after a grace period. This
  works with or without `--progress`. Exit 130, with no normal report. Before exiting, it tries to stop child
  processes and remove its temporary files and the output paths that did not exist when it started (an output
  directory only if it is empty). Removal errors are ignored, so leftovers are possible.

**Budgets (exit 4).** A miss means strictly more faces than `floor(budget x (1 + tolerance))`. The tolerance is 10 %
for `decimate`, `remesh --target-faces`, `voxel` and each `quad` LOD (quad counts triangles). When the default
`remesh --target-faces` loop ends over budget (with `--iterations` and `--budget-iterations` above 0), it runs a
bounded guarded recovery pass (scale-aware feature filtering, sub-resolution component retirement, bracketed controller
and QEM trim, without input repair; rejected if it fails the closed-shell orientation check, opens a closed input or
does not reduce the face count) and reports it on stderr and in `budget_recovery`; `--guarded` stays opt-in. The recovery
is also rejected when the sub-resolution components it would retire hold more than 5 % of the input surface area in
total: the legacy output is kept with all its parts, the run exits 4, and `budget_recovery.rejected_reason` names the
retired share (pass `--guarded` to retire them anyway, or raise `--target-faces`). Under `fymesher run`, only
the last budgeted step of the recipe is checked. Its tolerance is the recipe's `budget.tolerance` minus 1, floored at
0. A `budget` block without `tolerance` means 1.02, which is 2 % (this includes `builtin:decimate`). A recipe without
a `budget` block gets 10 %.

`remesh` gives a small part of a multi-part model a shorter edge (its diagonal / 8, at most 25 % more faces), so that
it is not dissolved; under `--target-faces N` the small parts get a fixed share and the rest of the model keeps at least
75 % of the faces it would have had. `--target-edge` is taken as given. A part that still keeps less than 90 % of its surface area is
named with its ratio in a `note:` line (and in the report); the exit code does not change.

**The Python scripts** (`make_lods.py`, `route.py`, `structure/run.py`) use argparse. An unknown option or a value
outside a choice list (for example a bad `--route`) prints argparse's usage and error and exits 2 before the script
does any work. Each script's own exit codes are listed in its section below.

## Input and output formats

- In: `.obj`, `.glb`, `.gltf`, `.ply` (ascii and binary). Textures are passed through, never decoded. glTF files with
  WebP or Basis textures load. Draco- or meshopt-compressed glTF is refused: decompress it first.
- Out: `.glb` or `.obj`, chosen by the file name.
- Plain commands (`decimate`, `remesh`, `voxel`, `quad`, `clean`, `run` without `--attributes`) and `scripts/router/route.py`
  write geometry only and print `warning: the output keeps positions and faces only; dropped from the input: ...` on
  stderr when the input carried attributes they drop. To keep UVs, normals, colours, materials, textures and glTF skins,
  use `fymesher run ... --attributes` (below) or `fymesher uv`.
- A `.gltf` whose image files are missing is refused under `--attributes`.

## Decimate

```bash
fymesher decimate model.glb -o model_2k.glb --target-faces 2000
```

Creases (dihedral angle over `--crease-deg`, default 60) and borders become weighted constraint
planes. The other defaults are `--crease-weight 0.5`, `--max-normal-turn-deg 90` and `--stall-recovery on`. The
pre-DC1 output comes from `--crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off`.
Geometry only. The output is checked against the input. A closed input that comes out open exits 3, and an output
more than 10 % over `--target-faces` exits 4 (see "Output, errors and exit codes").

If thin walls on a closed mesh turn inside out at low budgets, try `--guard-folds`: it rejects collapses that expose more back-facing samples in 14 views, but costs time and memory, can miss the budget and cannot guarantee a fold-free result.

Decimation protects every closed part, whichever way its faces are wound; open parts are not protected and are counted
in the report. A closed part whose next collapse would take it below 80 % of its volume is frozen there, and the other
parts go on reducing. When the budget is reached the run exits 0. When no allowed collapse is left the mesh is written,
one line says how many parts are frozen and the faces they hold, and the run exits 4. `--allow-volume-loss` (recipes: `allow_volume_loss`) continues to the
budget. `--work` is not bound.

On a model with many open parts (foliage, cards) the open parts give the rest of the budget: once the closed parts are
frozen, the open ones go on reducing, without limit, and can disappear, also in a run that exits 0. The sign to look for
is the line `note: decimate: N of M input part(s) disappeared, holding P % of the input surface area`.

Tie order: when the mesh that enters the QEM has 20,000 faces or more, collapses that cost exactly zero are taken
shortest edge first, so exactly flat CAD input gives a different (equally valid) mesh than older builds. This order is
used by plain `fymesher decimate` (not with `--work`), the `decimate.qem` recipe step, `decimate.qem_vis` and the
pre-decimation of `fymesher remesh` in its default (unguarded) mode. The `--work` working copy, the guarded remesh
mode, quad's pre-decimation, attribute-keeping and multi-part decimation keep the legacy order (every tie by edge
key). The environment variable `FYMESHER_DECIMATE_TIES=key|length` forces one order on every decimation (any other
value: no override). When it is set, one stderr line says so, and the decimate stats record `tie_order` and
`tie_order_source`.

### Keep the textures

```bash
fymesher run builtin:decimate model.glb -o keepuv --attributes --set decimate.target_faces=2000
```

Writes `keepuv/out.glb` with the same UVs, materials and textures. UV seams stay where they are. If the budget is
below what the UV layout allows, the run stops early and prints one `decimate: keep-UV floor: ...` line with the
floor and its cause. `builtin:decimate` has a `budget` block with the default 2 % tolerance, so an output stopped
more than 2 % above `target_faces` exits 4 unless you pass `--allow-over-budget`. Below that floor, use the LOD chain
below: it re-bakes.

## LOD chain

```bash
python3 scripts/lod/make_lods.py --in model.glb --out lods --faces 2000,800
```

Writes `lods/LOD0.glb` (your input), `LOD1.glb`, `LOD2.glb` and `lods.json`. For each LOD, a rule file picks either
keep-UV decimation or a new mesh with a texture re-bake (the bake runs Blender; [BAKING.md](BAKING.md) for the other baker), and `lods.json` records why.
`--lods 50,25,10,4` gives percentages instead. `--route keep-uv` or `--route bake` forces one route. `.gltf`,
`.obj` and `.ply` inputs are converted to `.glb` first. On the test model above it printed:

```text
LOD1: target 2000 -> keep-uv 2000 faces (R5_mild_reduction) 0.1s
LOD2: target 800 -> bake 800 faces (R6_default_bake) 11.5s
```

To keep deliberate inner parts (such as a lamp's bulb) in near LODs and drop them in higher/farther LODs so all budget
triangles go to the outer silhouette, pass `--inner-parts drop-from:3` (or `--inner-parts keep,keep,drop,drop`).

For generated props (colour patches that split the surface, hidden inner layers, double walls) and for far LODs,
`--route aggressive` throws the original UVs away: it welds and cleans the mesh into one closed outer skin (inner parts
dropped), decimates to the budget (closing small tunnels when a plain decimation stalls), makes new UVs with `fymesher
uv` and bakes every map from the original. It aims at the budget, and `lods.json` records `watertight` for each
aggressive LOD. It takes minutes on multi-million-face props (the clean step runs once). Check `ray_miss_pct` in
`lods.json`: thin or porous parts leave texels that no bake ray reaches.

`make_lods.py` exit codes, on every route:

- **0:** every LOD written and within 2 % of its target.
- **4:** a written LOD misses its target by more than 2 % (`reached: false`). This applies
  only when the run is otherwise fine. The LOD files and `lods.json` are still written. `--allow-over-budget` turns
  it into exit 0 with a `make_lods: warning:` line.
- **1:** some LOD got no mesh at all. This wins over 4.
- **2:** the script refused the job, with one `make_lods: ...` line.
- **128 + signal number:** SIGINT or SIGTERM during the run (130 or 143). It prints `make_lods: terminated by signal
  N` and kills the running child process tree.

A JSON summary goes to stdout only when the run gets to the end. Exceptions outside these cases are not caught by
the script.

```bash
python3 scripts/lod/make_lods.py --in prop.glb --out lods --faces 12000,3200,1600,500 --route aggressive --tex 2048
python3 scripts/lod/make_lods.py --in prop.glb --out lods --faces 12000,3200,1600,500 --source generated   # the same, from one hint
```

Which command to run for which kind of generated mesh (closed prop, open garment, double wall, multi-part, huge), with measured
results against Blender and the failures to expect: the decision table at the top of [GENERATED_MESHES.md](GENERATED_MESHES.md#which-path-for-which-generated-mesh-measured).

`--reduce-first N` runs the geometry steps on a copy decimated to N faces and still bakes the textures from the
original. Choose N above the largest LOD budget and below the input face count. For the prop above, try:

```bash
python3 scripts/lod/make_lods.py --in prop.glb --out lods --faces 3200,1600,500 --tex 2048 --source generated --reduce-first 8000
```

For an original with several million faces, try `--reduce-first 1000000` instead.
The option is off by default and applies to the bake routes only (`keep-uv` and `best` are refused: the reduced copy has no
UVs). Above 4,000,000 faces a run without it prints one line that names it.

`--source auto|generated|authored` (also on `route.py` and as a Source control in the Blender panel) is the hint:
`auto` (the default) changes no mesh or PNG and prints `looks generated: try --source generated` when the input looks
generated (`route.py` words it `may be generated: ...` and prints it only for a double shell or cavities with no inner parts); `generated` sets inner parts dropped, consolidation on and the aggressive route; `authored` forces the
conservative line (the default route choice, `--route auto`, with inner parts kept). An explicit `--route` / `--inner-parts` wins over the hint.
`--route aggressive` exits 2 without `--source generated` when the clean skin loses silhouette or bounding box against
an authored multi-part asset (the guard).

Without textures, a voxel ladder is the fast way to a closed LOD set:

```bash
fymesher voxel generated.glb -o voxel_lods --budgets 8000,2000,500
```

## Quads

```bash
fymesher quad generated.glb --out quads --budgets 3000
```

Writes `quads/lod0_quads_v01.obj` (quads), `lod0_v01.glb` (triangulated), `quad_report.json` and `work_v01.glb`
(the working copy). Budgets count triangles (a quad is 2). The three mesh files are byte-identical from run to run.
`quad_report.json` is not: its timing fields (every key that starts with `seconds`) and `peak_rss_mb` change.

**Several budgets, in any order** (`--budgets 4000,1000,250` or `250,1000,4000`). The chain is built from the largest
budget down, and `lod<k>` is the k-th budget you gave. Older builds gave every LOD about the smallest size when the
list started with the smallest budget (248, 248 and 246 triangles on the water bottle model). If a LOD ends outside 0.9
to 1.0 of its budget, `quad_report.json` says so (`budgets_missed`, and `budget_miss` on that LOD) and one line goes to
stderr. A LOD below the band, or above its budget by at most 10 %, keeps exit 0; a LOD with more than 1.1 x its
budget exits 4 (the files are written, `--allow-over-budget` exits 0 with a warning; a broken watertight
rule still exits 3 first). Large budgets are faster than before with the same output bytes (armadillo at 32,000
triangles: 948 s to 130 s); above about 64,000 the pairing walk still dominates. See
[KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md) 13, 14.

**Opt-in: close tiny tunnels first.** AI-generated meshes often have many tiny holes through thin parts. These
create extra poles in the quads. This switch closes only holes narrower than 2 quad edges, and only on closed
inputs with more than 3 such handles:

```bash
fymesher quad generated.glb --out quads_closed --budgets 3000 --params '{"close":{"noise_quad_edges":2}}'
```

When it helps: generated meshes full of pinholes. The quad share went 0.66 to 0.83 on a butterfly and 0.44 to 0.90
on a clamp part. Why it is off by default: it can close real, designed holes under 2 quad edges on CAD parts. On
one held-out mesh it lost 2.43 dB. One large mesh got 7 times slower.

Other solvers: `--params '{"integer_solver":"flow"}'` is experimental and not recommended (less regular quads, 6 to
146 times slower). Upstream QuadriFlow needs a build with `--features quadriflow` and its own executable.

**Thin and double-walled inputs.** `quad` no longer exits 3 with a non-manifold LOD on thin and folded inputs (a scan
at 20,000 faces, a cleaned buddha at 10,000 and 50,000: exit 0 with 0 non-manifold edges; everywhere else the output
is byte-identical to before). When the working copy is a thin double shell it prints one line, `quad: hint: ...`: run
`fymesher clean <in> -o <cleaned.glb>` first (an open input's close stage makes a thin double shell; on the bunny the
self-intersecting share fell from 0.08 to 0.002 through `clean`), or pick a finer budget, about 3 wall gaps per quad
(the hint prints the number). Walls far thinner than the quad spacing still fold at coarse budgets. Keeping quad
vertices on their own wall of a thin part is a switch, off by default because it costs up to 4.6 dB visible error on
open foliage cards:

```bash
fymesher quad nested.glb --out quads --budgets 3000 --params '{"extract":{"oriented_projection":true}}'
```

Every `quad_report.json` echoes `params.extract.oriented_projection`.

## UV unwrap

```bash
fymesher uv model.glb -o model_uv.glb
fymesher uv model.glb -o model_lightmap.glb --set 1 --texture-size 512 --margin-px 2
```

The first command replaces UV set 0, with one exception that holds for `.glb` output only: if the input has a set 0
and a material samples a texture through it, that set is kept, the new UVs go to a free set, and a `note:` line on
stderr gives the re-bake command that moves the textures (with no free set the command exits 2; `--set 0` replaces
set 0). For `.obj` output set 0 is always replaced, because an OBJ file holds one UV set. A `note:` line, not a
warning, also says when set 0 is written although the output's materials sample a texture through it: `.obj` output,
`--set 0`, or an input that had no set 0 yet. The second command writes a second set for lightmaps and leaves set 0
alone (`.glb` only). Positions, other UV sets (`.glb`), normals, materials and skins pass through. The unwrapper guarantees 0 flipped
triangles, 0 overlaps and all UVs inside [0, 1], checked exactly on the numbers written to the file (no tolerance). If
the normal repair rounds do not get there, a bounded fallback lays offending sliver triangles out on their own
(`guarantee_fallback_faces` in the report). If it still cannot keep the promise, it refuses with exit 2 and writes
nothing; on 60 unseen public models that did not happen once. The report's `flipped` and `overlapping` are the written
file's counts; what a repair round fixed is `flipped_repaired`. One exception to "0 flipped": a face of zero 3D area has
no orientation, so it is not counted; the report lists such faces as `degenerate_faces`.

The defaults aim for low stretch: no triangle more than 1.1x stretched (`--max-stretch-linf 1.1`), straightened chart
borders and packing with 4 rotations. The trade: about 3 times as many islands as before (median 18 to 49 on the
test set). For fewer islands, allow more stretch:

```bash
fymesher uv model.glb -o model_uv_fewer.glb --max-stretch-linf 1.3
```

On the test sets this gave 30.5 / 65 islands instead of 49 / 112.5, and it still ranked ahead of the `uvunwrap`
library. It is 5 to 10 times slower than `uvunwrap` (median 0.5 s and 2 s on the two test sets).

### Five more opt-in switches

All five are off. With none of them the output is byte-identical to the default above (checked on 47 inputs). Every
one costs islands or something else, and none of them passed the rule for becoming a default (win or tie on the
held-out models, no loss over 1 dB). Median island counts below are from the test sets: 16 public and generated
models, 12 generated, 10 CAD and prop models, 10 quad meshes.

```bash
# (run for the guide check on stand-in inputs, 2026-12-27; the numbers below are separate measurements)
fymesher uv part.glb -o part_dev.glb --developable
fymesher uv quads.obj -o quads_uv.glb --quad-loops
fymesher uv model.glb -o model_up.glb --upright --up-axis z
fymesher uv symmetric.glb -o symmetric_uv.glb --stack-symmetric
```

| switch | what it gives | what it costs (medians) |
|---|---|---|
| `--developable` | planes, cylinders and cones become flat pieces unrolled with stretch exactly 1. On the CAD set the share of borders on the texture's axes went 0.35 -> 0.56 and packing 0.65 -> 0.73 | islands 64 -> 100 (CAD), 49 -> 133 (the 16-model set), 112 -> 375 (generated). On a public bracket (fandisk): 7 -> 15 charts. Held-out: 13 better, 8 tied, 3 worse, but 22 cells more than 1 dB worse (21 of them island count) |
| `--quad-loops` | on a mesh that is quads (or tris that pair into quads): charts follow the edge loops, so the loops are straight, axis-aligned lines in the texture. On the quad set: axis share 0.12 -> 0.57, straight borders 0.55 -> 0.78 | islands 54 -> 165 (quad set); texel density varies more (spread 1.04 -> 1.16). A teapot at 1,500 tris: 32 -> 137 charts. One model gave 2 overlapping triangles in the merged build ([KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md)): read `overlapping` in the report |
| `--upright`, `--up-axis x\|y\|z\|-x\|-y\|-z` | every chart is turned by quarter turns so the world "up" is +V (the texture's up) | packing is worse (CAD set 0.65 -> 0.60: charts cannot be turned freely); islands unchanged; roughly half the time |
| `--stack-symmetric` | when the mesh is mirror-symmetric, only one half is unwrapped and the mirror half reuses its UVs. Half the texture space | **breaks unique baking**: both halves write into the same texels, so a bake cannot give them different details. Up to 2.5x the time on generated models |

`--wrap` is the fifth: **fewer, larger islands**.

```bash
# (run for the guide check on a stand-in, 2026-12-27; the numbers below are from tests on 24 public models)
fymesher uv prop.glb -o prop_uv_wrap.glb --wrap
```

Seams go along creases and hidden edges, and a region is cut further only where stretch passes a bound (Linf 3.0).
It also wraps scans and messy meshes: singular edges (duplicated triangles, coincident sheets) are
paired, small handles of scan noise go to the default charts, feature lines are filtered, and neighbouring wrap charts
merge. Medians on 16 public models held out of development: islands 1,050 (default), 775 (`--wrap` previous implementation), 304 (now);
packing 0.572 / 0.583 / 0.660; wrapped surface share median 0.97 (scans 0.88 to 0.97); a squirrel scan 1,631 -> 936
islands, a Kenney washer-dryer 572 -> 29. It costs worst-triangle stretch (Linf up to 3.0 against 1.10) and time
(about 2x the default plus its own work, because the default unwrap runs too and is kept when it has fewer islands;
1 M-face scans take 13 to 15 minutes or time out). A merge is refused when the union's bounding rectangle grows more
than `wrap.merge_max_bbox_growth` (1.1) over its parts. That is why it stays opt-in: it fails the default rule on
stretch. Use it on smooth props and scans when seams and island count matter more than worst-triangle stretch.

Use `--developable` for hard-surface parts you will texture by hand, `--quad-loops` when the texture should follow the
loops of a quad mesh, `--upright` for tiling or directional textures, and stacking only for assets that are
meant to share texels.

## Clean and hole fill

```bash
fymesher clean generated.glb -o clean.glb --report clean_report.json
fymesher clean generated.glb -o clean_fair.glb --params '{"fill":"fair"}'
fymesher clean generated.glb -o clean_closed.glb --params '{"close":"outer"}'
```

Plain `clean` drops the hidden inner side of double shells, repairs non-manifold edges and fills the holes it can
fill safely. `fill` is `minimal` (default), `refine` or `fair`. `close: outer` keeps going until the mesh is closed.
[BIG_MESHES.md](BIG_MESHES.md#step-2-clean) explains when to use each one. Two more opt-in keys refine `close: outer` (`close_skin_arrangement`, `close_resolve_fill_crossings`; [WHAT_IS_OPT_IN_AND_WHY.md](WHAT_IS_OPT_IN_AND_WHY.md)). Clean gives the same output at any thread
count. When a closed input would come out open, it retries once and keeps the closed result. This fixed 4 of
the 6 public models that used to break.

**Inner parts.** An inner part is a closed part nested inside another part on purpose: a bulb inside a lamp shade,
the liquid inside a bottle, screws inside a housing, eyeballs inside a head. `clean`, `make_lods.py` and the router
KEEP them by default. For higher LODs or aggressive outer-shell targets where hidden interiors waste triangles, drop
them from a chosen LOD onward with `python3 scripts/lod/make_lods.py --in model.glb --out lods --lods 50,25,10,4
--inner-parts drop-from:3` (or `--inner-parts keep,keep,drop,drop`), or on one command with `route.py --inner-parts
drop` or `fymesher clean in.glb -o out.glb --params '{"inner_parts":"drop"}'` (in Blender: **Inner parts: Remove
(aggressive)**). Which policy the router uses without a switch depends on the target: `--purpose static_prop` (the
default) keeps, `--purpose low_poly` drops them by design, and an explicit `--inner-parts` overrides the purpose. When
no candidate at the budget keeps them all, the router returns the one that keeps the largest inner-part volume share
and records it in `route.json` (`inner_parts.outcome`). Generated-shell layers evidence (double-shell area share >= 0.5 or >= 3 cavities; geometry only, so deliberate models can trip it too) is recorded as advisory without
silently dropping nested parts under the conservative default; pass `drop` (or run `generated_consolidate.json`) to
remove them.

## Generated meshes: consolidate into one closed skin (opt-in)

```bash
fymesher run recipes/gallery/generated_consolidate.json generated.glb -o consolidated
```

For AI-generated meshes made of many overlapping closed parts. Open borders are zipped, the closed parts are
unioned into one outer skin, and the result is cleaned. It writes `consolidated/consolidated.glb`. On the test model
above, 19 parts became 1, and the result is closed. Add `--attributes` to keep UVs and textures (99.94 to 100 % of
the texels kept on the test set). On 11 of 12 public generated models the result was watertight.

**Warning: it destroys deliberate inner parts.** Anything inside the outer skin is dropped: eyeballs inside a head,
the liquid inside a bottle, a bulb inside a lamp, a box inside a crate. An open bowl gets capped flat. That is why it
is opt-in and why the router does not pick it for you.

For quads after consolidation, use `recipes/gallery/generated_consolidate_quad.json ... --set budget.tris=5000`. It
closes every small handle, so it can also fill real holes larger than a quad edge on CAD-like meshes. Use it only
on generated meshes.

## The router: let it pick

```bash
python3 scripts/router/route.py --in generated.glb --budget 3000 --out routed
```

Measures the mesh, walks a readable rule tree (`recipes/tree/router_v1.json`), runs the 3 best candidate recipes,
scores each against the input, and keeps the best one that passes the quality guards. By default
(`--wt-preference absolute`), whenever the input has no open borders (including non-manifold meshes) or generated-mesh
consolidation ran, a guard-passing watertight candidate always beats an open one, while open inputs keep their borders.
It writes `routed/routed.<ext>` (the winning candidate's extension, usually `.glb`) and `routed/route.json`, which records every measured value and decision. Its candidate arms run geometry-only recipes, so it drops UVs, normals, vertex colours, materials, textures, skin weights, morph targets and animations from the input and prints `warning: the output keeps positions and faces only; dropped from the input: ...` on stderr whenever the input carried them and the written mesh does not (use `fymesher run ... --attributes`, `fymesher uv`, or `scripts/lod/make_lods.py` to keep or re-bake them). `--want quads`
asks for quads. `--purpose low_poly` favours the silhouette. For meshes with double shells or buried cavities (typical of AI-generated ones, but the rule looks only at the geometry, never at where a mesh came from), `--consolidate auto` (opt-in;
default `off` because thin CAD plates and nested small character parts can false-fire) lets `fymesher diagnose` add the
consolidation arm when double shells or buried cavities are found without inner parts (`--consolidate on` forces it);
deliberate inner parts are kept by default (see "Inner parts" below; `--inner-parts drop` is the aggressive result).
`--out` must be outside a git checkout.

`route.py` exit codes:

- **0:** a candidate passed. A one-line JSON summary goes to stdout.
- **3:** no candidate passed. The summary still goes to stdout, with status `no_candidate_passed`. If some failing
  candidate has a mesh, the best of them is written as `routed_best_failing.<ext>` and named in the summary
  (`best_failing`), never presented as a pass. If none has a mesh, there is no such file.
- **2:** the fymesher binary is missing, the script refused the job (for example `--out` inside a git checkout or
  equal to the input), or an `OSError`, `ValueError`, `KeyError` or `RuntimeError` came up during the run. One
  `route: ...` line goes to stderr and nothing goes to stdout. Other exceptions are not caught by the script.
- **130:** Ctrl-C (SIGINT), or SIGTERM unless SIGTERM was ignored when the script started. It prints
  `route: cancelled`.

In Blender, the router is the **Auto** box (**Generated mesh**: **Off** by default, **Auto** or **On** opt-in).

**Opt-in: `--consolidate auto`** lets the router try the generated-mesh recipe above as a fourth candidate when its
signal fires (two or more parts, one buried under a main body, or all parts weld into one), and prefers a watertight
result within 1 dB. It is off by default: on a test of 24 meshes that are not generated, the signal fired on 8 of
them, and consolidation destroys deliberate inner parts. The router's choice of this arm comes from `fymesher diagnose`'s layers signal (a generated double shell or buried
cavities, and no deliberate inner part); `--wt-preference absolute|banded|wide` says how hard it prefers a watertight
candidate (default `absolute`, but only for inputs without open borders, or after consolidation ran; a binary that does
not report `boundary_edges` is treated as possibly open), and
`--inner-parts keep|drop` protects or drops inner parts as above (`--keep-inner-parts on|off` is the old name).

## Function search (opt-in, for CAD-like and simple shapes)

`python3 scripts/structure/run.py --in part.obj --out fs --levels 300,1500,6000` describes a shape as mathematical
terms (boxes, cylinders, revolves, extrusions, patches) and meshes that description at each budget. Inputs:
`.obj`, `.glb`, `.gltf`. With the terms engine (`--levels`), it exits 10 and returns no mesh (`mesh: null` in
`program.json`) in two cases: a level cannot meet its budget or would open a closed input, or a level fails the
output guard. When the search finds no description worth emitting, it still meshes what it found. With
`--decline-exit` it exits 10 at once instead (the router's pre-filter).

Other exit codes:

- **3:** no mesh came out.
- **124:** `--timeout` was hit.
- **130:** cancelled (`structure: cancelled`).
- **2:** a bad command line or input: a missing input file, an unsupported extension, conflicting options, a missing
  dependency, or no fymesher binary. Except for the dependency case, it prints one `structure: ...` line.

It is not for scans or organic shapes. See [WHAT_IS_OPT_IN_AND_WHY.md](WHAT_IS_OPT_IN_AND_WHY.md) and
`scripts/structure/README.md`.

**Parts of a welded prop** (`--regions partial`, opt-in; `run.py --levels 500,2000,8000 --regions partial`, terms engine,
not with `--split`): a component the search cannot explain as a whole also gets plane / cylinder / cone / sphere regions
inside it, and accepted ruled pieces are redrawn from their own boundary (watertight, budget kept). The default
`--regions whole` is unchanged. It ties on generated props and scans and loses on exact CAD with fillets (on 5 unseen
models 0 wins / 12 ties / 3 losses against plain decimate), so it stays off; its gains were on CAD with large ruled
surfaces at mid budgets.

**A human head in scene mode** (`--split parts`, opt-in): a recognised head is drawn as one closed quad cage from a
nested ladder (`templates/human_head/cages/`: 56 / 246 / 984 / 3,000 quads, 90 to 95 % of the head's volume, 0 double
walls below 3,000 quads), chosen by a need-based budget; switch `scene_head.HEAD_CAGE` / `NEED_BUDGET` in
`scripts/structure/scene_head.py`. On the test scene the head has 0 double walls at every level and head
IoU 0.95 / 0.93; the scene as a whole still does not pass ([KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md) 23).
