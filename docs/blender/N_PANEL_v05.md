# fymesher add-on: the Mesh panel on big meshes (FYM-B5, 2026-12-15)

View3D > Sidebar (`N`) > **fymesher** > **Mesh**. This page adds to `docs/blender/N_PANEL_v04.md` (the boxes, Live,
the preferences): what the panel shows while a job runs, how Cancel works, Diagnose, Mesh from FILE and the reduced
import, End closed, the pre-pass switch and Generated mesh.

**Verified headless only.** Everything below ran in `blender -b --factory-startup` (Blender 5.3.0): the suite
`blender_addon/tests/blender_b5_suite.py` (25 checks) and the unit tests `blender_addon/tests/test_progress_b5.py`.
A background Blender cannot draw its UI, so there are no screenshots. Nobody has yet seen the progress bar, the status
bar, Esc or the defect toggles in a Blender window. The first-use walk below is that missing test.

## What you see while a job runs

Every job passes `--progress <job temp dir>/_progress.jsonl` to the CLI. The wrapper scripts (LOD chain, router,
function search) get the same flag. The CLI writes one JSON event per line (docs/API.md "FYM-P1 additions"): at most
10 per second, and a heartbeat after 1 s of silence. The panel's timer reads the new lines every 0.1 s.

- **Progress bar** in the box (Blender's `layout.progress`), with the overall share (it never runs backwards).
- **One text line**: `decimate (2/3) | 62 % | ETA ~0.5 s | 1.2 s`. That is the stage (index / count), its percent
  (`working` when the stage has no fraction: no fake percent), the ETA, and the elapsed time (always shown).
  Wrappers show their own stage plus the CLI call inside it: `LOD1 (1 of 2): 640 faces (1/2): run load`.
- **ETA** only for decimate, uv and quad stages, which have reasonable ETAs (FYM-P1v). Clean, remesh and voxel ETAs are
  coarse, so the panel does not show them.
- **NO SIGNAL n s** (red) when nothing new arrived for 5 s. The CLI sends a heartbeat every second, so 5 s of silence
  means the process is stalled or gone, not still working. Blender itself stays responsive either way.
- **Status bar**: a drawn bar (`STATUSBAR_HT_header`, `layout.progress`) for the first running job, with the same text.
- With **Import result reduced**, a job has two steps (`step 1/2: ...`, `step 2/2: ...`, see below).

Why a file and not a pipe: the Rust CLI drops events on a full pipe, but the Python wrappers write with a blocking write.
If Blender stops reading (a long import, a dialog), a pipe fills up and the wrapper's mesher stalls behind it. A file
never pushes back on the writer. The test `stalled_reader_catches_up` lets a 0.35 M-face decimate run with no reader:
it ends on its own, and the next ticks read all its events.

The UI cost of polling: on a 0.35 M-face decimate, 20 ticks took at most 0.22 ms each (median 0.17 ms). The tick that
imports the finished result is separate: 98 ms for a 20,000-face result. Importing a big result blocks, which is why
**Import result reduced** exists.

## Cancel

- **Cancel (Esc)** in the box, or **Esc** anywhere while a job runs. The button sends SIGTERM to the job's process group
  and returns at once (measured 0.001 s). The CLI stops at its next checkpoint, removes its partial outputs and exits
  130. The box shows `cancelling: SIGTERM sent`, then `cancelled (exit 130, SIGTERM)`.
  - Measured: clean (End closed) on the 0.35 M-face armadillo, cancelled during the `clean` stage. Gone 0.36 s after the
    click: exit 130, no new object, no temp dir left, no process left.
- **Kill** (the same button pressed again): SIGKILL, 3 s after the first SIGTERM. Without a second press, a job still
  alive 15 s after SIGTERM is killed anyway.
- A cancelled job never imports anything; the scene stays as it was.
- **Blender closing**: an exit handler SIGKILLs every job's group. For a crash or a `kill -9` of Blender, each CLI is
  started with `PR_SET_PDEATHSIG = SIGTERM` (Linux), so it cancels itself when Blender dies (test
  `test_no_orphan_when_the_parent_dies_without_cleanup`). Opening another .blend kills running jobs too.
- The LOD chain (`make_lods.py`) keeps its own exit code on SIGTERM: 143 (128 + 15), not 130. The panel shows it as
  `cancelled (exit 143, ...)`.

## Mesh from FILE and Import result reduced

At 17 M faces the expensive part is getting the mesh into Blender and out again, before the CLI starts:

- **Export of an object to the CLI's input**, measured in background Blender 5.3 (icosphere 81,920 and 327,680 faces;
  armadillo 345,944 faces as a check):
  - OBJ (quad / voxel / decimate without UVs / router): `t = 2.0 s per million faces` (0.161 s at 81,920; 0.660 s at
    327,680; armadillo 0.705 s).
  - GLB (keep UVs / clean / uv / consolidate / diagnose / LOD chain): `t = 1.1 s per million faces` (0.094 / 0.362 s;
    armadillo 0.356 s).
  - The intercept is about 0 (|a| < 0.01 s). Extrapolated, NOT measured: 17 M faces is about 35 s (OBJ) or 19 s (GLB)
    with the UI frozen, on top of importing the 17 M mesh into Blender in the first place. The OBJ path also builds
    Python lists of every vertex and face.
- **Mesh from FILE** (button at the top): pick a `.glb` / `.gltf` / `.obj` / `.ply` on disk. The add-on makes an Empty
  named after the file, which holds the settings. Every box (except function search) then passes the file itself to the
  CLI: no export, and the mesh never goes through Blender's Python. The face count comes from the file header: the PLY
  `element face` line, or the glTF accessors (both instant). For OBJ the add-on counts the `f` lines, about 1 s per GB.
  Live is off for a file.
- **Import result reduced** (with Preview faces, default 200,000, and Output folder): the job runs the box, then
  `fymesher decimate <full result> -o preview.obj --target-faces N --allow-open`. Only the preview is imported (geometry
  only, named `..._preview`). The full result is copied to the output folder, and its path is shown on the preview and in
  the box. Default output folder: `<file folder>/<file name>_fymesher` for a file, `//fymesher_out` next to a saved
  .blend, else Blender's temp folder.
- LOD chain with a file, or with reduced import on: the whole chain is kept in `<output folder>/<name>_LODs`. LOD0 (the
  input itself) is not imported.
- Placement: results of a `.glb` / `.obj` file come back Y-up to Z-up, as Blender's importers place those files. PLY
  results are not rotated (Blender's PLY importer does not rotate either).

## Diagnose

The **Diagnose** box at the top runs `fymesher diagnose <input> --json --mark` (read-only; FYM-DG1). Options:
**Self-intersections** and **Visibility** (both slower). The box shows:

- `WATERTIGHT: yes / no (faces, parts, boundary + non-manifold edges)`.
- One line per finding, with its count and the first cleanup command the report names, e.g.
  `boundary loops: 5 -> fymesher clean <in> -o clean.glb`.
- The defect neighbourhoods overlaid: an Empty `<name>_defects` with one child per defect class (`<name>_defects_<class>`,
  its own material and colour, drawn in front) plus `<name>_defects_ring` (the 2-ring context, wire). Each class has a
  toggle in the box. Running Diagnose again replaces the overlay.

Measured: bunny (69,451 faces, open) gave 2 findings, 1 class shown plus the ring, in 0.2 s. A closed icosphere gave
`WATERTIGHT: yes`, no overlay. From DG1: 35 s at 19.7 M faces, 2.2 GB peak.

## Clean: End closed and the fill modes

- **End closed** = `clean.t210` param `close: outer` (FYM-C1): closing rounds (MeshFix-style erosion and re-fill), a
  forced last fill, then the outer skin. The clean box runs `run --attributes`, so End closed also sets
  `cut_nonmanifold: false`: C1 measured 1,015 non-manifold edges left with the A11 cut on, 0 with it off.
  - Measured (C1): the owner's 17.4 M-face scan ended watertight at 4.9 M faces in 33 min 28 s, 3.6 GB. Plain clean took
    21 min and left 12,336 open edges. On 18 public models, watertight went from 14 to 17.
- **Hole fill** tooltips: minimal = fewest new faces; refine = fill at the loop's edge density; fair = smooth patches,
  best on scans (C1: 3 of 227,485 fill faces got zero-area UVs, against 11,384 of 29,721 with minimal), but it rounds
  90-degree creases of hard-surface holes.

## Pre-pass (decimate, quad, voxel)

**Pre-pass** off / on / auto, for each box that has it (grid clustering to about 1.5 M faces first, Lindstrom 2000;
auto = only above 4 M input faces). Under the switch, the box shows the measured text from FYM-P5 (held-out 8 M rows):

- decimate: 0.14-0.25x the time, but more error (organic mean x1.13, hard-surface Hausdorff x1.27).
- quad: organic Hausdorff x3.48 (the quads lose detail).
- voxel: 0.43-0.62x the time, error within 1 dB.

Refusals, shown before anything runs:

- **Keep UVs** with a pre-pass: `the pre-pass carries positions only ...`, because `run --attributes` refuses it.
- A CLI without `--prepass` on that command: `this CLI has no --prepass on quad ...`. Today only decimate has it on
  main + I14; FYM-P5 adds it to quad, voxel and clean.

## Auto (router): Generated mesh

**Generated mesh** (default OFF) adds `route.py --consolidate auto`, which lets the router try consolidation: outer skin
with buried parts dropped. Use it for AI-generated or photogrammetry output. Leave it off for assets with deliberate
inner parts. FYM-R5v measured consolidation destroying eyeballs inside a head (3 parts down to 1), an enclosed crate,
liquid in a bottle and a bulb in a lamp, and capping an open bowl mouth flat. It fired on 8 of 24 non-generated models.
The checkbox needs a `route.py` with `--consolidate` (lane FYM-R5). Without one, the box says so and refuses to run.
With FYM-R5 in the same tree (lane FYM-I15) the box runs: on the public generated arena-triposr-baby-penguin
(72,193 faces, budget 5,000) the route measures the signal as its own progress stage (`consolidation signal`), runs the
consolidation candidate as `arm 4 of 4`, and its result wins and imports (5,000 faces, WATERTIGHT, 12 s; 26 progress
events). Cancel while that candidate runs gives `cancelled (exit 130, SIGTERM)` in 0.1 s, the scene unchanged, the temp
dir gone, no process left. With the box off the router's output is byte-identical to the router without FYM-R5
(2 models). The router puts `prlimit --as=12 GB` on its CLI calls: a Blender started under a lower HARD address-space
limit refuses the router box (soft 10 GB + hard 13 GB works). Check: `blender_addon/tests/blender_i15_router_generated.py`.

FYM-R6: the box is now a choice **Off / Auto / On** (default Off). Auto passes `route.py --consolidate auto`: the router
decides from `fymesher diagnose` (a generated double shell or 3+ buried cavities, and no deliberate inner part found).
On passes `--consolidate on`: the consolidation candidate always runs (the i15 penguin run above is now 'On'; under
Auto the penguin is not fired: it has 1 cavity). Under both, a consolidated candidate that loses closed inner parts of
the input cannot win (`inner_parts_lost`). On needs a `route.py` with `--consolidate-rule` (FYM-R6); the box says so
otherwise. The paragraphs above describe the FYM-B5 checkbox (= today's Auto with FYM-R5's rule).

## Keep-UV decimate: the floor

When a keep-UV decimation stops above its target, the CLI report carries `keep_uv_floor` (FYM-A15). The decimate box
then shows `keep-UV floor N faces (cause: uv_layout; C charts); asked T, got G` plus the CLI's message, instead of
silently returning more faces than you asked for.

## First-use walk for a big mesh (the owner's 17 M-face scan)

1. Preferences: fymesher executable (a CLI with `diagnose`), **Timeout (s) = 7200**. The default 900 s kills the 33 min
   clean.
2. **Mesh from FILE**: pick the `.glb` / `.ply`. Its face count appears at once; nothing is loaded into Blender.
3. **Diagnose**: about 30-35 s at 17-20 M (DG1). Read WATERTIGHT and the findings; toggle the defect classes.
4. Clean / fill: tick **End closed**, fill **Fair**, tick **Import result reduced** (Preview faces 200,000), **Run**.
   The bar and the stage line move for about 33 min (C1). Cancel / Esc stops it cleanly at any point. The full closed
   result (about 4.9 M faces) lands in the output folder.
5. **Mesh from FILE** again, on that full result. Then Decimate (keep UVs off, or on) with Import result reduced, or the
   LOD chain (`50,25,10,4`). From P3 at 20 M: direct decimate to 100k took 270 s at 3.6 GB; with **Pre-pass on**, 71 s,
   with the error above.
6. View: the previews sit next to the Empty; **Side by side** lines them up. The full files are on disk.

Times are the hand-backs' measurements on a loaded 4-thread box (FYM-DG1, FYM-C1, FYM-P3, FYM-P5), not measured
through this panel. This lane measured the panel itself only up to 0.35 M faces.
