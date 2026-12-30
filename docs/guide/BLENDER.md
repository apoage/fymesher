# Blender add-on

Tested with Blender 5.3 on Linux only. Interactive testing has been limited to one user. Every
check described here ran in background Blender (`blender -b`): it starts jobs, waits for them and imports the
results. Drawing, buttons, the progress bar, Esc and dragging a slider with Live on have not been seen by anyone in a
real window.

## Install and point it at the binary

```bash
cargo build --release -p fymesher-cli  # (not run by the guide check: a full build)
blender --command extension build --source-dir blender_addon/fymesher_blender
```

Make the zip from your checkout with the command above. The zip under the project's `out/addon_v06/` is an older
snapshot and does not match `main` any more (checked file by file for this guide, 2026-12-27: 16 of its 18 files
differ, and `safety.py` is missing from it).

1. In Blender 5.3.0 or later disable any legacy copy, then Edit > Preferences > Get Extensions > Install from Disk > select the generated `fymesher-<version>.zip` and enable **fymesher**.
2. In the add-on's preferences set **fymesher executable** (`target/release/fymesher`), **fymesher checkout** (the
   repository folder, needed by the LOD chain, the router and the function search) and **Python for scripts**
   (`<repo>/.venv/bin/python`). Press **Check**. It prints the version and which boxes are available.
3. The same preferences hold **Timeout (s)** (default 900 per job), **Memory cap (GB, 0 = none)** (default 16),
   **Live: max input faces** (default 200,000) and two switches for how meshes travel (below).

Instead of the preferences you can start Blender with `FYMESHER_BIN=/path/to/fymesher blender`.

## A small mesh: the Mesh panel

Select a mesh, press `N`, open the **fymesher** tab. The **Mesh** panel is on top. Each box has a **Live** toggle
and **Run** in its header. A cancel button shows only while the box has something going on: **Cancel** while a Live
change is waiting, **Cancel (Esc)** while a job runs, and **Kill** (next to the `cancelling: ...` message) after a
cancel was asked for (see [Cancel, Kill and Esc](#cancel-kill-and-esc)). The result is a new object next to the
source, named like `Suzanne_voxel_2000f`, with a result line such as `2,000 faces, WATERTIGHT, 0.2 s`.

| box | what it runs |
|---|---|
| LOD chain | `scripts/lod/make_lods.py` (levels `50,25,10,4`; route auto / keep-uv / bake / best) |
| Quad remesh | `fymesher quad` (solver greedy / flow / QuadriFlow) |
| Voxel remesh | `fymesher voxel --faces N` |
| Decimate | `fymesher decimate`, or keep-UV decimation with **Keep UVs** |
| Clean / fill | `clean` with fill minimal / refine / fair and **End closed** |
| UV unwrap | `fymesher uv` (set 0 or 1, texture size, margin) |
| Consolidate generated mesh | the generated-mesh recipe (see the warning in [EVERYDAY.md](EVERYDAY.md#generated-meshes-consolidate-into-one-closed-skin-opt-in)) |
| Function search levels | `scripts/structure/run.py` levels |
| Auto (router) | the router `route.py` (purpose, budget, quads; the **Generated mesh** tick is explained below) |
| Diagnose | `fymesher diagnose`, read-only |
| Bake | **Bake (internal)** runs `fymesher bake` (maps, size, margin, cage, backend, Normal Y, ORM); **Bake (Blender, reference)** runs `scripts/bake/bake.py` with Blender's Cycles. Pick one: [BAKING.md](BAKING.md) |

**Live**: with Live on, changing one of the box's values (or switching Live on) schedules a re-run. The run starts at
the first timer tick that comes at least 0.6 s after the last change. The timer asks for a tick every 0.1 s, but
Blender does not guarantee it, so 0.6 s is the shortest wait, not a deadline. When the new result is imported, it
replaces that box's previous Live result. If the new run fails, the old result stays. Live turns itself off with a
message (press Run instead) when the object has more faces than the preference **Live: max input faces** (default
200,000), and for a **Mesh from FILE**.

**A change, Run, or switching Live off freezes Blender while the old job stops.** When that box already has a job
running, the add-on stops that job first and waits for it:

1. It sends SIGTERM to the job's process group and waits up to 2 s for the job's main process.
2. If the main process exits, it sends SIGKILL to whatever is left in the group.
3. If the main process is still there, it sends SIGKILL and waits up to 5 s more.

If both waits run out, the add-on carries on anyway: it removes the job's temp folder and forgets the job, without
proof that the processes are gone. So the old run is not guaranteed to be dead before the new one starts. The 2 s
and 5 s are waits for one job, not a limit on the freeze:

- the **Inner parts** and **Source** controls each feed two boxes, and each box's job is stopped in turn;
- removing the temp folder has no time limit.

If a closed mesh would come back open, nothing is imported and the box says `watertight rule broken`. Tick **Allow
open** to import it anyway.

### Cancel, Kill and Esc

This section describes what the code does. Nobody has tried it in a window.

- **Cancel (Esc)** on a running job does not freeze Blender. It sends SIGTERM to the job's process group once (this
  asks the program to stop) and schedules a SIGKILL for 15 s later. The box shows `cancelling: SIGTERM sent` and the
  button turns into **Kill**.
- **Kill**, or a second Cancel or Esc, within 3 s of the first: the SIGKILL moves to 3 s after the first press. If
  more than 3 s have passed, the add-on tries SIGKILL at once.
- **When the scheduled SIGKILL really happens:** only when the timer next checks the job, and only if the job's main
  process is still alive at that check. The check looks at the main process first. If it has exited, no SIGKILL is
  sent, even if child processes in the group are still running (the LOD chain and other scripts start their own). A
  busy Blender can delay the check for any length of time. A signal that fails (process not found, no permission) is
  silently ignored. So 3 s and 15 s are the earliest times. They do not promise that the job is dead by then.
- **When the job has ended after a cancel:** the next check shows `cancelled` with the exit code or signals and
  imports nothing. A chain (the LOD chain) starts no further step. The job's temp folder is removed, and errors while
  removing it are ignored.
- **Edge cases:**
  - A job whose process has exited but that the timer has not yet checked is treated as running: it gets the request
    and nothing is imported.
  - A job that has no process, or has already returned, is only marked as cancelled: no signal and no request time.
    The "import nothing" check needs that request time, so the code does not promise to skip the import here.
  - A result that has already been imported is left alone: Cancel removes nothing from the scene.
- **Cancel while a Live change is only waiting** drops the planned start. No process is involved and no signal is
  sent. The box shows `cancelled (not started)`.
- **Timeout (s)** is separate. The same timer check measures it, and when it runs out, the check stops the job the
  blocking way described above (up to 2 s + 5 s, inside Blender), even while a cancel is under way.
- **Esc** is caught by a watcher in the window that was active when a job started (never in background Blender). It
  cancels every box on every object that has a running or waiting job, not just one. Each press counts as a press
  for each of those boxes. The **Cancel** / **Kill** button acts on its own box only.

A first walk with the monkey, step by step, is in `docs/blender/N_PANEL_v04.md` ("First use: 10 steps").

## What changed: meshes move between Blender and the program much faster

Before, the panel wrote an OBJ text file from Python lists and read results line by line. It took about 2 seconds
per million faces each way. Now it moves raw number buffers (numpy), so the copy is close to memory speed.

| time to move a mesh (seconds, measured in background Blender 5.3) | 1 M faces | 2 M faces |
|---|---|---|
| send to the program, boxes without textures (quad, voxel, decimate, router): before | 2.3 | 4.4 |
| same, now | 0.07 | 0.14 |
| take a decimate / voxel result back into Blender: before | 3.6 | 6.9 |
| same, now | 0.13 | 0.34 |
| send, boxes that keep UVs and materials (clean, uv, keep-UV decimate): before -> now | 2.0 -> 1.0 | 3.7 -> 2.4 |
| take such a result back: before -> now | 1.9 -> 0.5 | 3.7 -> 1.7 |

End to end, a decimate to 100,000 faces from a 2 M-face object: 26.6 s before, 16.1 s now. The time in the bridge
dropped from 5.6 s to 0.5 s. The rest is the program itself, which is why a texture-keeping run of the same size is
still dominated by the program (about a minute). The machine was loaded (load average 7 to 27) during the
measurement: small differences are noise.

**Which format travels on which hop** (you never choose; it is for your own scripts):

| hop | format |
|---|---|
| boxes without textures -> program | binary PLY |
| decimate and voxel results -> Blender | the program's own `.glb` |
| boxes that keep UVs and materials, both ways | native `.glb` (the program reads and writes UVs and materials only in glTF) |
| quad, router and function-search results -> Blender | `.obj` (the program writes quads only as OBJ) |
| the function search's input | `.obj` |

**Quads arrive as quads.** A quad result comes back as quads and n-gons, not as triangles.

**An object with a modifier is now sent as its evaluated mesh**: what the viewport shows. A cube with Subdivision level
2 sends 96 faces. Before, it sent the 6 faces underneath and ignored the modifier. Quad guides and decimate Protect
still use the base mesh, because they point at its vertices. Switch it off with the preference **Send the evaluated
mesh** (on by default).

**The old way is still there**: preference **Old mesh bridge (slow)**, or `FYMESHER_LEGACY_BRIDGE=1` in the
environment.

The copy is exact: a round trip Blender -> file -> Blender gave bit-identical positions, UVs, colours, sharp edges,
seams, materials and custom normals on ten public models (a 1.5 M-face one among them). What is still slow: the
attribute `.glb` (about 1 s per million faces, because glTF needs one vertex per distinct position / normal / UV /
colour combination), and OBJ results (about 1 s per million faces of text).

## A big mesh in Blender

For a multi-million-triangle scan the panel has controls that keep the scan out of Blender's memory. All of them are
on `main` and were tested headless:

- **Mesh from FILE**: pick a `.glb`, `.gltf`, `.obj` or `.ply`. The add-on makes an Empty that holds the settings and
  passes the file to the program. Nothing is exported, and the face count appears at once.
- **Import result reduced** (with **Preview faces**, default 200,000, and an output folder): the box runs, then makes a
  small preview and imports only that. The full result stays on disk and its path is shown on the preview.
- **Diagnose**: the box shows `WATERTIGHT: yes / no`, one line per finding with the command that fixes it, and an
  overlay of the defect areas (one object per kind of defect, drawn in front, with a toggle each). The same report as
  `fymesher diagnose --mark`.
- **End closed** in the clean box (`close: outer`, see [BIG_MESHES.md](BIG_MESHES.md#step-2-clean)).
- **Pre-pass** off / on / auto on the decimate, quad and voxel boxes (see
  [BIG_MESHES.md](BIG_MESHES.md#the-fast-first-stage-the-pre-pass)). With **Keep UVs** it is refused: it carries
  positions only.
- **Progress bar and Cancel**: every job shows a bar, one text line (`decimate (2/3) | 62 % | ETA ~0.5 s | 1.2 s`) and
  `NO SIGNAL n s` in red when nothing has arrived for 5 seconds. **Cancel (Esc)** asks the job to stop. A second
  press (**Kill**) schedules a forced stop. Neither comes with a time guarantee: see
  [Cancel, Kill and Esc](#cancel-kill-and-esc).
- **Generated mesh** (Auto box: **Off** by default, **Auto** or **On**): lets the router try the generated-mesh recipe.
  It destroys deliberate inner parts (the router has a safety net, but leave it Off for game assets). See
  [EVERYDAY.md](EVERYDAY.md#the-router-let-it-pick).
- **Inner parts** (one control in the Clean and Auto boxes): **By target** (default: the router follows the purpose,
  Clean keeps), **Keep**, or **Remove (aggressive)**. See [EVERYDAY.md](EVERYDAY.md#clean-and-hole-fill).
- **Source** (one drop-down for the LOD chain and Auto boxes; `make_lods.py` / `route.py --source`):
  **Auto** (default: unchanged, the tools may print a `--source generated` hint as advice), **Generated
  (aggressive)** (inner parts dropped, consolidated, LODs take the aggressive route: new UVs + bake) or **Authored
  (conservative)** (inner parts kept, no consolidation). Read, not run in a window. See
  [EVERYDAY.md](EVERYDAY.md#lod-chain).

Walk for a 17 M-face scan: set **Timeout (s)** to 7200 (the default 900 s kills a 20 to 40 minute clean), **Mesh
from FILE**, **Diagnose**, then clean with **End closed** and **Import result reduced**, then **Mesh from FILE** on
the full result and decimate or run the LOD chain. The full walk is in `docs/blender/N_PANEL_v05.md`. Its times are
copied from terminal runs, not measured through the panel: the panel itself was measured only up to 0.35 M faces
for the controls and up to 5 M for the bridge.

Two older sentences are no longer true: the add-on does **not** spend about 35 s freezing Blender on the export of a
17 M-face object any more (the plain export is about 0.07 s per million faces now: about 1 s at 17 M, extrapolated),
and the geometry boxes do not write OBJ.

The router (Auto) box needs a memory limit of at least 12 GB for Blender's process, because `route.py` sets its own
12 GB limit and refuses to start under a lower hard limit.

The Bake boxes and the Inner parts control are in the same state as the rest: no one has used them in a real window.

## How it was verified

- `blender_addon/tests/test_blender_b4.py` runs `blender_addon/tests/blender_b4_suite.py` in background Blender: each
  box once, Live debounce and replace, Cancel, the face guard, exit 3, Check (26 checks). Opt-in, marked `blender`.
  The big-mesh controls have their own suite (`blender_b5_suite.py`, 25 checks) and the fast bridge too
  (`blender_b6_suite.py`, 22 checks; `test_fast_io_b6.py`, 13 tests without Blender).

```bash
# (not run by the guide check: needs Blender and the machine's Blender lease)
FYMESHER_BIN=target/release/fymesher python3 -m pytest -m blender -rs blender_addon/tests/test_blender_b4.py
```

- `blender_addon/tests/test_meshing_b4.py` and `test_live_b4.py` test the command lines and the job / cancel logic
  without Blender (part of the normal test run).
