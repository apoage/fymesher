# PROGRESS_P1: progress events and cancel for the CLI (FYM-P1, 2026-12-14)

Requirement 2026-12-14: show progress during meshing so users can distinguish ongoing work from a hang
("Blender is not responding"). The CLI had no progress output; the Blender panel (lane B4) could only show elapsed seconds.

## Methods followed (not invented)

- **Event stream**: newline-delimited JSON on a side channel (the JSON-lines convention of `ffmpeg -progress`,
  `cargo --message-format json`, `rsync --info=progress2` / `pv` one line per update); stdout keeps the one JSON result.
- **Fraction only where known**: the "determinate vs indeterminate progress indicator" rule (Apple HIG / GNOME HIG /
  Blender's own `wm.progress_update` + the job system's busy cursor): a stage that cannot measure its work reports
  `fraction: null` and a 1 s heartbeat, never a fake percent.
- **Cancel**: cooperative cancellation (Blender `wm_jobs` stop flag, Python `KeyboardInterrupt`, Rust's
  async-signal-safe "set an atomic in the handler" pattern): the SIGINT / SIGTERM handler only sets an atomic; loops
  check it at their progress tick; exit code 130 is the shell's 128 + SIGINT convention; children run in their own
  process group (already so for QuadriFlow) and are killed as a group.
- **ETA**: elapsed x (1 - p) / p over a stage plan weighted by measured stage shares (the classic "weighted phase"
  progress model of installers / build tools); the reader smooths it with an exponential average of the rate.

## Design (fymesher-core `progress`, fymesher-cli `progress_cli`)

- One process-wide sink; a loop calls `progress::tick(done, total)`: a relaxed atomic load (cancel flag) and, only with
  a sink, two relaxed stores. No lock, no clock in the loop. A ticker thread (50 ms) turns state changes into events.
- ONE rate limiter (`progress::emit`): an event inside 101 ms of the previous one is dropped (the next one carries the
  current stage); the terminal event waits for its slot. Hence at most 10 events in any 1 s window. Events are written
  by a background `AsyncWriter` thread (64-event ring, 250 ms terminal flush cap, `SIGPIPE` ignored) so `EPIPE` or a
  slow / non-reading pipe never stalls or aborts the mesher.
- Stage plan per subcommand (`progress_cli::plan_for`); core stage names inside the plan move `stage_index`, others are
  sub-stages. `run`: one stage per recipe step (`step:<id>`, `save:<path>`), weighted by module family. `overall` is
  clamped monotone across sub-stage / budget-loop restarts.
- Nesting: multipart decimates its components in parallel; the per-component decimate ticks are muted
  (`progress::nest`), multipart reports input faces of finished components / all.
- Cancel paths: checkpoint (the loop's next tick) or watchdog (0.5 s after the signal, for stages without a tick: load,
  sparse Cholesky, a single long rayon map). The `error` event names the path (`via`) and the latency.
- Cleanup on cancel & atomic outputs: every file output uses `io::atomic_write` (`.fymesher-tmp-<base>-<pid>-<seq>` +
  `checkpoint()` + `rename`), and created directories are tracked per component (`create_dir_all_tracked`). On cancel,
  registered child pids (process group SIGKILL), registered temp files / dirs, and newly created output files (anchored
  to the initial working directory) are removed, and created directories are removed via empty-only `rmdir` (never
  `remove_dir_all`), preserving pre-existing and sibling-process files. Under `SIGKILL` (uncatchable), pre-existing
  files remain intact while an in-flight `.fymesher-tmp-*`, already-renamed early files of a multi-file command, or an
  external child / scratch dir may remain.

## Measurements (2026-12-15, local, machine shared with other lanes: load average 13-16; wall times are noisy)

Inputs (public): small = Thingi10k 136023 violin bracket (9,970 tris), medium = Stanford armadillo (345,944),
large = Stanford happy buddha (1,087,716; the largest public mesh at hand; remesh refuses its 32 non-manifold edges, so
remesh large = Stanford dragon, 871,306). Runner `scripts/progress/measure_p1.py`; raw CSV + event files in the lead
checkout's out/progress_v01/ (m1 = first weights, m2 = measured weights, c1 = cancel, oh1 = overhead).

Events (m2, release CLI, one run each): longest gap between events 0.10-1.05 s (target <= 1.5 s); at most 8 events in
any 1 s window; every stream ends with `done`. ETA error = (eta_s - actual remaining) / run time, at 25 / 50 / 75 %:

| cmd | small | medium | large |
|---|---|---|---|
| decimate | (2 events, 0.06 s run) | -0.17 / -0.07 / -0.22 | -0.37 / -0.24 / -0.10 |
| clean | (2 events) | 2.04 / 7.17 / 1.23 | 3.07 / 0.72 / 0.00 |
| remesh | 0.99 / 1.41 / 1.03 | 0.53 / -0.48 / 4.31 | 0.79 / -0.39 / 4.22 |
| voxel | -0.36 / -0.26 / -0.32 | 0.21 / 0.14 / 0.33 | 1.75 / 4.22 / 0.26 |
| uv | -0.55 / -0.51 / -0.51 | -0.71 / -0.32 / -0.02 | -0.66 / -0.31 / -0.09 |
| quad | -0.33 / -0.18 / 0.02 | -0.25 / -0.08 / 0.16 | 0.31 / 0.01 / 0.17 |

Read: decimate, uv and quad ETAs are usable from 50 %; clean (passes / 4 is a poor work measure: the first pass is the
expensive one), remesh (its budget loop reruns the iterations: the fraction restarts) and voxel (step counter) are not:
the UI should show the stage and the bar, and treat their ETA as a rough hint. Improving these fractions (clean:
faces processed; remesh: budget runs x iterations) is a follow-up.

Cancel (c1, large input, SIGTERM 0.5 s after the named stage started): every case exit 130, no output, no temp file.

| cmd / stage | latency s | via |
|---|---|---|
| decimate / decimate | 0.120 | checkpoint |
| decimate / load | 0.624 | watchdog |
| clean / clean | 0.590 | watchdog |
| remesh / remesh | 0.557 | watchdog |
| voxel / voxelize | 0.573 | watchdog |
| uv / uv.param | 0.065 | checkpoint |
| uv / uv.pack | 0.716 | watchdog |
| quad / decimate | 0.164 | checkpoint |
| quad / integer | 0.665 | watchdog |
| quad / lod_reduce | 0.668 | watchdog |

Overhead (oh1, armadillo, 5 alternating runs per arm, median wall s): decimate main 2.995, branch without flag 2.903,
branch with flag 2.801; quad main 44.302, without flag 44.217, with flag 43.604. The differences are inside the run-to-run
noise (decimate 2.54-3.50 s, quad 38.4-48.2 s on the shared machine): no slowdown is measurable, but the 1 % bound
cannot be proven at this noise level; the disabled path adds two relaxed atomic loads per tick.
