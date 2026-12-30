<!-- status-fragment: id=FYM-B5; date=2026-12-15; title=FYM-B5 Mesh panel for big meshes: progress bar + non-blocking Cancel / Esc from the CLI's progress stream, Diagnose with defect overlay, End closed, pre-pass switch, Generated mesh, Mesh from FILE + reduced import -->
## FYM-B5 Blender Mesh panel for big meshes (2026-12-15)

Every Mesh-panel job now passes `--progress <job dir>/_progress.jsonl` (a file, not a pipe: the Python wrappers' writes
block on a full pipe) and the panel shows a progress bar, `stage (i/n) | percent or 'working' | ETA (decimate / uv /
quad only) | elapsed`, a drawn bar in the status bar, and NO SIGNAL after 5 s without an event. Cancel / Esc never
blocks: SIGTERM to the process group, the timer waits for exit 130, nothing is imported, temp files go; a second press
kills after 3 s (auto-kill after 15 s). CLIs get PR_SET_PDEATHSIG + an exit handler (no orphan when Blender dies).
New: Diagnose box (`diagnose --json --mark`: verdict, findings with their cleanup commands, overlay split per defect
class with toggles), clean 'End closed' (`close: outer`; `cut_nonmanifold: false` under --attributes), measured fill
tooltips, pre-pass off / on / auto on decimate / quad / voxel with the P5 numbers and the keep-UV refusal, router
'Generated mesh' (`--consolidate auto`, default off, refused when route.py lacks it), the keep-UV floor line (A15),
Mesh from FILE (no export) and Import result reduced (preview decimated to N faces, full result kept on disk).
Measured: export 2.0 s / M faces (OBJ), 1.1 s / M (GLB); poll tick <= 0.22 ms; cancel 0.36 s to exit 130 on 0.35 M.

Tests: `blender_addon/tests/test_progress_b5.py` (20, no Blender), `blender_b5_suite.py` (25 checks, Blender 5.3.0,
`-m blender`, test_blender_b5.py). User page: `docs/blender/N_PANEL_v05.md`; API: `docs/API.md` "FYM-B5 additions".
Not seen in a GUI session.
