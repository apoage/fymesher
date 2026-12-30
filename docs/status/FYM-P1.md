<!-- status-fragment: id=FYM-P1; date=2026-12-14; title=Progress events and cancel: the CLI says what it is doing -->
# Progress events and cancel (FYM-P1)

**Progress + cancel protocol (FYM-P1):** every subcommand takes `--progress <stderr|fd:N|append:PATH|PATH>` (or env
`FYMESHER_PROGRESS`) and then writes newline-delimited JSON events (stage, stage index / count, fraction of the
stage where the algorithm knows it, monotone weighted overall fraction, ETA, detail) via a bounded non-blocking I/O
thread (`SIGPIPE` ignored), at most 10 per second, a heartbeat after 1 s of silence (`fraction: null` where no fraction
is known: loading, UV border re-routing, factorisations, the QuadriFlow executable), the last event always `done` /
`error` with the exit code. Outputs are written atomically (`.fymesher-tmp-*` + `rename`); SIGINT / SIGTERM cancel at
the next loop checkpoint (or by a 0.5 s watchdog), kill child process groups, remove temp files / dirs, new outputs and
empty created dirs (`rmdir`, preserving pre-existing and sibling-process files), and exit 130. Without the flag no event
is written and every output byte is unchanged. `scripts/progress/reader.py` is the reference reader (smoothed ETA,
terminal bar, `run_cli`, `Forwarder` for wrapper scripts); make_lods.py, route.py and structure/run.py forward their
CLI calls' events under their own stage lists and clean up their CLI process groups on SIGTERM. Schema:
`docs/schemas/progress_event.schema.json`; docs: docs/API.md "FYM-P1 additions"; measurements:
docs/research/PROGRESS_P1.md.
