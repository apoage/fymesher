<!-- status-fragment: id=FYM-F2; date=2026-12-17; title=FYM-F2 independent review findings (lines D, E, F): doc corrections, router missing-field default, drift tests -->
## FYM-F2 independent review findings: doc corrections, one default, drift tests (2026-12-17)

- `docs/guide/BIG_MESHES.md`: the `close: outer` 17 M-scan time is now the logged range 33.5-38.2 min (two runs), not
  the unlogged 27.6 min endpoint. `docs/guide/EVERYDAY.md`: the generated-shell rule is described as what the code does
  (double-shell area share >= 0.5 or >= 3 cavities, geometry only, advisory), not as "AI-generated".
- Router (`scripts/router/route.py`): a missing `boundary_edges` field (older CLI binary) is now UNKNOWN, not "closed":
  the default `--wt-preference absolute` gate records `skipped_open_input` instead of going active. With a current
  binary nothing changes.
- Add-on GLB reader refuses a TRIANGLES primitive whose index count is not a multiple of 3 (it used to drop the
  trailing indices silently).
- New test `scripts/router/test_f2_constant_drift.py`: the router's copies of the generated-shell thresholds and the
  debris share fail the test when they drift from `diagnose/layers.rs` / `diagnose/mod.rs`.
