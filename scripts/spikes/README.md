# Research spikes (`scripts/spikes/`)

Python-only research code behind `docs/research/*.md` (UV, rings, topology score, protected decimation, templates,
bridge patterns, structure). These are **not** part of the product and **not** run by `pytest.ini` / CI: their
dependencies (`libigl`, `scikit-image`, `pillow`, `manifold3d`, `xatlas`, `rtree`, ...) are not in `requirements-dev.txt`.
(Correction 2026-12-27: `manifold3d` is now in `requirements-dev.txt`, owner decision 14; the others are still not.)
`requirements.txt` here pins the versions the lanes ran with (CPython 3.12).

## Run the tests

Most spike tests skip cleanly in the project `.venv` when optional packages are missing (`spike dependency \`libigl\` missing: see scripts/spikes/README.md`), and nothing fails to collect (648 passed, 16 skipped), **except two `toposcore` tests that require `libigl`** (`toposcore/test_rulecards_a2.py::test_ring_landmark_detection_library_reused` imports `igl` via `rings/synth_face`, and `toposcore/test_subdivision_proxy.py::test_catmull_clark_mixed_tri_quad_planar_boundary` asserts `< 1e-6` exact `igl.point_mesh_squared_distance` rather than the `~2e-3` sampled-KDTree fallback), so `.venv/bin/python -m pytest -q -rs scripts/spikes` exits 1 unless those two are deselected or the spike requirements are installed.

To run the full spike test suite (exit 0 across all 7 directories), create a venv OUTSIDE the repo with `scripts/spikes/requirements.txt` installed (replace `$VENV` with any path outside the checkout, e.g. `$TMPDIR/spikevenv`):

```bash
uv venv --python 3.12 "$VENV" && uv pip install --python "$VENV/bin/python" -r scripts/spikes/requirements.txt \
  && for d in uv rings toposcore protect template bridge bridge_patterns; do \
       "$VENV/bin/python" -m pytest -q -rs "scripts/spikes/$d" < /dev/null; done
```

Counts with every dependency installed (re-measured 2026-12-12, audit D7; without `FYMESHER_BIN` vs with `FYMESHER_BIN` = a release CLI of main):
uv 73 passed; rings 14 passed + 5 skipped without `FYMESHER_BIN` (19 passed with it); toposcore 167 passed + 1 skipped without `FYMESHER_BIN` (168 passed with it); protect 5 passed; template 4 passed + 3 skipped; bridge 6 passed; bridge_patterns 536 passed.

Notes:

- `toposcore/test_toposcore_v12.py::test_b2_consensus_landmarks_rotation_invariant_with_visibility_binary` skips with a
  stated reason when `FYMESHER_BIN` is unset (with `FYMESHER_BIN` set to a built `fymesher` CLI it runs and passes).

- `template` has 3 tests that skip until `scripts/spikes/template/build_templates.py` has built the template library.
- The spike runners (`run_*.py`, `blender_*.py`) need a built `fymesher` CLI (`FYMESHER_BIN`), Blender for the
  `blender_*` files, and write under `out/` (untracked local output); the research docs say which command regenerates
  which `out/<name>/` directory.
- All directories can also be collected in one process (`pytest scripts/spikes`): `conftest.py` here keeps the
  directories' bare-name sibling imports (`patterns`, `mesh_io`, ...) apart.
