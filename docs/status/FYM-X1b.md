<!-- status-fragment: id=FYM-X1b; date=2026-12-13; title=FYM-X1b clean UV layer, unwrapper comparison (`scripts/uv/`, 2026-12-13, BEFORE REVIEW) -->
## FYM-X1b clean UV layer, unwrapper comparison (`scripts/uv/`, 2026-12-13, BEFORE REVIEW)
Opt-in `python3 scripts/uv/unwrap.py --in low.glb --out low_uv.glb [--method] [--set 0|1]` writes a checked UV layer
(0 flips / 0 overlaps, else Smart UV fallback); default method uvunwrap 0.3.0 (MIT, PyPI; not in the repo venv: owner
question), the winner of 10 arms (incl. farthing) on 16 meshes by a pre-registered UV-quality rule (`scripts/uv/README.md`); no baking.
