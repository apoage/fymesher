# scripts/rd - rate-distortion harness (FYM-RD1, FYM-RD2)

Scores every output as rendered error against TOTAL bits (mesh + UVs + maps). Method and results:
`docs/research/RATE_DISTORTION_v01.md` (RD1), `docs/research/RATE_DISTORTION_v02.md` (RD2: a second reference that no
arm's layout matches, 16 models, the function search through the terms engine, the displaced distance of the
height-map arm, cheap predictors).

```
python3 -m venv $TMPDIR/venv && $TMPDIR/venv/bin/pip install numpy pillow scipy zstandard meshoptimizer DracoPy \
    etcpak texture2ddecoder flip-evaluator matplotlib manifold3d trimesh==5.2.4 rtree==1.4.1 networkx==3.7 \
    scikit-image==0.26.0 pytest
export RD_KTX=<KTX-Software 4.4.2>/bin/ktx          # optional: KTX2 download bytes
$TMPDIR/venv/bin/python scripts/rd/run_rd.py --model khr-water-bottle --step all --work $TMPDIR/rd --fymesher <cli>
$TMPDIR/venv/bin/python scripts/rd/run_rd.py --step report --work $TMPDIR/rd --out out/rd_v02
$TMPDIR/venv/bin/python scripts/rd/run_rd.py --model khr-lantern --step view --budget-kib 446 --work $TMPDIR/rd --out out/rd_v02
```

| file | what |
|---|---|
| `rate.py` | GPU bytes (quantised + welded vertex records, u16/u32 indices, BCn with the full mip chain), Draco / meshopt + zstd, BCn encode + decode, KTX2 / PNG bytes |
| `hull.py` | lower convex hull, Pareto front, best point under a budget, the budget ladder |
| `run_rd.py` | steps geo / refb / cands / render / score / geod / report / view (resumable, one model per process); `RD_S_GRID` (default `128,512,1024`, RD2's cut grid), `RD_SCORE_WORKERS` (default 4 FLIP processes) |
| `_blender_rd_render.py` | 12 views x 3 light rigs in the FYM-A3 / B3 study scene (reuses `scripts/bake/study/_blender_study.py`) |
| `_blender_rd_disp.py` | height map for the displacement arm from three Cycles EMIT bakes (no own ray caster) |
| `_blender_rd_view.py` | the arms side by side at one budget, labelled, as a .blend |
| `signals.py` | cheap source signals (curvature / colour / normal-map energy; RD2: spectra, UV stretch, components, source mesh bytes) |
| `report.py` | RD1's report (rows.json, curves_<model>.png, summary.md under reference (a) only) |
| `report_v2.py` | RD2's report: both references, keep-UV survival, the function-search answer, the displaced distance, signals.json, predictors.md |
| `geodist.py` | two-sided surface distance (exact point-triangle on candidate triangles), the displaced surface of the height-map arm |
| `predictors.py` | leave-one-out / nested leave-one-out of one- and two-signal linear rules for the winner's map share |
| `test_rd.py` | rate counters on known sizes, hull; codec round trips are `-m rddeps` (this venv) |
| `test_rd2.py` | point-triangle distance, displaced distance on a known height field, spectra / UV stretch, predictor LOO on synthetic data |
