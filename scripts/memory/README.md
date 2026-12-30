# scripts/memory: peak-RSS / identity harness

Compares two `fymesher` release binaries (BASE and NEW) on seeded synthetic meshes: every output must be identical and the
peak RSS ratio NEW/BASE is printed per stage. Moved into the repo from the FYM-T12 audit scratch; behaviour unchanged.

| file | what it does |
|---|---|
| `accept.sh` | driver: `accept.sh BASE_BIN NEW_BIN OUTDIR [small\|mid\|big] [stage=maxratio ...]`. Generates a box and an icosphere, runs clean/info/features (dihedral, voting)/decimate/remesh with both binaries, compares outputs and prints peak RSS. Downstream stages read the BASE clean output. |
| `measure.sh` | `measure.sh TAG OUTDIR -- CMD...`: runs CMD under `/usr/bin/time -v`, samples VmRSS every 0.2 s, writes `TAG.{time,stdout,stderr,rss}`. |
| `gen_mesh.py` | seeded procedural GLB generator (`ico N` / `box N`, optional inner shell, holes, noise). Needs numpy. |
| `norm_json.py` | prints a JSON file without volatile keys (timings, RSS, paths) so JSON/stdout can be compared. |

Meshes (`.glb`/`.obj`) are compared byte for byte; JSON (clean report, feature dumps) and stdout are compared after
`norm_json.py` (drops timings, RSS and paths; rounds `feature_length` to 12 significant digits).
Python: `$PY` if set, else `.venv/bin/python` of the repo, else `python3` (needs numpy). Needs `bash`, `bc`, `awk`,
`pgrep` (procps), GNU `/usr/bin/time` (for `-v`) and Linux `/proc` (RSS samples).

Exit codes: 0 all identical (and ratio bounds met), 1 an output differs, 2 a command failed, 3 a ratio bound missed.

## Commands (from the repo root; BASE/NEW = `target/release/fymesher` of the two commits)

| size | input | runtime | lease |
|---|---|---|---|
| small | ~0.5-0.65 M tris | ~1 min (identity check) | none needed |
| mid | ~2.2-2.6 M tris | ~5 min (RSS ratios) | `orch-res run heavy --` |
| big | ~8.6-10.5 M tris | ~35 min | `orch-res run heavy --` |

`orch-res` is an optional local wrapper (a machine-wide lease so that heavy jobs do not overlap and disturb the RSS
numbers); it is not part of this repository. Without it, run the same command bare on an otherwise idle machine.

```
scripts/memory/accept.sh BASE NEW $TMPDIR/acc_small small
orch-res run heavy -- scripts/memory/accept.sh BASE NEW $TMPDIR/acc_mid mid
orch-res run heavy -- scripts/memory/accept.sh BASE NEW $TMPDIR/acc_big big clean=0.88
```

Meshes of 19-31 M tris are beyond `big`: the 21 / 31 M measurement (`docs/status/FYM-M1h.md` §M1.8,
`docs/perf/m1_large_server_20261204.csv`) ran the same stage commands through `measure.sh` on meshes from `gen_mesh.py`
(`ico 10 --seed 1`, `box 1600 --noise 0.0005 --seed 7`) on a separate 64-core machine; the X0 clean alone needs ~10 GB.
