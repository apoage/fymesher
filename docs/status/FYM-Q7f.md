<!-- status-fragment: id=FYM-Q7f; date=2026-12-18; title=FYM-Q7f quad fold fix on main: oriented projection behind a switch (default off), topology fixes default -->
## FYM-Q7f quad fold fix on main: the oriented projection is a switch (2026-12-18)

FYM-Q7 + Q7b + Q6 + Q7bv merged onto main with `extract.oriented_projection` defaulting to `false` because only
universal improvements become defaults; improvements limited to edge cases remain opt-in. Turn it on with
`--params '{"extract":{"oriented_projection":true}}'`. The exit-3 topology guards, Q6's bounded-work tables and the
thin-wall stderr hint stay default.

Default arm (switch off) vs main ce2d1b0c, FYM-Q7bv's 16 pre-registered held-out models x {1500, 5000} x renumberings
17 / 42 / 7 (`scripts/quads_q7bv/eval_q7bv.py table-a`): `lod0_quads_v01.obj` and `lod0_v01.glb` byte-identical on
96 / 96 runs, all exit 0, mean_vis 0 W / 32 T / 0 L, self-intersections 0 W / 32 T / 0 L, total median seconds 145 vs 147.

Exit-3 cells (`scripts/quads_q7f/exit3_q7f.py`, renumberings 17 / 42 / 7): squirrel 20000 main 3 / 0 / 3 -> default
0 / 0 / 0; squirrel 5000 0 / 0 / 0 both (byte-identical); cleaned buddha 10000 and 50000 default 0 / 0 / 0 (main not
rerun: 3 / 3 / 3 at 10000 in FYM-Q7b).

Both arms on the self-intersection cases from FYM-Q7 (`scripts/quads_q7f/eval_q7f.py`, `--allow-open`, medians of 3
renumberings; default == main byte-identical on every cell):

| cell | SI main = default | SI switch on | mean_vis switch vs default |
|---|---|---|---|
| scan bust 2500 | 0.193 | 0.088 | -2.79 dB |
| scan bust 10000 | 0.092 | 0.042 | -0.73 dB |
| generated sweatshirt 2500 | 0.461 | 0.276 | -5.39 dB |
| generated sweatshirt 10000 | 0.211 | 0.025 | -9.85 dB |
| open foliage cards 1500 | 0.317 | 0.069 | +4.61 dB (why it is not default) |
