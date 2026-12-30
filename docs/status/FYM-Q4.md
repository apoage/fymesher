<!-- status-fragment: id=FYM-Q4; date=2026-12-15; title=FYM-Q4 size rule for the quad arm's handle closing (opt-in close.noise_quad_edges) -->
## FYM-Q4 size rule for the quad arm's handle closing (opt-in `close.noise_quad_edges`, 2026-12-15)

Lane GM2 found that `quad`'s S1c handle closing skipped closed generated meshes whose tunnels are narrower than one
quad edge (30 handles x 40 triangles < 5,000: the budget trigger stays off). New opt-in key `close.noise_quad_edges` k
(`crates/fymesher-core/src/close.rs`): on a closed input with more than 3 handles (`chi_trigger` 6) that the budget
trigger leaves alone, the closing radius is capped so that only gaps narrower than k quad edges at the smallest budget
close (quad edge = sqrt(2 x area / budget); Wood, Hoppe, Desbrun, Schroeder 2004; Guskov & Wood 2001); larger handles
stay. Guard `close.noise_min_cell_ratio` 2: no closing when the quad edge is under 2 closing cells. Report: `close.size_rule`.

k = 2 chosen on 8 dev models (raw + consolidated, 2,500 / 5,000 / 20,000: 4 W / 44 T / 0 L vs the old default);
held-out 9 generated models: 11 W / 42 T / 1 L (step1x3d raw 5,000: quad share 0.73 -> 0.79 but visible error
-2.43 dB). GM2's forced close (`tris_per_handle` 0): dev 4 / 42 / 2, held-out 12 / 39 / 3 (worst -6.70 dB). Real handles
(torus, cup, chain link, genus-3 part, rocker arm, impeller) kept 18 / 18 cells (all have at most 3 handles). Under the
DEFAULT RULE the held-out loss above 1 dB keeps it OPT-IN; default outputs unchanged. Numbers, scripts:
`scripts/quads_q4/`, `out/quads_v04/` (not tracked), API: `docs/API.md` "FYM-Q4 additions", `docs/QUADS.md`.
