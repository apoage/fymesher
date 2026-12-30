<!-- status-fragment: id=FYM-C1; date=2026-12-15; title=FYM-C1 clean param close: outer: a cleanup that ends closed at full resolution -->
## FYM-C1 clean param `close: outer`: a cleanup that ends closed at full resolution (2026-12-15)

Opt-in `clean` parameter (`--params '{"close":"outer"}'`, module `clean.t210`, `run --set clean.close=outer`); off
by default, default outputs byte-identical. After the passes: closing rounds (seal-only passes; loops whose fills
their own neighbourhood pierces lose those faces and their vertex ring and are re-filled: Attene 2010 MeshFix), a
forced last seal round (least-pierced fill, so 0 boundary edges), T210's debris strip, then `skin.outer` (Zhou et al.
2016 arrangements + Jacobson et al. 2013 winding numbers). Code: `crates/fymesher-core/src/clean.rs` (`close_outer`,
`loop_census`); tests `crates/fymesher-core/tests/c1_close_outer.rs` (one synthetic fixture per refused-loop class);
reference `docs/API.md` (FYM-C1 section).

Measured on a 17.4 M-face owner scan-like reference (not in the repo): plain `clean` leaves 12,336 boundary edges in
21 refused loops; `close: outer` gives 4,918,254 faces, 0 boundary / 0 non-manifold edges, 0 non-positive components,
9 components, watertight (`watertight_check`), 99.99 % of the output vertices are input vertices, 30,095 faces eroded,
mean output-to-input distance 7.8e-5 (bbox diagonal 1.79), +9.6 min on the 4-pass clean (33.5 min wall on a loaded
machine, 3.64 GB peak RSS). Census of the 19 loops the seal refused: 17 `near_fold` (the fill crosses the loop's own
rim faces: holes on folded / curled walls), 2 `crossing_layer` (the rim crosses another layer); no see-through
opening, no far piercer. Public set (12 generated + 6 scans): watertight 14 -> 17 of 18, none worse. Not closed:
3 loops got a pierced forced fill (157 fill faces cross kept faces); 8 crossing component pairs failed `skin.outer`'s
re-triangulation and stay separate; under `run --attributes` the A11 non-manifold cut leaves 1,015 non-manifold edges
(not watertight); with `--set clean.cut_nonmanifold=false --set clean.fill=fair` the attribute run is watertight
(5,117,082 faces, 3 of 227,485 fill faces with zero-area UV, 180,313 fill faces flagged "no kept neighbour", uv (0,0)).
