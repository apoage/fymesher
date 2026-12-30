<!-- status-fragment: id=FYM-H2; date=2026-12-15; title=FYM-H2 crease-aware fair hole fill (Jun 2005 piecewise fill): CAD crease holes fixed, default stays minimal (4 non-crease held-out cells lose > 1 dB) -->
## FYM-H2 crease-aware `fair` hole fill (experiment `H2`, 2026-12-15)

- **What**: `clean.t210` `fill: "fair"` fills a hole that a crease crosses piecewise (Jun 2005, CAD 37(2) 263-270):
  crease ends (dihedral > 30 degrees, a line of >= 2 sharp edges) are paired across the hole by direction and dihedral
  sign and joined by a Hermite polyline; three ends whose lines meet are joined at a corner (Attene et al., Edge-Sharpener,
  SGP 2003); each side is refined and faired on its own with the crease held. Ends walk on along loop edges that follow
  the crease (coarse CAD loops). Method: `docs/design/HOLE_FILL_v01.md` section 6; report keys: `docs/API.md`.
- **Synthetic crease fixtures** (`cargo test -p fymesher-core --lib h2_table -- --ignored`; max fill-vertex distance to
  the exact surface, largest dihedral at an edge touching a fill face, true crease dihedral in brackets):
  | case | minimal | fair (H1v) | fair (H2) |
  |---|---|---|---|
  | 90-degree valley / ridge (90) | 1.35e-1, 84.6 | 1.14e-1, 70.2 | 3.1e-33, 90.0 |
  | 135-degree fold (45) | 9.53e-2, 43.8 | 5.73e-2, 31.5 | 5.6e-17, 45.0 |
  | 90-degree, loop runs along the crease (90) | 1.09e-1, 133.0 | 1.01e-1, 90.0 | 9.2e-33, 90.0 |
  | cube edge (90) | 9.90e-2, 148.9 | 7.05e-2, 134.0 | 6.7e-16, 90.0 |
  | cube corner (90) | 1.56e-1, 129.4 | 1.03e-1, 73.4 | 4.4e-16, 90.0 (corner restored) |
  | cylinder rim, curved crease (90) | 9.90e-2, 161.0 | 9.63e-2, 153.7 | 2.4e-3, 90.0 |
  All closed / no new open or non-manifold edge, 0 intersecting pairs, 0 reverted patches.
- **Curved synthetic holes (H1v table a)**: 27/27 outputs `cmp`-identical to the FYM-H1v tip (no crease is detected there).
- **Pre-registered held-out 12 (FYM-H1v set, band and guards unchanged)**, fair vs minimal, same binary:
  CAD cells now win: `fandisk_h4` fill-to-reference +2.8 % -> -4.2 %, quad mean_vis -1.00 -> -8.13 dB, dec +0.36 ->
  -7.72 dB; `bracketinches_h4` fill-to-reference +27.7 % -> -10.9 %, dec +0.21 -> -2.05 dB; `khr-boombox` quad +2.61 ->
  -1.17 dB; `ph-drill-press-01` quad -0.28 -> -0.53 dB. Scan / generated cells unchanged (no crease there).
- **Default: NOT applied** (`fill: "minimal"` stays). Blocking cells (loss > 1 dB, no crease involved, identical to
  FYM-H1v): `ph-coast-rocks-01` quad +6.78 / dec +7.26 dB, `si-helen-keller-bust` dec +1.97 dB,
  `obja-diane-iv-louvre-museum-84dbfc` quad +1.71 dB, `arena-unique3d-cat` quad +1.12 dB; `khr-boombox` fill
  self-intersection pairs 133 (fair) vs 107 (minimal). Default `clean` outputs: 15/15 mesh files identical to main.
- Also: the fairing pierce guard's segment-triangle test refuses segments parallel to the plane (relative det): noise on
  edges lying on a restored crease gave false hits.
