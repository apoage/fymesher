<!-- status-fragment: id=FYM-UV4; date=2026-12-15; title=FYM-UV4 UV unwrapper: developable charts, quad-loop charts, upright orientation, mirror stacking (all opt-in) -->
## FYM-UV4 UV unwrapper: developable charts, quad-loop charts, upright, mirror stacking (opt-in; 2026-12-15)

- Four new switches of `fymesher uv`, all off by default (default output byte-identical to FYM-UV2: 47 / 47 inputs
  identical to main's CLI): `--developable` (feature-edge regions with zero angle defect unrolled isometrically, tubes
  cut along a ruling), `--quad-loops` (motorcycle-graph patches of quad inputs rectified to axis-aligned grids, texel
  density by 3D edge length), `--upright` / `--up-axis` (world up -> +V, quarter turns only), `--stack-symmetric`
  (mirror halves share UVs; BREAKS UNIQUE BAKING).
- None became a default under the pre-registered held-out rule (W >= L, no 1 dB cell loss, 0 flips / overlaps,
  <= 1.5x time): developable 13 W / 8 T / 3 L but 22 held-out cells lose > 1 dB (more islands); quad loops
  1 W / 16 T / 7 L; upright 4 W / 8 T / 12 L (packing); all three 5 W / 9 T / 10 L.
- Where they fire they do what they claim: on quad outputs `--quad-loops` raises the axis-aligned border share from
  0.120 to 0.570 (median, quad10) and straight borders from 0.551 to 0.779, at 3x the islands; `--developable` gives
  stretch-1 charts and axis share 0.345 -> 0.559 on 10 hard-surface models.
- Details: docs/design/UV_UNWRAP_UV4.md, docs/API.md "FYM-UV4".
