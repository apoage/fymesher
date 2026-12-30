<!-- status-fragment: id=FYM-UV7; date=2026-12-17; title=FYM-UV7 UV unwrapper: --wrap on scans and fewer islands on CAD -->
## FYM-UV7 UV unwrapper: `--wrap` on scans and fewer islands on CAD (opt-in; 2026-12-17)

- `fymesher uv --wrap` now wraps scans and messy meshes: small handles of scan noise (Guskov and Wood 2001) go to
  default charts, edges shared by more than two faces are paired, feature edges count only as long lines (LSCM
  section 3.1); wrapped charts merge across feature edges when the union still flattens within the bounds (D-Charts,
  Iso-charts), and islands of one or two triangles join a neighbour. Default output unchanged (40 / 40 files
  byte-identical); the exact no-flip / no-overlap guarantee holds on every output.
- 24 public models: wrapped surface share median 0.97 (scans 0.88 to 0.97, UV6 wrapped almost none of them); islands
  squirrel 1631 -> 936, Helen Keller bust 560 -> 206, Lincoln mask 769 -> 190, washer-dryer 571 -> 29, fandisk 12 -> 5
  (default 6); median islands of one or two triangles 0.
- Still not the default: worst-triangle stretch stays at the wrap bound (3.0, unchanged by request) and packing drops
  on some CAD parts (abc-00000050 0.68 -> 0.15); the owner's rule fails under both readings of "1 dB".
- Details: docs/design/UV_UNWRAP_UV7.md, docs/API.md "FYM-UV7".
