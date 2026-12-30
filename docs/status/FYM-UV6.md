<!-- status-fragment: id=FYM-UV6; date=2026-12-16; title=FYM-UV6 UV unwrapper: proper wrap (opt-in --wrap) -->
## FYM-UV6 UV unwrapper: proper wrap (opt-in `--wrap`; 2026-12-16)

- New switch `fymesher uv --wrap`: regions bounded by creases, seams placed by a cost that prefers creases and hidden
  edges (Seamster), each region cut to a disk and cut further only while stretch exceeds the bound (Gu, Gortler,
  Hoppe 2002 "Geometry Images" section 3.2); the exact no-flip / no-overlap guarantee is kept. Default output
  unchanged (20 / 20 models byte-identical).
- On 16 public models (held-out half) median islands 106 -> 64.5 and seam length 0.104 -> 0.074, but worst-triangle
  stretch 1.10 -> 2.78; held-out 25 W / 19 T / 28 L with 10 cells > 1 dB worse, so it is not the default.
- Scans and messy meshes mostly fall back to default charts.
- Details: docs/design/UV_UNWRAP_UV6.md, docs/API.md "FYM-UV6".
