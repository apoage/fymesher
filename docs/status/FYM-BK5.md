<!-- status-fragment: id=FYM-BK5; date=2026-12-17; title=FYM-BK5 known gaps of the internal baker closed: TEXCOORD_1 normal maps, UDIM height scale, alpha in AO / thickness, mip-4 gutter, texture decode on demand (2026-12-17) -->
## FYM-BK5 known gaps of the internal baker closed: TEXCOORD_1 normal maps, UDIM height scale, alpha in AO / thickness, mip-4 gutter, texture decode on demand (2026-12-17)

Five gaps named by FYM-BK3v and review LF1 fixed red-first, each with a mutant. A high normal map bound to
`TEXCOORD_1..3` is decoded in its own set's MikkTSpace basis (was set 0: 13.6 dB vs an analytic reference on a 90 deg
rotated set; a high without `TEXCOORD_0` lost its normal map). `--udim --maps height` writes every tile with ONE scale
(`--height-range global`, default; `tile` opt-in) and reports each tile's scale in `maps.height.tiles` (was: tile 1001's
scale only). `ao` / `bent_normal` / `thickness` rays pass alpha-MASK cut-outs (CPU; a MASK high traces its hemisphere
rays on the CPU in GPU bakes too). The default gutter is `16` px at `--size >= 1024` (mip-4 safe; `8` below), changing
only texels no ray hit (gutter and ray-miss texels; 4 public models: 0 hit texels changed). A high texture is decoded only when a requested map samples it. docs/API.md "FYM-BK5 additions",
docs/BAKE.md flags table.
