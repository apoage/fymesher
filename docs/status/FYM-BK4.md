<!-- status-fragment: id=FYM-BK4; date=2026-12-16; title=FYM-BK4 bake.py: alphaMode of the baked material from the baked alpha; the high's normal-map detail verified as carried (2026-12-16) -->
## FYM-BK4 bake.py: alphaMode of the baked material from the baked alpha; the high's normal-map detail verified as carried (2026-12-16)

Two defects of `scripts/bake/bake.py` reported by lane RD2. **(2) BLEND, fixed:** all high materials bake into one
material, and one `BLEND` material (the Glass pane of `obja-gas-stove`) made the whole atlas `BLEND`
(`_blender_bake.py` took `alpha["mode"]` = "BLEND if any high material is BLEND" from `bake.py`). The alpha is still
baked per texel into `basecolor.png`'s A channel; when a high material is `BLEND` the mode now follows the 8-bit alpha
of the ray-hit texels (`bake_mem.alpha_mode_from_histogram`): `OPAQUE` if all >= 0.999, `MASK` 0.5 if two levels (one
opaque) hold >= 99.5 % of the texels, else `BLEND`; `bake_report.json` `material.alpha_decision` says which and why.
Gas stove, 25 % / 4 % low, 2048 px: `MASK` 0.5 ("alpha 0.502 and 1.0 hold 100.00 %"), lit PSNR 11.98 -> 30.17 dB and
11.84 -> 20.75 dB, FLIP 0.465 -> 0.061 and 0.483 -> 0.148 (12 views x 3 rigs, scripts/rd renderer); every PNG
byte-identical, only the GLB material changes. **(1) normal-map detail, NOT reproduced:** the high's `normalTexture`
is wired by the glTF importer (Non-Color, tangent, `UVMap`, strength 1) and Cycles' selected-to-active NORMAL pass
bakes it: synthetic flat high with a patterned normal map -> 48.99 dB PSNR vs the source map (flat map 16.30 dB);
on si-helen-keller-bust / si-lincoln-life-mask / khr-boombox at 25 % the bake from the high WITH its normal map beats
the bake from the same high with the map stripped (FLIP 0.0118 vs 0.0186, 0.0368 vs 0.0415, 0.0518 vs 0.0661). RD2's
bust floor came mostly from a different cause: the baked material is double-sided while the source is single-sided
(the bust's open bottom is culled in the source render, drawn in the low): with a double-sided reference the bust's
25 % bake scores FLIP 0.0118 instead of 0.0494 (left open for the lead). Regression, 8-model study at 1024 px, 25 % / 4 %
(16 cells): lit PSNR, FLIP, `ray_miss_pct` and alpha mode identical in 16/16; 80/82 output files byte-identical, the 2
others a 1-texel 1-LSB normal.png flicker that the OLD code shows between its own repeated runs; Blender peak RSS (trace HWM)
within -2.6 % .. +4.4 % (bake seconds not comparable: they include the shared Blender-lease wait). Tests `scripts/bake/test_bake_bk4.py` (2 pure + 3 Blender), 3 mutants killed.
