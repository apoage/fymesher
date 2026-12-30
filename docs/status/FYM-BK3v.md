<!-- status-fragment: id=FYM-BK3v; date=2026-12-17; title=FYM-BK3v validation of the internal baker: default cage auto, alpha cut-outs, GPU fallbacks (2026-12-17) -->
## FYM-BK3v validation of the internal baker: default cage auto, alpha cut-outs, GPU fallbacks (2026-12-17)

Second-model validation of `fymesher bake` on a pre-registered set of 10 public models (3 refused by the Blender
reference: no base-colour texture; 7 comparable, 1024 + 2048 px, 12 views x 3 light rigs, lit PSNR vs the high).
The surveyed cage lost to Blender's bake on si-shuttle-discovery (`-1.28 / -1.24 dB`) and on the lane's baseball hat
(`-1.72 dB`), and bounding its inward reach, `--max-distance` or replacing disagreeing welded directions did not fix
it; `--cage auto` is within `-0.00 .. +0.70 dB` of Blender on all 7 and `+0.29 dB` on the hat, so the default is now
`auto` (`survey` opt-in; it still wins `+7.9 dB` on khr-traffic-cone). Fixed red-first: alpha-MASK cut-outs now let
correspondence rays through (they were parsed but never used); a BVH larger than the adapter's storage limits and GPU
init errors fall back to the CPU with one stderr line (was: bake failed), device loss exits 2 with no map (was: wgpu
panic); `bake` is a mesh writer under the WATERTIGHT RULE (`--allow-open`). CPU == GPU byte-identical on
correspondence maps for 4 real models on NVIDIA and lavapipe; hemisphere maps differ on <= 41 of 1 M texels.
`fymesher-mikk` is an adapted port of gltf-rs/mikktspace (not clean-room; NOTICE correct); tangents agree with Blender's
in sign on 13/13 lows, p99 <= 0.003 deg. docs/API.md section "FYM-BK3v additions", docs/BAKE.md "Cage default".
