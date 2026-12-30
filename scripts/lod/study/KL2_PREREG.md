# FYM-KL2 study: pre-registration (committed before the first KL2 study run)

Route under test: `make_lods.py --route aggressive` at this branch (KL2 changes: K1 base with `inner_parts: drop` in
the clean params, closing radius ladder 1/2/3, keep_closed skin when the close: outer skin invents > 2 % of the
diagonal, bake with `--miss-fallback nearest`, authored-asset guard). `--source` is NOT passed (auto), so the guard runs.
Reference arms: FYM-KL1's measured `--route bake` and KL1's aggressive route on the same inputs, same renderer
(scripts/rd/_blender_rd_render.py, 12 Fibonacci views x 3 light rigs, 384 px; PSNR = mean of 36 masked frames), same
texture sizes. KL1's reference renders are reused (same input, same renderer); every KL2 candidate is rendered new.

Sets (as KL1, nothing added or dropped):
- (a) game prop A @ 12000 / 3200 / 1600 / 500, game prop B @ 3200 / 1600 / 500, tex 2048.
- (b) the 9 bench arena / unirig models with a base-colour texture x 6000 / 2400 / 900, tex 1024:
  arena-3dtopia-xl-sweatshirt, arena-sf3d-tshirt, arena-spar3d-fox, arena-trellis-bowl, arena-trellis-sweatshirt,
  arena-trellis2-baseball-hat, arena-trellis2-bowl, arena-unilat3d-tshirt, unirig-tripo-carrot.
- (c) guard test: the 8 KL1 authored models x 2400 / 900 (khr- boombox, cesium-milk-truck, lantern, water-bottle,
  toy-car, chair-damask, glass-vase-flowers, traffic-cone), tex 1024, `--route aggressive` without `--source`.

Pass line per LOD cell (KL1's, plus the fallback share reported): budget (faces <= 1.02 x target) AND watertight AND
max ray_miss_pct < 2 % (the share no cage ray reached; `fallback_pct` printed next to it, not part of the gate) AND
lit PSNR >= KL1's bake PSNR - 1 dB where that bake reached the budget.
Bowl rule (brief step 3): arena-trellis2-bowl within 1 dB of the bake route at every budget.
Guard rule (brief step 5): (c) models whose clean skin loses visible parts (KL1: traffic cone, toy car, lantern)
must exit 2 with one line; models that lose nothing visible (boombox, milk truck, chair, water bottle) must not.
Expected from the bounds' source data (KL1 skins, before any KL2 run): refused = cone, toy car, lantern, glass vase.
Table: KL1 -> KL2 per cell (faces, components, watertight, max ray miss, fallback, PSNR), pass counts per set.
Order of runs: (b) first (small), then (c), then B, then A (one process at a time).
