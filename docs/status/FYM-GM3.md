<!-- status-fragment: id=FYM-GM3; date=2026-12-16; title=FYM-GM3 generated-mesh consolidation at scale: where it stalls, skin.self_shell for the surviving double wall (2026-12-16) -->
## FYM-GM3 generated-mesh consolidation at scale: where it stalls, `skin.self_shell` for the surviving double wall (2026-12-16)

New module `skin.self_shell`, run by the four opt-in `recipes/gallery/generated_consolidate*.json` recipes after
`clean.t210`: it removes the hidden inner layer of a wall folded back on itself (one closed component, two thin slabs
with a gap open only at the rim: the double wall that survived on a public generated bowl because `skin.outer` works
on component pairs and `clean`'s `keep_closed` puts the dropped gap faces back) and bridges the two rim loops. Rule:
hidden (visibility score 0) regions of closed components, at least half thin self layer by the FYM-DG2 layers rule,
every opened loop paired, the result closed, oriented and free of strip crossings; else unchanged with a counted
reason. On the 85-model FYM-R6 set with the recipe forced: the bowl's hidden area share 0.382 -> 0.0047 (faces
290,212 -> 164,392, watertight, one component, silhouette IoU 1.0 in 32 views); every other positive and all 7 GEN1
models unchanged; 53 negatives: one changed (a gas stove: 20 hidden faces replaced by 20 bridge faces, no part or
wall lost), none less watertight; on two weld-collapse fixtures that `clean` already empties the run now stops with a
typed "no faces" error at the new step instead of saving an empty mesh. Deliberate thin walls (two thin bowls, a glass vase, sunglasses) are unchanged.
`clean.t210` gains progress ticks and cancel checkpoints in its visibility loops, stages for the `keep_closed`
restore, and an opt-in visibility proxy (`vis_proxy_above`, `vis_proxy_faces`). The proxy did not pay on the measured
inputs and is off. On main the 17 M-face reference input's `clean` finishes (about 24 min wall on a loaded 4-core
machine, 8.4 GB); it is linear in faces and spends most of its time on the 56 second-stage rays of faces whose 8
first rays are blocked. Per-module times and growth exponents: the lane hand-back. docs/API.md
section "FYM-GM3 additions".
