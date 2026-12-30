<!-- status-fragment: id=FYM-G1q; date=2026-12-14; title=FYM-G1q why guide rings do not become quad edge loops; opt-in guide.align_integer (negative result, main 6c3ed9a) -->
## FYM-G1q guide rings into quads: measured by stage; opt-in `guide.align_integer` (negative result, main `6c3ed9a`, 2026-12-14)

Added by FYM-D9 from the lane's "DOC SENTENCES FOR THE LEAD" (hand-back FYM-G1q; numbers are the lane's own, not
re-run; out dir `out/guides_v03/`). No independent review.

- Guide rings reach the quad output as edge chains (share 0.8-1.0) but not as edge loops (the chains turn and pass
  poles); root cause = extraction (+ integer offsets): after the cross field (0.2-7.5 deg off tangent) the share drops
  in extraction (sphere 0.78, puck 0.35, crane_spot 0.11), the imprint then snaps a staircase chain.
- Opt-in `guide.align_integer` (default false, greedy solver only; Bommes, Zimmer, Kobbelt 2009 alignment constraints)
  pins the integer step across each guide edge: measured NEGATIVE: FS4 models 0/7 at 2,500 and 2/7 at 5,000 triangles
  (pass line >= 5/7; main without it: 1/7 and 2/7); 0 loops with <= 2 poles on any FS4 ring in any arm.
- Loop counter `scripts/guides_quads/loops.py` (definition in `docs/research/GUIDES_INTO_QUADS_v01.md` section 1).
- `docs/API.md` guide-check says "line exists" when an edge cycle exists; that is not a loop by the opposite-edge rule,
  which is why guide-check "present" and "0 loops" coexist.
- Default bytes unchanged: 16/16 invocations identical to main 202439d.
