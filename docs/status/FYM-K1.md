<!-- status-fragment: id=FYM-K1; date=2026-12-16; title=FYM-K1 deliberate inner parts are kept by default; `drop` is the aggressive opt-in, chosen per target (2026-12-16) -->
## FYM-K1 deliberate inner parts are kept by default; `drop` is the aggressive opt-in, chosen per target (2026-12-16)

Owner decision 2026-12-16: keep inner parts by default, remove them when the target is aggressive. One vocabulary
everywhere, `inner parts: keep | drop`: `clean` `{"inner_parts": "keep"|"drop"}` (default `keep`; the DG3 bool
`keep_inner_parts` stays as an alias), `scripts/router/route.py --inner-parts keep|drop` (alias
`--keep-inner-parts on|off`; without a switch the purpose data decides: `static_prop` keep, `low_poly` drop),
`make_lods.py --inner-parts` (one policy per chain), the Blender panel's "Inner parts" (By target / Keep / Remove
(aggressive)). route.json records the policy, its source (default | purpose | switch), the outcome and
`interior_dropped_by_design`. When no candidate keeps them all, the router takes the one keeping the largest inner-part
volume share (`partially_kept`), else today's pick with a stderr warning (`lost`); it never exits 3 because of inner
parts. Nested bits of a generated double shell (double-wall share >= 0.5 or >= 3 cavities) are not counted as
deliberate. The 8 outer-shell recipes set `drop` explicitly (outputs byte-identical to before). Measured on 150
pre-registered models (R7 110 + R7v 40, DG3 48 cleans): deliberate models whose routed output keeps >= 90 % of the
inner-part volume 8 -> 20 of 35, no-candidate 7 -> 7, router status unchanged on 150/150; default `clean` keeps them on
12/12 deliberate props (4 before); inputs without inner parts identical (routes 91/91 + 17 no-candidate both, cleans
29/29); `clean` + `drop` = the old default on 48/48. Known limit: geometry alone cannot tell a bulb from generated
junk: 4 of the 7 generated inputs with nested parts keep them in `clean` (55,272 faces), and the generated-shell test
also matches 2 deliberate props (ph-drill-press-01, ph-rusted-wheel-rim-01). docs/API.md section "FYM-K1 additions".
