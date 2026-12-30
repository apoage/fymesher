<!-- status-fragment: id=FYM-Q7fv; date=2026-12-18; title=FYM-Q7fv validate FYM-Q7f: default == main 28/28 (16 held-out + 12 unseen public), exit-3 fixes 4/4, switch == Q7bv 3/3, 2/2 mutants killed -->
## FYM-Q7fv validate FYM-Q7f: quad switch default OFF and topology guards default ON (2026-12-18)

Second-model validation of `FYM-Q7f` (`extract.oriented_projection` defaulting to `false`, opt-in via
`--params '{"extract":{"oriented_projection":true}}'`, while `FYM-Q7` / `Q7b` / `Q6` / `Q7bv` topological guards,
bounded-work step tables, and thin-wall stderr hint stay active by default) against `main` (`ce2d1b0c`) and `FYM-Q7bv`
(`46e9e692`) using fresh release builds (`scripts/quads_q7fv/validate_q7fv.py`).

### Validation targets

1. **Default byte identity (`cmp -s` on `lod0_quads_v01.obj` and `lod0_v01.glb` vs `main` `ce2d1b0c`):**
   - **Held-out random draw (`numpy.random.default_rng(20261218)`):** `8` random cells from the `32`-cell holdout $\times$
     `2` renumberings (`16 / 16` runs) exit `0 / 0` and are **byte-identical (`16 / 16`)** on both `.obj` and `.glb`.
   - **6 unseen public inputs (`0` overlap with Q7 / Q7b / Q7bv / Q7f; raw `s0` + renumbering `s2026` at `2,500` triangles):**
     `quadwild300-impeller` and `t10k-1483721-gopro-longboard-clamp` (closed CAD), `si-lincoln-life-mask` and
     `gso-razer-blackwidow-ultimate-2014-mechanica` (3D scans), `obja-curtain-024b7a` (open sheet, `--allow-open`), and
     `arena-hi3dgen-bowl` (closed thin double-walled bowl, `94.9 %` `offset_shell` area): **`12 / 12` runs exit `0 / 0`
     (`glb_nm = 0`) and are byte-identical (`12 / 12`)** on `.obj` and `.glb` (`28 / 28` total, `0` unexpected byte
     differences; thin-wall stderr hint fires only on `arena-hi3dgen-bowl`, `0 / 10` false positives elsewhere).
2. **Exit-3 topology fixes (default arm, switch OFF, no `--allow-open`):**
   - `gso-squirrel` @ `20,000` (`s17 / s42 / s7`): `main` exits `3 / 0 / 3` (`glb_nm = 3 / 0 / 1`, `46.9 / 55.5 / 41.8 s`)
     $\to$ branch exits **`0 / 0 / 0`** (`glb_nm = 0 / 0 / 0`, `49.5 / 60.8 / 40.0 s`; `s42` `.obj` + `.glb` byte-identical).
   - Cleaned `stanford-happy-buddha` (`clean --params '{"close":"outer"}'`) @ `10,000` (`s42`, `timeout 1500 s`):
     `main` exits **`3`** (`glb_nm = 3`, `381.9 s`) $\to$ branch exits **`0`** (`glb_nm = 0`, `259.4 s`).
3. **Golden (`crates/fymesher-cli/tests/golden/legacy_v1.json`):** `25` of `1,151` leaf entries (`1,127` `hashes/*`)
   differ from `main` `ce2d1b0c`: `24` `quad_report.json` hashes + `1` `quad_open/s/stderr` hash; **`0` `.obj`, `.glb`,
   or `stdout` entries differ**.
4. **Opt-in switch (`--params '{"extract":{"oriented_projection":true}}'` vs `FYM-Q7bv` tip `46e9e692`):**
   `si-helen-keller-bust @ 2500` (`s17`), `arena-trellis-sweatshirt @ 2500` (`s17`), and `arena-trellis-bowl @ 1500`
   (`s17`) are **`3 / 3` byte-identical** (`cmp -s` exit `0` on `.obj` and `.glb`) to `46e9e692` and actively differ from
   the default (`3 / 3`).
5. **Own mutants (`2 / 2` killed):** `Q7fv-M1` (`StepCounts::keeps_topology` topological counter direction flip in
   `quad/lod.rs:356-362`, exit `101`) and `Q7fv-M2` (`ExtractParams::default().oriented_projection: false -> true` in
   `quad/extract.rs:311`, exit `101`).
6. **Doc-vs-code fix (`docs/API.md`):** qualified two remaining `FYM-Q7` / `FYM-Q7b` lines that still stated default
   `fymesher quad` mesh outputs change on thin/double-walled surfaces (`opt-in since FYM-Q7f`).
