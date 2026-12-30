<!-- status-fragment: id=FYM-C2v; date=2026-12-15; title=FYM-C2v validate FYM-C2 default-path fixes (clean closed-input retry, decimate position-space link, attributes + close): 2 decimate defects + 3 test gaps fixed, 10/10 mutants killed, 97/97 unchanged-path runs byte-identical -->
## FYM-C2v validate `FYM-C2` (`2026-12-15`)

Second-model validation of `FYM-C2` (`C2`, `4a39368`; hand-back
`review FYM-C2v`; `docs/API.md` §FYM-C2):
**(A)** `clean` default closed-input retry with `orient_closed: true` (accepted iff `watertight::topo_summary` is
watertight), **(B)** `decimate` default position-space link condition on watertight inputs with coincident distinct
vertices, and **(C)** `run --attributes` with `clean.close = outer | force` keeping FYM-A11 `cut_nonmanifold` off unless
set. **All three defaults (`A on, B on, C on`) confirmed safe after two position-space fixes in `decimate.rs`.**

- **Part (A) `clean` closed-input retry (51 closed public models + 23 hostile runs + 12 public generated models)**:
  - `45/51` closed public models already watertight on `main` `7fb45e4`: **`45/45` `.glb` outputs SHA-256
    byte-identical** (`0` regressions; non-retry wall-time overhead `-2.27% .. +5.25%` across 6 models x 10 alternating
    runs).
  - `6/51` closed public models broke the watertight rule (`rc=3`) on `main`: **`4/6` rescued to `rc=0, watertight=true`**
    (`stanford-dragon` `.obj` `be 30 -> 0`, Hausdorff `9.35e-5 -> 2.90e-7`; `stanford-dragon` `.ply` `be 84 -> 0`,
    Hausdorff `9.15e-5 -> 2.90e-7`; `gso-squirrel` `be 6 -> 0`, Hausdorff `4.58e-4 -> 7.09e-9`;
    `obja-abandoned-washed-up-boat-a806f2` `be 8 -> 0`, `+26.7% .. +98.9%` retry wall time); **`2/6` retried, still open,
    cleanly rejected (`accepted=false`) with pass-1 `.glb` bytes SHA-256 identical to `main`** (`crane-chiba-city`,
    `unirig-tripo-carrot`).
  - Hostile geometry & double-wall safety: inside-out (`vol < 0`), flipped-face (`ok=false`), internal-membrane, and
    non-orientable Klein inputs are never locked; concentric `-V` cavities and synthetic `+V` inner shells are still
    culled (`lock` never forces `keep`); **`12/12` public generated models are SHA-256 byte-identical to `main`**.
- **Part (B) `decimate` coincident-vertex fixes (`crates/fymesher-core/src/decimate.rs`)**:
  - `20/20` non-coincident public models at `@2000` & `@500` (`40/40` runs) and `4/4` open coincident-vertex CAD runs
    (`t10k-87674-mccormick-tractor`, `ph-portable-generator`) are **SHA-256 byte-identical** to `main`.
  - **Defect D1 fixed red-first**: C2's `coincident_conflict` checked neighbour-vs-neighbour `f32` collisions only,
    missing collapses where `np` lands on an existing live vertex `z` of another part/fan that already shares a
    surviving neighbour `f32` key (`b2a` two cubes touching along an edge failed `rc=3, nm=1` at `@48, @24`), `f32`-
    degenerate surviving faces, and recovery stages 1–3. Added live `PosLink` (`f32_key -> vertex ids`) across pass 1,
    `stalled_edges`, and recovery stages 1–3.
  - **Defect D2 fixed red-first**: `1` `f64`-ULP seam duplicates with identical `f32` bits (`b4b`, `in_wt=true`) survived
    `f64` `weld(0.0)` as index-space boundary loops and tore open (`rc=3, be=32..6` at `@200..@4`). Position-only
    watertight inputs with index-space boundaries now run `f32_weld_pinch_split` before decimating, staying watertight
    down to `@4`.
- **Part (C) `run --attributes` + `clean.close` & Determinism**:
  - `arena-unilat3d-tshirt` (`14,394` faces, `2` non-manifold edges): `cut_nonmanifold=true` leaves `nm=2, wt=false`,
    whereas C2's default (`cut_nonmanifold=false`) reaches **`nm=0, be=0, wt=true`** with `0` new UV flips (`7,572 ->
    7,572`); `obja-electrical-box-free-383a23`, `arena-trellis-sweatshirt`, and `khr-potted-plant` all close to
    `wt=true, nm=0`. Added touching-edge degree-4 GLB regression test to `c2_attrs_close_cli.rs`.
  - `1 / 4 / 16` thread x `2` runs determinism: `6/6` `.glb` SHA-256 and non-timing reports identical on
    `stanford-dragon`, `stanford-happy-buddha`, and all coincident-vertex `decimate` fixtures.
  - **`10/10` mutants killed singly** (`M1..M6` + validator `V1, V2, V4, V5`).
