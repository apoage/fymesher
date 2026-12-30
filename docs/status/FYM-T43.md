<!-- status-fragment: id=FYM-T43; date=2026-12-13; title=Determinism sweep test -->
# Determinism sweep test

**Determinism (FYM-T43):** `crates/fymesher-cli/tests/t43_determinism_sweep.rs` runs 8 command lines on 3 fixtures in 3 separate processes each and compares every output byte (timing members masked); the hash-order sites listed by review R14 are checked, only the multipart error pick (first by component index) changed behaviour.
