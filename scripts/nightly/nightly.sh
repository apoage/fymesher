#!/usr/bin/env bash
# FYM-STR9: THE nightly. Every goal proof marked "nightly" (project goals), from a clean clone, one summary.
# usage: bash scripts/nightly/nightly.sh [options of nightly.py; --help lists them]
# It takes the machine-wide heavy lease itself (do NOT wrap it in `orch-res run heavy`, that would hold both slots).
# Writes: its run directory (under --root) and the nightly summary directory (<UTC>/SUMMARY.md) of the checkout it lives in. Nothing else
# in that checkout. No push, no dispatch, no mount. Exit 0 = every required proof passed; 1 = one did not; 2 = harness.
set -u
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
# the environment is a whitelist: nothing inherited (PYTEST_ADDOPTS, GIT_DIR, CARGO_*, RUSTFLAGS ...) can steer a proof
CLEAN=(env -i "HOME=$HOME" "USER=${USER:-$(id -un)}" LANG=C.UTF-8
  "FYMESHER_ALLOWED_DRIVES=${FYMESHER_ALLOWED_DRIVES:-}"
  "FYMESHER_TARGET_ROOT=${FYMESHER_TARGET_ROOT:-}"
  "FYMESHER_SHARED_TARGET_DIR=${FYMESHER_SHARED_TARGET_DIR:-}"
  "FYMESHER_MERGE_TARGET_DIR=${FYMESHER_MERGE_TARGET_DIR:-}"
  "PATH=$HOME/.cargo/bin:$HOME/.local/bin:$HOME/bin:$(dirname "$(command -v node || echo /usr/bin/node)"):/usr/local/bin:/usr/bin:/bin"
  RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
  CARGO_BUILD_JOBS=4 RUST_TEST_THREADS=4 MAKEFLAGS=-j4 PYTEST_XDIST_AUTO_NUM_WORKERS=4 RES_HOLDER=fymesher-nightly)
case " $* " in *" --help "*|*" -h "*) exec "${CLEAN[@]}" python3 -I -B "$HERE/nightly.py" --help ;; esac
exec "${CLEAN[@]}" orch-res run heavy -w "${FYM_NIGHTLY_LEASE_WAIT:-7200}" -- python3 -I -B "$HERE/nightly.py" "$@" < /dev/null
