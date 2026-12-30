#!/usr/bin/env bash
# Build the release `fymesher` CLI with build-machine paths remapped out of the binary (E6).
# Cargo 1.100.1 does not yet stabilize `trim-paths` (1.101+) and static `.cargo/config.toml`
# cannot expand `$HOME` / `$CARGO_HOME`, so we pass `--remap-path-prefix` via
# `CARGO_ENCODED_RUSTFLAGS`. Order matters: rustc applies the last matching prefix, so the
# broader `$HOME` rule precedes the more specific `$CARGO_HOME` rule.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO_ROOT="${REPO_ROOT%/}"
HOME_DIR="${HOME:-}"
HOME_DIR="${HOME_DIR%/}"
CARGO_HOME_DIR="${CARGO_HOME:-${HOME_DIR:+$HOME_DIR/.cargo}}"
CARGO_HOME_DIR="${CARGO_HOME_DIR%/}"

args=()
if [ -n "${HOME_DIR}" ]; then
  args+=("--remap-path-prefix=${HOME_DIR}=/home-redacted")
fi
if [ -n "${CARGO_HOME_DIR}" ]; then
  args+=("--remap-path-prefix=${CARGO_HOME_DIR}=/cargo")
fi
args+=("--remap-path-prefix=${REPO_ROOT}=.")

remaps="$(IFS=$'\x1f'; printf '%s' "${args[*]}")"
if [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
  CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS}"$'\x1f'"${remaps}"
else
  CARGO_ENCODED_RUSTFLAGS="${remaps}"
fi
export CARGO_ENCODED_RUSTFLAGS

exec cargo build --locked --release -p fymesher-cli "$@"
