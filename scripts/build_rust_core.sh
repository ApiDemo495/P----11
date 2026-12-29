#!/usr/bin/env bash
# Build p11_fast_core/_native.so — the C-ABI cdylib — with a bare
# rustc (no cargo, no crates.io). Used in sandboxed/offline envs; in a
# normal environment prefer:  cd rust_core && maturin build --release
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUSTC="${RUSTC:-$(command -v rustc || true)}"
if [ -z "${RUSTC}" ]; then
  for cand in /tmp/rusttc/package/rustc/bin/rustc "$HOME/.cargo/bin/rustc"; do
    [ -x "$cand" ] && RUSTC="$cand" && break
  done
fi
if [ -z "${RUSTC:-}" ] || [ ! -x "${RUSTC}" ]; then
  echo "rustc not found — p11_fast_core will run its NumPy fallback" >&2
  exit 1
fi
mkdir -p "$ROOT/p11_fast_core"
"$RUSTC" --edition 2021 -O --crate-type cdylib \
  --cfg 'feature="cabi"' \
  "$ROOT/rust_core/src/lib.rs" \
  -o "$ROOT/p11_fast_core/_native.so"
echo "built p11_fast_core/_native.so with $($RUSTC --version)"
