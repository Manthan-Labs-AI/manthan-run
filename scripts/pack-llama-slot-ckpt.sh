#!/usr/bin/env bash
# Pack the Manthan slot-ckpt llama pin into var/manthan-llama/ for API hosting.
# Prefer an already-built tree; otherwise run bun run llama:slot-ckpt -- --pack.
#
# Usage (repo root / API host):
#   bash scripts/pack-llama-slot-ckpt.sh
#   MANTHAN_LLAMA_SRC=$HOME/.infer-pool/bin/llama-b11146-slotckpt1 bash scripts/pack-llama-slot-ckpt.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_TAG="${LLAMA_RELEASE:-b11146-slotckpt1}"
OUT_DIR="${MANTHAN_LLAMA_OUT:-$ROOT/var/manthan-llama}"
mkdir -p "$OUT_DIR"

uname_m="$(uname -m)"
case "$uname_m" in
  arm64|aarch64) arch="arm64" ;;
  x86_64|amd64) arch="x64" ;;
  *) arch="$uname_m" ;;
esac

if [ "$(uname -s)" = "Darwin" ]; then
  plat="macos"
elif [ "$(uname -s)" = "Linux" ]; then
  plat="ubuntu"
else
  plat="$(uname -s | tr '[:upper:]' '[:lower:]')"
fi

ASSET="llama-${BUILD_TAG}-bin-${plat}-${arch}.tar.gz"

resolve_src() {
  if [ -n "${MANTHAN_LLAMA_SRC:-}" ] && [ -x "${MANTHAN_LLAMA_SRC}/llama-server" ]; then
    echo "$MANTHAN_LLAMA_SRC"
    return
  fi
  if [ -n "${LLAMA_SERVER_BIN:-}" ] && [ -x "$LLAMA_SERVER_BIN" ]; then
    dirname "$LLAMA_SERVER_BIN"
    return
  fi
  local cand="$HOME/.infer-pool/bin/llama-${BUILD_TAG}"
  if [ -x "$cand/llama-server" ]; then
    echo "$cand"
    return
  fi
  return 1
}

SRC="$(resolve_src || true)"
if [ -z "${SRC:-}" ]; then
  echo "[manthan:llama] no built pin at ~/.infer-pool/bin/llama-${BUILD_TAG}"
  echo "[manthan:llama] building via bun run llama:slot-ckpt -- --pack..."
  (cd "$ROOT" && bun run llama:slot-ckpt -- --pack)
  exit 0
fi

if [ ! -f "$SRC/.manthan-slot-ckpt" ]; then
  echo "[manthan:llama] WARNING: $SRC has no .manthan-slot-ckpt marker (may be unpatched)"
fi

# Refuse a pin that links a library only the build Mac has (Homebrew openssl, ...).
if [ "$(uname -s)" = "Darwin" ]; then
  bun "$ROOT/scripts/llama-portable-check.ts" "$SRC"
fi

OUT_PATH="$OUT_DIR/$ASSET"
# Same neutral pack as the builders (scripts/llama-neutral-build.ts): runtime files only, sorted,
# upstream commit time, owner 0:0 root/wheel, no extended attributes, gzip -n. It refuses a tree
# that holds a home-directory path or has no LICENSE / THIRD_PARTY_NOTICES (a build from before
# the neutral builders): rebuild that one with bun run llama:slot-ckpt -- --pack.
bun "$ROOT/scripts/llama-neutral-build.ts" pack "$SRC" "$BUILD_TAG" "llama-${BUILD_TAG}" "$OUT_PATH"
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$OUT_PATH" | awk '{print $1}' > "${OUT_PATH}.sha256"
elif command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$OUT_PATH" | awk '{print $1}' > "${OUT_PATH}.sha256"
fi

echo "[manthan:llama] packed $OUT_PATH"
if [ -f "${OUT_PATH}.sha256" ]; then
  echo "[manthan:llama] sha256 $(cat "${OUT_PATH}.sha256")"
fi
echo "[manthan:llama] copy $OUT_PATH (+ .sha256) to API host var/manthan-llama/ (gitignored), then restart manthan-api"
