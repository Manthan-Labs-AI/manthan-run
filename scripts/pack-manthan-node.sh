#!/usr/bin/env bash
# Compile standalone `manthan` CLI binaries (no repo needed at runtime).
# Usage (repo root):
#   bun run agent:node:pack
#   TARGET=bun-darwin-arm64 bun run agent:node:pack
#   MANTHAN_NODE_ALL_MAC=1 bun run agent:node:pack   # API host: arm64 + signed release manifest
#   MANTHAN_PACK_X64=1 MANTHAN_NODE_ALL_MAC=1 ...      # maintainers: also an x64 build (never served)
#   MANTHAN_PACK_MLX=1 bun run agent:node:pack       # experimental build: also embed MLX Python + wheels
#   MANTHAN_PACK_BUN_VERSION=1.3.15 bun run agent:node:pack   # pack with another Bun (see below)
#
# Bun version: the binary embeds the Bun runtime that runs this script, and its third-party
# notices list the components of one Bun version (oss/licenses.ts BUN_NOTICES). The pack refuses
# unless `bun --version` equals package.json engines.bun (1.3.14). MANTHAN_PACK_BUN_VERSION names
# another accepted version; the notices then carry a warning that the Bun section needs review.
#
# Notices: every pack writes the third-party notices into the binary (`manthan licenses`), from
# oss/pack-notices.ts when it exists (Bun components, llama.cpp, bundled npm packages), otherwise
# from oss/licenses.ts --write-bundle (open-source tree).
#
# Customer builds (default) do not embed the MLX payload (standalone CPython 3.12 + mlx /
# mlx-metal / mlx-lm / huggingface_hub wheels, about 99 MB). llama.cpp is the only customer
# Mac runtime (project rule: llama.cpp only for customer Macs). The MLX implementation
# (apps/agent/src/mlx-runtime.ts and the two small .py sources) stays in the binary; without the
# embedded payload it downloads the pinned Python and wheels on first `--runtime mlx` use.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

EXPECTED_BUN="${MANTHAN_PACK_BUN_VERSION:-$(bun -e 'const p = JSON.parse(await Bun.file(process.argv[1]).text()); console.log(p.engines?.bun ?? "")' "$ROOT/package.json")}"
ACTUAL_BUN="$(bun --version)"
if [ -z "$EXPECTED_BUN" ] || [ "$ACTUAL_BUN" != "$EXPECTED_BUN" ]; then
  echo "[manthan:pack] refusing to pack: bun --version is ${ACTUAL_BUN}, expected ${EXPECTED_BUN:-(package.json has no engines.bun)}." >&2
  echo "[manthan:pack] Install that Bun, or set MANTHAN_PACK_BUN_VERSION=${ACTUAL_BUN} to accept this one (the notices will say the Bun section needs review)." >&2
  exit 1
fi
OUT_DIR="${MANTHAN_NODE_OUT:-$ROOT/var/manthan-node}"
STAMP="$(date -u +%Y%m%d)"
# Security audit S-1: a compiled Bun binary autoloads `.env` and `bunfig.toml` (preload scripts)
# from the current working directory by default, so `manthan` run inside an untrusted repo would
# execute that repo's code. Customers run it inside the repos they work on. Never drop these.
# scripts/pack-manthan-node-autoload.test.ts compiles a probe with exactly this line.
COMPILE_SAFETY_FLAGS=(--no-compile-autoload-dotenv --no-compile-autoload-bunfig --no-compile-autoload-tsconfig --no-compile-autoload-package-json)
# Release build: the bundler drops every test-only seam (apps/agent/src/test-seams.ts), and
# scripts/check-no-test-seams.ts refuses the binary if a MANTHAN_TEST_ name survived.
RELEASE_DEFINE=(--define 'process.env.MANTHAN_BUILD_KIND="release"')
# Distribution: this script builds the COMMERCIAL binary only. It updates only from the commercial
# channel (the authenticated releases endpoint) and never from the public releases
# (shared/release-channels.ts). The public build defines "public" (oss/export.ts build script).
DISTRIBUTION_DEFINE=(--define 'MANTHAN_DISTRIBUTION="commercial"')

# MANTHAN_REQUIRE_SIGNED_MANIFEST=1: fail before building when the release manifest cannot be
# signed. Off by default while COMMERCIAL_RELEASE_PUBKEYS is empty (today's behaviour: the
# manifest is written unsigned and connected binaries check it by sha256). Turn it on in the
# commercial release pipeline once server-side signing is operational, before any build embeds a
# commercial key (scripts/release-signing/README.md, "Commercial channel").
if [ "${MANTHAN_REQUIRE_SIGNED_MANIFEST:-0}" = "1" ]; then
  if [ -z "${MANTHAN_MINISIGN_KEY:-}" ] || ! command -v minisign >/dev/null 2>&1; then
    echo "[manthan:pack] MANTHAN_REQUIRE_SIGNED_MANIFEST=1 but signing is unavailable (MANTHAN_MINISIGN_KEY not set or minisign not installed): nothing was built" >&2
    exit 1
  fi
fi

restore_vendor_stub() {
  # The open-source tree has no apps/agent/mlx (MLX is not part of it): only restore what exists.
  if [ -d "$ROOT/apps/agent/mlx" ]; then
    cat >"$ROOT/apps/agent/mlx/vendor-bundle.ts" <<'EOF'
/** Written by scripts/pack-manthan-node.sh for the Mac binary. Empty in dev. */
export type MlxVendorFile = { name: string; path: string };
export const MLX_VENDOR_FILES: MlxVendorFile[] = [];
EOF
  fi
  cat >"$ROOT/apps/agent/src/llama-vendor-bundle.ts" <<'EOF'
/** Written by scripts/pack-manthan-node.sh for the Apple Silicon binary. Empty in dev. */
export type LlamaVendor = { asset: string; sha256: string; path: string; id?: string };
export const LLAMA_VENDORS: LlamaVendor[] = [];
export const LLAMA_VENDOR: LlamaVendor | null = null;
EOF
  cat >"$ROOT/scripts/manthan-notices-bundle.ts" <<'EOF'
/** Written by the release build (oss/licenses.ts --write-bundle or the commercial pack step). Empty in dev. */
export const EMBEDDED_NOTICES: string = "";
EOF
}

# Third-party notices embedded in the binary (`manthan licenses`). Refuses when a bundled
# package or a licence text has no verified notice.
vendor_notices() {
  if [ -f "$ROOT/oss/pack-notices.ts" ]; then
    bun "$ROOT/oss/pack-notices.ts" --write-bundle "$ROOT/scripts/manthan-notices-bundle.ts"
  else
    bun "$ROOT/oss/licenses.ts" --root "$ROOT" --write-bundle "$ROOT/scripts/manthan-notices-bundle.ts"
  fi
}

# Embed every committed Apple Silicon llama runtime (apps/agent/llama-runtime/, one per id in
# shared/llama-runtimes.ts), built on a Mac by the pre-commit hook. Refuses when any runtime
# does not match the current source.
vendor_llama() {
  bun "$ROOT/scripts/llama-runtime-release.ts" --write-vendor "$ROOT/apps/agent/src/llama-vendor-bundle.ts"
}

write_vendor_bundle() {
  local dir="$1"
  local out="$ROOT/apps/agent/mlx/vendor-bundle.ts"
  local i=0 base
  {
    echo 'import pythonTar from "./vendor/python.tar.gz" with { type: "file" };'
    for whl in "$dir"/wheels/*.whl; do
      [ -f "$whl" ] || continue
      base=$(basename "$whl")
      echo "import wheel_${i} from \"./vendor/wheels/${base}\" with { type: \"file\" };"
      i=$((i + 1))
    done
    echo 'export type MlxVendorFile = { name: string; path: string };'
    echo 'export const MLX_VENDOR_FILES: MlxVendorFile[] = ['
    echo '  { name: "python.tar.gz", path: pythonTar },'
    i=0
    for whl in "$dir"/wheels/*.whl; do
      [ -f "$whl" ] || continue
      base=$(basename "$whl")
      echo "  { name: \"wheels/${base}\", path: wheel_${i} },"
      i=$((i + 1))
    done
    echo '];'
  } >"$out"
}

# The API host often has python3 and no pip package. Bootstrap pip into var/.
ensure_pack_pip() {
  if python3 -m pip --version >/dev/null 2>&1; then
    return 0
  fi
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[manthan:pack] python3 is not installed" >&2
    return 1
  fi
  local boot="$ROOT/var/pip-bootstrap"
  if ! PYTHONPATH="$boot" python3 -m pip --version >/dev/null 2>&1; then
    mkdir -p "$boot"
    echo "[manthan:pack] bootstrapping pip (this host has no pip package)" >&2
    curl -fL --retry 3 -o "$boot/get-pip.py" https://bootstrap.pypa.io/get-pip.py || return 1
    python3 "$boot/get-pip.py" --target "$boot" || return 1
  fi
  export PYTHONPATH="$boot${PYTHONPATH:+:$PYTHONPATH}"
}

vendor_mlx() {
  local arch="$1"
  local plat cpu
  case "$arch" in
    arm64)
      plat=macosx_14_0_arm64
      cpu=aarch64
      ;;
    x64)
      plat=macosx_14_0_x86_64
      cpu=x86_64
      ;;
    *)
      echo "[manthan:pack] skip MLX vendor for $arch"
      return 1
      ;;
  esac
  ensure_pack_pip || return 1
  local dir="$ROOT/apps/agent/mlx/vendor"
  rm -rf "$dir"
  mkdir -p "$dir/wheels"
  local tar="cpython-3.12.15+20261009-${cpu}-apple-darwin-install_only.tar.gz"
  local url="https://github.com/astral-sh/python-build-standalone/releases/download/20261009/${tar}"
  echo "[manthan:pack] embedding Python $tar"
  curl -fL --retry 3 -o "$dir/python.tar.gz" "$url" || return 1
  local tar_bytes
  tar_bytes=$(wc -c <"$dir/python.tar.gz" | tr -d ' ')
  if [ "$tar_bytes" -lt 20000000 ]; then
    echo "[manthan:pack] Python tarball is too small ($tar_bytes bytes)"
    return 1
  fi
  echo "[manthan:pack] embedding MLX wheels for $plat"
  python3 -m pip download --dest "$dir/wheels" \
    --python-version 312 \
    --platform "$plat" \
    --implementation cp \
    --only-binary=:all: \
    'mlx==0.32.3' 'mlx-metal==0.32.3' 'mlx-lm==0.32.0' 'huggingface_hub==2.2.0' || return 1
  local count
  count=$(find "$dir/wheels" -name '*.whl' | wc -l | tr -d ' ')
  if [ "$count" = "0" ]; then
    echo "[manthan:pack] no MLX wheels downloaded"
    return 1
  fi
  if ! find "$dir/wheels" -name 'mlx_metal-0.32.3-*.whl' | grep -q .; then
    echo "[manthan:pack] mlx-metal 0.32.3 wheel missing from the bundle"
    return 1
  fi
  write_vendor_bundle "$dir"
}

pack_one() {
  local target="${1:-}"
  local name="${2:-}"
  local embed_arch=""
  case "$target" in
    bun-darwin-arm64) embed_arch=arm64 ;;
    bun-darwin-x64) embed_arch=x64 ;;
    "")
      if [ "$(uname -s)" = "Darwin" ]; then
        case "$(uname -m)" in
          arm64) embed_arch=arm64 ;;
          x86_64) embed_arch=x64 ;;
        esac
      fi
      ;;
  esac
  if [ "$embed_arch" = "arm64" ] && ! vendor_llama; then
    echo "[manthan:pack] llama runtime not embedded: the arm64 binary is not packed" >&2
    restore_vendor_stub
    exit 1
  fi
  if [ "${MANTHAN_PACK_MLX:-0}" != "1" ]; then
    echo "[manthan:pack] release build: MLX payload not embedded (set MANTHAN_PACK_MLX=1 for an experimental build)"
  elif [ "$embed_arch" = "x64" ]; then
    echo "[manthan:pack] MLX ships Apple Silicon wheels only, so the x64 binary has no MLX runtime"
  elif [ -n "$embed_arch" ]; then
    if ! vendor_mlx "$embed_arch"; then
      echo "[manthan:pack] MLX runtime was not embedded for $embed_arch"
      restore_vendor_stub
      if [ "$embed_arch" = "arm64" ]; then
        exit 1
      fi
    fi
  fi
  if ! vendor_notices; then
    echo "[manthan:pack] third-party notices not written: the binary is not packed" >&2
    restore_vendor_stub
    exit 1
  fi
  # Build stamp for the `manthan update` downgrade guard (scripts/manthan-build-stamp.ts, S-6).
  local stamp_commit
  stamp_commit="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
  local build_stamp="manthan-build-stamp:$(date -u +%s):${stamp_commit}"
  local args=(build --compile "${COMPILE_SAFETY_FLAGS[@]}" --define "MANTHAN_BUILD_STAMP=\"${build_stamp}\"" "${DISTRIBUTION_DEFINE[@]}" "${RELEASE_DEFINE[@]}" --outfile="$OUT_DIR/$name" scripts/manthan-node.ts)
  if [ -n "$target" ]; then
    args+=(--target="$target")
    echo "[manthan:pack] --target=$target → $OUT_DIR/$name"
  else
    echo "[manthan:pack] host → $OUT_DIR/$name"
  fi
  echo "[manthan:pack] build stamp ${build_stamp}"
  bun "${args[@]}"
  restore_vendor_stub
  chmod +x "$OUT_DIR/$name"
  # Before signing: a binary with a test seam in it is never signed or listed.
  if ! bun "$ROOT/scripts/check-no-test-seams.ts" "$OUT_DIR/$name"; then
    rm -f "$OUT_DIR/$name"
    exit 1
  fi
  # Developer ID sign + notarize before the sha256 is taken. No-op without credentials
  # (see the Mac signing notes of 2026-11-27).
  case "$name" in
    *darwin*)
      # Bun's own ad hoc signature is reported invalid by `codesign -v` once the payload is
      # appended. Re-sign ad hoc (binary bytes only; no behaviour change) so an unsigned build
      # verifies; a Developer ID signature below replaces it. Skipped where codesign is absent.
      if command -v codesign >/dev/null 2>&1; then
        if ! codesign --force --sign - --identifier manthan "$OUT_DIR/$name" || ! codesign -v "$OUT_DIR/$name"; then
          echo "[manthan:pack] ad hoc signature of $OUT_DIR/$name does not verify: the binary is not packed" >&2
          rm -f "$OUT_DIR/$name"
          exit 1
        fi
      fi
      bash "$ROOT/scripts/mac-signing/sign-release.sh" sign "$OUT_DIR/$name"
      bash "$ROOT/scripts/mac-signing/sign-release.sh" notarize "$OUT_DIR/$name"
      ;;
  esac
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$OUT_DIR/$name" | awk '{print $1}' >"$OUT_DIR/$name.sha256"
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$OUT_DIR/$name" | awk '{print $1}' >"$OUT_DIR/$name.sha256"
  fi
  local bytes sha
  bytes=$(wc -c <"$OUT_DIR/$name" | tr -d ' ')
  sha=$(cat "$OUT_DIR/$name.sha256" 2>/dev/null || echo "(none)")
  echo "[manthan:pack] ok · ${bytes} bytes · sha256=${sha}"
}

mkdir -p "$OUT_DIR"
cd "$ROOT"
trap restore_vendor_stub EXIT

# Customer Mac builds are Apple Silicon only: the embedded llama.cpp runtime is arm64 only, and the
# API no longer lists or serves manthan-darwin-x64. MANTHAN_PACK_X64=1 still builds an x64 test
# binary; it is never put in the signed release manifest.
if [ "${MANTHAN_NODE_ALL_MAC:-}" = "1" ]; then
  pack_one "bun-darwin-arm64" "manthan-darwin-arm64"
  if [ "${MANTHAN_PACK_X64:-0}" = "1" ]; then
    pack_one "bun-darwin-x64" "manthan-darwin-x64"
  fi
  ln -sfn "manthan-darwin-arm64" "$OUT_DIR/manthan"
  ln -sfn "manthan-darwin-arm64" "$OUT_DIR/manthan-node"
  bash "$ROOT/scripts/mac-signing/sign-release.sh" manifest "$OUT_DIR" "$OUT_DIR/manthan-darwin-arm64"
  echo "[manthan:pack] ALL_MAC done · stamp=$STAMP"
  exit 0
fi

TARGET="${TARGET:-}"
uname_s="$(uname -s | tr '[:upper:]' '[:lower:]')"
uname_m="$(uname -m)"
case "$uname_m" in
  arm64|aarch64) arch="arm64" ;;
  x86_64|amd64) arch="x64" ;;
  *) arch="$uname_m" ;;
esac

# Prefer stable download names when TARGET is a known Mac triple.
if [ -n "${MANTHAN_NODE_NAME:-}" ]; then
  name="$MANTHAN_NODE_NAME"
elif [ "$TARGET" = "bun-darwin-arm64" ]; then
  name="manthan-darwin-arm64"
elif [ "$TARGET" = "bun-darwin-x64" ]; then
  name="manthan-darwin-x64"
else
  name="manthan-${uname_s}-${arch}"
fi

pack_one "$TARGET" "$name"
ln -sfn "$name" "$OUT_DIR/manthan"
ln -sfn "$name" "$OUT_DIR/manthan-node"
# Keep the (signed) release manifest in step with the served binary, or `manthan update`
# refuses it once a release key is embedded.
if [ "$name" = "manthan-darwin-arm64" ]; then
  bash "$ROOT/scripts/mac-signing/sign-release.sh" manifest "$OUT_DIR" "$OUT_DIR/manthan-darwin-arm64"
fi
echo "[manthan:pack] try: $OUT_DIR/manthan help · stamp=$STAMP"
