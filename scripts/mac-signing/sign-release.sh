#!/usr/bin/env bash
# Developer ID signing, notarization and a signed release manifest for the Mac `manthan` binary.
# Every step no-ops (exit 0, one log line) when its credentials are not set, so the normal
# pack keeps working without an Apple account.
#
# Usage (repo root):
#   bash scripts/mac-signing/sign-release.sh sign      <binary>...   # codesign (or rcodesign)
#   bash scripts/mac-signing/sign-release.sh notarize  <binary>...   # notarytool (or rcodesign)
#   bash scripts/mac-signing/sign-release.sh manifest  <out-dir> <binary>...  # sha256 manifest (+ minisign)
#   bash scripts/mac-signing/sign-release.sh all       <out-dir> <binary>...
#
# Signing (one of):
#   macOS:  MANTHAN_CODESIGN_IDENTITY="Developer ID Application: <Name> (<TEAMID>)"
#           (certificate + private key in the login keychain, or MANTHAN_CODESIGN_KEYCHAIN)
#   Linux:  MANTHAN_RCODESIGN_P12=/path/devid.p12 MANTHAN_RCODESIGN_P12_PASSWORD_FILE=/path/pw
#           (needs `rcodesign` from apple-codesign on PATH)
# Notarization (one of):
#   MANTHAN_NOTARY_PROFILE=<name>        xcrun notarytool store-credentials profile (macOS)
#   MANTHAN_NOTARY_KEY=/path/AuthKey_XXXX.p8 MANTHAN_NOTARY_KEY_ID=XXXX MANTHAN_NOTARY_ISSUER=<uuid>
#                                        App Store Connect API key (notarytool or rcodesign)
#   APPLE_ID=... APPLE_TEAM_ID=... APPLE_APP_PASSWORD=...   app-specific password (macOS)
# Manifest signature:
#   MANTHAN_MINISIGN_KEY=/path/minisign.key (+ MANTHAN_MINISIGN_PASSWORD_FILE when the key has one)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENTITLEMENTS="$ROOT/scripts/mac-signing/entitlements.plist"
IDENTIFIER="${MANTHAN_CODESIGN_IDENTIFIER:-cloud.manthan.cli}"
log() { echo "[mac-sign] $*"; }

is_macho() {
  # 0xfeedfacf (64-bit) little-endian or a universal header.
  local magic
  magic="$(head -c 4 "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n')"
  [ "$magic" = "cffaedfe" ] || [ "$magic" = "cafebabe" ]
}

sign_one() {
  local bin="$1"
  if ! is_macho "$bin"; then
    log "skip $bin: not a Mach-O file"
    return 0
  fi
  if [ -n "${MANTHAN_CODESIGN_IDENTITY:-}" ] && command -v codesign >/dev/null 2>&1; then
    local kc=()
    [ -n "${MANTHAN_CODESIGN_KEYCHAIN:-}" ] && kc=(--keychain "$MANTHAN_CODESIGN_KEYCHAIN")
    # --options runtime = hardened runtime (required for notarization); --timestamp = secure timestamp.
    codesign --force --options runtime --timestamp \
      --entitlements "$ENTITLEMENTS" \
      --identifier "$IDENTIFIER" \
      ${kc[@]+"${kc[@]}"} \
      --sign "$MANTHAN_CODESIGN_IDENTITY" "$bin"
    codesign --verify --strict --verbose=2 "$bin"
    log "signed $bin (codesign)"
    return 0
  fi
  if [ -n "${MANTHAN_RCODESIGN_P12:-}" ] && command -v rcodesign >/dev/null 2>&1; then
    rcodesign sign \
      --p12-file "$MANTHAN_RCODESIGN_P12" \
      ${MANTHAN_RCODESIGN_P12_PASSWORD_FILE:+--p12-password-file "$MANTHAN_RCODESIGN_P12_PASSWORD_FILE"} \
      --code-signature-flags runtime \
      --entitlements-xml-path "$ENTITLEMENTS" \
      --binary-identifier "$IDENTIFIER" \
      "$bin"
    log "signed $bin (rcodesign)"
    return 0
  fi
  log "skip signing $bin: no Developer ID credentials (MANTHAN_CODESIGN_IDENTITY or MANTHAN_RCODESIGN_P12)"
}

notarize_one() {
  local bin="$1"
  if ! is_macho "$bin"; then
    log "skip $bin: not a Mach-O file"
    return 0
  fi
  # Decide before zipping: the Linux API host has no `zip`/`ditto`, and with `set -e` a failed
  # zip used to abort the whole pack, so the sha256 sidecar and manthan-release.json were never
  # written. Without notary credentials there is nothing to submit.
  if [ -z "${MANTHAN_NOTARY_PROFILE:-}" ] \
    && ! { [ -n "${MANTHAN_NOTARY_KEY:-}" ] && [ -n "${MANTHAN_NOTARY_KEY_ID:-}" ] && [ -n "${MANTHAN_NOTARY_ISSUER:-}" ]; } \
    && ! { [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] && [ -n "${APPLE_APP_PASSWORD:-}" ]; }; then
    log "skip notarizing $bin: no notary credentials (MANTHAN_NOTARY_PROFILE, MANTHAN_NOTARY_KEY*, or APPLE_ID/APPLE_TEAM_ID/APPLE_APP_PASSWORD)"
    return 0
  fi
  local tmp zip
  tmp="$(mktemp -d)"
  zip="$tmp/$(basename "$bin").zip"
  # notarytool takes zip/dmg/pkg, not a bare Mach-O. The ticket cannot be stapled to a bare
  # binary; Gatekeeper fetches it online on first launch of a quarantined copy.
  if command -v ditto >/dev/null 2>&1; then
    ditto -c -k --keepParent "$bin" "$zip"
  else
    (cd "$(dirname "$bin")" && zip -q "$zip" "$(basename "$bin")")
  fi
  local done=0
  if command -v xcrun >/dev/null 2>&1; then
    if [ -n "${MANTHAN_NOTARY_PROFILE:-}" ]; then
      xcrun notarytool submit "$zip" --keychain-profile "$MANTHAN_NOTARY_PROFILE" --wait
      done=1
    elif [ -n "${MANTHAN_NOTARY_KEY:-}" ] && [ -n "${MANTHAN_NOTARY_KEY_ID:-}" ] && [ -n "${MANTHAN_NOTARY_ISSUER:-}" ]; then
      xcrun notarytool submit "$zip" --key "$MANTHAN_NOTARY_KEY" --key-id "$MANTHAN_NOTARY_KEY_ID" \
        --issuer "$MANTHAN_NOTARY_ISSUER" --wait
      done=1
    elif [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] && [ -n "${APPLE_APP_PASSWORD:-}" ]; then
      xcrun notarytool submit "$zip" --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" \
        --password "$APPLE_APP_PASSWORD" --wait
      done=1
    fi
  fi
  if [ "$done" = "0" ] && command -v rcodesign >/dev/null 2>&1 \
    && [ -n "${MANTHAN_NOTARY_KEY:-}" ] && [ -n "${MANTHAN_NOTARY_KEY_ID:-}" ] && [ -n "${MANTHAN_NOTARY_ISSUER:-}" ]; then
    # rcodesign wants a unified API key JSON; build it once in the temp folder.
    rcodesign encode-app-store-connect-api-key -o "$tmp/asc.json" \
      "$MANTHAN_NOTARY_ISSUER" "$MANTHAN_NOTARY_KEY_ID" "$MANTHAN_NOTARY_KEY" >/dev/null
    rcodesign notary-submit --api-key-file "$tmp/asc.json" --wait "$zip"
    done=1
  fi
  rm -rf "$tmp"
  if [ "$done" = "1" ]; then
    log "notarized $bin"
  else
    log "skip notarizing $bin: no notary credentials (MANTHAN_NOTARY_PROFILE, MANTHAN_NOTARY_KEY*, or APPLE_ID/APPLE_TEAM_ID/APPLE_APP_PASSWORD)"
  fi
}

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'; else sha256sum "$1" | awk '{print $1}'; fi
}

# manthan-release.json: name, bytes, sha256 per binary + commit; minisign signature next to it.
write_manifest() {
  local out="$1"
  shift
  mkdir -p "$out"
  local commit
  commit="$(git -C "$ROOT" rev-parse --verify -q HEAD 2>/dev/null || echo unknown)"
  {
    printf '{\n  "schema": 1,\n  "channel": "commercial",\n  "commit": "%s",\n  "createdAt": "%s",\n  "files": [\n' \
      "$commit" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local first=1 f
    for f in "$@"; do
      [ -f "$f" ] || continue
      [ "$first" = "1" ] || printf ',\n'
      first=0
      printf '    { "name": "%s", "bytes": %s, "sha256": "%s" }' \
        "$(basename "$f")" "$(wc -c <"$f" | tr -d ' ')" "$(sha256_of "$f")"
    done
    printf '\n  ]\n}\n'
  } >"$out/manthan-release.json"
  log "wrote $out/manthan-release.json"
  if [ -n "${MANTHAN_MINISIGN_KEY:-}" ] && command -v minisign >/dev/null 2>&1; then
    rm -f "$out/manthan-release.json.minisig"
    if [ -n "${MANTHAN_MINISIGN_PASSWORD_FILE:-}" ]; then
      minisign -S -s "$MANTHAN_MINISIGN_KEY" -m "$out/manthan-release.json" -t "manthan-commercial $commit" <"$MANTHAN_MINISIGN_PASSWORD_FILE"
    else
      minisign -S -s "$MANTHAN_MINISIGN_KEY" -m "$out/manthan-release.json" -t "manthan-commercial $commit"
    fi
    log "signed manifest: $out/manthan-release.json.minisig"
  elif [ "${MANTHAN_REQUIRE_SIGNED_MANIFEST:-0}" = "1" ]; then
    # Fail closed: once the commercial build embeds COMMERCIAL_RELEASE_PUBKEYS, an unsigned
    # manifest would make every connected `manthan update` refuse. Set by the commercial release
    # pipeline when server-side signing is operational (scripts/release-signing/README.md).
    rm -f "$out/manthan-release.json"
    echo "[mac-sign] MANTHAN_REQUIRE_SIGNED_MANIFEST=1 but the manifest cannot be signed (MANTHAN_MINISIGN_KEY not set or minisign not installed); nothing was written" >&2
    exit 1
  else
    log "skip manifest signature: MANTHAN_MINISIGN_KEY not set or minisign not installed"
  fi
}

cmd="${1:-}"
shift || true
case "$cmd" in
  sign) for b in "$@"; do sign_one "$b"; done ;;
  notarize) for b in "$@"; do notarize_one "$b"; done ;;
  manifest)
    out="${1:?out dir}"
    shift
    write_manifest "$out" "$@"
    ;;
  all)
    out="${1:?out dir}"
    shift
    for b in "$@"; do sign_one "$b"; done
    for b in "$@"; do notarize_one "$b"; done
    write_manifest "$out" "$@"
    ;;
  *)
    echo "usage: $0 sign|notarize <binary>... | manifest|all <out-dir> <binary>..." >&2
    exit 2
    ;;
esac
