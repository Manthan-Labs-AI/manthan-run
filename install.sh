#!/bin/sh
# Install Manthan Run (the public `manthan` build) on a Mac with Apple silicon.
#
#   sh install.sh                     install the latest release into ~/.local/bin
#   sh install.sh --prefix <dir>      install into another folder you own
#   sh install.sh --version <v>       install a specific release, for example 0.1.2
#   sh install.sh --help              show the usage
#   curl -fsSL <url of this script> | sh -s -- --version <v>     the same, piped
#
# What it does, and nothing else:
#   1. downloads manthan-release-manifest.json, its minisign signature and the binary from the
#      public GitHub release (https only);
#   2. verifies the signature with minisign and the public key below (channel public, the version
#      in the signed trusted comment), then the binary's size and sha256 against the signed manifest;
#   3. checks the binary starts (`--version`), then moves it into place with one rename in the same
#      folder (the previous one is kept as manthan.previous).
# It never uses sudo and never installs anything that did not verify. There is no unsigned mode.
#
# Without minisign: `brew install minisign`, then run this again. Or download the release by hand
# and verify it as docs/install.md describes. After the first verified install, `manthan update`
# verifies every later release itself.
set -eu

# Public release key (minisign, the base64 line of manthan-release.pub): the primary release key,
# key id FBD6250867B8E437, also printed in .github/SECURITY.md. The script refuses to run if this is
# not a minisign public key.
MANTHAN_RELEASE_PUBKEY="RWQ35LhnCCXW+yDGr9VODL4bbwp0wjYg0VwDa0pn24/Ncl5BLkYo+IRu"
REPO_URL="https://github.com/Manthan-Labs-AI/manthan-run"
ASSET="manthan-darwin-arm64"
MANIFEST="manthan-release-manifest.json"

say() { printf '%s\n' "manthan-install: $*" >&2; }
# Printed by --help. Not read from this file, so it also works when the script is piped into sh.
usage() {
  cat <<'USAGE'
Install Manthan Run (the public `manthan` build) on a Mac with Apple silicon.

  sh install.sh                     install the latest release into ~/.local/bin
  sh install.sh --prefix <dir>      install into another folder you own
  sh install.sh --version <v>       install a specific release, for example 0.1.2
  curl -fsSL <url of this script> | sh -s -- --version <v>     the same, piped

It downloads the signed release manifest, its minisign signature and the binary from the public
GitHub release (https only), verifies the signature with the release public key in this script,
checks the binary's size and sha256 against the signed manifest and that it starts, then moves it
into place (the previous one is kept as manthan.previous). It never uses sudo and never installs
anything that did not verify. It needs minisign:  brew install minisign

With MANTHAN_INSTALL_CODE set, it runs `manthan connect` after installing.
USAGE
}
die() { say "$*"; say "nothing was installed."; exit 1; }

prefix="${HOME:?HOME is not set}/.local/bin"
version=""
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) [ $# -ge 2 ] || die "--prefix needs a folder"; prefix="$2"; shift 2 ;;
    --version) [ $# -ge 2 ] || die "--version needs a value"; version="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

case "$MANTHAN_RELEASE_PUBKEY" in
  RW*) ;;
  *) die "this install script has no release public key yet, so it cannot verify a release. See ${REPO_URL}/releases" ;;
esac
case "$version" in
  "") ;;
  *[!0-9A-Za-z.-]*) die "--version $version is not a version" ;;
esac
[ "$(id -u)" != "0" ] || die "do not run this as root or with sudo; it installs into a folder you own"
[ "$(uname -s)" = "Darwin" ] || die "Manthan runs on macOS only"
[ "$(uname -m)" = "arm64" ] || die "Manthan needs a Mac with Apple silicon (arm64); this is $(uname -m)"
command -v curl >/dev/null 2>&1 || die "curl is required"
command -v shasum >/dev/null 2>&1 || die "shasum is required"
if ! command -v minisign >/dev/null 2>&1; then
  say "minisign is not installed, so the release signature cannot be checked."
  say "install it with:  brew install minisign   then run this script again."
  say "or download ${ASSET} from ${REPO_URL}/releases and verify it as docs/install.md describes."
  die "refusing to install an unverified binary"
fi

case "$REPO_URL" in
  https://*) proto="=https" ;;
  http://127.0.0.1:*) proto="=http" ;; # offline test fixture only (never in a published script)
  *) die "release URL must be https" ;;
esac
if [ -n "$version" ]; then
  base="${REPO_URL}/releases/download/v${version}"
else
  base="${REPO_URL}/releases/latest/download"
fi

mkdir -p "$prefix" || die "cannot create $prefix"
[ -w "$prefix" ] || die "$prefix is not writable by you; choose another folder with --prefix (never sudo)"
work="$(mktemp -d "${TMPDIR:-/tmp}/manthan-install.XXXXXX")" || die "cannot create a temp folder"
stage=""
cleanup() {
  rm -rf "$work"
  if [ -n "$stage" ]; then rm -f "$stage"; fi
}
trap cleanup EXIT INT TERM

fetch() {
  curl --fail --silent --show-error --location --proto "$proto" --proto-redir "$proto" \
    --retry 2 --max-time 600 -o "$2" "$base/$1" || die "download failed: $base/$1"
}

fetch "$MANIFEST" "$work/$MANIFEST"
fetch "$MANIFEST.minisig" "$work/$MANIFEST.minisig"

# 1. Signature: the file and the trusted comment, with this script's key only.
if ! minisign -V -q -P "$MANTHAN_RELEASE_PUBKEY" -m "$work/$MANIFEST" -x "$work/$MANIFEST.minisig" >/dev/null 2>&1; then
  die "the release manifest signature does not verify"
fi
comment="$(sed -n 's/^trusted comment: //p' "$work/$MANIFEST.minisig")"

# 2. Channel and version, from the signed bytes (fixed layout, scripts/manthan-release-manifest.ts).
grep -qx '  "schema": 2,' "$work/$MANIFEST" || die "unsupported release manifest"
grep -qx '  "channel": "public",' "$work/$MANIFEST" || die "the release manifest is not for the public channel"
mver="$(sed -n 's/^  "version": "\([0-9A-Za-z.-]*\)",$/\1/p' "$work/$MANIFEST")"
[ -n "$mver" ] || die "the release manifest has no version"
case "$comment" in
  "manthan-run release channel=public version=$mver"|"manthan-run release channel=public version=$mver "*) ;;
  *) die "the signed trusted comment does not name channel public and version $mver" ;;
esac
if [ -n "$version" ] && [ "$version" != "$mver" ]; then
  die "asked for $version but the signed manifest is for $mver"
fi
line="$(grep -E "^    \{\"name\":\"${ASSET}\",\"os\":\"darwin\",\"arch\":\"arm64\",\"sha256\":\"[0-9a-f]{64}\",\"size\":[0-9]+\},?$" "$work/$MANIFEST" || true)"
[ -n "$line" ] || die "the signed manifest has no darwin/arm64 build"
want_sha="$(printf '%s' "$line" | sed 's/.*"sha256":"\([0-9a-f]*\)".*/\1/')"
want_size="$(printf '%s' "$line" | sed 's/.*"size":\([0-9]*\).*/\1/')"

# 3. The binary: into the target folder (same volume), checked before it is used.
stage="$(mktemp "$prefix/.manthan-install.XXXXXX")" || die "cannot write into $prefix"
fetch "$ASSET" "$stage"
got_size="$(wc -c <"$stage" | tr -d ' ')"
[ "$got_size" = "$want_size" ] || die "the downloaded binary is $got_size bytes; the signed manifest says $want_size"
got_sha="$(shasum -a 256 "$stage" | awk '{print $1}')"
[ "$got_sha" = "$want_sha" ] || die "the downloaded binary's sha256 does not match the signed manifest"
chmod 755 "$stage"
xattr -d com.apple.quarantine "$stage" 2>/dev/null || true
"$stage" --version >/dev/null 2>&1 || die "the downloaded binary does not start"

dest="$prefix/manthan"
# The current binary stays in place (a hard link keeps a copy as manthan.previous) and the new one
# replaces it in a single rename, so there is no moment without a manthan.
had_previous=0
if [ -e "$dest" ]; then
  rm -f "$dest.previous"
  ln "$dest" "$dest.previous" 2>/dev/null || cp -p "$dest" "$dest.previous" || die "cannot keep a copy of the current $dest"
  had_previous=1
fi
if ! mv -f "$stage" "$dest"; then
  die "cannot move the new binary into place; the current one is unchanged"
fi
stage=""
if ! "$dest" --version >/dev/null 2>&1; then
  if [ "$had_previous" = 1 ]; then
    mv -f "$dest.previous" "$dest"
    die "the installed binary does not start; the previous one was restored"
  fi
  rm -f "$dest"
  die "the installed binary does not start; it was removed"
fi

say "installed manthan $mver to $dest (signature and sha256 verified)"

# Optional: connect this Mac to a Manthan workspace right away, exactly as the platform installer does.
# The single-use install code comes from the environment (MANTHAN_INSTALL_CODE), never the command line.
if [ -n "${MANTHAN_INSTALL_CODE:-}" ]; then
  if "$dest" connect; then
    say "connected to Manthan Cloud"
  else
    say "installed, but connecting failed (see above); run: manthan connect --code <new code>"
  fi
fi
case ":${PATH}:" in
  *":$prefix:"*) ;;
  *) say "add it to your PATH:  export PATH=\"$prefix:\$PATH\"" ;;
esac
