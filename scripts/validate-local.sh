#!/usr/bin/env bash
# Local mode validation with a REAL model. This loads a model into memory and uses the GPU.
#
# It is not part of `bun test` and nothing runs it automatically. It refuses to start unless
# MANTHAN_VALIDATE_LOCAL_OK=1 is set by the person at the keyboard.
#
# Usage (from the repository root, on an Apple Silicon Mac with the model already downloaded):
#   MANTHAN_VALIDATE_LOCAL_OK=1 bash scripts/validate-local.sh <model> [port]
#   MANTHAN_VALIDATE_LOCAL_OK=1 MANTHAN_BIN=/path/to/manthan bash scripts/validate-local.sh <model> [port]
#
# MANTHAN_BIN runs a compiled binary (for example one packed by scripts/pack-manthan-node.sh,
# which embeds the engine) instead of the source checkout. HOME, MANTHAN_STATE_DIR and
# VALIDATE_OUT_DIR are honoured either way.
#
# What it does, each step with a time limit:
#   1. starts `serve <model> --offline` (no download of any kind) on the given port
#   2. waits for /health to report ready
#   3. calls every route: models, chat (plain, stream, tool call), messages (plain, stream),
#      count_tokens, a two-turn conversation, and the request guard (Origin, OPTIONS)
#   4. stops the server with SIGTERM and checks that it left nothing behind
# It writes one PASS or FAIL line per check, keeps the raw responses, and exits 1 on any FAIL.
#
# Before running: close other heavy apps, and do not run it next to another model server.
set -euo pipefail

if [[ "${MANTHAN_VALIDATE_LOCAL_OK:-}" != "1" ]]; then
  echo "validate-local: refused. This loads a real model. Set MANTHAN_VALIDATE_LOCAL_OK=1 to run it." >&2
  exit 2
fi

MODEL="${1:-}"
PORT="${2:-11517}"
if [[ -z "$MODEL" ]]; then
  echo "usage: MANTHAN_VALIDATE_LOCAL_OK=1 bash scripts/validate-local.sh <model> [port]" >&2
  exit 2
fi
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "validate-local: needs an Apple Silicon Mac." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOAD_TIMEOUT_S="${VALIDATE_LOAD_TIMEOUT_S:-600}"
REQUEST_TIMEOUT_S="${VALIDATE_REQUEST_TIMEOUT_S:-300}"
STOP_TIMEOUT_S="${VALIDATE_STOP_TIMEOUT_S:-30}"
BASE="http://127.0.0.1:${PORT}"
OUT="${VALIDATE_OUT_DIR:-$ROOT/validate-local-results/$(date +%Y%m%d-%H%M%S)}"
STATE_DIR="${MANTHAN_STATE_DIR:-$HOME/.infer-pool}"
mkdir -p "$OUT"
RESULTS="$OUT/results.txt"
: > "$RESULTS"
FAILED=0
SERVER_PID=""

pass() { echo "PASS  $1" | tee -a "$RESULTS"; }
fail() { echo "FAIL  $1" | tee -a "$RESULTS"; FAILED=1; }
check() { if "${@:2}"; then pass "$1"; else fail "$1"; fi; }

# The pid the local server wrote to its state file. On macOS the launched pid re-execs under
# caffeinate, so the process that listens is not SERVER_PID. Empty when there is no state file.
state_pid() {
  [[ -f "$STATE_DIR/local-server.json" ]] || return 0
  grep -o '"pid": *[0-9]*' "$STATE_DIR/local-server.json" 2>/dev/null | grep -o '[0-9]*$' | head -1 || true
}
# Pids that listen on PORT (lsof), or a non-empty marker when /health still answers.
port_listeners() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true
  elif curl -s -o /dev/null --max-time 2 "$BASE/health"; then
    echo "unknown"
  fi
}
alive() { [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null; }

STOP_STATE_PID=""
# Stop with SIGTERM to the launched pid. Succeeds only when, within STOP_TIMEOUT_S, the launched
# pid AND the pid in the state file have exited AND nothing listens on the port. Otherwise it says
# what is left, kills it with SIGKILL (so the run leaves nothing behind) and fails.
stop_server() {
  [[ -z "$SERVER_PID" ]] && return 0
  STOP_STATE_PID="$(state_pid)"
  kill -TERM "$SERVER_PID" 2>/dev/null || true
  local stopped=0
  for _ in $(seq 1 "$STOP_TIMEOUT_S"); do
    if ! alive "$SERVER_PID" && ! alive "$STOP_STATE_PID" && [[ -z "$(port_listeners)" ]]; then
      stopped=1
      break
    fi
    sleep 1
  done
  if [[ "$stopped" == "1" ]]; then
    return 0
  fi
  local left
  left="$(port_listeners | tr '\n' ' ')"
  echo "validate-local: still running after ${STOP_TIMEOUT_S}s: launched pid $SERVER_PID $(alive "$SERVER_PID" && echo alive || echo gone), state-file pid ${STOP_STATE_PID:-none} $(alive "$STOP_STATE_PID" && echo alive || echo gone), port listeners: ${left:-none}" | tee -a "$RESULTS" >&2
  for p in "$SERVER_PID" "$STOP_STATE_PID" $left; do
    [[ "$p" =~ ^[0-9]+$ ]] && kill -KILL "$p" 2>/dev/null || true
  done
  return 1
}
trap 'stop_server || true' EXIT

# Nothing may already be listening on the port.
if curl -s -o /dev/null --max-time 2 "$BASE/health"; then
  echo "validate-local: something already answers on $BASE. Stop it or pick another port." >&2
  exit 2
fi

echo "validate-local: starting $MODEL on $BASE (results in $OUT)"
if [[ -n "${MANTHAN_BIN:-}" ]]; then
  if [[ ! -x "$MANTHAN_BIN" ]]; then
    echo "validate-local: MANTHAN_BIN is not an executable file: $MANTHAN_BIN" >&2
    exit 2
  fi
  echo "validate-local: using binary $MANTHAN_BIN ($("$MANTHAN_BIN" --version 2>/dev/null | head -1))" | tee -a "$RESULTS"
  "$MANTHAN_BIN" serve "$MODEL" --offline --yes --port "$PORT" > "$OUT/server.log" 2>&1 &
else
  bun scripts/manthan-node.ts serve "$MODEL" --offline --yes --port "$PORT" > "$OUT/server.log" 2>&1 &
fi
SERVER_PID=$!

READY=0
for _ in $(seq 1 "$LOAD_TIMEOUT_S"); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
  if curl -s --max-time 2 "$BASE/health" 2>/dev/null | grep -q '"ready":true'; then READY=1; break; fi
  sleep 1
done
if [[ "$READY" != "1" ]]; then
  fail "server ready within ${LOAD_TIMEOUT_S}s (see $OUT/server.log)"
  exit 1
fi
pass "server ready"

post() { # post <name> <path> <json>
  curl -s --max-time "$REQUEST_TIMEOUT_S" -o "$OUT/$1.body" -w '%{http_code}' \
    -H 'content-type: application/json' -d "$3" "$BASE$2" > "$OUT/$1.status" || echo "000" > "$OUT/$1.status"
}
status_is() { [[ "$(cat "$OUT/$1.status")" == "$2" ]]; }
body_has() { grep -q -- "$2" "$OUT/$1.body"; }

READ_TOOL_OPENAI='{"type":"function","function":{"name":"Read","description":"Read a file from disk","parameters":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}}'
READ_TOOL_ANTHROPIC='{"name":"Read","description":"Read a file from disk","input_schema":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}'

curl -s --max-time 10 -o "$OUT/health.body" -w '%{http_code}' "$BASE/health" > "$OUT/health.status"
check "GET /health is 200 and local" status_is health 200
check "GET /health names local mode" body_has health '"mode":"local"'

curl -s --max-time 10 -o "$OUT/models.body" -w '%{http_code}' "$BASE/v1/models" > "$OUT/models.status"
check "GET /v1/models is 200" status_is models 200

post chat /v1/chat/completions '{"model":"local","max_tokens":64,"messages":[{"role":"user","content":"Reply with the single word: ready"}]}'
check "chat completion is 200" status_is chat 200
check "chat completion has a choice" body_has chat '"finish_reason"'

post chat-stream /v1/chat/completions '{"model":"local","stream":true,"max_tokens":64,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Count from 1 to 5."}]}'
check "chat stream is 200" status_is chat-stream 200
check "chat stream ends with [DONE]" body_has chat-stream 'data: \[DONE\]'
check "chat stream reports usage" body_has chat-stream '"prompt_tokens"'

post chat-tool /v1/chat/completions "{\"model\":\"local\",\"max_tokens\":256,\"tools\":[$READ_TOOL_OPENAI],\"messages\":[{\"role\":\"user\",\"content\":\"Use the Read tool to read /tmp/example.txt. Call the tool; do not answer in text.\"}]}"
check "tool request is 200" status_is chat-tool 200
check "tool request returns a Read call" body_has chat-tool '"name":"Read"'
check "tool request finishes with tool_calls" body_has chat-tool '"finish_reason":"tool_calls"'

post messages /v1/messages '{"model":"local","max_tokens":64,"messages":[{"role":"user","content":"Reply with the single word: ready"}]}'
check "messages is 200" status_is messages 200
check "messages returns a message" body_has messages '"type":"message"'

post messages-stream /v1/messages "{\"model\":\"local\",\"max_tokens\":256,\"stream\":true,\"tools\":[$READ_TOOL_ANTHROPIC],\"messages\":[{\"role\":\"user\",\"content\":\"Use the Read tool to read /tmp/example.txt. Call the tool; do not answer in text.\"}]}"
check "messages stream is 200" status_is messages-stream 200
check "messages stream starts" body_has messages-stream 'event: message_start'
check "messages stream stops" body_has messages-stream 'event: message_stop'
check "messages stream carries a tool_use block" body_has messages-stream '"type":"tool_use"'

post count /v1/messages/count_tokens '{"model":"local","messages":[{"role":"user","content":"count these words"}]}'
check "count_tokens is 200" status_is count 200

# Two turns of one conversation: the second must reuse the first as its prefix.
post turn1 /v1/chat/completions '{"model":"local","max_tokens":32,"messages":[{"role":"system","content":"You are terse."},{"role":"user","content":"Name one primary colour."}]}'
check "turn one is 200" status_is turn1 200
post turn2 /v1/chat/completions '{"model":"local","max_tokens":32,"messages":[{"role":"system","content":"You are terse."},{"role":"user","content":"Name one primary colour."},{"role":"assistant","content":"Red."},{"role":"user","content":"Name another."}]}'
check "turn two is 200" status_is turn2 200
check "turn two reports cached prompt tokens" body_has turn2 '"cached_tokens"'

# Request guard.
curl -s --max-time 10 -o "$OUT/origin.body" -w '%{http_code}' -H 'origin: https://example.com' "$BASE/health" > "$OUT/origin.status"
check "a web page origin is refused (403)" status_is origin 403
curl -s --max-time 10 -o "$OUT/options.body" -w '%{http_code}' -X OPTIONS "$BASE/v1/chat/completions" > "$OUT/options.status"
check "OPTIONS is refused (403)" status_is options 403

# Shutdown.
check "server stops on SIGTERM within ${STOP_TIMEOUT_S}s (launched pid, state-file pid, port)" stop_server
SERVER_PID=""
sleep 1
if [[ -n "$(port_listeners)" ]]; then fail "nothing listens on the port after stop"; else pass "nothing listens on the port after stop"; fi
if alive "$STOP_STATE_PID"; then fail "state-file pid ${STOP_STATE_PID} exited"; else pass "state-file pid ${STOP_STATE_PID:-none} exited"; fi
if [[ -e "$STATE_DIR/local-server.json" ]]; then fail "state file removed after stop"; else pass "state file removed after stop"; fi

echo
echo "validate-local: results in $RESULTS"
if [[ "$FAILED" != "0" ]]; then
  echo "validate-local: FAILED"
  exit 1
fi
echo "validate-local: all checks passed"
