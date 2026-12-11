# API compatibility

In local mode (`manthan serve`, or `manthan run` when the saved mode is local) the runtime serves
one loaded model over HTTP on this machine. This page lists the routes, what each accepts, and
where the local server differs from the OpenAI and Anthropic APIs of the same shape.

The routes below are covered by automated tests that run the real command-line tool against a
stand-in engine. Both coding-client routes also have recorded end-to-end runs with real models on
release-candidate builds before 0.1.2, most recently Qwen3.5 9B on 10 Dec 2026 (see "Clients").

## Where it listens

- `http://127.0.0.1:11500` by default. `--port` changes the port.
- Loopback only. A request whose `Host` header does not name this server is refused (403), which
  stops DNS rebinding.
- A request that carries an `Origin` header, or `Sec-Fetch-Site: cross-site`, is refused (403)
  unless the origin was allowed with `--cors-origin`. `OPTIONS` is always refused, so a browser
  preflight never succeeds; see "Browser pages".
- `POST` bodies must be `application/json` (415 otherwise) and at most 16 MiB (413).
- No API key is needed on loopback; an `Authorization` or `x-api-key` header is not checked.
  With `--allow-remote` every request must carry the key stored in
  `local-api-key` in the data folder (`~/.manthan/local-api-key`, or `~/.infer-pool/local-api-key` on older installs) (created on first use, readable by the owner only) as
  `Authorization: Bearer <key>` or `x-api-key: <key>`. A host other than loopback (`--host`) is
  refused unless `--allow-remote` is given.
- There is no TLS. Put a TLS proxy in front of the server before using `--allow-remote` on a
  network you do not control.

## Routes

| Route | Shape | Notes |
|---|---|---|
| `GET /health` | `{ok, mode:"local", model, ready, ctx, slots:{total, active, queued}}` | No job is started |
| `GET /api/hello`, `HEAD /api/hello` | `{ok:true}` | Reachability probe some clients send |
| `GET /v1/models` | OpenAI model list | One entry: the loaded model |
| `POST /v1/chat/completions` | OpenAI Chat Completions | Streaming (SSE) and non-streaming |
| `POST /v1/messages` | Anthropic Messages | Streaming (SSE) and non-streaming |
| `POST /v1/messages/count_tokens` | Anthropic token count | An estimate; no job is started |

Any other path answers 404.

### One model

The server has one model loaded. The `model` field of a request is accepted whatever it says, and
the response reports the id of the loaded model. Requests are not routed anywhere else.

### `POST /v1/chat/completions`

Used: `messages`, `tools`, `tool_choice`, `parallel_tool_calls`, `temperature`, `max_tokens` (or
`max_completion_tokens`), `stop`, `stream`, `stream_options.include_usage`, `response_format`,
`reasoning_effort` (also `reasoning.effort`). Other fields are ignored.

- Streaming sends a role chunk, then content deltas, then a chunk with `finish_reason`, then
  `data: [DONE]`. With `stream_options.include_usage` a usage chunk is included.
- Tool calls arrive as `tool_calls` deltas with `finish_reason: "tool_calls"`.
- Reasoning text arrives as `reasoning_content`, before the answer.
- While a request waits or the model is silent, the stream carries an SSE comment line
  (`: keep-alive`) about every 15 seconds.

Not provided: more than one choice per request (`n`), `logprobs`, audio and image output, the
Responses API, the Assistants API, embeddings, and file or batch endpoints.

### `POST /v1/messages`

Streaming sends `message_start`, then content blocks one at a time in index order
(`content_block_start`, `content_block_delta`, `content_block_stop`), then `message_delta` with
the `stop_reason`, then `message_stop`. Reasoning is a `thinking` block; a tool call is a
`tool_use` block filled by `input_json_delta`. `ping` events are sent while the model is silent.
The `anthropic-version` and `anthropic-beta` headers are accepted and not interpreted.

Not provided: server tools (web search, code execution and similar), the Batches and Files APIs,
and citations. The engine's own prompt cache is always used; there is no per-request cache
control.

## Limits and errors

| Case | Answer |
|---|---|
| The prompt does not fit the context | 400 context-length error. Nothing is trimmed or summarized on the server; the client compacts |
| All slots busy and the queue (16 requests) full | 429 with `Retry-After: 5` |
| The model is still loading | 503 with `Retry-After` |
| The client disconnects | The job is cancelled and its slot freed |
| The engine fails | 500 |

Requests beyond the number of parallel slots wait in order. A second request never cancels the
first.

## Prompt cache

Consecutive requests of one conversation reach the engine as an append of the previous prompt, so
the engine reuses its cached prefix. A client that changes earlier messages between turns loses
that reuse and pays a full prompt evaluation.

## Clients

Settings are printed when the server starts.

| Client | Route | Tested setup |
|---|---|---|
| Claude Code | `POST /v1/messages` | [Claude Code guide](../guides/clients/claude-code.md) |
| OpenCode (`@ai-sdk/openai-compatible`) | `POST /v1/chat/completions` | [OpenCode guide](../guides/clients/opencode.md) |

Both have recorded two-turn coding runs (file creation, command execution, verification of the
resulting program) with several models on release-candidate builds; the client pages list each
run. Small models are weaker at tool use; see the client pages.

Any other OpenAI-compatible client: base URL `http://127.0.0.1:11500/v1`, any non-empty API key.
It is expected to work but has not been tested.

`scripts/validate-local.sh` loads a real model and calls every local route (see
[build from source](../build.md#check-it-with-a-real-model)).

## What the local server does not add

The local server passes requests to the engine and returns what the model produced. It adds no
agent reliability layer of its own. With small models you will more often see malformed or repeated
tool calls, a model that describes an action instead of calling the tool, and loops; nothing on the
server interrupts them. There is no server-side conversation compaction: when the context fills,
the request fails with a context-length error and your client compacts. Web search and other server
tools are not available. Claude Code's permission classifier requests are answered by the local
model.

In detail:

- Reasoning effort is used as the client sends it; no per-client default is applied when a client
  sends none.
- `response_format` is passed to the engine as received, without further validation (on MLX it is
  not enforced at all, see [backends](../concepts/backends.md)).
- `tool_choice` is passed through as received, including in Claude Code's plan mode.
- A file write whose arguments were cut off by the output limit reaches the client as a tool call
  with incomplete input, which the client rejects.
- A client that stays connected but stops reading its stream is not detected; only a disconnect
  cancels the job.

## Browser pages

`--cors-origin <origin>` lets a page at that origin make simple requests (`GET /health`,
`GET /v1/models`); the response carries `Access-Control-Allow-Origin` for that origin only.
A JSON `POST` from a browser needs a preflight, and the server refuses `OPTIONS`, so a web page
cannot call the completion routes today. Call the server from a program instead.

## Not part of the local server

- Accounts, API keys issued by a service, usage metering.
- Any request to a Manthan service. Local mode makes none. Its only outbound traffic is the model
  download from Hugging Face (`manthan pull`, or the first `manthan serve` of a model) and, with
  `--backend mlx`, the one-time MLX runtime download ([backends](../concepts/backends.md)).
  `--offline` turns off both. The full list is in
  [architecture](../concepts/architecture.md#network-destinations).
