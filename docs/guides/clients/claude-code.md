# Claude Code with Manthan Run

Claude Code talks to the local server through its Anthropic Messages route (`POST /v1/messages` on
`http://127.0.0.1:11500`). No Anthropic account is used and the model turns are not sent to
Anthropic. Claude Code is a separate tool: install it before you follow this page.

For your Manthan workspace's hosted models instead of a local one, see the
[cloud launcher](../launch.md). In this release `manthan launch claude` uses Manthan Cloud only; it
does not start a local model.

## Setup

1. Start the server in one terminal:

   ```sh
   manthan serve qwen3.5-4b
   ```

   When the model is ready, `serve` prints a Claude Code block with the model id and the context it
   actually loaded. Use that block: it matches your server.

2. In another terminal, in your project folder, paste the printed block and start `claude`. For
   `qwen3.5-4b` loaded with a 65,536-token context it looks like this:

   ```sh
   unset CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX CLAUDE_CODE_USE_FOUNDRY CLAUDE_CODE_USE_MANTLE CLAUDE_CODE_USE_ANTHROPIC_AWS CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD
   export CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST=1
   export ANTHROPIC_BASE_URL=http://127.0.0.1:11500
   export ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_API_KEY=""
   export ANTHROPIC_MODEL=qwen3.5-4b ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3.5-4b ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3.5-4b \
          ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.5-4b ANTHROPIC_SMALL_FAST_MODEL=qwen3.5-4b
   export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_DISABLE_1M_CONTEXT=1 CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536
   claude
   ```

   Optionally also `export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, which stops Claude Code's
   own usage logs to Anthropic. The recorded runs below used it; `serve` does not print it.

3. Check the setup with Claude Code's `/status`, then try a small task in a disposable folder.
   Review tool calls and file changes before you allow larger tasks.

What the variables do:

| Variable | Why |
|---|---|
| `unset CLAUDE_CODE_USE_...`, `CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST=1` | Stop a cloud provider you set up earlier (Bedrock, Vertex and similar) from taking over. Without them, Claude Code sends requests to that provider and ignores the base URL. The first line covers your shell, the second your Claude Code settings files |
| `ANTHROPIC_BASE_URL` | Sends every model request to the local server |
| `ANTHROPIC_AUTH_TOKEN=local`, `ANTHROPIC_API_KEY=""` | Any token works on loopback; an empty API key stops Claude Code from looking for an Anthropic login. With `serve --allow-remote` the token must be the key in `<data folder>/local-api-key`, and the printed block says so |
| `ANTHROPIC_MODEL` and the `ANTHROPIC_DEFAULT_*_MODEL` / `ANTHROPIC_SMALL_FAST_MODEL` variables | Every model alias Claude Code uses (main, background, subagents) maps to the one loaded model |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` | Keeps request features the local route does not implement out of the requests |
| `CLAUDE_CODE_DISABLE_1M_CONTEXT=1` | Stops Claude Code from changing a saved `opus` model to `opus[1m]` in your own settings, which it does when `ANTHROPIC_DEFAULT_OPUS_MODEL` is set. The context size below is not affected |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | The context size the server loaded, so Claude Code plans its context use against the real limit. `serve` prints the value it chose; omitted when it has none |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` (optional) | Stops Claude Code's own usage logs to Anthropic (checked with 2.1.355). Claude Code's documentation says it also turns off error reports, auto-updates, release notes and `/feedback`; run `claude update` yourself |

Claude Code prints a one-line `unrecognized_model` notice for a model id it does not know; it is
harmless. The model requests stay on this Mac, but Claude Code can still use the network,
also with the setting above: it downloads its official plugin list when it starts, it sends a site's
name to Anthropic before it fetches a web page, and tools, plugins and MCP servers connect where they
need to. Manthan Run does not control client traffic.

## Recorded runs

Every run below is a two-turn coding task in a fresh project folder (create a Python file, edit it,
run it), on one M1 Pro Mac with 32 GB, with a release-candidate build before 0.1.2. None was
recorded on the published 0.1.2 binary itself. Treat them as evidence for those builds, not as a
promise for every model, build or Claude Code version.

| Date (2026) | Build | Model (model build) | Result |
|---|---|---|---|
| 10 Dec | 0.1.0 release candidate | Qwen3.5 9B: Q4_K_M on llama.cpp, the pinned 4-bit MLX conversion on MLX (`--backend mlx`) | Passed on both backends; prompt cache reused on turn 2 |
| 10 Dec | 0.1.0 release candidate | gpt-oss 20B | First turn passed; the second turn did not run because other apps left too little free memory |
| 8-9 Dec | earlier release candidates | Qwen3.5 9B (llama.cpp and MLX), Gemma 4 26B-A4B, gpt-oss 20B, Qwen3.6 35B-A3B (UD-IQ3_XXS build only) | Passed; Claude Code reported 54k-75k cached input tokens on turn 2 |
| 8-9 Dec | earlier release candidates | Inkling 2 Mini | Did not pass: the first turn did not finish within the test's time limit, mainly because it processes long prompts slowly on this Mac |
| 7 Dec | release candidate 4 | Qwen3.5 4B (Q4_K_M, context 65,536), offline, Claude Code 2.1.337 | Passed and exited by itself; about 56k cached input tokens on turn 2 |

The Qwen3.6 35B-A3B record covers its UD-IQ3_XXS build only. Other builds of that model, including
the one `manthan pull` may pick by default on your Mac, have no recorded run. The
[hardware and model guide](../hardware-and-models.md) shows the evidence level of each model.

The recorded runs used the non-interactive form
`claude -p "<task>" --dangerously-skip-permissions --max-turns 10` with the same variables. Only
skip permission prompts in a folder you are prepared to have changed.

## What to expect

- Small models are weaker at tool use: expect more malformed or repeated tool calls, and turns
  where the model describes a change instead of making it. With Qwen3.5 4B the model sometimes
  wrote a file to an absolute path such as `/tmp` instead of the project folder. The runtime never
  rewrites a path the model asked for; check where files went. For agentic coding prefer a larger
  model from `manthan models` when your Mac has the memory.
- There is no server-side compaction. When the conversation fills the context the server answers
  with a context-length error, and Claude Code compacts.
- Web search and other Anthropic server tools are not available. Claude Code's permission
  classifier requests are answered by the local model.
- See [API compatibility](../../reference/api-compatibility.md) for the route details and the full
  list of differences.

## Troubleshooting

| You see | What to do |
|---|---|
| Claude Code asks you to log in | `ANTHROPIC_API_KEY=""` and `ANTHROPIC_AUTH_TOKEN` are not set in this terminal. Paste the block again in the terminal that starts `claude` |
| Connection refused | `manthan serve` is not running, or runs on another port (`manthan ps` shows it). Use the base URL it printed |
| `503` while the server starts | The model is still loading. Wait for the ready line |
| A context-length error | The conversation is larger than the loaded context. Let Claude Code compact, or serve with a larger `--ctx` if the memory plan allows it |
| `401` or `403` | With `--allow-remote` the token must be the key in `<data folder>/local-api-key`. A `Host` or `Origin` that does not name this server is refused (see API compatibility) |
