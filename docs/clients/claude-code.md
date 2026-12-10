# Claude Code with manthan-run

Claude Code talks to the local server through its Anthropic Messages route
(`POST /v1/messages` on `http://127.0.0.1:11500`). No Anthropic account is used and nothing is sent
to Anthropic for the model turns.

## Tested setup

Validated on 7 Dec 2026 with release candidate 4, Qwen3.5 4B (`qwen3.5-4b`, Q4_K_M, context
65,536) on an M1 Pro Mac with 32 GB, offline (no network), Claude Code 2.1.337. In a fresh project
folder Claude Code completed a two-turn task (create a Python file, edit it, run it) and exited by
itself. On the second turn Claude Code reported about 56k cached input tokens: the prompt prefix
from the first turn was reused instead of being processed again.

On the 0.1.0 release candidate (10 Dec 2026) Qwen3.5 9B passed again on llama.cpp and on MLX;
the [README](../../README.md#coding-clients) table shows which other models were re-run on it.
Earlier release candidates, validated on 8-9 Dec 2026 (same Mac, same two-turn task, Claude Code reported 54k-75k cached
input tokens on the second turn): Qwen3.5 9B (llama.cpp, and MLX with `--backend mlx`), Gemma 4
26B-A4B, gpt-oss 20B and Qwen3.6 35B-A3B (UD-IQ3_XXS build). Replace `qwen3.5-4b` below with the
model id you serve. Inkling 2 Mini has not completed this check yet: its first turn did not finish
within the test's time limit, mainly because it processes long prompts slowly on this Mac.

1. Start the server in one terminal:

   ```sh
   manthan serve qwen3.5-4b
   ```

2. In another terminal, in your project folder:

   ```sh
   export ANTHROPIC_BASE_URL=http://127.0.0.1:11500
   export ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_API_KEY=""
   export ANTHROPIC_MODEL=qwen3.5-4b ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3.5-4b \
          ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3.5-4b ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.5-4b \
          ANTHROPIC_SMALL_FAST_MODEL=qwen3.5-4b
   export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
   claude
   ```

   The recorded run used the non-interactive form
   `claude -p "<task>" --dangerously-skip-permissions --max-turns 10` with the same variables.
   Only skip permission prompts in a folder you are prepared to have changed.

What the variables do:

| Variable | Why |
|---|---|
| `ANTHROPIC_BASE_URL` | Sends every model request to the local server |
| `ANTHROPIC_AUTH_TOKEN=local`, `ANTHROPIC_API_KEY=""` | Any token works on loopback; an empty API key stops Claude Code from looking for an Anthropic login |
| `ANTHROPIC_MODEL` and the `ANTHROPIC_DEFAULT_*_MODEL` / `ANTHROPIC_SMALL_FAST_MODEL` variables | Every model alias Claude Code uses (main, background, subagents) maps to the one loaded model |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` | Keeps request features the local route does not implement out of the requests |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` | Stops Claude Code's own non-essential network traffic, so the session stays local |

`manthan serve` prints the same block, with the model id and context it loaded, when it starts.
Claude Code prints a one-line `unrecognized_model` notice for a model id it does not know; it is
harmless.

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
- See [../api-compatibility.md](../api-compatibility.md) for the route details and the full list of
  differences.
