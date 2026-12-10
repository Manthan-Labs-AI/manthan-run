# OpenCode with manthan-run

OpenCode talks to the local server through its OpenAI-compatible provider package
(`@ai-sdk/openai-compatible`) and the Chat Completions route
(`POST /v1/chat/completions` on `http://127.0.0.1:11500/v1`).

## Tested setup

Validated on 7 Dec 2026 with release candidate 4, Qwen3.5 4B (`qwen3.5-4b`, Q4_K_M, context
65,536) on an M1 Pro Mac with 32 GB, offline (no network). In a fresh project folder OpenCode
completed a two-turn task (create a Python file, edit it, run it) and `opencode run` exited by
itself.

On the 0.1.0 release candidate (10 Dec 2026) Qwen3.5 9B passed again on llama.cpp and on MLX;
the [README](../../README.md#coding-clients) table shows which other models were re-run on it.
Earlier release candidates, validated on 8-9 Dec 2026 (same Mac, same task): Qwen3.5 9B (llama.cpp and MLX), Gemma 4
26B-A4B, gpt-oss 20B, Qwen3.6 35B-A3B (UD-IQ3_XXS build) and Inkling 2 Mini. With Inkling the task
outcome passed, but the model edited the file through the shell tool instead of the edit tool.
Replace `qwen3.5-4b` below with the model id you serve.

1. Start the server in one terminal:

   ```sh
   manthan serve qwen3.5-4b
   ```

2. Put this `opencode.json` in your project folder:

   ```json
   {
     "$schema": "https://opencode.ai/config.json",
     "provider": {
       "manthan-local": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "manthan-run (local)",
         "options": { "baseURL": "http://127.0.0.1:11500/v1", "apiKey": "local", "includeUsage": true },
         "models": { "qwen3.5-4b": { "name": "qwen3.5-4b" } }
       }
     },
     "model": "manthan-local/qwen3.5-4b"
   }
   ```

3. Run OpenCode in that folder. The recorded run used the non-interactive form:

   ```sh
   opencode run --auto --model manthan-local/qwen3.5-4b "<task>"
   ```

   `--auto` approves every tool call. Only use it in a folder you are prepared to have changed.

Notes:

- `apiKey` can be any non-empty string on loopback.
- `includeUsage` asks for the usage chunk at the end of a stream, so OpenCode can show token counts.
- To use another model, pull it, serve it, and change the model id in both places.

## What to expect

- Small models are weaker at tool use: wrong paths, malformed or repeated tool calls, and turns that
  describe a change instead of making it. A small model sometimes writes a file to an absolute path
  such as `/tmp` instead of the project folder (seen with Claude Code and Qwen3.5 4B). The runtime
  never rewrites a path the model asked for; check where files went. For agentic coding prefer a
  larger model from `manthan models` when your Mac has the memory.
- There is no server-side compaction. A conversation that fills the context gets a context-length
  error.
- See [../api-compatibility.md](../api-compatibility.md) for the route details and the full list of
  differences.
