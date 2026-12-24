# OpenCode with Manthan Run

OpenCode talks to the local server through its OpenAI-compatible provider package
(`@ai-sdk/openai-compatible`) and the Chat Completions route (`POST /v1/chat/completions` on
`http://127.0.0.1:11500/v1`). OpenCode is a separate tool: install it before you follow this page.

For your Manthan workspace's hosted models instead of a local one, see the
[cloud launcher](../launch.md). In this release `manthan launch opencode` uses Manthan Cloud only;
it does not start a local model.

## Setup

1. Start the server in one terminal:

   ```sh
   manthan serve qwen3.5-4b
   ```

   When the model is ready, `serve` prints the OpenCode provider block for the model it loaded:

   ```
   "provider": { "manthan-local": { "npm": "@ai-sdk/openai-compatible",
     "options": { "baseURL": "http://127.0.0.1:11500/v1", "apiKey": "local", "includeUsage": true },
     "models": { "qwen3.5-4b": {} } } }
   ```

2. Put a complete `opencode.json` in your project folder. Apart from the display `name`, this is the
   file the recorded runs used; if you already have an `opencode.json`, merge the `manthan-local` provider into it instead of
   overwriting other providers:

   ```json
   {
     "provider": {
       "manthan-local": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "Manthan Run (local)",
         "options": { "baseURL": "http://127.0.0.1:11500/v1", "apiKey": "local", "includeUsage": true },
         "models": { "qwen3.5-4b": { "name": "qwen3.5-4b" } }
       }
     },
     "model": "manthan-local/qwen3.5-4b"
   }
   ```

   The recorded file also had OpenCode's `$schema` line; add it if you want editor validation.

3. Run OpenCode in that folder, select the Manthan model (it is the default with the `model` line
   above) and try a small task in a disposable folder. The server terminal shows each request.

Notes:

- `apiKey` can be any non-empty string on loopback. With `serve --allow-remote` it must be the key
  in `<data folder>/local-api-key`; the printed block says so.
- `includeUsage` asks for the usage chunk at the end of a stream, so OpenCode can show token counts.
- To use another model, pull it, serve it, and change the model id in both places.

## Recorded runs

Every run below is a two-turn coding task in a fresh project folder (create a Python file, edit it,
run it), on one M1 Pro Mac with 32 GB, with a release-candidate build before 0.1.2. None was
recorded on the published 0.1.2 binary itself. Check your OpenCode version too: a newer release may
behave differently.

| Date (2026) | Build | Model (model build) | Result |
|---|---|---|---|
| 10 Dec | 0.1.0 release candidate | Qwen3.5 9B: Q4_K_M on llama.cpp, the pinned 4-bit MLX conversion on MLX (`--backend mlx`) | Passed on both backends |
| 10 Dec | 0.1.0 release candidate | gpt-oss 20B, Gemma 4 26B-A4B | Not re-run: other apps left too little free memory (API checks passed) |
| 8-9 Dec | earlier release candidates | Qwen3.5 9B (llama.cpp and MLX), Gemma 4 26B-A4B, gpt-oss 20B, Qwen3.6 35B-A3B (UD-IQ3_XXS build only) | Passed |
| 8-9 Dec | earlier release candidates | Inkling 2 Mini | Task outcome passed, but the model edited the file through the shell tool instead of the edit tool |
| 7 Dec | release candidate 4 | Qwen3.5 4B (Q4_K_M, context 65,536), offline | Passed; `opencode run` exited by itself |

The Qwen3.6 35B-A3B record covers its UD-IQ3_XXS build only. Other builds of that model, including
the one `manthan pull` may pick by default on your Mac, have no recorded run. The
[hardware and model guide](../hardware-and-models.md) shows the evidence level of each model.

The recorded runs used the non-interactive form:

```sh
opencode run --auto --model manthan-local/qwen3.5-4b "<task>"
```

`--auto` approves every tool call. Only use it in a folder you are prepared to have changed.

## What to expect

- Small models are weaker at tool use: wrong paths, malformed or repeated tool calls, and turns that
  describe a change instead of making it. A small model sometimes writes a file to an absolute path
  such as `/tmp` instead of the project folder (seen with Claude Code and Qwen3.5 4B). The runtime
  never rewrites a path the model asked for; check where files went. For agentic coding prefer a
  larger model from `manthan models` when your Mac has the memory.
- There is no server-side compaction. A conversation that fills the context gets a context-length
  error.
- OpenCode can make its own network requests independently of Manthan Run; for
  example, it downloads its model list when it starts.
- See [API compatibility](../../reference/api-compatibility.md) for the route details and the full
  list of differences.

## Troubleshooting

| You see | What to do |
|---|---|
| The Manthan model is not in OpenCode's list | `opencode.json` is not in the folder OpenCode was started in, or the provider block is not inside `"provider"`. Check the JSON is valid |
| Connection refused | `manthan serve` is not running, or runs on another port (`manthan ps` shows it). Use the `baseURL` it printed, ending in `/v1` |
| `503` while the server starts | The model is still loading. Wait for the ready line |
| A context-length error | The conversation is larger than the loaded context. Start a new session, or serve with a larger `--ctx` if the memory plan allows it |
| `401` | With `--allow-remote` the `apiKey` must be the key in `<data folder>/local-api-key` |
