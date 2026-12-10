## What this changes

<!-- One or two sentences. Link the issue it closes. -->

## Why

## How it was tested

<!-- Commands you ran and what they showed. A behaviour change needs a test that fails without it. -->

- [ ] `bun run typecheck`
- [ ] `bun test`
- [ ] `bun run scan`
- [ ] `bun run licenses` (when dependencies change)

## Checklist

- [ ] Every commit is signed off (`git commit -s`), as CONTRIBUTING.md requires.
- [ ] A model-specific fix is gated to that model, and a test asserts another model is unchanged.
- [ ] No output-faking workaround: nothing scans the model's answer to force a turn, fabricates a
      tool call or overrides the client's `tool_choice`.
- [ ] The prompt prefix stays append-only across the turns of a session.
- [ ] Performance work is lossless and follows docs/benchmarks/METHODOLOGY.md. Raw results and
      rerun commands are attached.
- [ ] No credentials, personal paths or internal host names.

<!-- Pull requests are imported into the source repository and replayed here with you as author
     in the next release. The pull request is then closed with a link to that commit. -->
