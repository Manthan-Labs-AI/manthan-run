# Contributing

Thank you for taking the time to contribute to Manthan Run. Please read this page before you open a
pull request. Questions, ideas and setups you want to share belong in
[Discussions](https://github.com/Manthan-Labs-AI/manthan-run/discussions); reproducible bugs and
model requests in [issues](https://github.com/Manthan-Labs-AI/manthan-run/issues/new/choose).

## How changes land

This repository is published from a private source repository. Each release is one snapshot
commit made by an automated publisher. Because of that, the merge button is not used here.

1. Open an issue first for anything larger than a small fix, so the direction can be agreed.
2. Open a pull request against `main`. Public CI runs on it.
3. A maintainer reviews it here.
4. An accepted pull request is applied to the source repository as it is (same changes, every
   commit signed off), with a `Co-authored-by:` line for each author of the pull request.
5. The next automated publication carries it here: right away for a documentation change, with
   the next release for anything that changes the binary. The publisher commit names you with
   `Co-authored-by:`, and the publisher comments on your pull request with that commit and
   closes it.

Changes to files the publisher generates (`package.json`, the notices, the SBOM, the export
manifest, the hardware and model guide) are made at their source instead; the review says
where.

## Developer Certificate of Origin

Every commit must be signed off:

```sh
git commit -s -m "Describe the change"
```

The sign-off certifies the [Developer Certificate of Origin](https://developercertificate.org/):
you wrote the change, or you have the right to submit it under the licence of this project
(Apache License 2.0; MIT as well for changes under `patches/llama.cpp/`). CI rejects a commit
without a `Signed-off-by:` line.

## Before you open a pull request

```sh
bun install --frozen-lockfile
bun run typecheck      # zero TypeScript errors
bun test               # every test passes; no network, no database, no model needed
bun run scan           # secret, identity, endpoint, private-code and build-metadata scanners
bun run licenses       # dependency licence audit
```

CI runs the same commands on every pull request and fails on any finding. A change that adds
behaviour comes with a test that fails without the change. A change to the MLX server
(`apps/agent/mlx/`) also runs its Python contract tests, which CI does not run yet:

```sh
cd apps/agent/mlx && python3 -m unittest test_manthan_mlx_contract
```

A change to the local API server also keeps `scripts/validate-local.sh` passing against a real
model (it needs the GPU, so it is run by hand, see
[build from source](docs/build.md#check-it-with-a-real-model)).

## Rules

These are the rules the maintainers hold themselves to. Pull requests are reviewed against them.

1. **Model-specific fixes stay gated.** A fix found on one model must not change the engine
   arguments, the request body or the message shape of another model. Put it behind a predicate
   for that model in `apps/agent/src/capabilities.ts` or in that model's preset, state the upstream
   reason next to the gate, and add a test that asserts one other model is unchanged.
2. **No hacks that fake model output.** Do not scan the model's answer for phrases in order to
   force another turn, do not fabricate or substitute a tool call, do not rewrite a path the model
   asked for, and do not override the client's `tool_choice`. If the model got it wrong, pass the
   error back and let the client and the model correct it.
3. **The prompt prefix is the cache.** Across the requests of one session the model-facing
   messages only grow at the end. Do not edit an earlier message, the system prompt or the
   template inputs between turns. A lost prefix turns a sub-second request into a full prefill.
4. **Lossless-only performance work.** A speed change must not change what the model computes:
   same weights, same quantization, same sampling. Anything that trades quality for speed is a
   separate, clearly labelled option and never the default. See
   [docs/research/CONTRIBUTING-RESEARCH.md](docs/research/CONTRIBUTING-RESEARCH.md).
5. **No performance claim without the protocol.** Numbers in a pull request, a document or a
   release note follow [docs/benchmarks/METHODOLOGY.md](docs/benchmarks/METHODOLOGY.md).
6. **No checks bypassed.** No `@ts-ignore`, no `any` to silence a type, no skipped test, no
   weakened assertion, no retry added to hide a flake.
7. **No private data.** No credentials, no personal paths or names, no internal host names. The
   scanners in `oss/scan/` run in CI and fail the build on any of them.
8. **Local mode must never contact a Manthan service.** The cloud endpoint belongs in one
   module, `apps/agent/src/connect/defaults.ts`, and only connected mode may import it. The
   endpoint scanner fails the build when that host appears anywhere else.

## Adding a model

A Mac model needs an entry in `shared/mac-catalog.ts`: pinned GGUF builds (repository, revision,
file, size, SHA-256), the model's licence, and a plan per memory size. Record a run before you
mark it as tested on a Mac, and say which build, which model build and which Mac the run used. Use the "Model request" issue form if you want a model added and
cannot do this yourself.

## Changing the engine

llama.cpp is not vendored. The runtime is built from a pinned upstream tag plus the patches in
`patches/llama.cpp/`. A patch that is useful upstream should also be proposed upstream. Each
patch names the upstream tag and commit it applies to.

## Conduct and security

- The [code of conduct](.github/CODE_OF_CONDUCT.md) applies to all project spaces.
- Report vulnerabilities privately, as described in the [security policy](.github/SECURITY.md).
- How the project is run: [governance](.github/GOVERNANCE.md).
