# Contributing performance research

Engine performance work is welcome. It is held to stricter rules than ordinary code, because a
speed result is easy to get wrong and hard to take back.

## Lossless only

A performance change must not change what the model computes.

- Same weights, same quantization, same number of active experts and layers, same sampling.
- No layer skipping, no early exit, no pruning, no lower precision that changes the output, as a
  default. A change of that kind is a separate, clearly named option with its measured quality
  cost, and it is never switched on silently.
- "Lossless" is shown, not asserted: see the correctness gate in
  [../benchmarks/METHODOLOGY.md](../benchmarks/METHODOLOGY.md). State whether you showed
  bit-identical output or numerical equivalence within a stated tolerance.

## The research log

Research is recorded in an append-only log, one file per line of work, written while the work
happens. This repository has no shared research folder: keep the log (for example `LOG.md`) with
your raw results, and attach both to the pull request (see "What to send").

Each entry has:

- the date,
- the question or hypothesis,
- hardware, model, quantization, context size, engine version and flags,
- the exact command,
- the path of the raw result file,
- which numbers are measured and which are estimated,
- what changed since the previous entry, and why.

Rules:

- **Append only.** An old entry is never rewritten to tidy up a failed run. A correction is a new
  entry that refers to the old one.
- **Negative results are kept.** A hypothesis that failed is as much a result as one that held. It
  saves the next person the same experiment.
- **Raw files are never deleted.** Logs, traces and result files of failed, aborted and partial
  runs stay.
- **Measured and estimated are separate.** An estimate is labelled as an estimate every time it
  appears.

A bad entry and a good one:

```text
Bad:  "decode was about 20 tok/s" with no command and no result file.

Good: 2026-01-15. Does batching the verify step reduce decode time at depth 4K?
      M-series laptop, 32 GB. <model> Q4_K_M, ctx 4096, llama-server <commit>, flags: ...
      Command: <exact command>
      Measured: decode 14.8 tok/s on repetition 0. Partial run, aborted (thermal limit).
      Raw: results/<file>.jsonl
      Changed since last entry: batch size 1 -> 4. Reason: ...
```

## Patch layout

- One patch per idea. A patch applies on its own to the upstream commit it names, or it names the
  patches it depends on.
- File name: `<upstream tag>-<short topic>.patch`, under `patches/llama.cpp/`.
- The head of the patch states: the upstream tag and commit it applies to, what it changes, why,
  and how it was validated (which gate, which result file).
- A patch that is useful upstream is also proposed upstream. Patches are offered under the MIT
  License for that reason, as well as under this project's licence.
- An experimental patch does not enter a shipped runtime. A runtime's patch list in
  `shared/llama-runtimes.ts` changes only when the patch has passed the correctness gate and shows
  a measured, reproducible gain under the benchmark protocol.

## Safety of the test machine

- Do not run a configuration whose memory footprint the machine cannot hold. Estimate first, then
  measure with a guard that stops the run.
- Let the machine cool between long runs, and record when a run was stopped for temperature.
- No other heavy load during a measurement.

## What to send

A pull request for performance work contains the patch, the log entries, the raw results, the
commands to rerun them, and the quality evidence. Without those it cannot be reviewed.
