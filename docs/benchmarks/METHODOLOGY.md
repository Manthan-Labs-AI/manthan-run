# Benchmark methodology

This is the protocol every published performance number of this project must follow. No results
are published yet. A number that did not come out of this protocol is not quoted in this
repository, in release notes or anywhere else under the project's name.

## Principles

1. The objective is the truth, favourable or not.
2. Nothing is rounded up. 1.8x is reported as 1.8x, not "about 2x".
3. Unfavourable results are reported next to favourable ones. Workloads are not dropped because
   the result is poor.
4. No per-prompt selection after the fact. Each configuration is frozen before the final run.
5. A crash, an unsupported configuration or a failed run is reported as such. It is never counted
   as a win for the other side.
6. Measured values and estimates are kept apart and labelled.

## What every result must disclose

**Hardware and system**

- Machine model, chip, CPU and GPU core counts, unified memory.
- Operating system version.
- Power source and power mode. Runs on battery and runs on mains power are not mixed.
- Other load on the machine. No builds and no background jobs during a run.

**Software**

- Engine name, version, upstream tag and commit, and the hash of the binary.
- For this project: the runtime id and the patch list from `shared/llama-runtimes.ts`.
- The backend actually used, confirmed from the engine's own log, not assumed from a flag.

**Model**

- Model repository and pinned revision.
- File name, quantization and SHA-256 of the weights.
- When two engines cannot run the same file, the difference is stated in every row it affects.

**Configuration**

- Every flag and setting that differs from the engine's default, and the defaults that matter:
  context allocated, context occupied, key-value cache precision, GPU offload, batch sizes,
  threads, concurrency, sampling settings, output limit, speculative decoding settings.
- The exact command line or request for every run.

## Measurements

- **Decode speed**: generated tokens per second, from the first generated token to the last.
  `(tokens - 1) / (time of last token - time of first token)`.
- **Prefill speed**: prompt tokens per second. Reported separately, never mixed into decode.
- **Time to first token** and **end-to-end latency**.
- **Memory**: peak resident memory, GPU memory where the system reports it, swap used.
- **Context**: the context size the configuration supports on that machine.
- **Throughput under concurrency**, when concurrency is part of the comparison.
- For speculative decoding: draft acceptance rate and committed tokens per verification round.
- **Stability**: errors, aborted runs.

Two measurement paths exist and are never mixed in one table:

| Path | Tool | Use |
|---|---|---|
| Engine bench | the engine's own benchmark tool and timers, no server | comparing builds of the same engine |
| Cross-engine | one client script against each engine's server, streaming | comparing different engines |

Where an engine reports its own timings, they are recorded next to the client's timings.

## Run rules

- **Repetitions**: at least three sustained runs per primary cell. Report mean, median, minimum,
  maximum and standard deviation.
- **Length**: target 1,024 generated tokens per run. Record the number actually generated and
  whether the run ended early. A short run is marked and repeated, not silently averaged.
- **Warm and cold**: state for each cell whether the model was already loaded and whether a prompt
  cache was available. Cold runs and warm runs are separate cells.
- **Context depth**: measure at an empty context and at filled contexts (for example 4K, 16K,
  32K tokens, and larger where the machine can hold it safely). The prompt for a depth is fixed,
  and its token count is verified per engine.
- **Interleaving**: alternate the competitors (A, B, A, B) instead of running all of one and then
  all of the other, so that drift in temperature and system state affects both alike.
- **Fresh prompts**: final prompts were not used while tuning. No contamination from repeated
  prompts, n-gram caches or earlier responses.
- **Workloads**: general chat, new code, code edit, reasoning, tool calling, long-context coding
  and multi-turn sessions. Results are reported per workload as well as in aggregate.
- **Screening**: short runs may be used to find each competitor's strongest configuration. Only
  the long runs count as results.
- **Safety**: memory and temperature limits of the machine are respected. A run that would exceed
  them is not attempted, and that is reported.

## Correctness and quality gate

A speed number is published only together with its quality evidence. Unchanged weights alone
prove nothing.

- Token-level comparison against the reference configuration on the same inputs: divergence of
  the output distributions (KL divergence), top-1 agreement, perplexity.
- Greedy decoding: identical output where the change is meant to be exact.
- Task-level checks: coding tasks with executable tests, reasoning tasks with known answers,
  tool-calling correctness, long-context retrieval, and correctness of stochastic sampling.
- Numerical equivalence and bit-identical execution are different claims. Say which one was shown.
- A change that alters the model's output distribution is not described as having no quality
  loss unless task-level validation supports that, and the measured divergence is published.

## Three comparisons

Every comparison against another runtime is reported three ways. They answer different questions
and are never merged.

**A. Out of the box.** The default experience of each runtime as a user would get it. No manual
tuning of either side.

**B. Strict apples-to-apples.** Same machine, same weights (by SHA-256), same quantization, same
key-value cache precision, same context allocated and occupied, same rendered prompt and input
token ids, same sampling, same output limit, same GPU offload, same concurrency, same prompt-cache
conditions. First with speculative decoding off on both sides, then with equivalent speculative
configurations where both support them. Where identical weights or settings are impossible, the
difference is documented and the comparison is not called strict.

**C. Strongest against strongest.** The fastest validated configuration of this runtime against
the fastest working, supported configuration of each competitor, including the competitor's own
model formats and speculative options. A default is not assumed to be the fastest.

## Ablations

When a result depends on several changes, each contribution is measured separately: upstream
improvements, configuration, cache precision, speculative decoding, kernel changes and any other
original change. The baseline is the exact upstream commit the patches apply to.

## What is kept and published

- Raw outputs and logs of every run, including failed, aborted and unfavourable ones.
- A machine-readable manifest per run: hardware, versions, hashes, configuration, command.
- The script that reruns the benchmark from those manifests.
- The full result matrix, not only the summary.

A result that cannot be rerun from what is published is not a result of this project.

## Reporting checklist

A report answers each of these explicitly:

1. Is this runtime faster out of the box?
2. Is it faster than the unmodified engine under identical conditions?
3. Is it faster than the competitor's strongest supported configuration?
4. Is it faster without speculative decoding?
5. Is it faster without measurable loss of output quality?
6. Which workloads are slower, and by how much?
7. What failed or was unsupported, on either side?
