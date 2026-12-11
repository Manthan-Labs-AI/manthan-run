# Hardware and models

Generated from `shared/mac-catalog.ts` when the repository is published. Do not edit by hand.

## Supported hardware

- Apple Silicon Macs (M1 or later, arm64) running macOS 14 or later. Intel Macs are not supported.
- The engine is llama.cpp with Metal. Models are GGUF files.
- Linux, Windows and GPU servers: not supported in this release.

## How a model is chosen for a Mac

Each model has one or more pinned GGUF builds. For the unified memory of the Mac, the catalog
plans which build to load and how much context to configure.

## Models

Weights are not part of this repository or of any release. They are downloaded from the model
host at a pinned revision and checked against a pinned SHA-256. Each model has its own licence.
Read it before you download. "Smallest Mac" is the smallest unified-memory size the catalog
plans a build for.

| Model | Developer | Licence | Smallest Mac | Native context | Tools | Reasoning | Evidence |
|---|---|---|---|---|---|---|---|
| Qwen3 Coder 30B-A3B (`qwen3-coder-30b-a3b`) | Alibaba Qwen | Apache-2.0 | 24 GB | 256K | yes | no | Run recorded on a Mac |
| Qwen3.6 35B-A3B (`qwen3.6-35b-a3b`) | Alibaba Qwen | Apache-2.0 | 24 GB | 256K | yes | no | Static checks only |
| North Mini Code 1.0 (`north-mini-code-1.0`) | Cohere | Apache-2.0 | 24 GB | 128K | yes | no | Run recorded on a Mac |
| Mellum 2.1 12B Thinking (`mellum2.1-12b-thinking`) | JetBrains | Apache-2.0 | 16 GB | 128K | yes | yes | Static checks only |
| Gemma 4 26B-A4B (`gemma-4-26b-a4b`) | Google | Apache-2.0 | 24 GB | 256K | yes | yes | Run recorded on a Mac |
| Qwen3.5 2B (`qwen3.5-2b`) | Alibaba Qwen | Apache-2.0 | 8 GB | 256K | yes | no | Run recorded on a Mac |
| Qwen3.5 4B (`qwen3.5-4b`) | Alibaba Qwen | Apache-2.0 | 8 GB | 256K | yes | no | Run recorded on a Mac |
| Qwen3.5 9B (`qwen3.5-9b`) | Alibaba Qwen | Apache-2.0 | 16 GB | 256K | yes | no | Run recorded on a Mac |
| gpt-oss 20B (`gpt-oss-20b`) | OpenAI | Apache-2.0 | 24 GB | 128K | yes | yes | Run recorded on a Mac |
| Gemma 4 E4B (`gemma-4-e4b`) | Google | Apache-2.0 | 16 GB | 128K | yes | yes | Static checks only |
| Gemma 4 12B (`gemma-4-12b`) | Google | Apache-2.0 | 16 GB | 256K | yes | yes | Static checks only |
| Qwen3.8 27B (`qwen3.8-27b`) | Alibaba Qwen | Apache-2.0 | 48 GB | 256K | yes | no | Not yet run on a Mac |
| GLM-4.7 Flash (`glm-4.7-flash`) | Z.ai | MIT | 24 GB | 198K | yes | no | Run recorded on a Mac |
| Laguna XS 2.1 (`laguna-xs-2.1`) | Poolside | OpenMDW-1.1 | 32 GB | 128K | yes | yes | Run recorded on a Mac |
| Qwen3 Coder Next (`qwen3-coder-next`) | Alibaba Qwen | Apache-2.0 | 48 GB | 256K | yes | no | Static checks only |
| Gemma 4 31B (`gemma-4-31b`) | Google | Apache-2.0 | 48 GB | 256K | yes | yes | Static checks only |
| Ministral 3 14B (`ministral-3-14b`) | Mistral AI | Apache-2.0 | 18 GB | 256K | yes | no | Run recorded on a Mac |
| Nemotron Cascade 2 (`nemotron-cascade-2`) | NVIDIA | NVIDIA Open Model License | 32 GB | 256K | yes | yes | Run recorded on a Mac |
| Inkling 2 Mini (`inkling-2-mini`) | Thinking Machines | Apache-2.0 | 24 GB | 1024K | yes | yes | Run recorded on a Mac |

Evidence levels: "Run recorded on a Mac" means a llama.cpp run of the model on Apple Silicon is
on record. "Static checks only" means the file, checksum, chat template and parser were checked
without a run. "Not yet run on a Mac" means the recipe exists and nothing more.

## Licence notes

- gpt-oss 20B: Apache 2.0 plus the OpenAI gpt-oss usage policy.
- Nemotron Cascade 2: NVIDIA Open Model License (commercial use allowed; attribution and terms apply).

## Build and context per memory size

The build `pull` and `serve` take by default and the context window (in tokens) the catalog plans for each unified-memory size. A build the memory plan says a size cannot run is never the default: the largest smaller build that fits is used, and its context is set by the memory plan when it starts. A dash means the model is not offered for that size.

| Model | 8 GB | 16 GB | 18 GB | 24 GB | 32 GB | 36 GB | 48 GB | 64 GB |
|---|---|---|---|---|---|---|---|---|
| Qwen3 Coder 30B-A3B | - | - | - | UD-IQ3_XXS, 64K | UD-IQ3_XXS, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Qwen3.6 35B-A3B | - | - | - | UD-IQ3_XXS, set at start | UD-IQ4_XS, set at start | Q4_K_M, set at start | UD-Q6_K, 64K | Q8_0, 128K |
| North Mini Code 1.0 | - | - | - | UD-IQ3_S, 64K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Mellum 2.1 12B Thinking | - | Q4_K_M, 32K | Q4_K_M, 32K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Gemma 4 26B-A4B | - | - | - | QAT Q4_0, 64K | QAT Q4_0, 64K | QAT Q4_0, 64K | QAT Q4_0, 128K | QAT Q4_0, 128K |
| Qwen3.5 2B | Q4_K_M, 8K | Q4_K_M, 32K | Q4_K_M, 32K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Qwen3.5 4B | Q4_K_M, 8K | Q4_K_M, 32K | Q4_K_M, 32K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Qwen3.5 9B | - | Q4_K_M, 32K | Q4_K_M, 32K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| gpt-oss 20B | - | - | - | MXFP4, 64K | MXFP4, 64K | MXFP4, 64K | MXFP4, 128K | MXFP4, 128K |
| Gemma 4 E4B | - | QAT Q4_0, 32K | QAT Q4_0, 32K | QAT Q4_0, 64K | QAT Q4_0, 64K | QAT Q4_0, 64K | QAT Q4_0, 128K | QAT Q4_0, 128K |
| Gemma 4 12B | - | QAT Q4_0, 32K | QAT Q4_0, 32K | QAT Q4_0, 64K | QAT Q4_0, 64K | QAT Q4_0, 64K | QAT Q4_0, 128K | QAT Q4_0, 128K |
| Qwen3.8 27B | - | - | - | - | - | - | Q4_K_M, 128K | Q4_K_M, 128K |
| GLM-4.7 Flash | - | - | - | UD-IQ3_XXS, 64K | UD-IQ3_XXS, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Laguna XS 2.1 | - | - | - | - | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Qwen3 Coder Next | - | - | - | - | - | - | UD-Q3_K_XL, 32K | UD-Q3_K_XL, 128K |
| Gemma 4 31B | - | - | - | - | - | - | QAT Q4_0, 128K | QAT Q4_0, 128K |
| Ministral 3 14B | - | - | Q4_K_M, 32K | Q4_K_M, 32K | Q4_K_M, 64K | Q4_K_M, 64K | Q4_K_M, 128K | Q4_K_M, 128K |
| Nemotron Cascade 2 | - | - | - | - | Q4_K_S, 64K | Q4_K_S, 64K | Q4_K_S, 128K | Q4_K_S, 128K |
| Inkling 2 Mini | - | - | - | UD-Q4_K_M, 32K | UD-Q4_K_M, 64K | UD-Q4_K_M, 64K | UD-Q4_K_M, 128K | UD-Q4_K_M, 128K |

## Pinned builds

| Model | Quantization | Repository | Revision | File | Size |
|---|---|---|---|---|---|
| Qwen3 Coder 30B-A3B | UD-IQ3_XXS | unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF | `b17cb02dd882` | Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf | 12.8 GB |
| Qwen3 Coder 30B-A3B | Q4_K_M | unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF | `b17cb02dd882` | Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf | 18.6 GB |
| Qwen3.6 35B-A3B | UD-IQ3_XXS | unsloth/Qwen3.6-35B-A3B-GGUF | `a483e9e6cbd5` | Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf | 13.2 GB |
| Qwen3.6 35B-A3B | UD-Q3_K_M | unsloth/Qwen3.6-35B-A3B-GGUF | `a483e9e6cbd5` | Qwen3.6-35B-A3B-UD-Q3_K_M.gguf | 16.6 GB |
| Qwen3.6 35B-A3B | UD-IQ4_XS | unsloth/Qwen3.6-35B-A3B-GGUF | `a483e9e6cbd5` | Qwen3.6-35B-A3B-UD-IQ4_XS.gguf | 17.7 GB |
| Qwen3.6 35B-A3B | Q4_K_M | bartowski/Qwen_Qwen3.6-35B-A3B-GGUF | `5c2410d71524` | Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf | 22.3 GB |
| Qwen3.6 35B-A3B | UD-Q5_K_M | unsloth/Qwen3.6-35B-A3B-GGUF | `a483e9e6cbd5` | Qwen3.6-35B-A3B-UD-Q5_K_M.gguf | 26.5 GB |
| Qwen3.6 35B-A3B | UD-Q6_K | unsloth/Qwen3.6-35B-A3B-GGUF | `a483e9e6cbd5` | Qwen3.6-35B-A3B-UD-Q6_K.gguf | 29.3 GB |
| Qwen3.6 35B-A3B | Q8_0 | unsloth/Qwen3.6-35B-A3B-GGUF | `a483e9e6cbd5` | Qwen3.6-35B-A3B-Q8_0.gguf | 36.9 GB |
| North Mini Code 1.0 | UD-IQ3_S | unsloth/North-Mini-Code-1.0-GGUF | `e306bb4bf0df` | North-Mini-Code-1.0-UD-IQ3_S.gguf | 12.8 GB |
| North Mini Code 1.0 | Q4_K_M | bartowski/North-Mini-Code-1.0-GGUF | `6ff656300217` | North-Mini-Code-1.0-Q4_K_M.gguf | 18.7 GB |
| Mellum 2.1 12B Thinking | Q4_K_M | JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF | `42f68c5f5397` | Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf | 8.1 GB |
| Gemma 4 26B-A4B | QAT Q4_0 | google/gemma-4-26B-A4B-it-qat-q4_0-gguf | `d1c082be9cf3` | gemma-4-26B_q4_0-it.gguf | 14.4 GB |
| Qwen3.5 2B | Q4_K_M | bartowski/Qwen_Qwen3.5-2B-GGUF | `7d26695454df` | Qwen_Qwen3.5-2B-Q4_K_M.gguf | 1.4 GB |
| Qwen3.5 4B | Q4_K_M | jc-builds/Qwen3.5-4B-Q4_K_M-GGUF | `816bbda2c1aa` | Qwen3.5-4B-Q4_K_M.gguf | 2.7 GB |
| Qwen3.5 9B | Q4_K_M | unsloth/Qwen3.5-9B-GGUF | `3885219b6810` | Qwen3.5-9B-Q4_K_M.gguf | 5.7 GB |
| gpt-oss 20B | MXFP4 | ggml-org/gpt-oss-20b-GGUF | `41e8a94d15d6` | gpt-oss-20b-MXFP4.gguf | 12.1 GB |
| Gemma 4 E4B | QAT Q4_0 | google/gemma-4-E4B-it-qat-q4_0-gguf | `4b4a2c1d584b` | gemma-4-E4B_q4_0-it.gguf | 5.2 GB |
| Gemma 4 12B | QAT Q4_0 | google/gemma-4-12B-it-qat-q4_0-gguf | `29d097773436` | gemma-4-12b-it-qat-q4_0.gguf | 7.0 GB |
| Qwen3.8 27B | Q4_K_M | bartowski/Qwen3.8-27B-GGUF | `87410e7b9a5c` | Qwen3.8-27B-Q4_K_M.gguf | 17.4 GB |
| GLM-4.7 Flash | UD-IQ3_XXS | unsloth/GLM-4.7-Flash-GGUF | `0d32489ecb9d` | GLM-4.7-Flash-UD-IQ3_XXS.gguf | 12.9 GB |
| GLM-4.7 Flash | Q4_K_M | unsloth/GLM-4.7-Flash-GGUF | `0d32489ecb9d` | GLM-4.7-Flash-Q4_K_M.gguf | 18.3 GB |
| Laguna XS 2.1 | Q4_K_M | poolside/Laguna-XS-2.1-GGUF | `1a37c0a5fb8c` | Laguna-XS-2.1-Q4_K_M.gguf | 20.3 GB |
| Qwen3 Coder Next | UD-Q3_K_XL | unsloth/Qwen3-Coder-Next-GGUF | `ce09c67b53bc` | Qwen3-Coder-Next-UD-Q3_K_XL.gguf | 36.3 GB |
| Gemma 4 31B | QAT Q4_0 | google/gemma-4-31B-it-qat-q4_0-gguf | `59dde24573e7` | gemma-4-31B_q4_0-it.gguf | 17.7 GB |
| Ministral 3 14B | Q4_K_M | mistralai/Ministral-3-14B-Instruct-2512-GGUF | `74fac473c433` | Ministral-3-14B-Instruct-2512-Q4_K_M.gguf | 8.2 GB |
| Nemotron Cascade 2 | Q4_K_S | bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF | `931b595fc71b` | nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf | 22.4 GB |
| Inkling 2 Mini | UD-Q4_K_M | unsloth/Inkling-2-Mini-GGUF | `8078d149286e` | Inkling-2-Mini-UD-Q4_K_M.gguf | 16.6 GB |

