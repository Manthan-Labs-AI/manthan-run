# MLX runtime: third-party components

The MLX backend (`manthan serve --backend mlx`, see [../concepts/backends.md](../concepts/backends.md)) is optional.
Its runtime is not part of the manthan-run binary or of this repository. The first MLX serve
downloads the components below onto your Mac, each pinned by size and SHA-256
(`scripts/manthan-mlx-install.ts`), from their own distribution points. Each one is under its
own licence, which ships inside the downloaded package. The table lists the licence each
package declares in its own metadata.

## Python

| Component | Version | Source | Licence |
|---|---|---|---|
| CPython (python-build-standalone, `install_only`, aarch64-apple-darwin) | 3.12.15, release 20261009 | python-build-standalone project (astral-sh), GitHub releases | PSF-2.0 (text in `lib/python3.12/LICENSE.txt` of the download). The build includes third-party libraries listed by python-build-standalone, each under its own licence |

## Python packages (from PyPI)

| Package | Version | Licence (package metadata) |
|---|---|---|
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| filelock | 4.3.1 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT |
| hf-xet | 1.8.0 | Apache-2.0 |
| httpcore2 | 2.16.2 | BSD-3-Clause |
| httpx2 | 2.16.2 | BSD-3-Clause |
| huggingface_hub | 2.2.0 | Apache-2.0 |
| idna | 3.20 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD License |
| markdown-it-py | 4.3.0 | MIT License |
| MarkupSafe | 3.0.4 | BSD-3-Clause |
| mdurl | 0.1.2 | MIT License |
| mlx | 0.32.3 | MIT |
| mlx-lm | 0.32.0 | MIT |
| mlx-metal | 0.32.3 | MIT |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| protobuf | 7.36.2 | 3-Clause BSD License |
| pydantic | 2.14.4 | MIT |
| pydantic_core | 2.50.5 | MIT |
| Pygments | 2.21.0 | BSD-2-Clause |
| PyYAML | 6.0.4 | MIT |
| regex | 2026.11.25 | Apache-2.0 AND CNRI-Python |
| rich | 15.0.0 | MIT |
| safetensors | 0.8.0 | Apache Software License |
| sentencepiece | 0.2.3 | Apache-2.0 |
| shellingham | 1.5.4 | ISC License |
| tokenizers | 0.23.3 | Apache Software License |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| transformers | 5.24.1 | Apache 2.0 License |
| truststore | 0.10.5 | MIT |
| typer | 0.29.3 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| typing-inspection | 0.4.5 | MIT |

The virtual environment also contains `pip` (MIT), which Python's own `venv` module installs.

## Model weights

MLX model conversions are downloaded from Hugging Face at a pinned commit. Each model has its own
licence, shown before the first download (the same notice as for GGUF builds).
