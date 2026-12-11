# Governance

## Who decides

Manthan Run is developed and maintained by Manthan Labs. The maintainers decide what is
merged, what is released and when. Decisions are made in the open where they concern this
repository: in issues and pull requests.

## How the repository is published

- The source of truth is a private repository that also holds code that is not open source.
- This repository is generated from it. An allowlist names every published file; scanners check
  the generated tree for credentials, personal data, internal endpoints and private code; the tree
  is then built and tested on its own, with no access to the private repository.
- An automated publisher pushes each release as one commit and one tag. Maintainers reply to
  issues and pull requests as "Manthan maintainers" through that same automation.
- Release binaries are built by the workflows in `.github/workflows/` on hosted runners, never on
  a maintainer's machine.

## Contributions

Anyone can open an issue or a pull request. Accepted pull requests are imported and replayed with
the contributor as author, as described in [CONTRIBUTING.md](../CONTRIBUTING.md). Commit access to
this repository is held by the publisher only.

## Roadmap and scope

Manthan Run targets Apple Silicon Macs with macOS 14 or later. llama.cpp is the default engine;
MLX is an experimental, opt-in backend for one model. Local mode needs no account; connected mode
and the cloud launcher (`manthan launch`) work with a Manthan workspace. Other platforms and engines are not supported; they are added only when they can
be built, tested and supported to the same standard. A feature request is more likely to be accepted when it
fits that scope.

## Changes to this document

Changes to governance are made by the maintainers through the normal release process and are
recorded in [CHANGELOG.md](../CHANGELOG.md).
