# Contributing to thresh

Thank you for your interest in contributing to thresh!

## Getting Started

1. Fork the repository and clone your fork.
2. Create a feature branch from `develop`: `git checkout -b feature/your-feature develop`
3. Install pre-commit hooks: `pre-commit install`
4. Make your changes and ensure all checks pass before pushing.

## Development Workflow

We use **Gitflow**: feature branches are created from `develop`, PRs target `develop`, and releases are cut from `develop` → `main`.

### Build and Test

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
cargo doc --workspace --no-deps
```

CI enforces `RUSTFLAGS=-Dwarnings` — all warnings are compile errors.

### Feature-Gated Code

Several crates have optional features that pull in heavy dependencies (PyO3, ONNX Runtime). When modifying feature-gated code, test with the feature enabled:

```sh
cargo test -p thresh-data --features adsb
cargo test -p thresh-data --features orbital
cargo clippy -p thresh-synth --features rcs-compute --all-targets -- -D warnings
```

### Code Style

- **nalgebra** for all matrix/vector math.
- Keep function cognitive complexity ≤ 15 (SonarCloud `rust:S3776`). When a function grows past this, use the **phase-helper decomposition** pattern documented in `CLAUDE.md`.
- Don't add features, refactor code, or make improvements beyond what was asked.
- Prefer editing existing files over creating new ones.

### OpenSpec

Design specs live in `openspec/`. CI uses **OpenSpec 2.4.1** on Node 22.
Install the matching version (Node >=20.19.0 is required) and verify it before
validating; do not use a floating `@latest` for reproducibility:

```sh
npm install -g @fission-ai/openspec@2.4.1
openspec --version # must report 2.4.1
```

Run all three checks from the repository root before committing. `--all` does
not validate archived tasks, and document validation alone does not check active
change metadata:

```sh
node scripts/check-openspec-strict.mjs
openspec validate --archived --strict --no-interactive
for change in openspec/changes/*; do
  if [ -d "$change" ] && [ "${change##*/}" != archive ]; then
    openspec status --change "${change##*/}" || exit 1
  fi
done
```

Upgrade the CI version pin and these instructions together in a reviewed PR,
exercising all three checks. Keep strict validation enabled; do not weaken specs
or remove archive/metadata checks to work around a validator mismatch.

`scripts/check-openspec-strict.mjs` runs `openspec validate --all --strict` and
fails on every finding except one: OpenSpec's 500-character requirement-length
warning, and only for the requirements listed in
`scripts/openspec-length-baseline.txt`. Those predate the rule becoming a
warning (OpenSpec 1.15.0). The list only shrinks: write new requirements within
the limit, and remove a line when a change shortens, splits, or retires its
requirement. The script fails on a listed requirement that is no longer over
the limit.

OpenSpec 2.x generates agent skills only (`openspec update`): the shared copies
live in `.agents/skills/openspec*`, and `.claude/skills/openspec*` are symlinks
to them. The former `/opsx:*` command files are no longer generated.

### Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(tracker): add stereographic projection variant
fix(hungarian): correct augmenting-path search for non-greedy matching
docs(readme): add sensor fidelity levels table
refactor(adsb): extract ground-truth interpolation into helper
test(orbital): add ISS propagation accuracy test
```

## Pull Requests

- Keep PRs focused — one logical change per PR.
- Target the `develop` branch.
- Include a test plan in the PR description.
- Ensure all CI checks pass before requesting review.
- Squash-merge is the default merge strategy.

## Reporting Issues

Open an issue at https://github.com/Chaffgold/thresh/issues with:
- A clear description of the problem or feature request.
- Steps to reproduce (for bugs).
- Expected vs actual behaviour.

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed under the MIT license
([LICENSE-MIT](LICENSE-MIT)) and the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)),
without any additional terms or conditions. This is the same statement as in the
[README](README.md#contribution).
