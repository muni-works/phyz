# Releasing the `phyz` Python package

Nothing here runs automatically. Publishing is a manual decision.

The name `phyz` was free on PyPI on 2026-12-15. Claim it with the first upload.

## 1. Build the wheels

Run the `wheels` workflow: Actions → wheels → Run workflow. Or open a PR that
touches `crates/phyz-py`.

It builds three abi3 wheels plus an sdist and tests each wheel on Python 3.10:

| platform | wheel |
|---|---|
| macOS arm64 | `phyz-X-cp39-abi3-macosx_11_0_arm64.whl` |
| Linux x86-64 | `phyz-X-cp39-abi3-manylinux_2_28_x86_64.whl` |
| Linux aarch64 | `phyz-X-cp39-abi3-manylinux_2_28_aarch64.whl` |

The macOS arm64 wheel is not built in CI: GitHub does not assign this org a
macOS runner. Build it on a Mac before uploading:

```bash
cd crates/phyz-py && maturin build --release -o ../../dist/macos
```

## 2. Upload (the one command)

Download the run's artifacts into `dist/`, then:

```bash
gh run download <run-id> -R muni-works/phyz -D dist --pattern 'wheel-*' && uvx twine upload dist/*/*  # includes dist/macos from step 1
```

`twine` reads the token from `TWINE_PASSWORD`, with `TWINE_USERNAME=__token__`.
To dry-run against TestPyPI first, add `--repository testpypi`.

## Versioning

`pyproject.toml` and `Cargo.toml` carry the same version as the Rust
workspace (`[workspace.package]` in the root `Cargo.toml`). Bump all three
together.
