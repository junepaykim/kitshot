# Native extension

## Verification Commands

Run from the repository root with the prepared Rust/Python environment.

```bash
cargo test --locked --manifest-path native/Cargo.toml figure::tests
cargo test --locked --manifest-path native/Cargo.toml resample::tests
cargo test --locked --manifest-path native/Cargo.toml portrait::tests
KITSHOT_REQUIRE_NATIVE=1 uv run --no-sync pytest tests/parity/test_native.py -q
uv run --no-sync pytest tests/integration/setup/test_native_wheel.py -q
```

After Rust edits on Linux/WSL, rebuild with `uv sync --locked --inexact --no-group gpu`
before parity. This preserves installed GPU packages. `--no-sync` alone tests the old
binary. See the [root guide](../AGENTS.md) for Rust lint and format checks.

## Compatibility and performance

- Keep `kitshot_native` (PyO3 abi3, Python 3.12+) CPU-only. Exclude game policy, databases,
  models, CLI and UI. Python chooses crops, sizes and thresholds and must retain a
  fallback for every operation.
- Match Pillow/Python resize and scan pixels exactly. Never widen the encoder's
  fixed-point rounding tolerance. Preserve packed RGB length/size checks and Python
  errors for `Grid`.
- Release the GIL with `py.detach` for expensive resizing and encoding. Preserve
  input order in Rayon batch results. Keep resize on a separate pool capped at eight
  threads to avoid contention with the global encoder pool.

## Packaging

- Keep `native/Cargo.toml`, `native/pyproject.toml` and
  `src/kitshot/platform/native.py:VERSION` in sync. Include Rust sources and Cargo
  files in Maturin's cache keys so edits invalidate the installed build.
- Windows installs prebuilt wheels with `kitshot native --install`. For each
  `native-v<version>` release copy `SHA256SUMS.txt` entries to `native/wheels.sha256`.
  The installer accepts only listed hashes. See the
  [wheel workflow](../.github/workflows/wheels.yml).
- Keep `KITSHOT_REQUIRE_NATIVE=1` in wheel verification so missing or broken
  extensions fail parity instead of silently skipping it.
