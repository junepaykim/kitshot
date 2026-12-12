# Test suite

## Verification Commands

Run from the repository root in the prepared environment.

```bash
uv run --no-sync pytest tests/unit/core/test_classify.py -q
uv run --no-sync pytest tests/integration/pipeline/test_manual.py -q
uv run --no-sync pytest tests/integration/contracts/test_di.py -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync pytest tests/integration/contracts tests/parity -q
```

Use focused cases while editing and the [root guide](../AGENTS.md) for the final gate.
Preserve cases, parameters, content checks, deterministic outputs and parity tolerances.
Never weaken or bypass contract, DI or parity assertions without explicit user approval.
Fix the implementation or raise the conflict.

## Placement and imports

- Mirror the source domain except for CLI cases in `integration/test_cli.py`. Use
  `unit/` for pure synthetic cases and `integration/` for SQLite (even in memory),
  files, processes, HTTP or application wiring. Put boundary and compatibility checks
  in `integration/contracts/`, implementation comparisons in `parity/` and real
  hardware, save or OS cases in `opt_in/`.
- Pytest derives a single tier marker from the directory and adds `di` to contracts.
  A GPU or Windows name does not determine placement. Markers cannot replace explicit
  environment and OS gates.
- With importlib collection, `tests/` is on the import path. Use `factories`, `fakes`,
  `support.*` and `support.paths.ROOT` / `TESTS`. Never import other test modules or
  `conftest.py`, or count parents from a test file.

## Fixtures and doubles

- `no_folder_detection` blocks real FM discovery. `settings` uses defaults, but the
  temporary `config_file` selects Animagine women and shows CA/PA. For actual defaults
  use `support.config.write_config(tmp_path, style=True, hide_abilities=True)`
  or save the setting.
- Extend existing doubles and injection points first. Reserve focused monkeypatches
  for platform/import boundaries. Keep shared helpers at the test root for diagnostics
  and `encoding_reference.py` independent of optimized code.
- Compare previews with `FakeRenderer` prompts and exercise pack writes through
  `publish_pack`. Use child doubles for protocol failures and Quit timing.
  `gpu_child.py` runs the real worker loop with fakes and needs no GPU.

## Isolation and opt-ins

- Use `tmp_path`, fake disks/fetchers, installed packages and loopback HTTP. Never
  download, sync dependencies, install wheels, open the real app, configure real FM
  folders or runtime databases, or mutate user state or caches.
- Real GPU/save tests require separate authorization and explicit selection.
  `KITSHOT_TEST_GPU=1` uses cached models. `KITSHOT_TEST_SAVE` names a snapshot copy.
- The Windows pipe test skips on Linux/WSL. Future GUI tests require explicit opt-in
  plus `windows_only`.
- CPU encoding/quantization parity uses tiny random models and installed tensor
  libraries without pretrained weights. Report optional-library skips as unverified parity.
