# Kitshot

Kitshot generates FM27 portraits locally from save snapshots, checks them and publishes
an FM graphics pack. The web UI also runs inside the Windows desktop app.

## Full-project verification

Use the prepared environment from the repository root in Bash/WSL. Run the default
suite offline with the real GPU and save opt-ins unset, as in Windows CI.

```bash
env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --no-sync pytest -ra
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check src/kitshot/core src/kitshot/runtime/contracts.py
cargo test --locked --manifest-path native/Cargo.toml
cargo clippy --locked --manifest-path native/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path native/Cargo.toml --check
git diff --check
```

Run affected tests and lint for Python changes and Rust checks for extension changes.
Do not sync dependencies just to run a check. Report passes and skips. Windows GUI and
in-game acceptance require separate verification.

Read the relevant local guide for focused checks and constraints before editing
[Python](src/kitshot/AGENTS.md), [FM adapters](src/kitshot/datasource/AGENTS.md),
[web UI](src/kitshot/web/AGENTS.md), [Rust](native/AGENTS.md) or [tests](tests/AGENTS.md).

## Project workflow

- Start with the [local docs index](docs/README.md) and read the relevant sections
  before changing behavior. The [spec](docs/spec/README.md) takes precedence over
  code. Raise conflicts. Consult [active plans](docs/plans/README.md) as needed and
  exclude archives by default.
- Work on the requested task or current phase. Tick tasks as they land. Track phases
  in the [implementation plan](docs/status/implementation-plan.md) and advance only
  after the phase exit test passes. Use each ticket's checklist for its remaining checks.
- Record [decisions](docs/decisions/README.md) and mark proposals decided only after
  user confirmation. Document newly verified facts and how you checked them in
  [research](docs/research/README.md).
- Commit only when asked.

## Tickets

Use the [ticket skill](.agents/skills/ticket/SKILL.md) and the local
[ticket rules](docs/tickets/README.md) for registration and status changes.
Registration stops at backlog. For explicit implementation by ticket ID, use
[implement](.agents/skills/implement/SKILL.md) and [cross-review](.agents/skills/cross-review/SKILL.md).
Read the [roster](scripts/workflow_roster.json) through `scripts/dispatch.py roster`
and `doctor` each time. Keep defaults and escalation limits there.

Run Waves in order. Give every parallel Task or concurrent ticket a separate
`wt/*` checkout via `scripts/worktree.py` under ignored `var/worktrees/`.
A dedicated Integrator reconciles the results on `ticket/*` or `phase/*`,
runs integrated checks, then requests independent review. Require a fresh final PASS.
Only the Orchestrator updates the primary checkout's local tickets and evidence.
In linked checkouts, find local docs under `$(git rev-parse --path-format=absolute --git-common-dir)/../docs`.
Keep all prompts and responses in ignored `var/`. The roster grants no transfer,
commit, main merge, release, push or Personal update permission. Inspect the
handoff and confirm authorization for the chosen provider before external dispatch.
Run `uv run --no-sync pytest tests/integration/workflow -q` after workflow changes.

## Repository-local provider approval

Check Git's local configuration before dispatch. A true value from
`git config --local --bool --get kitshot.solImplementation` records standing
user approval for Codex GPT-6.2 Sol (`gpt-6.2-sol`) to receive scoped Kitshot
implementation requirements, relevant code and tests. A true value from
`git config --local --bool --get kitshot.astraEscalation` records standing
user approval for Codex GPT-6.3 Astra (`gpt-6.3-astra`) to receive the same
scoped implementation handoff only when `scripts/dispatch.py next-action`
returns `escalate` or `retry_escalation` after primary blockers, up to one
initial escalation and one retry (at most two escalated attempts) per Wave or
final gate; stop and report to the user on `stop_and_report` or exhaustion.
A true value from `git config --local --bool --get kitshot.opusReview` records
standing approval for Claude Opus 5.6 (`claude-opus-5-6`) to review ticket
requirements, scoped diffs and sanitized verification results. Do not ask again
within these bounds. Inspect each handoff. Exclude saves, player records,
images, credentials, local settings, home paths and raw logs. These grants do
not extend to other models, unescalated Astra runs, repositories, commits,
publishing or Personal updates. Respect later revocation.

## Environment and setup

- Develop and test on WSL2/Linux with Python 3.12+ and `uv`. Run the web UI there
  with `kitshot serve`. Desktop dependencies and GUI checks require native Windows.
  From WSL, launch GUI checks via PowerShell `Start-Process`. Windows torch uses
  the `pytorch-cu132` index.
- For a new light environment run `uv sync --locked --no-group gpu --no-group native`.
  Default `uv sync` includes large GPU downloads (hard rule 4). Use `--inexact` to
  retain a separately installed native wheel. Native builds use stable Rust, rustfmt,
  clippy and maturin.
- FM folder discovery can be overridden in ignored `config/local.toml`. With
  `--config X`, Kitshot reads `local.toml` beside X. Windows paths work in WSL.
  Never hardcode a Windows user name in tracked files.
- Keep `Start.bat` thin, ASCII and CRLF. Put launch decisions in `setup/launch.py`.
- Pre-Turing NVIDIA cards (before GTX 16 / RTX 20) are unsupported. Block cards the
  installed PyTorch cannot run and cards under 6 GB (BUG-013). Keep a single PyTorch
  build without legacy GPU paths.

## Cross-module rules

- `core/` imports only the standard library and `kitshot.core`, including lazy and
  type-only imports. Policy takes plain records. Adapters own I/O. Keep type hints.
- Seed all randomness from career, unique ID and version so identical inputs reproduce
  the sheet and prompt. Store the full prompt, seed and model name with each picture.
- Access `fmsave` only through `DataSource`. Read settings through the accessor that
  combines `config/default.toml` defaults with database overrides.
- Launch subprocesses through `platform.procs.run_quiet` / `popen_quiet` so Windows
  shows no console. Poll files on `/mnt/c` because change events do not work there.

## Hard rules

1. **Never modify saves.** Do not write, move or delete anything in FM27's `games/`.
   Copy a save to `data/snapshots/` and parse the copy.
2. **Keep FM writes scoped to their purpose.** Under the FM27 user folder write only inside
   `graphics/kitshot/`. In a validated FM27 install, only a user's confirmed Install, Update
   or Uninstall may add, replace or remove Kitshot's own `BepInEx/plugins/Kitshot.ManagerPortrait.dll`.
   Disclose all Kitshot-owned temporary siblings in the confirmation and remove them on completion.
   The user manages BepInEx and all other plugins. Status and preview are read-only.
3. **Content is fixed.** Fully clothed, non-sexual sports portraits only. No setting,
   prompt, wardrobe or pose may weaken this; never publish an image that failed QC.
4. **Ask before large downloads.** Get approval before model weights or GPU libraries.
5. **Pin `fmsave` exactly** in `pyproject.toml`. An intentional bump requires Phase 0.1
   checks and a result in `docs/research/fm-save-and-data.md`.
6. **Keep game data local.** Never upload saves, player records or pictures. Only an
   explicit Send report may share the user's entries and previewed diagnostic text with
   the private issue inbox. Hide home paths. Logs may retain names and save filenames.
7. **Keep generated data out of git:** root `data/`, models, pictures and saves.
   Only small made-up README samples in `docs/images/` are excepted. `docs/` stays
   ignored except `docs/images/` and must never be added back to git; bundled
   `src/kitshot/data/` is source data.
