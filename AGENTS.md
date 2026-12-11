# AGENTS.md

## Project

Local FM27 portrait generator: snapshot a save, select players/staff/media, draw anime or
photo portraits on the GPU, check them, then publish an FM graphics pack. FastAPI serves the
settings/manual-request UI; Windows adds a tray and pywebview window.

## Project references and workflow

Read the relevant sections before changing behavior (start with `docs/README.md` for routing):

| Local document | Authority |
|---|---|
| `docs/README.md` | Entry point and directory-to-doc routing table. |
| `docs/spec/` | Source of truth over code; raise any conflict. |
| `docs/architecture/` | System design, data flow, database and file formats. |
| `docs/decisions/` | Active user decisions, proposals and open questions. |
| `docs/research/` | Verified save-format, model and platform facts (`README.md` maps legacy section numbers). |
| `docs/status/implementation-plan.md` | Phase status, remaining tasks and unverified checks; keep phase status here. |
| `docs/tickets/` | Bugs, features and debt by lifecycle folder; a ticket's checklist is authoritative for its remaining checks. |

`docs/plans/` holds active one-off plans only; `docs/archive/` is historical and excluded
from default reading.

- Work on the current phase or the user's explicitly requested task. Tick tasks as they
  land; advance the phase only after its exit test passes.
- Record new decisions; mark proposals as decided only when the user confirms them.
  Update research when an unverified fact is checked, with how it was checked.
- Do not commit unless asked.

## Tickets

Rules and template: `docs/tickets/README.md`; writing workflow: the `ticket` skill
(`.agents/skills/ticket/SKILL.md`, also `.claude/skills/ticket/`). The helper is
`uv run --no-sync python scripts/tickets.py next|list|where|move|release|fix-links`.

- Folders are states: `backlog/` → `in-progress/` → `verify/` → `done/` → `docs/archive/tickets/`
  at release; `wontfix` goes straight to the archive. Frontmatter `status` matches the folder.
- Move tickets yourself with `tickets.py move`, without being asked: to `in-progress` when
  implementation starts; to `verify` (with `--commit`) when code and Automated checks pass
  but Manual checks remain; to `done` when all checks pass or the user waives the rest,
  after folding durable outcomes into the living docs and `release-notes-next.md`.
  `tickets.py release vX.Y.Z` archives `done/` when a release is tagged.
- Tickets are always in English, even when the request is in Korean; quote fixed Korean
  UI strings inline. Split acceptance criteria into Automated (Offline) and
  Manual / Windows / GPU / In-game.
- Before writing a ticket, look up what code and spec already answer. Ask only about
  behavior that could go two ways, unclear scope boundaries or costly trade-offs: 2–4
  questions at most, each with options, a `(Recommended)` choice and a one-line trade-off.
  Record answers and assumed defaults under Decisions & Trade-offs.

## Repository map

Local guides add only directory-specific instructions; commands below use the repo root.

| Path | Responsibility / local guide |
|---|---|
| `src/kitshot/` | Python implementation; [guide](src/kitshot/AGENTS.md). |
| `src/kitshot/core/` | Plain records, classification, sheets, prompts and planning. |
| `src/kitshot/{persistence,pipeline,render}/` | Storage, application operations, image generation/QC. |
| `src/kitshot/{runtime,platform,setup,desktop}/` | Services/processes, OS adapters, installation and Windows shell. |
| `src/kitshot/web/` | HTTP/templates/JS/CSS; [guide](src/kitshot/web/AGENTS.md). |
| `src/kitshot/datasource/` | Save, photo and kit adapters; [guide](src/kitshot/datasource/AGENTS.md). |
| `native/` | Optional Rust/PyO3 CPU extension; [guide](native/AGENTS.md). |
| `tests/` | Test tiers, fixtures and doubles; [guide](tests/AGENTS.md). |
| `config/` | Defaults and kit table; `local.toml` holds this PC's paths. |
| `installer/` | Inno Setup script, payload staging and the pinned uv checksum (Phase 13). |
| `scripts/spikes/`, `scripts/archive/` | Active probes and completed experiments. |
| `.github/workflows/` | Python CI, native wheel builds and the installer release. |
| `data/` | Local runtime state and snapshots. |

## Environment and setup

- Python 3.12+, `uv`; WSL2/Linux for development/tests, native Windows for the desktop.
  Stable Rust with rustfmt/clippy builds the optional extension via maturin.
- Light setup in a new environment: `uv sync --locked --no-group gpu --no-group native`.
  Default `uv sync` includes the large GPU group; hard rule 4 applies. Use `--inexact`
  when syncing an environment with a separately installed native wheel to retain it.
- Windows torch uses the configured `pytorch-cu132` index. Desktop dependencies install
  only on Windows; Linux/WSL uses `kitshot serve`. This PC has an RTX 4080 (16 GB).
- FM folders are discovered by `platform/fm_paths.py` or set in ignored
  `config/local.toml`; `--config X` uses `local.toml` beside X. Windows paths work in WSL.
  Never hardcode a Windows user name in tracked files.
- `Start.bat` stays ASCII/CRLF and thin; launch decisions belong in `setup/launch.py`.
  From WSL, launch native Windows GUI checks with PowerShell `Start-Process`.

## Cross-module rules

- `core/` imports only the standard library and `kitshot.core`, including lazy and
  type-only imports. Policy takes plain records; adapters own I/O. Keep type hints.
- Seed all randomness from career, unique ID and version; identical inputs reproduce
  the sheet and prompt. Store the full prompt, seed and model name with each picture.
- Access `fmsave` only through `DataSource`. Read settings through the accessor:
  `config/default.toml` defaults plus database overrides.
- Launch subprocesses through `platform.procs.run_quiet` / `popen_quiet` so Windows
  shows no console. Poll files on `/mnt/c`; change events do not work there.

## Old NVIDIA cards

Cards older than GTX 16 / RTX 20 (pre-Turing) are not supported. The card check blocks any
card the installed PyTorch cannot run, and any card under 6 GB (BUG-013). Do not add a
separate PyTorch build or old-card code paths for them.

## Full-project verification

Use the prepared environment; targeted checks live in the local guides. The default
suite must run offline. These are Bash/WSL commands; CI sets the same offline variables
on Windows. Keep real-GPU/save opt-ins unset for the final default gate.

```bash
env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --no-sync pytest -ra
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
cargo test --locked --manifest-path native/Cargo.toml
cargo clippy --locked --manifest-path native/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path native/Cargo.toml --check
git diff --check
```

Run the Rust checks when changing the extension; Python changes need the affected tests
and lint. Report actual results and skips; automated checks do not imply in-game or
Windows GUI acceptance. Do not synchronize dependencies just to run a check.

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
6. **Nothing leaves this PC.** Do not upload saves, player data or pictures.
7. **Keep generated data out of git:** root `data/`, models, pictures and saves.
   Only small made-up README samples in `docs/images/` are excepted. `docs/` stays
   ignored except `docs/images/` and must never be added back to git; bundled
   `src/kitshot/data/` is source data.
