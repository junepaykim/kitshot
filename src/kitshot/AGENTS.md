# Python implementation

## Verification Commands

Run the affected checks from the repository root.

```bash
uv run --no-sync pytest tests/unit/core tests/integration/contracts -q
uv run --no-sync pytest tests/integration/persistence tests/integration/pipeline -q
uv run --no-sync pytest tests/unit/runtime tests/integration/runtime -q
uv run --no-sync pytest tests/integration/platform tests/integration/desktop tests/integration/setup -q
uv run --no-sync pytest tests/unit/render -q
```

## Package boundaries

- Import implementations from their owning domains. Reserve the package root for metadata,
  shared locations and entry points. Web code may use metadata and `locations`. Keep app
  composition in `web/app.py` and UI/CLI imports out of persistence and pipeline code.
- Keep storage and settings in persistence, orchestration in the pipeline and front-end
  wiring in runtime. Use plain `runtime.contracts` protocols and records. Defer reader,
  renderer and tagger construction through dependency factories until first use.
- Preserve the [three pre-rename compatibility anchors](../../docs/architecture/data-and-state.md)
  exactly (database filename, trait seed text and PNG metadata key on read and write).
  Never add pre-rename shims.
- Package initializers, `desktop/shell.py` and `setup/venv_check.py` must import with only
  the standard library. Entry-point `--help` must leave runtime state untouched.
  Resolve repository/config/native paths via `locations.py` and packaged resources via
  `importlib.resources`. Counting parents breaks when modules move.
- Installer and updater share `setup/release_payload.py`. The already-installed updater
  must accept new top-level files and exclude user data, environments, tools and local
  configuration. Keep `setup/install_transaction.py` runnable standalone for recovery
  during partial replacement. Test with temporary installs and fake release responses.

## Storage and jobs

- `persistence.db.connect` migrates immediately and autocommits. Group writes with
  `db.transaction` (`BEGIN IMMEDIATE`). Validate against temporary databases.
- Create empty databases atomically at `CREATE_VERSION` using the frozen DDL in
  `persistence.schema_v43`. Keep `MIN_SUPPORTED_VERSION` at 40, reject schemas 1–39 before
  writes, and direct schemas 18–39 to the pinned recovery bridge in README.md. Preserve
  interrupted supported upgrades through the numbered migrations. Add upgrades through
  `LATEST_VERSION`, independent of the creation version. Include settings history in renames
  via `persistence.db.CONVERTED_SETTINGS`. Test supported upgrades with the independent
  snapshots in `tests/fixtures/db`. Use the pinned test-only bridge for older conversion cases.
- Keep queue transitions in `persistence.jobs`. Recheck revision and eligibility inside
  the claim transaction to prevent stale renders. Persist the assigned sheet before GPU
  work and reuse it after interruption.
- Use `prepare_portrait` for dry runs, encoding upcoming jobs and drawing. Previews
  read or sample a sheet without storing it. Running jobs use their assigned sheet.
- Call `read_settings` inside the write transaction for ingestion, planning and manual
  actions. Settings changes, Undo and Redo reclassify stored facts. Manual actions
  re-plan only the affected players (`only=`).

## Publishing

- Commit the pending publication marker with sync. Only a successful active-pack publish
  clears it (`publish_active`). Use `publish_pack` for a selected career from CLI, worker
  and restore. Commit restored sheet/image choices before publishing.
- When both locks are needed, take the publish lock before the database transaction.
  Keep PNG and mapping writes outside SQLite's write lock to prevent sync timeouts.
  Record each `stage_pictures` chunk in a short transaction. Revalidate the snapshot
  in the final transaction before acknowledging publication.
- Route every write and delete under `graphics/kitshot/` through `pack_files._guard`.
  Keep writes atomic and preserve both numeric and `r-` mappings per person.
  Query stored photo counts and scan status via `persistence.photo_index` to avoid rescans.

## Runtime and rendering

- `build_runtime` constructs without starting. Desktop, tray and development server share
  one lifecycle. Quit signals the worker immediately, stops downloads, active sync and
  watcher, reaps the worker, then closes the server and UI. Allow a committed sync
  time to publish.
- Give the GPU worker, WebView2 window and each production sync separate child processes.
  Inline sync requires explicit test opt-in. Keep snapshot I/O in datasource, orchestration
  in pipeline and shutdown timing in runtime. A fatal CUDA fault requires worker exit
  and restart before rendering again.
- Reserve child stdout for JSON lines and stderr for diagnostics. Use
  `platform.pipes.JsonWriter` for atomic write/flush. Hold its lock across status read
  and send. Poll Windows pipes to avoid blocking DLL loads.
- Defer torch, diffusers and tagger imports. Run `render.gpu.prepare_environment` before
  importing torch. Keep quality checks usable without model libraries.
- Prompt embeddings and the IP-Adapter encoder wait in CPU memory between uses.
  Load text encoders from disk for each encoding trip and release them afterward.
  Never leave encoders resident on the GPU alongside the UNet.
- Keep 3:4 geometry in `render.picture`. Check the detail pass and fall back to the passing
  candidate on failure. Keep renderer and tagger interfaces usable with fakes.
