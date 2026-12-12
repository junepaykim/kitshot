# Web UI

## Verification Commands

Run from the repository root.

```bash
uv run --no-sync pytest tests/integration/web -q
uv run --no-sync pytest tests/integration/contracts/test_message_catalog.py tests/unit/i18n -q
uv run --no-sync pytest tests/integration/web/test_web.py -k 'csrf or origin or host or token or pictures or redirects' -q
uv run --no-sync ruff check src/kitshot/web
```

## Requests and data

- Compose fresh routers, dependencies and presentation per app. Routers must never
  import `app.py`, and shared helpers must never import routers. Delegate work through
  `AppContext` and pipeline operations. Keep torch, fmsave, model loading, rendering and
  save parsing out of handlers.
- Each request or blocking function owns and closes its SQLite connection. Offload
  blocking work via `run_in_threadpool`. Never share connections with long-lived services.
- Import read models, URL filters and settings view helpers directly from their owners.
  Keep settings routes focused on request handling. Apply roster filtering, ordering and
  pagination in SQLite. Read photo counts and scan state via `persistence.photo_index`.
- Mutate via pipeline/settings-history APIs and wake the worker after queue changes.
  Pass the queried career ID from player forms to manual operations with
  `active_only=True` so concurrent syncs cannot retarget edits.

## Security and live updates

- Enforce loopback hosts, exact origins and per-app CSRF tokens in `security.py`.
  POST forms need `csrf_token` and fetch requests use `X-CSRF-Token`. HTTP tests need
  a loopback `base_url` and a token from the app's HTML. The default TestClient host
  is rejected. Never bypass middleware.
- Resolve pictures beneath masters, keep thumbnails in the thumb cache and validate
  redirects with `_safe_next`.
- Serialize autosaves, send only dirty fields and preserve edits made in flight.
  Undo, redo and reset wait for pending saves. Basic and Advanced share one history.
- Use plain deferred scripts with `app-core.js` first. Edit the script that owns the
  feature. Keep shared CSS in one `style.css` and version assets via `static_version`.
  No Node build, bundler or JS modules.
- Keep template and JS `data-*` contracts aligned. Live parts require `data-refresh`,
  `data-topic` and `data-rev`. Preserve the career marker for first-sync reloads and
  merge `data-pictures` cards by `data-id`.
- The test client waits for EOF on `/events`. Shorten `live.STREAM_SECONDS` in tests
  and call `close_streams` before server shutdown. Inspect JS/CSS interactions separately
  because HTTP tests cannot verify browser behavior.

## Presentation

- Use catalog keys for all copy. Use `t("…")` in templates, `tr("…")` for attributes and
  the request `Translator` in routes. Add keys to both `en.toml` and `ko.toml`. Tests rely
  on stable English wording. Register dynamic vocabularies in `test_message_catalog.py`.
  Catalog text may contain markup. `t` escapes interpolated text automatically.
- Write group names as `{a}/{b}/{c}` for chips on pages and names elsewhere. Omit obvious
  notes and put longer help in the `_icons.html` info tip.
- Show errors via `messages.problem` with `_problem.html` (raw details folded) or
  `problem_line`. Format `WorkerStatus.reason` and `values` via `messages.worker_sentence`.
  Register new error kinds in `core/problems.py` and worker reasons in
  `contracts.WORKER_REASONS`. Translate each in both catalogs.
- Define colours in `:root` with dark overrides for both `prefers-color-scheme` and
  `html[data-theme=dark]`.
