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

## Test growth and setup checks

- Which defect does the case detect? Keep expected results independent of the
  implementation and builders. Identify an assertion that fails under that defect.
- Can a row in an existing parameter table cover the same behavior with new input?
  Reuse builders such as `insert_portrait` for repeated setup while keeping flags
  explicit. Give distinct behaviors and order-sensitive scenarios their own cases.
- Count extra DB opens, app creations, requests, processes and waits. Explain why
  repetition is needed and share setup only where isolation permits.

Compare the same selection before and after with the root offline settings and
opt-ins unset. Run `uv run --no-sync pytest --collect-only -q` and repeat with
`-ra` instead of collection only. Use
[`scripts/pytest_timings.py`](../scripts/pytest_timings.py) with
`run --output PATH --` followed by pytest arguments for per-node phase results.
Use `git diff --numstat BASE` and include untracked helpers separately.
Apply the [review rubric](../.agents/skills/ticket/SKILL.md#reviewer-rubric-and-corrections).

### Examples

- Add another unsupported draft count to the manager rejection table. Every row
  expects the same localized error and no queued job.
- Keep stale manager actions separate. Submit an old image ID after a new picture
  becomes current and check for `picture_changed` and the current card. An invalid
  count cannot exercise this sequence.
- In DEBT-045, `career_form` replaced setup at 18 sites and saved five lines
  including the helper. Both versions made 859 requests and 137 preparation reads.
  The same four tests caught wrong-career and stale-revision faults. With no
  product change, compare defect detection directly and omit the growth ratio.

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

### Focused WSL temporary storage (DEBT-043)

Use disk by default, including for web tests alone. On WSL, a private tmpfs
directory is optional for the twelve synthetic service cases selected below.
With Jinja reuse off, the first three paired comparisons of the 59 combined cases
(47 web and 12 service) showed time reductions of 40.3%, 30.4% and 29.5%.
The service-only reductions were 61.3%, 60.1% and 58.1%. Web alone failed the
within-mode spread criterion in one of the three comparisons. All phases matched.
Peak sampled usage was under 43 MiB. These gains are specific to the measured
host and are not guaranteed on other hosts. Recheck locally before extending this
advice to other selections.

Always keep `test_database_contention_during_claim_retries_the_same_job` and
`test_generate_now_expires_during_old_career_ticket_wait` on disk because they
exercise real locking.

This Bash one-run example selects exactly the twelve measured service node IDs,
checks for 512 MiB free on tmpfs and 1 GiB available RAM,
falls back to disk and cleans up even on test failure. If neither temporary
directory offers disk storage and tmpfs is unavailable, the example stops. Concurrent runs have
separate directories but share capacity. Keep full gates, CI, locking, physical
storage, recovery, backups and crash checks on disk.

```bash
(
    root=
    if [ -d /dev/shm ] && [ -w /dev/shm ] && [ -x /dev/shm ] &&
        [ "$(stat -f -c %T /dev/shm)" = tmpfs ] &&
        [ "$(df -Pk /dev/shm | awk 'NR == 2 {print $4}')" -ge 524288 ] &&
        [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge 1048576 ]; then
        root=$(mktemp -d /dev/shm/kitshot-focus.XXXXXXXX) || root=
    fi
    if [ -z "$root" ]; then
        for disk in /tmp /var/tmp; do
            fs=$(stat -f -c %T "$disk") || continue
            case "$fs" in tmpfs|ramfs) continue ;; esac
            root=$(mktemp -d "$disk/kitshot-focus.XXXXXXXX") && break
        done
        [ -n "$root" ] || exit 1
    fi
    trap 'status=$?; rm -rf -- "$root"; exit "$status"' EXIT
    env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE -u PYTEST_ADDOPTS -u PYTEST_PLUGINS \
        TMPDIR="$root" TMP="$root" TEMP="$root" \
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
        uv run --no-sync pytest -p no:cacheprovider --basetemp "$root/pytest" \
        tests/integration/runtime/test_service.py::test_{\
empty_worker_poll_issues_no_portrait_or_thumbnail_io,\
draws_my_club_first_publishes_and_goes_idle,\
inline_outcomes_stay_indented_under_each_header,\
waits_while_fm27_runs_and_generate_now_overrides,\
generate_now_does_not_follow_a_newer_career,\
a_threshold_change_requeues_and_a_new_face_is_drawn_next,\
hand_picked_players_of_any_group_are_drawn,\
pause_frees_the_gpu_and_resume_goes_on,\
idle_offloads_tagger_and_the_next_job_reuses_it,\
tagger_residency_can_be_disabled_before_the_next_job,\
switching_renderers_releases_tagger_memory_during_reload,\
an_error_pauses_the_worker_and_keeps_the_job}
)
```

### Served web UI in Chromium (DEBT-047)

Run the explicit offline browser gate from the repository root with the prepared
Kitshot environment and a locally installed Playwright with cached headless
Chromium. The selected Python need only have Playwright. If it is omitted, the
runner tries the current interpreter.

```bash
env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python scripts/check_web_browser.py --all
KITSHOT_PLAYWRIGHT_PYTHON=/path/to/prepared/python \
  python scripts/check_web_browser.py --case settings-smoke-en
KITSHOT_PLAYWRIGHT_PYTHON=/path/to/prepared/python \
  python -m pytest tests/integration/web/test_browser_runner.py -ra
```

Use the locally prepared Chromium cache (including `PLAYWRIGHT_BROWSERS_PATH`
if supplied by the environment). The command never installs packages or browsers.
Missing interpreters, Playwright, Chromium, or loopback access fail the explicit
run. The ordinary pytest suite can collect without Playwright. The real-browser
runner self-tests are selected when `KITSHOT_PLAYWRIGHT_PYTHON` is set. Select
that interpreter for the browser gate's self-tests.

Each case starts a real app on an OS-assigned loopback port, with a synthetic
career, temporary defaults, DB, browser profile and model-cache path, and a fake
worker without a background loop. The usual synthetic Animagine women defaults
match the fake tagger, with CA/PA hidden. The existing server shutdown closes live
streams. The driver closes Chromium in a finally block, and the parent removes
temporary files after the server stops. Network routing blocks other origins and
websockets, and Chromium uses the local server as a proxy for non-loopback
requests. All unexpected HTTP errors, request failures and uncaught page errors
fail the case. Explicit context teardown and EventSource cancellation can abort
requests normally.

Add cases under `tests/support/browser_cases/` by exporting a `CASES` mapping
with unique case names and functions accepting a `BrowserSession`. Public
modules are discovered by `--all`. Underscore-prefixed modules are reserved for
intentional failure cases selected by `--faults`. Use Playwright locator
assertions and `session.wait_response` around actions. Use `session.fault_http`
for one-shot, expected local HTTP faults and `session.step_worker` for a
controlled worker pass via the synthetic app's CSRF-protected endpoint. Use the
`expected_aborts` counts only for deliberately cancelled requests and match their
paths exactly. Case names ending in `-ko` receive a Korean browser locale.
Keep existing HTTP and Node coverage alongside the real browser cases.
