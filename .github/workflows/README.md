# Hosted CI and release checks

Use an untagged validation branch and record its commit SHA. Use existing repository
access. For Release dispatches, leave `release_tag` blank. Confirm the GitHub Release
job is skipped and no tag or release was created. If you retry, select **Re-run all
jobs** so the Windows gate receives reports from the same attempt.

Dispatch in Actions or set `validation_branch` to the branch name and use the CLI.
Substitute `compare` or `parallel` for `serial` where the checks below call for it.

```bash
gh workflow run ci.yml --ref "$validation_branch" -f windows_mode=serial
gh workflow run release.yml --ref "$validation_branch" -f release_tag= -f windows_mode=serial
```

## Windows shards (DEBT-029)

1. Dispatch **CI** on the validation branch with `windows_mode=compare`. Download
   `windows-test-gate-attempt-<attempt>` and each
   `windows-pytest-attempt-<attempt>-<role>` artifact (serial, manifest, web, runtime, other).
   Verify that `gate.json` passed at the expected SHA and attempt, the manifest covers
   every node exactly once across shards, and the serial and shard outcomes match,
   including phase outcomes, skip reasons and expected failures.
2. After review, set the repository variable `KITSHOT_WINDOWS_EXPECTATIONS` to
   `expectations_sha256` from the compare gate. Dispatch three pairs of **CI** runs at the
   same SHA with `windows_mode=serial` and `windows_mode=parallel`, alternating
   which starts first. Record the median time from run start through the Windows gate,
   per-job queue times, and the sum of Windows runner durations. For parallel, include
   the manifest and all three shard jobs. The compare gate waits for serial, so use
   the standalone runs for the parallel elapsed measurement.
3. Dispatch **Release** with the same branch, blank `release_tag` and
   `windows_mode=parallel` to verify the fallback. Set `KITSHOT_WINDOWS_TEST_MODE` to
   `parallel` only after the outcomes match and the parallel median is shorter. Unset it or set it
   to `serial` to roll back.

## Pytest timing reports (DEBT-030)

1. Dispatch **CI** with `windows_mode=serial` and **Release** with blank `release_tag`
   and `windows_mode=serial`. Inspect Linux and Windows job summaries and download
   `ci-pytest-timings-Linux-attempt-<attempt>` and
   `windows-pytest-attempt-<attempt>-serial`. Check SHA, run and attempt, collected counts,
   phase totals, slow tests and modules, and the difference between elapsed and summed
   test time. Check that identifiers and reasons contain no raw parameters or local paths.
2. Repeat on a temporary validation branch with a synthetic test under `tests/unit/`
   that fails deterministically. Confirm pytest exits with status 1, reports remain
   downloadable, and staging and publication are blocked in Release. Inspect the
   failed phase in the report and check that only a fully finished suite is marked
   complete. Remove the synthetic test from the validation branch before the next run.
3. Pair the bare commands `uv run --no-sync pytest` for CI and
   `uv run --no-sync pytest -q` for Release with the reporting commands on the
   same OS and SHA using the same locked setup and offline settings. Record test-step
   wall time separately from the summary and upload durations. Report wrapper overhead as the
   paired difference from the bare pytest baseline.

## Installer artifact (DEBT-031)

1. Dispatch **Release** on the untagged validation branch with blank `release_tag` and
   `windows_mode=serial`. Confirm the stage, wheel and portrait resource checks,
   pinned Inno compilation, and installer artifact verification all pass.
2. Download `installer-<attempt>`. Confirm it contains exactly
   `Kitshot-setup-<version>.exe`, `SHA256SUMS.txt` and `release-notes.md` for the version at
   the resolved SHA. Run `sha256sum --check SHA256SUMS.txt` in the download directory
   and read the English and Korean notes and installation instructions.
3. Use an Inno Setup-compatible extractor to inspect the downloaded installer in a
   scratch directory. Check `Start.bat`, `.bin/uv.exe`, `kitshot.ico`, `config/default.toml`,
   and the bundled catalog, notes and translations. Compare the `manager_portrait`
   manifest and DLL hash against the checkout and qualified distribution record. If
   the record is unqualified, confirm the payload is absent. Verify the installer
   without launching it or writing to an FM install.

## Exact-commit CI reuse (DEBT-028)

1. Wait for a **push** CI run on `main` with green Linux lint and tests and all
   Windows evidence jobs green. Keep `main` at that SHA and dispatch **Release**
   on `main` with `release_tag` blank and the same Windows test mode. Record the
   resolved SHA, source CI run and attempt, **REUSE** decision, and elapsed time
   through the installer job. Confirm the local Windows suite is skipped, all
   installer gates pass, and the publication jobs are skipped.
2. Dispatch **Release** on an untagged validation branch at a different SHA with
   no main push CI result. Record the **FALLBACK** decision, SHA, full Windows
   test result, and elapsed time. Confirm the same installer gates pass. Compare
   the matched and unmatched runs and confirm neither created a tag or release.
3. For the failure path, use an existing failed main push with these workflows
   or reproduce it in a disposable private test repository. A Release build at
   that SHA must report **BLOCK** and skip the installer. A partial rerun or
   expired artifact supplies no reuse approval. Retry with **Re-run all jobs**
   when a current CI attempt is needed.

## Web test template cache

Set the Actions repository variable `KITSHOT_TEST_JINJA_CACHE` to `1` to reuse
compiled templates within each web test process on Linux and Windows, including
the Windows release fallback. Unset it or set it to `0` for an uncached control.
Compare the same commit's serial reports with and without the cache, including
phase outcomes and reason IDs. This setting does not affect the installed app.
