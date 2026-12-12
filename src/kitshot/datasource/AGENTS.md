# FM data adapters

## Verification Commands

Run from the repository root.

```bash
uv run --no-sync pytest tests/integration/datasource tests/unit/datasource -q
uv run --no-sync pytest tests/integration/datasource/test_fmsave_source.py -q
uv run --no-sync ruff check src/kitshot/datasource
uv run --no-sync python scripts/spikes/kit_colour_probe.py --help
uv run --no-sync python scripts/spikes/kit_coverage.py --help
```

## Save readers

- Translate reader data to `core.records.Snapshot` and re-export the core records as
  aliases. Keep CLI, UI, renderer and runtime services out of adapters. Import `fmsave`
  inside `load`, translate its exceptions and always close the save.
- Club UIDs are save-local. Normalize them via `uid_map`. Prefer database IDs for
  competitions and use `-(local_id + 1)` when absent. Unknown potential stays unknown.
  Skip players with missing or repeated unique IDs.
- Warn on optional reader failures and continue player sync. Preserve `staff_read` and
  `media_read` so a failed read cannot erase stored people. On competition or fixture
  failure, return no competition records and set `competitions_read` false to retain
  stored leagues and managers. If only the league tables fail, keep `competitions_read`
  true and return the competition data derived from fixtures.
- `fmsave` retains tables until close. Keep two openings to bound memory. Summarize
  clubs, competitions, fixtures and tables in `read_leagues`, then read people together
  because `staff()` calls `players()`. Keep large tables in their original pass. Share one
  `game_db_borrowed` per pass and call `fixtures()` outside it.
- Parse people and league rules from bytes so tests can use synthetic data. Reject
  chance matches for people with ID/name/date/personality checks. For league rules,
  skip records with unknown value types. Respect look-back limits and choose the
  nearest record whose own fields start at the field in question.

## Photos and kits

- `PhotoIndex.game is None` means unknown. An empty set means known absent.
  `PhotoScan.index is None` preserves stored IDs. Warn and retry incomplete external
  scans. Exclude Kitshot's own pack and reuse folder/catalog fingerprints to avoid
  rescanning unchanged files. Keep SQLite state and counts in `persistence.photo_index`.
- Keep all kit values, including shirt styles and colour names, in `core.kit_values`.
  Load configuration and catalogs here. A local report overrides the bundle only when newer.
- Read game kits from the FM27 install database in read-only mode. Consume both club
  tables to their exact ends, join by position and verify club IDs. On any read,
  parse or validation failure, discard the whole source, log a warning and continue.
  Never bundle the game's data. Import zstd lazily so `kitshot.cli --help` works
  without site-packages.
- Key the game kit cache by file path, size, time and `READER_VERSION`. Bump the
  version when what the reader extracts changes.
- Never hand-edit `kit_catalog.json`. After FM updates run
  `scripts/spikes/kit_colour_probe.py` with `--install-dir` and `--all-home` (UnityPy,
  numpy and Pillow or `--deps`), then `scripts/build_kit_catalog.py`. The builder rejects
  partial probes. Bundle only club IDs and colour names, never images or textures.
