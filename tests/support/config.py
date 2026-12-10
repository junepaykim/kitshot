"""Temporary settings files with all writable paths inside the test directory."""

from pathlib import Path

from kitshot.persistence.settings import DEFAULTS_PATH

FM_USER_LINE = 'fm_user_dir = ""'
FM_INSTALL_LINE = 'fm_install_dir = ""'
FM_CLOUD_LINE = 'fm_cloud_dir = ""'
STYLE_LINES = {
    'model = "realvis"': 'model = "animagine"',
    'player_gender = "in_game"': 'player_gender = "female"',
    'staff_gender = "in_game"': 'staff_gender = "female"',
    'framing = "face"': 'framing = "varied"',
}
"""The picture style the tests' small made-up world was written for: Animagine women, the
defaults before 0.1.8 (user, 2026-11-25). The fake tagger answers as for one girl unless told
otherwise. The contract tests check the real defaults."""


def old_style(text: str) -> str:
    """A defaults file's text with STYLE_LINES: Animagine women."""
    for line, old in STYLE_LINES.items():
        assert text.count(line) == 1, line
        text = text.replace(line, old)
    return text


HIDE_ABILITIES_LINE = "hide_abilities = true"
"""CA and PA are hidden by default (user, 2026-11-29); the pages' tests were written showing them."""


def write_config(tmp_path: Path, *, style: bool = False, hide_abilities: bool = False) -> Path:
    """A defaults file whose FM27 user, install and cloud folders and data folder are under
    tmp_path, so no test process (a companion child included) looks for the real ones. It
    draws Animagine women (`old_style`); `style=True` keeps the real picture style. It shows
    CA and PA unless `hide_abilities` keeps the real default."""
    text = DEFAULTS_PATH.read_text(encoding="utf-8")
    assert text.count(HIDE_ABILITIES_LINE) == 1
    if not hide_abilities:
        text = text.replace(HIDE_ABILITIES_LINE, "hide_abilities = false")
    assert FM_USER_LINE in text and FM_INSTALL_LINE in text and FM_CLOUD_LINE in text
    text = text.replace(FM_USER_LINE, f'fm_user_dir = "{(tmp_path / "fm").as_posix()}"')
    text = text.replace(
        FM_INSTALL_LINE, f'fm_install_dir = "{(tmp_path / "fm-install").as_posix()}"'
    )
    text = text.replace(FM_CLOUD_LINE, f'fm_cloud_dir = "{(tmp_path / "fm-cloud").as_posix()}"')
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp_path / "data").as_posix()}"')
    if not style:
        text = old_style(text)
    config = tmp_path / "test.toml"
    config.write_text(text, encoding="utf-8")
    return config
