"""Per-application template freshness policy on disposable installation layouts."""

import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from kitshot.web import presentation


@pytest.mark.parametrize("layout", ["installed", "checkout", "worktree", "override"])
def test_nested_template_freshness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str):
    monkeypatch.setattr(presentation, "HERE", tmp_path)
    monkeypatch.setattr(presentation, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("KITSHOT_TEMPLATE_RELOAD", raising=False)
    if layout == "checkout":
        (tmp_path / ".git").mkdir()
    elif layout == "worktree":
        (tmp_path / ".git").write_text("gitdir: ../main/.git/worktrees/example")
    elif layout == "override":
        monkeypatch.setenv("KITSHOT_TEMPLATE_RELOAD", "1")
    directory = tmp_path / "templates"
    directory.mkdir()
    (tmp_path / "static").mkdir()
    (directory / "outer.html").write_text('{% include "inner.html" %}')
    inner = directory / "inner.html"
    inner.write_text("first")
    templates = presentation.create_templates()
    loader = templates.env.loader
    get_source = loader.get_source
    freshness = Mock()

    def counted_source(env, name):
        source, filename, current = get_source(env, name)

        def check():
            freshness(name)
            return current()

        return source, filename, check

    monkeypatch.setattr(loader, "get_source", counted_source)

    def render():
        return templates.get_template("outer.html").render()

    assert render() == render() == "first"
    if layout == "installed":
        freshness.assert_not_called()
    else:
        assert {call.args[0] for call in freshness.call_args_list} == {"outer.html", "inner.html"}
    old_time = inner.stat().st_mtime
    inner.write_text("second")
    os.utime(inner, (old_time + 5, old_time + 5))
    assert render() == ("first" if layout == "installed" else "second")
