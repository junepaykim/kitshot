"""Text a user can see never sends them to the developers' own documents (BUG-017).

`docs/` is not shipped, and `AGENTS.md` and the phase checks are instructions for whoever
works on Kitshot: a warning, a log line or a page says what happened and what the user can
do instead. Docstrings and comments may still cite them.
"""

from __future__ import annotations

import ast
import re

from support.paths import ROOT

from kitshot.i18n import LANGUAGES, catalog

SRC = ROOT / "src" / "kitshot"

DEVELOPER_REFERENCE = re.compile(r"AGENTS\.md|research\.md|Phase 0\.1")

# String literals that name these files without showing them to anyone.
ALLOWED = {
    ("src/kitshot/setup/release_payload.py", "AGENTS.md"),  # left out of the release copy
}


def _string_literals(tree: ast.Module) -> list[tuple[int, str]]:
    """Every string constant, f-string parts included, but no docstring or bare string."""
    bare = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in bare
    ]


def test_the_message_catalogs_cite_no_developer_documents() -> None:
    found = [
        f"{lang}: {key}"
        for lang in LANGUAGES
        for key, text in catalog(lang).items()
        if DEVELOPER_REFERENCE.search(text)
    ]
    assert not found, "Catalog texts citing developer documents:\n" + "\n".join(found)


def test_no_string_in_the_code_cites_developer_documents() -> None:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        for line, text in _string_literals(tree):
            if DEVELOPER_REFERENCE.search(text) and (relative, text) not in ALLOWED:
                found.append(f"{relative}:{line}: {text!r}")
    assert not found, "Strings citing developer documents:\n" + "\n".join(found)


def test_the_unsupported_save_advice_says_what_happens_and_what_can_change() -> None:
    from kitshot.datasource.fmsave_source import unknown_build_note
    from kitshot.pipeline.sync_operation import UNSUPPORTED_ADVICE

    assert "queue are unchanged" in UNSUPPORTED_ADVICE
    assert "Kitshot update may add support" in UNSUPPORTED_ADVICE
    note = unknown_build_note("27.1.1+2511875", "fmsave 0.17.1")
    assert "players and clubs look right" in note
    assert "Kitshot update may add support" in note
    assert "queue are kept" in catalog("en")["dash.unsupported.advice"]
    assert "Kitshot 업데이트" in catalog("ko")["dash.unsupported.advice"]
