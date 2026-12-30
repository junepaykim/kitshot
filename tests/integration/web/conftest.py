"""Fixtures applied only to the web test tier."""

import os

import pytest
from support.template_cache import TemplateCodeCache

from kitshot.web import presentation


@pytest.fixture(scope="session")
def web_template_code_cache() -> TemplateCodeCache:
    return TemplateCodeCache()


@pytest.fixture(autouse=True)
def _web_template_cache(
    monkeypatch: pytest.MonkeyPatch, web_template_code_cache: TemplateCodeCache
):
    """Leave app construction uncached unless the test process opts in."""
    create_templates = presentation.Jinja2Templates

    def templates(*args, **kwargs):
        result = create_templates(*args, **kwargs)
        if os.environ.get("KITSHOT_TEST_JINJA_CACHE") == "1":
            result.env.bytecode_cache = web_template_code_cache
        return result

    monkeypatch.setattr(presentation, "Jinja2Templates", templates)
