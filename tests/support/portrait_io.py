"""Count foreground filesystem work below portrait and thumbnail storage roots."""

import builtins
import io
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import pytest


@contextmanager
def portrait_io(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> Iterator[list[tuple[str, Path]]]:
    roots = [
        data_dir / folder
        for folder in (
            "masters",
            "masks",
            "references",
            "thumbs",
            "thumb-cache",
            "archives",
            "locks",
        )
    ]
    calls: list[tuple[str, Path]] = []

    def trace(function):
        @wraps(function)
        def recorded(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                target = Path(os.fsdecode(path))
                if any(target.is_relative_to(root) for root in roots):
                    calls.append((function.__name__, target))
            return function(path, *args, **kwargs)

        return recorded

    with monkeypatch.context() as patch:
        for name in (
            "listdir",
            "scandir",
            "stat",
            "lstat",
            "open",
            "unlink",
            "remove",
            "mkdir",
            "rmdir",
        ):
            patch.setattr(os, name, trace(getattr(os, name)))
        for module in (builtins, io):
            patch.setattr(module, "open", trace(module.open))
        yield calls
