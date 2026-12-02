from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from kitshot.desktop import app_exe, shortcuts


@pytest.fixture
def launcher_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run this_app's real Windows refresh against a temporary venv with synthetic resources."""
    scripts = tmp_path / "venv" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts.parent / "pyvenv.cfg").touch()
    (scripts / app_exe.LAUNCHER).write_bytes(b"launcher")

    def make(part: Path, launcher: bytes, ico: bytes, version: str) -> None:
        part.write_bytes(ico + version.encode("ascii"))

    monkeypatch.setattr(shortcuts, "sys", SimpleNamespace(executable=str(scripts / "pythonw.exe")))
    monkeypatch.setattr(app_exe, "ensure", partial(app_exe.ensure, os_name="nt", maker=make))
    return scripts
