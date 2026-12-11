"""The environment set before torch loads: the allocator, MIOpen's folders and the ROCm SDPA flag.

No torch needed: the AMD setup is told from a stand-in for the installed torch's version.
"""

from __future__ import annotations

import os
from importlib import metadata
from pathlib import Path

import pytest

from kitshot.render import gpu

ALLOC = "PYTORCH_CUDA_ALLOC_CONF"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    if not str(tmp_path).isascii():
        pytest.skip("the temporary folder itself is not written in ASCII")
    for name in (ALLOC, gpu.ROCM_SDPA_EXPERIMENTAL, *gpu.MIOPEN_FOLDERS, *gpu._OFFLINE_FLAGS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ProgramData", str(tmp_path / "ProgramData"))


def windows_amd(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(gpu, "windows_rocm", lambda: True)
    monkeypatch.setattr(gpu, "PROJECT_ROOT", root)


def miopen() -> list[str | None]:
    return [os.environ.get(name) for name in gpu.MIOPEN_FOLDERS]


def test_cuda_keeps_expandable_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu, "windows_rocm", lambda: False)
    gpu.prepare_environment()
    assert os.environ[ALLOC] == "expandable_segments:True"
    assert miopen() == [None, None]
    assert gpu.ROCM_SDPA_EXPERIMENTAL not in os.environ


def test_windows_rocm_uses_the_data_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    windows_amd(monkeypatch, tmp_path / "Kitshot")
    gpu.prepare_environment()
    folder = tmp_path / "Kitshot" / "data" / "miopen"
    assert miopen() == [str(folder), str(folder)] and folder.is_dir()
    assert ALLOC not in os.environ  # HIP's expandable segments are unverified on Windows
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ[gpu.ROCM_SDPA_EXPERIMENTAL] == "1"


def test_a_non_ascii_user_folder_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "Users" / "홍길동" / "AppData" / "Local" / "Kitshot"
    windows_amd(monkeypatch, root)
    gpu.prepare_environment()
    folder = tmp_path / "ProgramData" / "Kitshot" / "miopen"
    assert miopen() == [str(folder), str(folder)] and folder.is_dir()
    assert all(value is not None and value.isascii() for value in miopen())
    assert not root.exists()


def test_user_choices_are_kept(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    windows_amd(monkeypatch, tmp_path / "Kitshot")
    monkeypatch.setenv("MIOPEN_CUSTOM_CACHE_DIR", r"D:\miopen\cache")
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", r"D:\miopen\db")
    monkeypatch.setenv(ALLOC, "max_split_size_mb:128")
    gpu.prepare_environment()
    assert miopen() == [r"D:\miopen\cache", r"D:\miopen\db"]
    assert os.environ[ALLOC] == "max_split_size_mb:128"
    assert not (tmp_path / "Kitshot").exists()


def test_one_user_choice_is_kept_and_the_other_filled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", r"D:\miopen\db")
    folder = gpu.use_ascii_miopen_folder(tmp_path / "data")
    assert folder == tmp_path / "data" / "miopen"
    assert miopen() == [str(folder), r"D:\miopen\db"]


def test_a_folder_that_cannot_be_made_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "data").write_text("a file where the folder should be")
    folder = gpu.use_ascii_miopen_folder(tmp_path / "data")
    assert folder == tmp_path / "ProgramData" / "Kitshot" / "miopen"
    assert miopen() == [str(folder), str(folder)]


def test_without_an_ascii_folder_miopen_keeps_its_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ProgramData", str(tmp_path / "데이터"))
    assert gpu.use_ascii_miopen_folder(tmp_path / "사용자" / "data") is None
    assert miopen() == [None, None]
    assert "MIOpen" in capsys.readouterr().err


def test_folder_choices_keep_only_ascii_paths() -> None:
    environ = {"ProgramData": r"C:\ProgramData"}
    ascii_data = Path("C:/Kitshot/data")
    assert gpu.miopen_folder_choices(ascii_data, environ) == [
        ascii_data / "miopen",
        Path(r"C:\ProgramData") / "Kitshot" / "miopen",
    ]
    korean = Path("C:/Users/김철수/AppData/Local/Kitshot/data")
    assert gpu.miopen_folder_choices(korean, environ) == [
        Path(r"C:\ProgramData") / "Kitshot" / "miopen"
    ]


def _missing(name: str) -> str:
    raise metadata.PackageNotFoundError(name)


@pytest.mark.parametrize(
    ("platform", "version", "expected"),
    [
        ("win32", lambda _: "2.15.0+rocm10.2.0", True),
        ("win32", lambda _: "2.15.0+cu132", False),
        ("win32", lambda _: None, False),  # a dist-info without METADATA
        ("win32", _missing, False),
        ("linux", lambda _: "2.15.0+rocm10.2.0", False),
    ],
)
def test_windows_rocm_reads_the_installed_torch(platform, version, expected) -> None:
    assert gpu.windows_rocm(platform, version) is expected
