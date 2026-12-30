"""Finding FM27's PC Game Pass install wherever the Xbox app put its library (BUG-019): the
package Windows registered, each drive's `.GamingRoot`, then `XboxGames`."""

from __future__ import annotations

from pathlib import PurePath, PurePosixPath, PureWindowsPath

import pytest

from kitshot.platform import fm_paths
from kitshot.platform.fm_paths import (
    WindowsInfo,
    find_install_dir,
    is_fm27_package,
    parse_gaming_root,
    parse_powershell_info,
    xbox_candidates,
    xbox_library_folders,
    xbox_package_candidates,
)

TITLE = "Football Manager 27"
PACKAGE = "SportsInteractive.FootballManager27_1.0.2.0_x64__8wekyb3d8bbwe"


class BytesDisk:
    """Files by path (bytes) and empty folders; ignores case in paths, like Windows's drives."""

    def __init__(self, flavour: type[PurePath]) -> None:
        self.flavour = flavour
        self.sep = "\\" if flavour is PureWindowsPath else "/"
        self.files: dict[str, bytes] = {}
        self.dirs: dict[str, str] = {}
        self.reads: list[str] = []

    def add_file(self, path: str, data: bytes) -> BytesDisk:
        self.files[str(self.flavour(path)).lower()] = data
        self.dirs.update(self._parents(path))
        return self

    def add_dir(self, path: str) -> BytesDisk:
        self.dirs[str(self.flavour(path)).lower()] = str(self.flavour(path))
        self.dirs.update(self._parents(path))
        return self

    def _parents(self, path: str) -> dict[str, str]:
        return {str(p).lower(): str(p) for p in self.flavour(path).parents}

    def is_dir(self, path: PurePath) -> bool:
        return str(path).lower() in self.dirs

    def read_text(self, path: PurePath) -> str | None:
        data = self.read_bytes(path, 1 << 20)
        return data.decode("utf-8", errors="replace") if data is not None else None

    def read_bytes(self, path: PurePath, limit: int) -> bytes | None:
        self.reads.append(str(path))
        data = self.files.get(str(path).lower())
        return data[:limit] if data is not None else None

    def list_dir(self, path: PurePath) -> list[str]:
        prefix = str(path).rstrip(self.sep).lower() + self.sep
        return sorted(
            {
                p[len(prefix) :].split(self.sep)[0]
                for p in self.dirs.values()
                if p.lower().startswith(prefix)
            }
        )

    def newest_save(self, games: PurePath) -> float | None:
        return None


def gaming_root(*folders: str, count: int | None = None) -> bytes:
    """A `.GamingRoot` as the Xbox app writes it: RGBX, a count, NUL-ended UTF-16LE folders."""
    n = len(folders) if count is None else count
    body = b"".join(f.encode("utf-16-le") + b"\x00\x00" for f in folders)
    return b"RGBX" + n.to_bytes(4, "little") + body


# --- .GamingRoot ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data,expected",
    [
        (gaming_root("XboxGames"), ["XboxGames"]),
        (gaming_root("XboxGames\\"), ["XboxGames"]),
        (gaming_root("\\XboxGames\\"), ["XboxGames"]),
        (gaming_root("게임\\"), ["게임"]),
        (gaming_root("F:\\게임\\Xbox 라이브러리"), ["게임\\Xbox 라이브러리"]),
        (gaming_root("Games/Xbox"), ["Games\\Xbox"]),
        (gaming_root("XboxGames", "게임", "xboxgames\\"), ["XboxGames", "게임"]),
        (gaming_root("XboxGames", count=0), ["XboxGames"]),
        (gaming_root("XboxGames")[:-2], ["XboxGames"]),  # no final NUL
        (None, []),
        (b"", []),
        (b"RGBX", []),
        (b"RGBX\x01\x00\x00\x00", []),
        (b"XGBR\x01\x00\x00\x00" + "XboxGames".encode("utf-16-le"), []),
        (b"RGBX\x01\x00\x00\x00\x00\xd8\x41\x00", []),  # a lone surrogate
        (gaming_root("\\"), []),
        (gaming_root("..\\Windows"), []),
        (gaming_root("Xbox\x01Games"), []),
        (gaming_root("Xbox|Games"), []),
    ],
)
def test_gaming_root_is_read(data: bytes | None, expected: list[str]) -> None:
    assert parse_gaming_root(data) == expected


def test_a_custom_library_with_a_korean_name_is_found_on_windows() -> None:
    """As on the reporter's PC: F:\\게임\\Football Manager 27\\Content with fm.exe and fm_Data."""
    info = WindowsInfo(drives=("C:\\", "F:\\"))
    disk = (
        BytesDisk(PureWindowsPath)
        .add_file(r"C:\.GamingRoot", gaming_root("XboxGames"))
        .add_file(r"F:\.GamingRoot", gaming_root("게임\\"))
        .add_file(rf"F:\게임\{TITLE}\Content\fm.exe", b"MZ")
        .add_dir(rf"F:\게임\{TITLE}\Content\fm_Data")
    )
    assert find_install_dir("windows", info, disk) == PureWindowsPath(rf"F:\게임\{TITLE}\Content")
    assert xbox_library_folders("windows", info, disk) == [
        PureWindowsPath(r"C:\XboxGames"),
        PureWindowsPath(r"F:\게임"),
        PureWindowsPath(r"F:\XboxGames"),
    ]


def test_a_custom_library_is_found_from_wsl() -> None:
    info = WindowsInfo(drives=("C:\\", "F:\\"))
    disk = (
        BytesDisk(PurePosixPath)
        .add_file("/mnt/f/.GamingRoot", gaming_root("\\게임\\Xbox"))
        .add_dir(f"/mnt/f/게임/Xbox/{TITLE}/Content/fm_Data")
    )
    assert find_install_dir("wsl", info, disk) == PurePosixPath(f"/mnt/f/게임/Xbox/{TITLE}/Content")
    assert "/mnt/f/.GamingRoot" in disk.reads


def test_without_gaming_root_xbox_games_is_still_looked_in() -> None:
    info = WindowsInfo(drives=("D:\\", "E:\\"))
    for gaming in (None, b"not a gaming root"):
        disk = BytesDisk(PureWindowsPath).add_dir(rf"E:\XboxGames\{TITLE}\Content\fm_Data")
        if gaming is not None:
            disk.add_file(r"E:\.GamingRoot", gaming)
        assert find_install_dir("windows", info, disk) == PureWindowsPath(
            rf"E:\XboxGames\{TITLE}\Content"
        )


def test_xbox_games_is_kept_when_gaming_root_moved_elsewhere() -> None:
    """A game installed before the library was moved stays in XboxGames."""
    info = WindowsInfo(drives=("C:\\",))
    disk = (
        BytesDisk(PureWindowsPath)
        .add_file(r"C:\.GamingRoot", gaming_root("Games"))
        .add_dir(rf"C:\XboxGames\{TITLE}\fm_Data")
    )
    assert find_install_dir("windows", info, disk) == PureWindowsPath(rf"C:\XboxGames\{TITLE}")


def test_editions_and_editors_in_a_library_are_not_fm27() -> None:
    info = WindowsInfo(drives=("F:\\",))
    disk = (
        BytesDisk(PureWindowsPath)
        .add_file(r"F:\.GamingRoot", gaming_root("게임"))
        .add_dir(r"F:\게임\Football Manager 26\Content\fm_Data")
        .add_dir(r"F:\게임\Football Manager 27 Editor\Content\fm_Data")
    )
    assert xbox_candidates("windows", info, disk) == []
    assert find_install_dir("windows", info, disk) is None


# --- the package Windows registered -----------------------------------------------------------


@pytest.mark.parametrize(
    "name,root,expected",
    [
        ("Publisher.FootballManager27_1.0_x64__x", r"D:\Somewhere", True),
        ("Anything_1.0_x64__x", rf"F:\Library\{TITLE}\Game\Content", True),
        ("Anything_1.0_x64__x", rf"F:\게임\{TITLE}\Content", True),
        (PACKAGE, rf"C:\Program Files\WindowsApps\{PACKAGE}", True),
        ("SportsInteractive.FootballManager2027_1.0_x64__x", r"D:\Somewhere", True),
        ("SportsInteractive.FootballManager26_1.0_x64__x", r"D:\XboxGames\FM26\Content", False),
        ("SportsInteractive.FootballManager270_1.0_x64__x", r"D:\Somewhere", False),
        ("SportsInteractive.FootballManager27Editor_1.0_x64__x", r"D:\Somewhere", False),
        ("Anything_1.0_x64__x", r"F:\게임\Football Manager 27 Editor\Content", False),
        ("Microsoft.WindowsCalculator_11.2607.0.0_x64__8wekyb3d8bbwe", r"C:\Program Files", False),
    ],
)
def test_fm27_packages(name: str, root: str, expected: bool) -> None:
    assert is_fm27_package(name, root) is expected


def test_package_roots_become_candidates_on_windows_and_wsl() -> None:
    info = WindowsInfo(
        packages=(
            ("Microsoft.WindowsCalculator_1_x64__x", r"C:\Program Files\WindowsApps\Calc"),
            (PACKAGE, rf"F:\게임\{TITLE}\Content"),
            (PACKAGE.replace("1.0.2.0", "1.0.1.0"), rf"f:\게임\{TITLE}\content"),  # a repeat
            ("SportsInteractive.FootballManager27_2_x64__x", rf"G:\Games\{TITLE}"),
            ("SportsInteractive.FootballManager27_3_x64__x", r"\\server\share\FM27"),
        )
    )
    assert xbox_package_candidates("windows", info) == [
        PureWindowsPath(rf"F:\게임\{TITLE}\Content"),
        PureWindowsPath(rf"G:\Games\{TITLE}\Content"),
        PureWindowsPath(rf"G:\Games\{TITLE}"),
        PureWindowsPath(r"\\server\share\FM27\Content"),
        PureWindowsPath(r"\\server\share\FM27"),
    ]
    assert xbox_package_candidates("wsl", info) == [
        PurePosixPath(f"/mnt/f/게임/{TITLE}/Content"),
        PurePosixPath(f"/mnt/g/Games/{TITLE}/Content"),
        PurePosixPath(f"/mnt/g/Games/{TITLE}"),
    ]


def test_the_package_comes_first_and_is_not_repeated_by_the_library_scan() -> None:
    info = WindowsInfo(drives=("F:\\",), packages=((PACKAGE, rf"F:\게임\{TITLE}\Content"),))
    disk = (
        BytesDisk(PureWindowsPath)
        .add_file(r"F:\.GamingRoot", gaming_root("게임"))
        .add_dir(rf"F:\게임\{TITLE}\Content\fm_Data")
        .add_dir(rf"F:\XboxGames\{TITLE}\Content\fm_Data")
    )
    assert xbox_candidates("windows", info, disk) == [
        PureWindowsPath(rf"F:\게임\{TITLE}\Content"),
        PureWindowsPath(rf"F:\게임\{TITLE}"),
        PureWindowsPath(rf"F:\XboxGames\{TITLE}\Content"),
        PureWindowsPath(rf"F:\XboxGames\{TITLE}"),
    ]


def test_a_registered_package_is_found_without_any_drive() -> None:
    info = WindowsInfo(packages=((PACKAGE, rf"H:\내 게임\{TITLE}\Content"),))
    disk = BytesDisk(PurePosixPath).add_dir(f"/mnt/h/내 게임/{TITLE}/Content/fm_Data")
    assert find_install_dir("wsl", info, disk) == PurePosixPath(f"/mnt/h/내 게임/{TITLE}/Content")


def test_steam_is_still_preferred_to_the_xbox_app() -> None:
    steam = r"C:\Program Files (x86)\Steam"
    info = WindowsInfo(
        steam_path=steam, drives=("F:\\",), packages=((PACKAGE, rf"F:\게임\{TITLE}\Content"),)
    )
    disk = (
        BytesDisk(PureWindowsPath)
        .add_dir(rf"{steam}\steamapps\common\{TITLE}\fm_Data")
        .add_dir(rf"F:\게임\{TITLE}\Content\fm_Data")
    )
    assert find_install_dir("windows", info, disk) == PureWindowsPath(
        rf"{steam}\steamapps\common\{TITLE}"
    )


def test_powershell_is_asked_for_the_packages() -> None:
    query = fm_paths.POWERSHELL_QUERY
    assert fm_paths.XBOX_PACKAGES_KEY in query and "PackageRootFolder" in query
    assert "'package='" in query


def test_powershell_package_lines_are_read() -> None:
    text = (
        "steam=c:/program files (x86)/steam\r\n"
        f"package={PACKAGE}|F:\\게임\\{TITLE}\\Content\r\n"
        "package=no bar here\r\n"
        "package=|C:\\nameless\r\n"
        "package=Rootless_1|\r\n"
    )
    info = parse_powershell_info(text, ["F:\\"])
    assert info.packages == ((PACKAGE, rf"F:\게임\{TITLE}\Content"),)
    assert info.steam_path == "c:/program files (x86)/steam"


@pytest.mark.parametrize(
    "full_name,expected",
    [
        (PACKAGE, "SportsInteractive.FootballManager27_8wekyb3d8bbwe"),
        ("SEGA.Codename_27.1.2.3_arm64_en-US_8wekyb3d8bbwe", "SEGA.Codename_8wekyb3d8bbwe"),
        ("FM27_1.0.0.0_neutral__abc", "FM27_abc"),
        ("SEGA.FM27_1.0.0.0_neutral_~_abc", "SEGA.FM27_abc"),
        ("", None),
        ("SEGA.Codename_8wekyb3d8bbwe", None),
        ("SEGA.Codename_bad_x64__abc", None),
        ("SEGA.Codename_1.0.0.0_bad__abc", None),
        ("SEGA.Codename_1.0.0.0_x64__", None),
        ("_1.0.0.0_x64__abc", None),
        ("../Name_1.0.0.0_x64__abc", None),
    ],
)
def test_package_family_name(full_name: str, expected: str | None) -> None:
    assert fm_paths.package_family_name(full_name) == expected
