import sys
from dataclasses import replace
from pathlib import Path

import pytest
from support.portrait_plugin import LOADER_VERSION, FmFixture, files_under, pe, write

from kitshot.platform.portrait_plugin import AFFECTED_BUILD, GAME_PLUGIN, PortraitPluginDetector
from kitshot.platform.portrait_plugin_files import mutation_file
from kitshot.platform.portrait_plugin_windows import MetadataConflict, directory_handle


def test_manual_configured_and_cached_alternate_steam_library(tmp_path):
    fixture = FmFixture.create(tmp_path, "풋볼 Football Manager 27")
    detector = fixture.detector()
    auto = detector.inspect()
    assert auto.source == "auto"
    assert (auto.root, auto.build, auto.arch, auto.storefront) == (
        fixture.root,
        AFFECTED_BUILD,
        "x64",
        "steam",
    )
    assert detector.inspect(configured_root=fixture.root) == replace(auto, source="configured")
    assert detector.inspect(str(fixture.root), tmp_path) == replace(auto, source="manual")
    moved = fixture.root.with_name("moved")
    fixture.root.rename(moved)
    assert "root_missing" in detector.inspect().reasons
    assert "game_metadata_conflict" in detector.inspect(moved).reasons


def test_unknown_or_wrong_game_install_evidence(tmp_path):
    fixture = FmFixture.create(tmp_path)
    detector = fixture.detector()
    user = tmp_path / "Sports Interactive" / "Football Manager 27"
    (user / "games").mkdir(parents=True)
    status = detector.inspect(user)
    assert {"game_layout_invalid", "game_metadata_missing", "storefront_unverified"} <= set(
        status.reasons
    )
    fixture.set_build("27.1.3+2500000")
    assert detector.inspect().build == "27.1.3.2500000"
    fixture.set_build("27.9.0.2999999")
    assert detector.inspect().build == "27.9.0.2999999"
    fixture.set_build("28.1.0+3000000", "Football Manager 28")
    assert "game_metadata_conflict" in detector.inspect().reasons
    fixture.set_build("malformed")
    assert "game_metadata_missing" in detector.inspect().reasons

    fixture.set_build("27.2.0+2531741")
    pe(fixture.root / "fm.exe", 0x14C)
    assert "game_arch_unsupported" in detector.inspect().reasons
    fixture.manifest.unlink()
    assert "storefront_unverified" in detector.inspect().reasons

    write(fixture.manifest, '"appid" "4530370" "appid" "4530370"')
    assert "game_metadata_conflict" in detector.inspect().reasons
    detector.metadata = lambda _: (_ for _ in ()).throw(PermissionError())
    assert "game_metadata_unreadable" in detector.inspect().reasons
    detector.metadata = lambda _: (_ for _ in ()).throw(MetadataConflict())
    assert "game_metadata_conflict" in detector.inspect().reasons
    (fixture.root / GAME_PLUGIN).unlink()
    assert "game_metadata_missing" in detector.inspect().reasons


def test_non_windows_reports_observed_build_without_enabling_actions(tmp_path):
    fixture = FmFixture.create(tmp_path)
    detector = fixture.detector()
    detector.host = lambda: "wsl"
    observation = detector.inspect()
    assert observation.build == AFFECTED_BUILD
    assert "unsupported_platform" in observation.reasons


def test_unsafe_paths_and_stale_discovery(tmp_path):
    fixture = FmFixture.create(tmp_path)
    detector = fixture.detector()
    assert detector.inspect("not-absolute").reasons == ("unsafe_path",)
    assert detector.inspect(fixture.root / "..").reasons == ("unsafe_path",)
    assert "unsafe_path" in detector.inspect(r"\\remote.invalid\steamapps\common\FM27").reasons

    def missing():
        raise FileNotFoundError

    assert PortraitPluginDetector(discover=missing).inspect().root is None


@pytest.mark.parametrize(
    ("proxy", "version"),
    [
        ("winhttp.dll", LOADER_VERSION),
        ("version.dll", LOADER_VERSION),
        ("winhttp.dll", "6.0.0-be.794+abc"),
        ("winhttp.dll", "6.0.0-be.700"),
        ("winhttp.dll", "6.1.0"),
    ],
)
def test_ready_loader_and_disabled_config_are_read_only(tmp_path, proxy, version):
    fixture = FmFixture.create(tmp_path)
    detector = fixture.detector()
    assert detector.inspect().loader == "absent"
    fixture.set_loader(proxy=proxy, version=version)
    before = files_under(fixture.root)
    status = detector.inspect()
    assert (status.loader, status.loader_version) == ("ready", version)
    assert files_under(fixture.root) == before
    fixture.set_loader(enabled=False, proxy=proxy, version=version)
    before = files_under(fixture.root)
    assert detector.inspect().loader == "disabled"
    assert files_under(fixture.root) == before


@pytest.mark.parametrize(
    ("change", "state"),
    [
        ("plugins_only", "partial"),
        ("foreign_proxy", "indeterminate"),
        ("inaccessible_proxy", "indeterminate"),
        ("another_loader", "indeterminate"),
        ("mono", "incompatible"),
        ("wrong_proxy_arch", "incompatible"),
        ("missing_core", "partial"),
        ("conflicting_core", "indeterminate"),
        ("ambiguous_config", "indeterminate"),
        ("two_proxies", "indeterminate"),
    ],
)
def test_partial_unsupported_and_ambiguous_loader_states(tmp_path, change, state):
    fixture = FmFixture.create(tmp_path)
    detector = fixture.detector()
    root = fixture.root
    if change == "plugins_only":
        (root / "BepInEx" / "plugins").mkdir(parents=True)
    elif change == "foreign_proxy":
        write(root / "winhttp.dll", b"foreign proxy")
    elif change == "another_loader":
        (root / "MelonLoader").mkdir()
    else:
        fixture.set_loader()
        if change == "inaccessible_proxy":
            metadata = detector.metadata

            def read(path: Path) -> dict[str, str]:
                if path.name == "winhttp.dll":
                    raise PermissionError
                return metadata(path)

            detector.metadata = read
        elif change == "mono":
            write(root / "BepInEx" / "core" / "BepInEx.Unity.Mono.dll")
        elif change == "wrong_proxy_arch":
            pe(root / "winhttp.dll", 0x14C)
        elif change == "missing_core":
            (root / "BepInEx" / "core" / "Il2CppInterop.Runtime.dll").unlink()
        elif change == "conflicting_core":
            fixture.metadata[root / "BepInEx" / "core" / "BepInEx.Core.dll"]["ProductVersion"] += (
                "1"
            )
        elif change == "ambiguous_config":
            ini = root / "doorstop_config.ini"
            write(ini, ini.read_text() + "\n[General]\nenabled = false\n")
        elif change == "two_proxies":
            pe(root / "version.dll")
    assert detector.inspect().loader == state


@pytest.mark.skipif(sys.platform != "win32", reason="Native Windows NTFS sharing behavior")
def test_native_directory_pin_and_unrecorded_stage_cleanup(tmp_path):
    folder = tmp_path / "plugins"
    folder.mkdir()
    with directory_handle(folder):
        with pytest.raises(PermissionError) as blocked:
            folder.rename(tmp_path / "replacement")
        assert blocked.value.winerror == 32

        unrecorded = folder / "unrecorded.tmp"
        with mutation_file(unrecorded, create=True) as entry:
            entry.write(b"staging test")
        assert not unrecorded.exists()

        staged = folder / "staged.tmp"
        target = folder / "test.dll"
        with mutation_file(staged, create=True) as entry:
            entry.preserve()
            entry.write(b"staging test")
            expected = entry.evidence()
            entry.rename(target)
        with mutation_file(target) as entry:
            assert entry.evidence() == expected
            entry.remove()
        assert not target.exists()


@pytest.mark.parametrize(
    ("path", "key"),
    [
        (
            "C:/Program Files (x86)/Steam/steamapps/common/Football Manager 27/",
            "d360e45b8e5b6f1195c19b91a0b6802806944fcecd7aced954c0f612c379f763",
        ),
        (
            "E:/SteamLibrary/steamapps/common/Football Manager 27",
            "2024d73ab46fd06aafe4ef6c6a83bba71015127ca1b0d01a85b46437a661bb76",
        ),
        (
            "C:/İstanbul/ＦＭ/Équipe/Football Manager 27",
            "b94e7e1a587828cc4c630046257f6dbfa939cc81224508748fc4f66c4f41e6c5",
        ),
    ],
)
def test_runtime_installation_keys(path, key):
    from pathlib import PureWindowsPath

    from kitshot.platform.portrait_plugin_evidence import installation_key

    assert installation_key(PureWindowsPath(path)) == key
