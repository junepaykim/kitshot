"""What Kitshot keeps on this PC and removing it (setup/cleanup.py, user 2026-11-29): the sizes
the uninstaller shows, only Kitshot's model repositories deleted, uv's cache cleaned first and
never waited on, and the uninstaller's tab-separated files. Everything is in tmp_path; uv is a
small fake script."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kitshot.core.settings_values import Paths, StyleSettings
from kitshot.setup import cleanup, models
from kitshot.setup.cleanup import CleanupError, Places
from kitshot.setup.models import HubCache

REALVIS = models.REALVIS
ANIMAGINE = models.ANIMAGINE
ZIMAGE = models.ZIMAGE_TURBO
IP = models.IP_ADAPTER
TAGGER = models.TAGGER
COMPACT_ANIMAGINE = "junpyungk/Animagine-XL-4.0-INT8"
COMPACT_ZIMAGE = "junpyungk/Z-Image-Turbo-NF4-INT8"
OTHER = "openai/clip-vit-large-patch14"
"""Another program's model in the same cache: never touched."""
REF = len("abc123")
"""Each made-up repository's refs/main holds its commit."""


def make_repo(hub: Path, repo: str, size: int = 1000, *, partial: int = 0) -> Path:
    """A repository folder as huggingface_hub leaves it on Windows (files in the snapshot)."""
    folder = HubCache(hub).repo_dir(repo)
    snap = folder / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("abc123", encoding="utf-8")  # REF bytes
    (snap / "model.safetensors").write_bytes(b"x" * size)
    (folder / "blobs").mkdir()
    if partial:
        (folder / "blobs" / "f00d.incomplete").write_bytes(b"p" * partial)
    locks = hub / ".locks" / folder.name
    locks.mkdir(parents=True)
    (locks / "f00d.lock").write_text("", encoding="utf-8")
    return folder


def fake_uv(tmp_path: Path, cache: Path, *, mode: str = "ok") -> list[str]:
    """A command standing in for uv: `cache dir` prints `cache`; `cache clean` empties it (ok),
    says it waits for another uv and sleeps (wait), sleeps silently (slow), or fails (fail)."""
    script = tmp_path / f"fake_uv_{mode}.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import shutil, sys, time
            cache = {str(cache)!r}
            if sys.argv[1:] == ["cache", "dir"]:
                print(cache)
            elif sys.argv[1:] == ["cache", "clean"]:
                mode = {mode!r}
                if mode == "wait":
                    print("Cache is currently in-use, waiting for other uv processes to finish"
                          " (use `--force` to override)", file=sys.stderr, flush=True)
                    time.sleep(60)
                elif mode == "slow":
                    time.sleep(60)
                elif mode == "fail":
                    print("error: failed to remove file: Access is denied.", file=sys.stderr)
                    sys.exit(2)
                else:
                    print("Clearing cache at: " + cache, file=sys.stderr)
                    shutil.rmtree(cache)
            else:
                sys.exit(9)
            """
        ),
        encoding="utf-8",
    )
    return [sys.executable, str(script)]


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    """FM27's folder with our pack, another pack and a save; Kitshot's folder with data; a
    Hugging Face cache with our models and another program's; uv's cache."""
    fm = tmp_path / "fm"
    (fm / "games").mkdir(parents=True)
    (fm / "games" / "career.fm").write_bytes(b"save")
    pack = fm / "graphics" / "kitshot" / "career-1"
    pack.mkdir(parents=True)
    (pack / "1001.png").write_bytes(b"p" * 500)
    (fm / "graphics" / "other-pack").mkdir()
    (fm / "graphics" / "other-pack" / "config.xml").write_text("<record/>", encoding="utf-8")
    root = tmp_path / "app"
    (root / "data" / "masters").mkdir(parents=True)
    (root / "data" / "masters" / "v001.png").write_bytes(b"m" * 300)
    hub = tmp_path / "hub"
    for repo in (ANIMAGINE, IP, TAGGER):
        make_repo(hub, repo)
    make_repo(hub, OTHER)
    uv_cache = tmp_path / "uv-cache"
    (uv_cache / "archive-v0" / "torch").mkdir(parents=True)
    (uv_cache / "archive-v0" / "torch" / "torch_cuda.dll").write_bytes(b"t" * 4000)
    return {"fm": fm, "root": root, "hub": hub, "uv_cache": uv_cache, "tmp": tmp_path}


def places_for(world: dict[str, Path], **kw: object) -> Places:
    paths = Paths(fm_user_dir=world["fm"], data_dir=world["root"] / "data", fm_install_dir=None)
    uv = kw.pop("uv", fake_uv(world["tmp"], world["uv_cache"]))
    return Places(paths, root=world["root"], hub_root=lambda: world["hub"], uv=lambda: uv, **kw)  # type: ignore[arg-type]


# --- sizes and the models ----------------------------------------------------------------------


def test_folder_size_counts_the_files_and_not_what_links_lead_to(tmp_path: Path) -> None:
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "one").write_bytes(b"1" * 10)
    (tmp_path / "a" / "b" / "two").write_bytes(b"2" * 20)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big").write_bytes(b"x" * 5000)
    try:
        (tmp_path / "a" / "link").symlink_to(outside, target_is_directory=True)
        (tmp_path / "a" / "file-link").symlink_to(outside / "big")
    except OSError:
        pass  # no symbolic links for this Windows user: the plain count still holds
    assert cleanup.folder_size(tmp_path / "a") == 30
    assert cleanup.folder_size(tmp_path / "missing") == 0


def test_stored_models_lists_only_ours_with_size_and_whether_the_style_uses_them(
    tmp_path: Path,
) -> None:
    hub = tmp_path / "hub"
    make_repo(hub, ANIMAGINE, 700, partial=50)
    make_repo(hub, REALVIS, 600)
    make_repo(hub, IP, 300)
    make_repo(hub, TAGGER, 100)
    make_repo(hub, OTHER, 9000)
    cache = HubCache(hub)

    rows = cleanup.stored_models(cache, "realvis")
    assert [r.repo for r in rows] == [ANIMAGINE, REALVIS, IP, TAGGER]  # models.REPOS order
    assert {r.repo: r.in_use for r in rows} == {
        ANIMAGINE: False,
        REALVIS: True,
        IP: True,
        TAGGER: True,
    }
    assert {r.repo: r.size for r in rows}[ANIMAGINE] == 700 + 50 + REF  # unfinished ones too
    assert {r.repo: r.partial for r in rows}[ANIMAGINE] == 50
    # Z-Image-Turbo takes no reference picture: IP-Adapter is free to go then.
    uses = {r.repo: r.in_use for r in cleanup.stored_models(cache, "zimage_turbo")}
    assert uses[IP] is False and uses[TAGGER] is True


def test_storage_roles_and_protection_share_the_configured_dependencies(tmp_path: Path) -> None:
    cache = HubCache(tmp_path / "hub")
    cutout = models.CUTOUT_FILE.repo
    for repo in models.REPOS:
        make_repo(cache.root, repo)
    style = StyleSettings("realvis", staff_model="animagine", journalist_model="zimage_turbo")
    expected = {
        REALVIS: ("players",),
        ANIMAGINE: ("staff",),
        ZIMAGE: ("journalists",),
        COMPACT_ANIMAGINE: ("staff",),
        COMPACT_ZIMAGE: ("journalists",),
        IP: ("players", "staff"),
        TAGGER: ("players", "staff", "journalists"),
    }
    assert models.repo_roles(style) == expected
    studio = cleanup.stored_models(cache, style)
    assert [r.repo for r in studio] == list(models.REPOS)
    assert {r.repo: r.roles for r in studio if r.in_use} == expected
    assert cleanup.used_repos(style) == set(expected)
    for background in ("cutout", "gunzo"):
        masked = cleanup.stored_models(cache, style, background)
        assert {r.repo: r.roles for r in masked if r.in_use} == {**expected, cutout: ()}
        assert cleanup.used_repos(style, background) == set(expected) | {cutout}

    staff_and_media = StyleSettings(
        "realvis", staff_model="animagine", journalist_model="animagine"
    )
    merged = {r.repo: r for r in cleanup.stored_models(cache, staff_and_media)}
    assert merged[ANIMAGINE].roles == ("staff", "journalists")
    assert merged[COMPACT_ANIMAGINE].roles == ("staff", "journalists")
    assert merged[IP].roles == ("players", "staff", "journalists")
    assert not merged[ZIMAGE].in_use and merged[ZIMAGE].roles == ()
    assert not merged[COMPACT_ZIMAGE].in_use and merged[COMPACT_ZIMAGE].roles == ()
    assert cleanup.used_repos(StyleSettings("zimage_turbo")) == {ZIMAGE, COMPACT_ZIMAGE, TAGGER}


def test_remove_model_deletes_that_repository_with_its_locks_and_nothing_else(
    tmp_path: Path,
) -> None:
    hub = tmp_path / "hub"
    make_repo(hub, ANIMAGINE)
    make_repo(hub, OTHER)
    cache = HubCache(hub)
    (cache.repo_dir(ANIMAGINE) / "snapshots" / "abc123" / "model.safetensors").chmod(0o444)

    cleanup.remove_model(cache, ANIMAGINE)

    assert not cache.repo_dir(ANIMAGINE).exists()
    assert not (hub / ".locks" / cache.repo_dir(ANIMAGINE).name).exists()
    assert cache.repo_dir(OTHER).is_dir()
    assert (hub / ".locks" / cache.repo_dir(OTHER).name).is_dir()
    cleanup.remove_model(cache, ANIMAGINE)  # gone already: nothing to do


def test_remove_model_refuses_any_other_name(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    make_repo(hub, OTHER)
    with pytest.raises(CleanupError):
        cleanup.remove_model(HubCache(hub), OTHER)
    with pytest.raises(CleanupError):
        cleanup.remove_partials(HubCache(hub), OTHER)
    assert HubCache(hub).repo_dir(OTHER).is_dir()


def test_a_linked_repository_loses_the_link_and_keeps_what_it_leads_to(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    hub.mkdir()
    elsewhere = make_repo(tmp_path / "elsewhere", ANIMAGINE)
    try:
        HubCache(hub).repo_dir(ANIMAGINE).symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("this Windows user cannot make symbolic links")
    cleanup.remove_model(HubCache(hub), ANIMAGINE)
    assert not HubCache(hub).repo_dir(ANIMAGINE).is_symlink()
    assert (elsewhere / "snapshots" / "abc123" / "model.safetensors").is_file()


def test_remove_partials_deletes_only_the_unfinished_downloads(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    folder = make_repo(hub, REALVIS, 600, partial=80)
    (folder / "blobs" / "beef").write_bytes(b"done")
    assert cleanup.remove_partials(HubCache(hub), REALVIS) == 80
    assert sorted(p.name for p in (folder / "blobs").iterdir()) == ["beef"]
    assert (folder / "snapshots" / "abc123" / "model.safetensors").is_file()
    assert cleanup.remove_partials(HubCache(hub), REALVIS) == 0


# --- uv's cache --------------------------------------------------------------------------------


def test_uv_cache_dir_asks_uv(tmp_path: Path) -> None:
    cache = tmp_path / "uv-cache"
    assert cleanup.uv_cache_dir(fake_uv(tmp_path, cache), tmp_path) == cache
    assert cleanup.uv_cache_dir([sys.executable, "-c", "raise SystemExit(1)"], tmp_path) is None
    assert cleanup.uv_cache_dir(str(tmp_path / "no-such-uv"), tmp_path) is None


def test_find_uv_looks_on_path_then_in_kitshots_bin_folder(tmp_path: Path) -> None:
    assert cleanup.find_uv(tmp_path, which=lambda _: "/usr/bin/uv") == "/usr/bin/uv"
    assert cleanup.find_uv(tmp_path, which=lambda _: None) is None
    (tmp_path / ".bin").mkdir()
    (tmp_path / ".bin" / "uv.exe").write_bytes(b"MZ")
    assert cleanup.find_uv(tmp_path, which=lambda _: None) == str(tmp_path / ".bin" / "uv.exe")


def test_clean_uv_cache_empties_it(tmp_path: Path) -> None:
    cache = tmp_path / "uv-cache"
    (cache / "wheels").mkdir(parents=True)
    cleanup.clean_uv_cache(fake_uv(tmp_path, cache), tmp_path)
    assert not cache.exists()


def test_clean_uv_cache_stops_at_once_when_uv_waits_for_another_uv(tmp_path: Path) -> None:
    cache = tmp_path / "uv-cache"
    cache.mkdir()
    start = time.monotonic()
    with pytest.raises(CleanupError, match="another program is using uv's cache"):
        cleanup.clean_uv_cache(fake_uv(tmp_path, cache, mode="wait"), tmp_path)
    assert time.monotonic() - start < 20  # not the fake's 60 s
    assert cache.is_dir()


def test_clean_uv_cache_gives_up_after_its_time(tmp_path: Path) -> None:
    with pytest.raises(CleanupError, match="took longer than 0.5 s"):
        cleanup.clean_uv_cache(
            fake_uv(tmp_path, tmp_path / "c", mode="slow"), tmp_path, timeout=0.5
        )


def test_clean_uv_cache_says_why_it_failed(tmp_path: Path) -> None:
    with pytest.raises(CleanupError, match="Access is denied"):
        cleanup.clean_uv_cache(fake_uv(tmp_path, tmp_path / "c", mode="fail"), tmp_path)


# --- the inventory and removing ------------------------------------------------------------------


def test_inventory_lists_each_item_with_its_size_and_folder(world: dict[str, Path]) -> None:
    items = cleanup.inventory(places_for(world))
    assert [(i.key, i.size, i.where) for i in items] == [
        ("pack", 500, world["fm"] / "graphics" / "kitshot"),
        ("data", 300, world["root"] / "data"),
        ("models", 3 * (1000 + REF), world["hub"]),  # ours, not the other program's
        ("python-cache", 4000, world["uv_cache"]),
    ]


def test_inventory_leaves_out_what_is_not_there(world: dict[str, Path], tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    paths = Paths(fm_user_dir=None, data_dir=empty / "data", fm_install_dir=None)
    places = Places(paths, root=empty, hub_root=lambda: tmp_path / "no-hub", uv=lambda: None)
    assert cleanup.inventory(places) == []


def test_remove_cleans_uvs_cache_first_then_the_models_then_the_pack(
    world: dict[str, Path],
) -> None:
    order: list[str] = []
    hub = HubCache(world["hub"])

    def clean(uv: object, cwd: Path) -> None:
        # Nothing has loaded the native extension yet: the models and the pack are still there.
        assert hub.repo_dir(ANIMAGINE).is_dir()
        assert (world["fm"] / "graphics" / "kitshot").is_dir()
        order.append("python-cache")
        cleanup.clean_uv_cache(uv, cwd)  # type: ignore[arg-type]

    outcomes = cleanup.remove(["pack", "models", "python-cache"], places_for(world, clean=clean))

    assert [o.key for o in outcomes] == ["python-cache", "models", "pack"]
    assert all(o.removed for o in outcomes)
    assert order == ["python-cache"]
    assert not world["uv_cache"].exists()
    assert [r for r in models.REPOS if hub.repo_dir(r).exists()] == []
    assert hub.repo_dir(OTHER).is_dir()
    assert not (world["fm"] / "graphics" / "kitshot").exists()
    assert (world["fm"] / "graphics" / "other-pack" / "config.xml").is_file()
    assert (world["fm"] / "games" / "career.fm").is_file()
    assert (world["root"] / "data" / "masters" / "v001.png").is_file()  # the uninstaller's


def test_remove_reports_a_failure_and_goes_on(world: dict[str, Path]) -> None:
    places = places_for(world, uv=fake_uv(world["tmp"], world["uv_cache"], mode="fail"))
    outcomes = cleanup.remove(["models", "python-cache"], places)
    assert [(o.key, o.removed) for o in outcomes] == [("python-cache", False), ("models", True)]
    assert outcomes[0].where == world["uv_cache"]
    assert "Access is denied" in (outcomes[0].error or "")
    assert not HubCache(world["hub"]).repo_dir(ANIMAGINE).exists()


def test_remove_refuses_the_data_folder(world: dict[str, Path]) -> None:
    with pytest.raises(CleanupError):
        cleanup.remove(["data"], places_for(world))
    assert (world["root"] / "data").is_dir()


# --- the command the uninstaller runs ------------------------------------------------------------


def test_list_writes_the_uninstallers_file(world: dict[str, Path], tmp_path: Path) -> None:
    hub = tmp_path / "허브 캐시"  # a Korean user name in the path: UTF-8, no byte-order mark
    make_repo(hub, TAGGER, 2_500_000_000)
    places = Places(
        places_for(world).paths,
        root=world["root"],
        hub_root=lambda: hub,
        uv=lambda: fake_uv(world["tmp"], world["uv_cache"]),
    )
    out = tmp_path / "list.txt"
    assert cleanup.main(["--out", str(out)], places=places) == 0
    raw = out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    lines = raw.decode("utf-8").splitlines()
    assert lines == [
        f"pack\t0 MB\t{world['fm'] / 'graphics' / 'kitshot'}",
        f"data\t0 MB\t{world['root'] / 'data'}",
        f"models\t2.5 GB\t{hub}",
        f"python-cache\t0 MB\t{world['uv_cache']}",
    ]


@pytest.mark.parametrize("folder", ["games", "skins", "graphics/other-pack", "graphics/facegen"])
def test_list_preserves_files_under_the_fm_folder(world: dict[str, Path], folder: str) -> None:
    target = world["fm"] / folder / "sentinel"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"keep")

    assert cleanup.main(["--out", str(target)], places=places_for(world)) == 2
    assert target.read_bytes() == b"keep"


def test_list_rechecks_a_report_redirected_during_inventory(world: dict[str, Path]) -> None:
    report = world["tmp"] / "list.txt"
    save = world["fm"] / "games" / "career.fm"

    def find_uv() -> None:
        try:
            report.symlink_to(save)
        except OSError as exc:
            pytest.skip(f"cannot create a symbolic link on this system: {exc}")

    places = Places(places_for(world).paths, world["root"], lambda: world["hub"], uv=find_uv)
    assert cleanup.main(["--out", str(report)], places=places) == 2
    assert save.read_bytes() == b"save"


def test_remove_checks_its_report_before_removing_the_pack(
    config_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = tmp_path / "fm" / "graphics" / "kitshot"
    pack.mkdir(parents=True)
    portrait = pack / "1001.png"
    portrait.write_bytes(b"portrait")
    report = pack / "result.txt"

    assert (
        cleanup.main(
            ["--config", str(config_file), "--remove", "pack", "--yes", "--out", str(report)]
        )
        == 2
    )
    assert "--out" in capsys.readouterr().out
    assert portrait.read_bytes() == b"portrait"
    assert not report.exists()
    assert not (tmp_path / "data").exists()  # the pack removal lock lives here


def test_remove_asks_first_unless_yes(world: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "result.txt"
    places = places_for(world)
    asked: list[str] = []

    def no(question: str) -> str:
        asked.append(question)
        return "n"

    code = cleanup.main(["--remove", "models", "--out", str(out)], places=places, ask=no)
    assert code == 1 and asked and not out.exists()
    assert HubCache(world["hub"]).repo_dir(ANIMAGINE).is_dir()

    code = cleanup.main(["--remove", "models", "--yes", "--out", str(out)], places=places)
    assert code == 0
    assert out.read_text(encoding="utf-8").splitlines() == [f"models\tremoved\t{world['hub']}\t"]
    assert not HubCache(world["hub"]).repo_dir(ANIMAGINE).exists()


def test_remove_names_what_failed_and_exits_1(world: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "result.txt"
    places = places_for(world, uv=fake_uv(world["tmp"], world["uv_cache"], mode="fail"))
    code = cleanup.main(
        ["--remove", "python-cache,pack", "--yes", "--out", str(out)], places=places
    )
    assert code == 1
    lines = [line.split("\t") for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(k, state, where) for k, state, where, _ in lines] == [
        ("python-cache", "failed", str(world["uv_cache"])),
        ("pack", "removed", str(world["fm"] / "graphics")),
    ]


@pytest.mark.parametrize("keys", ["data", "models,games", ""])
def test_remove_takes_only_what_it_deletes(world: dict[str, Path], keys: str) -> None:
    assert cleanup.main(["--remove", keys, "--yes"], places=places_for(world)) == 2


def test_the_cleanup_loads_nothing_compiled_from_the_environment() -> None:
    """`.venv`'s compiled modules are uv's cache files, and Windows refuses to delete a loaded
    module's last name (older builds perhaps any name): as a precaution, what runs before
    `uv cache clean` loads none of them."""
    code = textwrap.dedent(
        """
        import sys, sysconfig
        from pathlib import Path
        from kitshot.setup import cleanup, models
        import kitshot.persistence.settings  # main() loads the folders with it
        models.hub_cache_root()
        cleanup.build_parser().parse_args(["--remove", "python-cache,models", "--yes"])
        env = Path(sysconfig.get_paths()["purelib"]).resolve()
        loaded = []
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None) or ""
            if file.endswith((".so", ".pyd")) and Path(file).resolve().is_relative_to(env):
                loaded.append(name)
        print(",".join(sorted(loaded)))
        """
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == ""


def test_quantized_cache_can_be_inspected_and_removed_independently(world: dict[str, Path]) -> None:
    places = places_for(world)
    cache = world["root"] / "data" / "quantized-zimage"
    component = cache / f"transformer-{'a' * 40}-v1"
    component.mkdir(parents=True)
    (component / "weights.safetensors").write_bytes(b"q" * 123)
    (component / "manifest.json").write_bytes(b"{}")
    rows = {item.key: item for item in cleanup.inventory(places)}
    assert rows[cleanup.QUANTIZED_CACHE].size == 125
    assert rows[cleanup.DATA].size == 425
    assert cleanup.remove([cleanup.QUANTIZED_CACHE], places)[0].removed
    assert not cache.exists()
    assert (world["root"] / "data" / "masters" / "v001.png").is_file()
    assert HubCache(world["hub"]).repo_dir(ANIMAGINE).is_dir()
    assert (world["fm"] / "graphics" / "kitshot" / "career-1" / "1001.png").is_file()


def test_quantized_cache_removal_respects_conversion_lock(world: dict[str, Path]) -> None:
    places = places_for(world)
    cache = world["root"] / "data" / "quantized-zimage"
    staging = cache / ".conversion-12345678" / "component"
    staging.mkdir(parents=True)
    (staging / "weights.safetensors").write_bytes(b"partial")
    with cleanup.quantized_cache_lock(cache):
        rows = {item.key: item for item in cleanup.inventory(places)}
        assert rows[cleanup.QUANTIZED_CACHE].size == 7
        assert not cleanup.remove([cleanup.QUANTIZED_CACHE], places)[0].removed
        assert (staging / "weights.safetensors").read_bytes() == b"partial"
    assert cleanup.remove([cleanup.QUANTIZED_CACHE], places)[0].removed
    assert not cache.exists()


def test_quantized_cleanup_only_counts_and_removes_owned_entries(world: dict[str, Path]) -> None:
    places = places_for(world)
    cache = world["root"] / "data" / "quantized-zimage"
    owned = cache / f"text_encoder-{'b' * 40}-v2"
    owned.mkdir(parents=True)
    (owned / "manifest.json").write_bytes(b"{}")
    (owned / "weights.safetensors").write_bytes(b"owned")
    mixed = cache / f"transformer-{'a' * 40}-v1"
    mixed.mkdir()
    (mixed / "notes.txt").write_bytes(b"preserve")
    unrelated = cache / "transformer-revision-v1"
    unrelated.mkdir()
    staging = cache / ".conversion-12345678" / "component"
    staging.mkdir(parents=True)
    (staging / "extra").mkdir()
    for folder in (mixed, unrelated, staging):
        (folder / "weights.safetensors").write_bytes(b"unrelated")
        (folder / "manifest.json").write_bytes(b"{}")
    rows = {item.key: item for item in cleanup.inventory(places)}
    assert rows[cleanup.QUANTIZED_CACHE].size == 7
    assert cleanup.remove([cleanup.QUANTIZED_CACHE], places)[0].removed
    assert not owned.exists()
    for folder in (mixed, unrelated, staging):
        assert (folder / "weights.safetensors").read_bytes() == b"unrelated"
        assert (folder / "manifest.json").read_bytes() == b"{}"
    assert (mixed / "notes.txt").read_bytes() == b"preserve"
    assert (staging / "extra").is_dir()


@pytest.mark.parametrize("redirect", ["data", "cache", "component", "weights"])
def test_quantized_cleanup_preserves_redirected_paths(world, monkeypatch, redirect):
    places = places_for(world)
    data = world["root"] / "data"
    cache = data / "quantized-zimage"
    component = cache / f"transformer-{'a' * 40}-v1"
    component.mkdir(parents=True)
    weights = component / "weights.safetensors"
    weights.write_bytes(b"outside")
    manifest = component / "manifest.json"
    manifest.write_bytes(b"{}")
    junction = {"data": data, "cache": cache, "component": component, "weights": weights}[redirect]
    original = Path.is_junction
    monkeypatch.setattr(Path, "is_junction", lambda path: path == junction or original(path))
    rows = {item.key: item for item in cleanup.inventory(places)}
    assert cleanup.QUANTIZED_CACHE not in rows or rows[cleanup.QUANTIZED_CACHE].size == 0
    outcome = cleanup.remove([cleanup.QUANTIZED_CACHE], places)[0]
    if redirect in ("data", "cache"):
        assert not outcome.removed
    assert weights.read_bytes() == b"outside" and manifest.read_bytes() == b"{}"
