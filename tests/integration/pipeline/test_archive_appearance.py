"""Archive the period-specific output of a real publish without consulting the shared pack."""

import hashlib
import json

import pytest
from PIL import Image
from support.portrait_io import portrait_io

from kitshot.core.kit_values import ClubKits, Kit, KitTable
from kitshot.core.retention import RETENTION_GRACE_SECONDS
from kitshot.persistence import db, masks, retention_queue
from kitshot.persistence.retention import reconcile_retention
from kitshot.pipeline import pack_plan
from kitshot.pipeline.archive_appearance import selected_raster
from kitshot.pipeline.publish import publish_career
from kitshot.pipeline.retention_cleanup import run_due_batch


@pytest.fixture
def album(conn, tmp_path):
    root = tmp_path / "private"
    folder = root / "masters" / "career" / "7"
    folder.mkdir(parents=True)
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(1,'career','Career','x','0','0')"
    )
    conn.execute(
        "INSERT INTO players(career_id,unique_id,name,club_id,ca,age,is_newgen,in_scope,"
        " at_my_club,in_my_league,in_continental,academy) VALUES(1,7,'Period Name',5,1,25,1,1,0,0,0,0)"
    )
    conn.execute(
        "INSERT INTO portrait_retention_owners(id,career_id,unique_id,last_apply_seq,is_archive_tier)"
        " VALUES(1,1,7,3,1)"
    )
    for version in range(1, 4):
        master = folder / f"v{version:03d}.png"
        Image.new("RGB", (53, 37), (70, 85, 103)).save(master, icc_profile=b"period profile")
        conn.execute(
            "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
            " prompt,negative_prompt,seed,created_at,master_path,apply_seq,is_current,check_result)"
            """ VALUES(1,7,1,?,'initial','a','m','p','n',23,'0',?,?,?,'{"passed":true}')""",
            (version, master.relative_to(root).as_posix(), version, version == 1),
        )
    return root


def _matte(conn, root):
    master = root / "masters/career/7/v001.png"
    sha = masks.digest(master)
    name = f"masks/{masks.MODEL}/{sha}.png"
    matte = root / name
    matte.parent.mkdir(parents=True)
    alpha = Image.linear_gradient("L").resize((53, 37))
    alpha.save(matte)
    conn.execute(
        "INSERT INTO image_masks(image_id,master_path,model,mask_path,source_sha256,status)"
        " SELECT id,master_path,?,?,?,'done' FROM images WHERE id=1",
        (masks.MODEL, name, sha),
    )
    return matte, alpha


def _publish(conn, root, background):
    report = publish_career(
        conn, 1, "career", root.parent / "fm", {"a": 128}, data_dir=root, background=background
    )
    assert report.written == 1
    return report.folder / "7.png"


def _retire(conn, root, *, stop_after_commit=False):
    with db.transaction(conn):
        conn.execute("UPDATE images SET is_current=0 WHERE id=1")
        conn.execute("UPDATE images SET is_current=1 WHERE id=3")
        reconcile_retention(conn, 1, changed=[1, 2, 3], now=10)
    assert (
        run_due_batch(
            conn,
            root,
            clock=lambda: RETENTION_GRACE_SECONDS + 10,
            stopping=lambda: (
                stop_after_commit and retention_queue.image(conn, 1)["storage_state"] == "archived"
            ),
        )
        == 1
    )
    return retention_queue.image(conn, 1)


@pytest.mark.parametrize("masked", [True, False])
def test_card_archive_preserves_period_name_colours_matte_and_pixel_size(
    conn, album, masked, monkeypatch
):
    kits = KitTable(
        clubs={5: ClubKits(Kit(("red", "white")), Kit(("green",), goalkeeper=True))},
        fallback=ClubKits(Kit(("grey",)), Kit(("grey",), goalkeeper=True)),
    )
    monkeypatch.setattr(pack_plan, "card_kits", lambda *_: kits)
    matte = _matte(conn, album)[0] if masked else None
    conn.execute("""UPDATE images SET render='{"card_style":"legacy_bordered"}' WHERE id=1""")
    published = _publish(conn, album, "gunzo")
    original_png = published.read_bytes()
    # The persisted recipe of a pre-Classic installation lacks a draw style marker.
    conn.execute("UPDATE images SET render=json_remove(render,'$.card_style') WHERE id=1")
    with monkeypatch.context() as patch:
        patch.setattr(pack_plan, "card_bytes", lambda *_a, **_kw: pytest.fail("legacy re-encoded"))
        report = publish_career(
            conn,
            1,
            "career",
            album.parent / "fm",
            {"a": 128},
            data_dir=album,
            background="gunzo",
        )
        assert report.written == 0
    assert published.read_bytes() == original_png
    with Image.open(published) as picture:
        pixels = picture.tobytes()
        alpha = picture.getchannel("A").tobytes()
    row = retention_queue.image(conn, 1)
    recipe = json.loads(row["render"])["selected_appearance"]
    assert recipe["selection_revision"] == 1 and recipe["seed"] == 23
    assert recipe["card"] == {
        "name": "Period Name",
        "club_id": 5,
        "body": [200, 16, 46],
        "accent": [240, 240, 240],
    }
    assert recipe["size"] == [96, 128] and recipe["background"] == row["published_background"]
    assert recipe["card_sha256"] == hashlib.sha256(pixels).hexdigest()
    conn.execute("UPDATE players SET name='Later Name',club_id=NULL")
    # Another installation can replace the shared PNG. Only private immutable inputs count.
    published.write_bytes(b"later shared portrait")
    monkeypatch.setattr(
        pack_plan, "card_kits", lambda *_: pytest.fail("archiving read today's kits")
    )
    reconstructed, background = selected_raster(album, row)
    assert reconstructed.tobytes() == pixels and background == recipe["background"]
    archived = _retire(conn, album)
    assert archived["storage_state"] == "archived", retention_queue.entry(conn, 1)
    with Image.open(album / archived["archive_path"]) as webp:
        webp.load()
        assert webp.format == "WEBP" and webp.size == (96, 128)
        assert webp.getchannel("A").tobytes() == alpha
        assert webp.info["icc_profile"] == b"period profile"
    if matte:
        assert not matte.exists()
        assert not masks.is_referenced(conn, recipe["mask_path"])
    assert published.read_bytes() == b"later shared portrait"


@pytest.mark.parametrize(
    "failure",
    [
        "missing matte",
        "changed matte",
        "invalid matte path",
        "changed source",
        "missing cutout recipe",
        "missing card recipe",
        "changed card style",
        None,
    ],
)
def test_applied_matte_is_exact_or_the_full_selection_survives(conn, album, failure):
    matte, alpha = _matte(conn, album)
    master = album / "masters/career/7/v001.png"
    background = "gunzo" if failure in {"missing card recipe", "changed card style"} else "cutout"
    if background == "gunzo":
        conn.execute("""UPDATE images SET render='{"card_style":"legacy_bordered"}' WHERE id=1""")
    _publish(conn, album, background)
    row = retention_queue.image(conn, 1)
    render = json.loads(row["render"])
    recipe = render["selected_appearance"]
    assert recipe["mask_sha256"] == masks.digest(matte)
    assert recipe["source_sha256"] == masks.digest(master)
    if failure == "missing matte":
        matte.unlink()
    elif failure == "changed matte":
        Image.new("L", alpha.size, 99).save(matte)
    elif failure == "invalid matte path":
        conn.execute(
            "UPDATE images SET render=json_set(render,'$.selected_appearance.mask_path','../other.png')"
            " WHERE id=1"
        )
    elif failure == "changed source":
        Image.new("RGB", alpha.size, "red").save(master)
    elif failure in {"missing card recipe", "missing cutout recipe"}:
        conn.execute("UPDATE images SET render='{}' WHERE id=1")
    elif failure == "changed card style":
        conn.execute(
            "UPDATE images SET render=json_set(render,'$.selected_appearance.card_sha256','wrong') WHERE id=1"
        )

    row = _retire(conn, album, stop_after_commit=failure is None)
    if failure:
        assert row["storage_state"] == "full" and row["archive_path"] is None
        assert master.exists() and row["master_path"] == master.relative_to(album).as_posix()
        error = retention_queue.entry(conn, 1)["last_error"]
        assert "UnreconstructableAppearance" in error
        assert ("Card" if "card" in failure else "Matte") in error
        assert not list((album / "archives").rglob("*.webp"))
    else:
        assert row["storage_state"] == "archived" and row["master_path"] is None
        cleanup = retention_queue.entry(conn, 1)
        assert cleanup["phase"] == "sweeping" and master.exists() and matte.exists()
        manifest = json.loads(cleanup["manifest"])
        assert recipe["mask_path"] in manifest["paths"]
        assert recipe["mask_path"] in [entry["path"] for entry in manifest["remaining"]]
        assert json.loads(row["render"])["selected_appearance"] == {
            key: value for key, value in recipe.items() if key != "mask_path"
        }
        assert run_due_batch(conn, album, clock=lambda: RETENTION_GRACE_SECONDS + 10) == 1
        assert not master.exists() and retention_queue.entry(conn, 1) is None
        with Image.open(album / row["archive_path"]) as webp:
            webp.load()
            assert webp.format == "WEBP" and webp.size == alpha.size
            assert webp.getchannel("A").tobytes() == alpha.tobytes()
        assert not matte.exists()
        assert not masks.is_referenced(conn, recipe["mask_path"])
        assert not conn.execute("SELECT * FROM image_masks WHERE image_id=1").fetchall()


def test_mask_writer_reuses_a_matte_still_needed_by_a_full_recipe(conn, album):
    from kitshot.pipeline.masking import MaskProcessor

    matte, alpha = _matte(conn, album)
    original = matte.read_bytes()
    _publish(conn, album, "cutout")
    # The second full selection uses the same source and keeps its own recipe.
    render = retention_queue.image(conn, 1)["render"]
    conn.execute(
        "UPDATE images SET render=json_set(?, '$.selected_appearance.master_path',master_path,"
        " '$.selected_appearance.selection_revision',apply_seq),published_background='cutout' WHERE id=2",
        (render,),
    )
    assert _retire(conn, album)["storage_state"] == "archived"
    second = retention_queue.image(conn, 2)
    assert second["storage_state"] == "full"
    assert masks.digest(album / second["master_path"]) == matte.stem
    assert matte.read_bytes() == original
    # This version has the same immutable source. A later model run returns different alpha.
    master = "masters/career/7/v003.png"
    assert masks.digest(album / master) == matte.stem
    masks.enqueue_new(conn, 3, master)
    task = masks.claim(conn, 1, 3)
    assert task is not None
    processor = MaskProcessor(
        lambda _: (
            lambda rgb: alpha.transpose(Image.Transpose.FLIP_LEFT_RIGHT).point(lambda n: 255 - n)
        )
    )
    assert processor.process(conn, 1, album, task, lambda: False, lambda *_: None)
    assert masks.mask_path(conn, 3, master, masks.MODEL) == matte.relative_to(album).as_posix()
    assert matte.read_bytes() == original


def test_archive_sweeps_recipe_matte_after_a_requeued_mask_was_cancelled(conn, album):
    matte, alpha = _matte(conn, album)
    _publish(conn, album, "cutout")
    original = matte.read_bytes()
    matte.unlink()
    assert masks.enqueue_batch(conn, 1, masks.MODEL, album) == 1
    conn.execute("UPDATE images SET is_current=0 WHERE id=1")
    assert conn.execute("SELECT 1 FROM image_masks WHERE image_id=1").fetchone() is None
    matte.write_bytes(original)
    assert masks.is_referenced(conn, matte.relative_to(album).as_posix())

    archived = _retire(conn, album)
    assert archived["storage_state"] == "archived"
    with Image.open(album / archived["archive_path"]) as webp:
        assert webp.getchannel("A").tobytes() == alpha.tobytes()
    assert not matte.exists()


def test_older_archived_selection_with_a_mask_path_does_not_retain_the_matte(conn, album):
    path = f"masks/{masks.MODEL}/{'a' * 64}.png"
    conn.execute(
        "UPDATE images SET storage_state='archived',master_path=NULL,render=? WHERE id=2",
        (json.dumps({"selected_appearance": {"mask_path": path}}),),
    )
    assert not masks.is_referenced(conn, path)


def test_legacy_explicit_selection_uses_the_checked_pick_after_a_windows_path_move(conn, album):
    from kitshot.persistence.image_store import save_png

    original = album / "masters/career/7/v001.png"
    chosen = {"attempt": 1, "index": 2, "seed": 45}
    relative = "masters/career/7/v001-candidates/a1c2-45.webp"
    master = original.with_name("v001-pick-a1c2.png")
    meta = {
        "seed": 45,
        "model": "m",
        "prompt": "p",
        "negative": "n",
        "picked": {"attempt": 1, "index": 2},
    }
    save_png(master, Image.new("RGB", (37, 53), (30, 60, 90)), meta)
    check = {
        "passed": True,
        "selected": chosen,
        "candidates": [{**chosen, "path": relative, "passed": True}],
    }
    conn.execute(
        "UPDATE images SET master_path=?,seed=45,check_result=? WHERE id=1",
        (master.relative_to(album).as_posix().replace("/", "\\"), json.dumps(check)),
    )
    row = _retire(conn, album)
    assert row["storage_state"] == "archived"
    with Image.open(album / row["archive_path"]) as image:
        assert image.size == (37, 53)
        assert (
            max(abs(a - b) for a, b in zip(image.getpixel((0, 0)), (30, 60, 90), strict=True)) < 4
        )
    assert not original.exists() and not master.exists()


@pytest.mark.parametrize("stored_winner", [False, True])
@pytest.mark.parametrize("classic", [False, True])
def test_full_legacy_pick_can_return_to_its_verified_auto_and_pick_again(
    conn, album, settings, stored_winner, classic
):
    from dataclasses import replace

    from kitshot.persistence.image_store import save_png
    from kitshot.pipeline.picture_history import pick_candidate

    settings = replace(
        settings, paths=replace(settings.paths, data_dir=album, fm_user_dir=album.parent / "fm")
    )
    if classic:
        settings = replace(settings, picture=replace(settings.picture, background="gunzo"))
        conn.execute(
            """UPDATE images SET render='{"card_style":"classic","crop_box":[2,2,22,22]}' WHERE id=1"""
        )
    original = album / "masters/career/7/v001.png"
    picked = original.with_name("v001-pick-a0c1.png")
    candidates = []
    for index, (seed, colour, target) in enumerate([(23, "green", original), (46, "blue", picked)]):
        identity = {"attempt": 0, "index": index, "seed": seed}
        picture = Image.new("RGB", (24, 32), colour)
        source = original.parent / "v001-candidates" / f"a0c{index}-{seed}.webp"
        source.parent.mkdir(exist_ok=True)
        picture.save(source, format="WEBP")
        meta = {"seed": seed, "model": "m", "prompt": "p", "negative": "n"}
        if index:
            meta["picked"] = {"attempt": 0, "index": index}
        save_png(target, picture, meta)
        candidates.append(
            {**identity, "passed": True, "path": source.relative_to(album).as_posix()}
        )
    check = {
        "passed": True,
        "selected": {"attempt": 0, "index": 1, "seed": 46},
        "candidates": candidates,
    }
    if stored_winner:
        check["chosen"] = {"attempt": 0, "index": 0, "seed": 23}
    conn.execute(
        "UPDATE images SET seed=46,master_path=?,check_result=? WHERE id=1",
        (picked.relative_to(album).as_posix(), json.dumps(check)),
    )
    for index, seed, path in [(0, 23, original), (1, 46, picked)]:
        pick_candidate(conn, 1, "career", 7, 0, index, settings, version=1)
        row = retention_queue.image(conn, 1)
        recipe = json.loads(row["render"])["selected_appearance"]
        evidence = json.loads(row["check_result"])
        assert "selected" not in evidence and evidence["chosen"]["index"] == index
        assert row["seed"] == recipe["seed"] == seed
        assert row["master_path"] == recipe["master_path"] == path.relative_to(album).as_posix()
        assert recipe["selection_revision"] == row["apply_seq"] == 4 + index
        if classic:
            assert recipe["card"]["style"] == "classic"
            assert recipe["card"]["crop_box"] == ([2, 2, 22, 22] if index == 0 else None)
            selected_raster(album, row)


@pytest.mark.parametrize("field", ["mask_path", "card"])
def test_conflicting_studio_recipe_keeps_full(conn, album, field):
    _publish(conn, album, "studio")
    conn.execute(
        "UPDATE images SET render=json_set(render,?,'unexpected') WHERE id=1",
        (f"$.selected_appearance.{field}",),
    )
    assert _retire(conn, album)["storage_state"] == "full"
    assert retention_queue.entry(conn, 1)["last_error"].startswith("UnreconstructableAppearance:")


def test_unreconstructable_archive_stays_idle_until_eligibility_changes(conn, album, monkeypatch):
    matte, _ = _matte(conn, album)
    _publish(conn, album, "cutout")
    master = album / "masters/career/7/v001.png"
    original = master.read_bytes()
    matte.unlink()

    assert _retire(conn, album)["storage_state"] == "full"
    parked = retention_queue.entry(conn, 1)
    assert parked["phase"] == "waiting" and parked["token"] is None and parked["manifest"] is None
    assert (
        parked["last_error"]
        == "UnreconstructableAppearance: Matte is missing from the recorded appearance"
    )
    assert conn.execute(
        "SELECT date(?, 'unixepoch', 'localtime')", (parked["scheduled_at"],)
    ).fetchone()[0]

    later = RETENTION_GRACE_SECONDS + 10 + 3601
    with portrait_io(monkeypatch, album) as calls:
        assert run_due_batch(conn, album, clock=lambda: later) == 0
    assert calls == [] and retention_queue.entry(conn, 1) == parked
    assert master.read_bytes() == original

    with db.transaction(conn):
        conn.execute("UPDATE images SET held='studio' WHERE id=1")
        reconcile_retention(conn, 1, changed=[1], now=later)
        assert retention_queue.entry(conn, 1) is None
        conn.execute("UPDATE images SET held=NULL WHERE id=1")
        reconcile_retention(conn, 1, changed=[1], now=later)
    rescheduled = retention_queue.entry(conn, 1)
    assert rescheduled["scheduled_at"] == later + RETENTION_GRACE_SECONDS
    assert rescheduled["last_error"] is None


@pytest.mark.parametrize("tamper", [None, "crop_box", "white_studio", "style", "card_sha256"])
def test_classic_archive_reconstructs_only_verified_card_pixels(conn, album, tamper):
    conn.execute(
        """UPDATE images SET render='{"card_style":"classic","prompt_mode":"white_studio","crop_box":[8,2,38,32]}' WHERE id=1"""
    )
    published = _publish(conn, album, "gunzo")
    row = retention_queue.image(conn, 1)
    render = json.loads(row["render"])
    recipe = render["selected_appearance"]
    assert recipe["card"]["style"] == "classic"
    assert recipe["card"]["crop_box"] == [8, 2, 38, 32]
    assert recipe["card"]["white_studio"] is True
    with Image.open(published) as picture:
        pixels = picture.tobytes()
    if tamper is None:
        reconstructed, background = selected_raster(album, row)
        assert reconstructed.tobytes() == pixels
        assert background == row["published_background"]
        return
    if tamper == "card_sha256":
        recipe[tamper] = "wrong"
    else:
        recipe["card"][tamper] = {
            "crop_box": [9, 2, 39, 32],
            "white_studio": False,
            "style": "legacy_bordered",
        }[tamper]
    conn.execute("UPDATE images SET render=? WHERE id=1", (json.dumps(render),))
    assert _retire(conn, album)["storage_state"] == "full"
    assert "UnreconstructableAppearance" in retention_queue.entry(conn, 1)["last_error"]
