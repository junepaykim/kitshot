"""The settings page after the user's Phase 12 review (2026-11-17): plain words, group names
as chips, age looks by name with an empty cell to leave one out ("-" before Phase 17l), ⓘ tips
instead of long notes, and the run's details in About this run."""

from __future__ import annotations

import re
from collections.abc import Iterator
from html import unescape
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from support.hub import make_snapshot
from support.web import KOREAN_WINDOWS, autosave, settings_client

from kitshot.core.age import WORDINGS
from kitshot.setup.models import REALVIS, HubCache
from kitshot.web.forms import BAND_TAGS


@pytest.fixture
def client(config_file: Path) -> Iterator[TestClient]:
    c = settings_client(config_file)
    yield c
    c.close()


def test_each_band_tag_is_part_of_its_wording_and_fits_men_and_women() -> None:
    """Men and women are chosen in Settings, so a look's words name neither (user, 2026-11-29)."""
    assert list(BAND_TAGS) == list(WORDINGS)
    gendered = {"girl", "boy", "woman", "man", "female", "male"}
    for wording, tags in BAND_TAGS.items():
        for tag in tags.split(", "):
            assert tag in WORDINGS[wording].text, wording
            assert not gendered & set(tag.split()), wording


def test_age_looks_are_named_with_their_words_and_an_empty_cell_is_not_used(
    client: TestClient,
) -> None:
    """Each look is a numbered row with its name and, in grey, a few of its prompt words; a look
    a table leaves out is an empty cell, "Not used", stored as "-" (Phase 17l; "-" before)."""
    page = unescape(client.get("/settings/advanced").text)
    assert (
        '<span class="look-no">1</span><span class="look-name">Child face</span></span>'
        '<span class="look-words muted small">child</span>'
    ) in page
    assert '<span class="look-words muted small">young adult</span>' in page
    for word in ("girl", "woman", "female"):
        assert word not in page.split('class="age-looks"')[1].split("</tbody>")[0]
    assert '<span class="look-no">6</span><span class="look-name">Young adult</span>' in page
    assert '<span class="look-no">11</span><span class="look-name">Middle-aged look</span>' in page
    assert '<span class="look-no">12</span><span class="look-name">Senior look</span>' in page
    assert re.search(
        r'name="age.b.W03" data-key data-default="" value="" placeholder="Not used"', page
    )
    korean = unescape(client.get("/settings/advanced", headers=KOREAN_WINDOWS).text)
    assert '<span class="look-name">어린 얼굴</span>' in korean
    assert '<span class="look-name">중년 외형</span>' in korean
    assert '<span class="look-name">장년 외형</span>' in korean
    assert 'placeholder="사용 안 함"' in korean
    data = autosave(client, **{"age.b.W03": "17"})
    assert data["ok"] and data["fields"]["age.b.W03"]["text"] == "17"
    assert "Age looks: Standard · Late teens not used → 17" in data["message"]
    back = autosave(client, **{"age.b.W03": ""})
    assert back["ok"] and back["fields"]["age.b.W03"] == {
        "value": "-", "text": "", "changed": False,
    }  # fmt: skip
    assert "Age looks: Standard · Late teens 17 → not used" in back["message"]
    # "-" is still taken, and shown empty.
    autosave(client, **{"age.b.W03": "17"})
    dash = autosave(client, **{"age.b.W03": "-"})
    assert dash["ok"] and dash["fields"]["age.b.W03"]["text"] == ""
    bad = autosave(client, **{"age.b.W03": "soon"})
    assert not bad["ok"] and "leave it empty if not used" in bad["errors"]["age.b.W03"]


def test_group_names_show_as_chips_in_labels_and_titles(client: TestClient) -> None:
    page = client.get("/settings/advanced").text
    standard = '<span class="grp grp-b" data-tip="One picture each at standard quality: strong and promising players in my league, continental competitions and my youth teams, and the press.">Standard</span>'
    assert f"Academy players stay in the {standard} group after they leave" in page
    assert f"<th>{standard}</th>" in page  # the quality table's column
    assert f'<th scope="row">{standard}</th>' in page  # the cutoffs table's row
    korean = client.get("/settings/advanced", headers=KOREAN_WINDOWS).text
    assert re.search(
        r'내 구단 출신 유스는 이적해도 <span class="grp grp-b" data-tip="[^"]+">표준</span> 그룹에 남기기',
        korean,
    )


def test_groups_drawn_automatically_are_tick_boxes(client: TestClient) -> None:
    page = client.get("/settings/advanced").text
    assert '<input type="hidden" name="schedule.auto_groups" data-key' in page
    for group in "abc":
        assert f'data-group-of="schedule.auto_groups" value="{group}" checked' in page
    data = autosave(client, **{"schedule.auto_groups": "a, c"})
    assert data["ok"]
    assert (
        "Groups drawn automatically Detailed, Standard, Light → Detailed, Light"
        in (data["message"])
    )
    page = client.get("/settings/advanced").text
    assert 'data-group-of="schedule.auto_groups" value="b" >' in page


def test_long_notes_are_tips_and_the_obvious_ones_are_gone(client: TestClient) -> None:
    page = unescape(client.get("/settings/advanced").text)
    assert '<p class="muted">Settings save' not in page  # in the heading's ⓘ (user, 2026-11-17)
    for gone in (
        "Thresholds re-classify",
        "The worker and the save watcher use it at once",
        "The install folder is found on this PC",
        "Without a photo means",
    ):
        assert gone not in page, gone
    tips = re.findall(r'<span class="tip" aria-hidden="true">(.*?)</span></span>', page, re.DOTALL)
    assert any(tip.startswith("Settings save automatically and apply at once") for tip in tips)
    assert any(tip.startswith("How much a new character's expression") for tip in tips)
    assert any(tip.startswith("When a picture is drawn again") for tip in tips)
    assert any(tip.startswith("Auto-configure sets the") for tip in tips)
    assert any(tip.startswith("The age each look starts at") for tip in tips)
    assert "Pictures with these words become much less likely." in tips
    korean = unescape(client.get("/settings/advanced", headers=KOREAN_WINDOWS).text)
    assert "금지어에 추가된 키워드를 포함하는 이미지가 생성될 가능성이 대폭 줄어듭니다." in korean


def test_about_this_run_has_what_left_the_dashboard(client: TestClient) -> None:
    page = unescape(client.get("/settings/advanced").text)
    assert "About this run" in page
    assert "Image model</th><td>not loaded" in page
    assert "This run</th><td>0 made, 0 sent to review" in page
    assert "Save watcher</th><td>off (" in page  # no watcher in this app
    status = client.get("/status").text
    assert "Rust code" not in status and "--no-watch" not in status
    assert "The worker draws manual requests first" not in status


def test_review_says_why_in_a_tip_and_an_empty_list_plainly(client: TestClient) -> None:
    page = client.get("/review").text
    assert re.search(r'<h1>Review <span class="info"', page)
    assert "Use Send to Review to pin a picture for later." in page
    assert "No pinned pictures or failed draws." in page
    korean = client.get("/review", headers=KOREAN_WINDOWS).text
    assert "나중에 볼 그림을 임시 고정할 수 있습니다." in korean
    assert "임시 고정한 그림이나 생성에 실패한 그림이 없습니다." in korean


def test_only_mounted_system_gets_updated_storage(config_file: Path, tmp_path: Path) -> None:
    calls = []
    (make_snapshot(tmp_path / "synthetic-model-cache", REALVIS) / "fixture.bin").write_bytes(
        b"fixture"
    )

    def cache():
        calls.append(True)
        return HubCache(tmp_path / "synthetic-model-cache")

    with settings_client(config_file, model_cache=cache) as c:
        calls.clear()
        d = autosave(c, headers={"X-Settings-View": "basic"}, **{"style.model": "realvis"})
        assert d["ok"] and "role-model-status" in d["parts"]
        assert not calls and "storage" not in d["parts"]
        headers = {"X-Settings-View": "advanced", "X-Settings-Panels": "quality,targets"}
        d = autosave(c, headers=headers, **{"style.staff_model": "zimage_turbo"})
        assert d["ok"] and not calls and "storage" not in d["parts"]
        headers["X-Settings-Panels"] += ",system"
        d = autosave(
            c, headers=headers, **{"style.journalist_model": "realvis", "media.journalists": ""}
        )
        assert calls == [True]
        fresh = c.get("/settings/advanced/panels/system").text
        assert d["parts"]["storage"].strip() in fresh
        assert "Used for Players · Journalists" in fresh
        calls.clear()
        d = autosave(c, headers=headers, **{"staff.enabled": ""})
        assert d["ok"] and "storage" not in d["parts"] and not calls


def test_existing_photo_switches_share_one_card(client: TestClient) -> None:
    keys = ("no_photo.enabled", "facepacks.ignore_at_my_club", "facepacks.ignore_everywhere")
    paths = ("/settings/advanced", "/settings/advanced/panels/targets")
    for changed in (False, True):
        if changed:
            saved = autosave(client, **dict.fromkeys(keys, "on"))
            assert saved["ok"] and all(saved["fields"][key]["changed"] for key in keys)
        for path in paths:
            page = client.get(path).text
            card = page.split('<fieldset id="section-existing_photos">', 1)[1].split(
                "</fieldset>", 1
            )[0]
            assert "<legend>Existing photos and facepacks</legend>" in card
            assert card.count("field-bool") == 3
            for key in keys:
                assert f'<input type="hidden" name="{key}" value="off">' in card
                assert f'<input type="checkbox" name="{key}" data-key' in card
            assert card.count("data-default-note") == 3
            assert card.count("data-default-note hidden") == (0 if changed else 3)
            assert card.count("data-use-default") == 3
            assert card.count("data-error") == 3
            assert "can be picked automatically using the same ability cutoffs as newgens" in card
            assert 'id="section-no_photo"' not in page
            assert 'id="section-facepacks"' not in page
