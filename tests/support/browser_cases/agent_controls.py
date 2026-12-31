"""Agent target disclosure, shared history and legacy role filters in Chromium."""

from functools import partial
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import urlsplit

from support.browser_cases.gallery_metadata import database, png
from support.browser_cases.settings_entry import select

BASIC = "/settings/basic"
ADVANCED = "/settings/advanced"
AGENTS = 'input[type="checkbox"][name="media.agents"]'


def seed_roles():
    """Add two grouped people and small synthetic pictures to the case-owned database."""
    master = Path(gettempdir()) / "data" / "masters" / "agent-controls.png"
    master.parent.mkdir(exist_ok=True)
    master.write_bytes(png((35, 80, 110)))
    with database() as conn:
        for uid, role in ((2001, "agent"), (2002, "intermediary")):
            conn.execute(
                "INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,"
                "at_my_club,in_my_league,in_continental,academy,media_role,group_name)"
                " VALUES(1,?,?,0,0,1,0,0,0,0,?,'b')",
                (uid, f"Synthetic {role}", role),
            )
            conn.execute(
                "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
                "negative_prompt,seed,master_path,is_current,created_at,check_result)"
                " VALUES(1,?,1,'initial','b','synthetic','','',1,'masters/agent-controls.png',1,"
                "'2026-12-30T12:00:00','{\"passed\":true}')",
                (uid,),
            )


def check_fold(page, *, enabled, suffix, expanded=False):
    from playwright.sync_api import expect

    fold = page.locator("#who details.basic-more[data-fold]")
    field = fold.locator(AGENTS)
    expect(field).to_have_count(1)
    expect(page.locator(AGENTS)).to_have_count(1)
    assert field.is_checked() == enabled
    assert fold.evaluate("(node) => node.open") == expanded
    count = fold.locator("[data-fold-count]")
    expect(count).to_have_text(f"{2 if enabled else 1}{suffix}")
    expect(count).to_be_visible()
    return field


def save_toggle(session, field, enabled, *, pending=None):
    from playwright.sync_api import expect

    page = session.page
    page.evaluate("window.agentEditPage = true")
    if pending is None:
        with session.wait_response("/settings/save", method="POST") as saved:
            field.set_checked(enabled)
    else:
        url = session.url + "/settings/save"
        held = []
        page.route(url, lambda route: held.append(route))
        with page.expect_request(url):
            field.set_checked(enabled)
        pending()
        assert len(held) == 1
        with session.wait_response("/settings/save", method="POST") as saved:
            held[0].fallback()
        page.unroute(url)
    result = saved.value.json()
    assert result["ok"] and result["changed"]
    assert result["fields"]["media.agents"]["value"] == enabled
    expect(page.locator("[data-save-status]")).to_have_class("save-status ok")
    assert page.evaluate("window.agentEditPage") is True


def check_filters(session, combined):
    from playwright.sync_api import expect

    page = session.page
    seed_roles()
    for path, rows in (
        ("/players", ".col-name a"),
        ("/gallery", ".thumb-name"),
    ):
        for role, present in (
            ("any", (2001, 2002)),
            ("agents", (2001, 2002)),
            ("agent", (2001,)),
            ("intermediary", (2002,)),
        ):
            with session.wait_response(path):
                session.goto(path if role == "any" else f"{path}?role={role}")
            select_role = page.locator('select[name="role"]')
            if path == "/players" and role == "any":
                page.locator(".filters-more summary").click()
            expect(select_role).to_be_visible()
            expect(select_role.locator('option[value="agents"]')).to_have_count(1)
            expect(select_role.locator('option[value="agents"]')).to_have_text(combined)
            expect(select_role).to_have_value(role)
            for legacy in ("agent", "intermediary"):
                expect(select_role.locator(f'option[value="{legacy}"]')).to_have_count(
                    int(role == legacy)
                )
            for uid in (2001, 2002):
                expect(page.locator(f'{rows}[href="/players/{uid}"]')).to_have_count(
                    int(uid in present)
                )


def controls(session, *, lang, suffix, combined, heading, journalist, agent):
    from playwright.sync_api import expect

    page = session.page
    with session.wait_response(BASIC):
        session.goto(BASIC)
    expect(page.locator("html")).to_have_attribute("lang", lang)
    check_fold(page, enabled=True, suffix=suffix)
    page.locator("#who details.basic-more summary").click()
    field = check_fold(page, enabled=True, suffix=suffix, expanded=True)
    save_toggle(
        session,
        field,
        False,
        pending=lambda: check_fold(page, enabled=False, suffix=suffix, expanded=True),
    )
    check_fold(page, enabled=False, suffix=suffix, expanded=True)

    with session.wait_response(ADVANCED):
        page.locator('nav.tabs a[href="/settings/advanced?panels=1"]').click()
        page.wait_for_url("**/settings/advanced?panels=1", wait_until="load")
    select(session, "targets", load=True)
    media = page.locator("#section-media")
    expect(media.locator("legend")).to_contain_text(heading)
    expect(media.locator("legend .info")).to_have_count(1)
    expect(media.locator("legend .info .tip")).to_contain_text(
        "기자회견" if lang == "ko" else "press-conference"
    )
    expect(media.locator("p.muted.small")).to_have_count(0)
    expect(media.locator('[data-field]:has([name="media.journalists"]) .name')).to_contain_text(
        journalist
    )
    expect(media.locator('[data-field]:has([name="media.agents"]) .name')).to_contain_text(agent)
    agent_tip = media.locator('[data-field]:has([name="media.agents"]) .info .tip')
    expect(agent_tip).to_have_count(1)
    expect(agent_tip).not_to_contain_text("FM 상태 코드" if lang == "ko" else "FM status")
    expect(
        media.locator('[data-field]:has([name="media.journalists"]) .info .tip')
    ).to_contain_text("기자회견" if lang == "ko" else "press-conference")
    advanced = media.locator(AGENTS)
    expect(advanced).not_to_be_checked()
    save_toggle(session, advanced, True)

    with session.wait_response(BASIC):
        page.locator('nav.tabs a[href="/settings/basic"]').click()
        page.wait_for_url("**/settings/basic", wait_until="load")
    check_fold(page, enabled=True, suffix=suffix)
    for action, enabled in (("undo", False), ("redo", True)):
        previous = page.url
        with (
            session.wait_response("/settings", method="POST", status=303),
            session.wait_response(BASIC),
        ):
            page.locator(f"[data-{action}]").click()
            page.wait_for_url(
                lambda url, previous=previous: url != previous and urlsplit(url).path == BASIC,
                wait_until="load",
            )
        check_fold(page, enabled=enabled, suffix=suffix)

    check_filters(session, combined)


CASES = {
    "agent-controls-en": partial(
        controls,
        lang="en",
        suffix=" on",
        combined="Agents and intermediaries",
        heading="Media and agents",
        journalist="Draw journalists",
        agent="Draw agents and intermediaries",
    ),
    "agent-controls-ko": partial(
        controls,
        lang="ko",
        suffix="개 켜짐",
        combined="에이전트·중개인",
        heading="미디어·에이전트",
        journalist="기자 그리기",
        agent="에이전트·중개인 그리기",
    ),
}
