"""Deliberate failures selected only by runner self-tests."""


def script_exception(session):
    session.context.add_init_script(
        "document.addEventListener('DOMContentLoaded', () => { throw new Error('injected script exception'); });"
    )
    session.goto("/")


def wrong_dom(session):
    from playwright.sync_api import expect

    session.goto("/")
    expect(session.page.locator("html")).to_have_attribute("lang", "invalid", timeout=500)


def failed_request(session):
    session.goto("/")
    session.page.evaluate("fetch('/missing-browser-resource')")


def transport_failure(session):
    session.goto("/")
    session.page.route("**/missing-browser-resource", lambda route: route.abort("failed"))
    session.page.evaluate("fetch('/missing-browser-resource').catch(() => null)")


def external_request(session):
    session.goto("/")
    session.page.evaluate("fetch('https://invalid.example/blocked').catch(() => null)")


CASES = {
    "script-exception": script_exception,
    "wrong-dom": wrong_dom,
    "failed-request": failed_request,
    "transport-failure": transport_failure,
    "external-request": external_request,
}
