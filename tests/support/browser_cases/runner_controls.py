"""Exercise the local fault injector and test-controlled worker through real requests."""

import re


def controls(session):
    from playwright.sync_api import expect

    page = session.page
    with session.wait_response("/events"):
        session.goto("/")
    state = page.locator(".side .side-state .dot-state")
    expect(state).to_have_class(re.compile(r"\bstate-starting\b"))
    session.fault_http("/__browser__/step", method="POST")
    with session.wait_response("/__browser__/step", method="POST", status=503):
        status = page.evaluate(
            """async () => (await fetch('/__browser__/step', {
                method: 'POST', headers: {['X-CSRF-Token']: document.querySelector('#csrf').value}
            })).status"""
        )
    assert status == 503
    expect(state).to_have_class(re.compile(r"\bstate-starting\b"))

    # The injected response was one-shot. The next call reaches the real app,
    # its security middleware, and the synthetic worker.
    with session.wait_response("/__browser__/step", method="POST"):
        delay = session.step_worker()
    assert delay is None or isinstance(delay, (int, float)), delay
    expect(state).not_to_have_class(re.compile(r"\bstate-starting\b"))


CASES = {"runner-controls": controls}
