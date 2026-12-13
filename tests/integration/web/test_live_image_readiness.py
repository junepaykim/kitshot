"""Controlled browser image completion never blocks live state acceptance."""

from support.paths import ROOT, TESTS

from kitshot.platform.procs import run_quiet


def test_shipped_live_image_readiness():
    run_quiet(
        ["node", str(TESTS / "integration/web/live_image_readiness.cjs")],
        cwd=ROOT,
        check=True,
        timeout=30,
    )
