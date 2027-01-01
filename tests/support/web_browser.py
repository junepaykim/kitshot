"""Real loopback server and optional, separately installed Playwright driver.

The server runs in the prepared Kitshot interpreter. The driver imports only the
standard library and Playwright, so its interpreter need not contain Kitshot.
"""

from __future__ import annotations

import argparse
import importlib
import os
import pkgutil
import shutil
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

from support.paths import TESTS

TIMEOUT_MS = 10_000
CASE_TIMEOUT = 90
Case = Callable[["BrowserSession"], None]


def discover(*, faults: bool = False) -> dict[str, Case]:
    from support import browser_cases

    cases = {}
    for module in pkgutil.iter_modules(browser_cases.__path__):
        if module.name.startswith("_") != faults:
            continue
        registered = importlib.import_module(f"{browser_cases.__name__}.{module.name}").CASES
        for name, case in registered.items():
            if name in cases:
                raise ValueError(f"duplicate browser case {name}")
            cases[name] = case
    if not faults:
        from support.web_profile import browser_regression

        cases["profile-live"] = browser_regression
    return cases


@contextmanager
def served_app(
    root: Path, *, case: str = "", workload=None, recorder=None, counts=None
) -> Iterator[str]:
    from kitshot.persistence import db
    from kitshot.runtime.composition import ServerThread
    from kitshot.web.app import AppContext, create_app
    from support.config import write_config
    from support.web import fake_worker, players_world, synced

    # Use the same Animagine women style as the HTTP fixtures so FakeTagger
    # can pass portraits for cases that step the worker.
    config = write_config(root, style=workload is not None, hide_abilities=True)
    (root / "fm").mkdir()
    cache = root / "models"
    cache.mkdir()
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            'model_cache_dir = ""', f'model_cache_dir = "{cache.as_posix()}"'
        ),
        encoding="utf-8",
    )
    if workload is None:
        db_path = synced(config, players_world())
    else:
        from kitshot.persistence.settings import load_settings
        from kitshot.web import guide
        from support.web_profile import seed, seed_model_markers, world

        db_path = synced(config, world(workload))
        counts.update(seed(root, db_path, workload))
        counts["model_markers"] = seed_model_markers(
            cache, load_settings(defaults_path=config).style
        )
        guide.close(root / "data")
    if recorder is not None:
        recorder.capture = True
    with closing(db.connect(db_path)) as conn:
        worker = fake_worker(config, db_path, conn=conn)
        ctx = AppContext(db_path, config, worker)
        if workload is not None:
            from kitshot.web.context import ModelStatusProvider

            recorder.worker = worker
            ctx.models = ModelStatusProvider(lambda: cache)
        if case == "page-scripts-services":
            from support.browser_cases.page_scripts import configure_context

            configure_context(ctx, root)
        with recorder.span("app_create") if recorder is not None else nullcontext():
            app = create_app(ctx)

        @app.post("/__browser__/step")
        def step() -> dict:
            # Only the synthetic app has this endpoint. The normal CSRF and origin
            # middleware still applies. No background worker runs between steps.
            return {"delay": worker.step()}

        if recorder is not None:
            from support.web_profile import wrap_handlers

            wrap_handlers(app, recorder)
            app.add_middleware(recorder.middleware)
        server = ServerThread(app, "127.0.0.1", 0)
        try:
            server.start()
            port = server.server.servers[0].sockets[0].getsockname()[1]
            yield f"http://127.0.0.1:{port}"
        finally:
            server.stop()
            worker.stop()
            if server.running or not app.state.closing.is_set():
                raise RuntimeError("browser case server or live streams did not stop")


class BrowserSession:
    """Case-owned page, event waits, and narrowly scoped fault allowances."""

    def __init__(self, context: Any, url: str) -> None:
        self.context = context
        self.url = url
        self.errors: list[str] = []
        self.responses: list[tuple[str, int]] = []
        self.expected_http: dict[tuple[str, int], int] = {}
        self.expected_aborts: dict[str, int] = {}
        self.closing = False
        context.on("page", self._watch_page)
        context.on("response", self._response)
        context.on("requestfailed", self._failed)
        context.route("**/*", self._route)
        context.route_web_socket("**/*", self._websocket)
        initial_pages = context.pages
        self.page = initial_pages[0] if initial_pages else context.new_page()
        # The persistent context starts with an already-created blank page.
        for page in initial_pages:
            self._watch_page(page)

    def _watch_page(self, page: Any) -> None:
        page.on("pageerror", lambda error: self.errors.append(f"page error: {error}"))

    def _route(self, route: Any) -> None:
        if not route.request.url.startswith(self.url + "/"):
            self.errors.append(f"external request denied: {route.request.url}")
            route.abort()
        else:
            route.continue_()

    def _websocket(self, route: Any) -> None:
        self.errors.append(f"unexpected websocket denied: {route.url}")
        route.close()

    def _response(self, response: Any) -> None:
        path = urlsplit(response.url).path
        status = response.status
        self.responses.append((path, status))
        if status >= 400:
            key = (path, status)
            if self.expected_http.get(key, 0):
                self.expected_http[key] -= 1
            else:
                self.errors.append(f"HTTP {status}: {response.url}")

    def _failed(self, request: Any) -> None:
        path = urlsplit(request.url).path
        if request.failure == "net::ERR_ABORTED":
            if self.closing:
                return  # Explicit context teardown cancels pending requests.
            # EventSource is intentionally closed by the application on navigation.
            if (
                path == "/events"
                and request.resource_type == "eventsource"
                and request.url.startswith(self.url + "/")
            ):
                return
            if self.expected_aborts.get(path, 0):
                self.expected_aborts[path] -= 1
                return
        self.errors.append(f"request failed: {request.method} {request.url}: {request.failure}")

    def goto(self, path: str) -> Any:
        return self.page.goto(self.url + path, wait_until="load")

    def wait_response(self, path: str, *, method: str = "GET", status: int = 200) -> Any:
        """Use with an action to wait for the matching actual network response."""
        return self.page.expect_response(
            lambda r: (
                urlsplit(r.url).path == path and r.request.method == method and r.status == status
            ),
            timeout=TIMEOUT_MS,
        )

    def fault_http(self, path: str, status: int = 503, *, method: str = "GET") -> None:
        """Fail the next matching local request, and require that fault to be observed."""

        def pattern(url: str) -> bool:
            return url.startswith(self.url + "/") and urlsplit(url).path == path

        def inject(route: Any) -> None:
            if route.request.method != method:
                route.fallback()
                return
            self.context.unroute(pattern, inject)
            route.fulfill(status=status, body="synthetic browser fault")

        key = (path, status)
        self.expected_http[key] = self.expected_http.get(key, 0) + 1
        self.context.route(pattern, inject)

    def step_worker(self) -> Any:
        """Advance the fake worker by one pass through the protected test endpoint."""
        response = self.page.evaluate(
            """async () => {
                const result = await fetch('/__browser__/step', {
                    method: 'POST', headers: {['X-CSRF-Token']: document.querySelector('#csrf').value}
                });
                if (!result.ok) throw new Error('worker step: ' + result.status);
                return result.json();
            }"""
        )
        return response["delay"]

    def check(self) -> None:
        for key, count in self.expected_http.items():
            if count:
                self.errors.append(f"expected HTTP fault not seen: {key} ({count})")
        for path, count in self.expected_aborts.items():
            if count:
                self.errors.append(f"expected abort not seen: {path} ({count})")
        if self.errors:
            raise AssertionError("\n".join(self.errors))


def drive(name: str, url: str, root: Path, *, faults: bool) -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is unavailable in the selected interpreter") from exc

    case = discover(faults=faults)[name]
    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            root / "profile",
            headless=True,
            locale="ko-KR" if name.endswith("-ko") else "en-US",
            service_workers="block",
            accept_downloads=False,
            args=[
                "--disable-background-networking",
                f"--proxy-server={url}",
                "--proxy-bypass-list=127.0.0.1",
                f"--disk-cache-dir={root / 'browser-cache'}",
                "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
            ],
        )
        session = None
        try:
            context.set_default_timeout(TIMEOUT_MS)
            session = BrowserSession(context, url)
            case(session)
        finally:
            if session is not None:
                session.closing = True
            try:
                context.close()
            finally:
                if session is not None:
                    session.check()


def run_case(name: str, *, faults: bool = False, python: str | None = None) -> None:
    from kitshot.platform.procs import run_quiet

    interpreter = python or os.environ.get("KITSHOT_PLAYWRIGHT_PYTHON") or sys.executable
    if not shutil.which(interpreter):
        raise RuntimeError(f"browser interpreter not found: {interpreter}")
    with TemporaryDirectory(prefix="kitshot-browser-") as directory:
        root = Path(directory)
        recorder = None
        workload = None
        instrumentation = nullcontext()
        if name == "profile-live":
            from support.web_profile import Recorder, Workload, instrument

            recorder = Recorder(ledger=root / "profile-events.jsonl", capture=False)
            workload = Workload(25)
            instrumentation = instrument(recorder)
        with (
            instrumentation,
            served_app(root, case=name, recorder=recorder, workload=workload, counts={}) as url,
        ):
            print(f"{name}: loopback {url} in {root}", flush=True)
            env = {
                **os.environ,
                "PYTHONPATH": str(TESTS),
                "PYTHONDONTWRITEBYTECODE": "1",
                "XDG_CONFIG_HOME": str(root / "xdg-config"),
                "TMPDIR": str(root),
                "TMP": str(root),
                "TEMP": str(root),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
            command = [interpreter, "-m", "support.web_browser", name, url, str(root)]
            if faults:
                command.append("--faults")
            run_quiet(command, env=env, check=True, timeout=CASE_TIMEOUT)
        if recorder is not None:
            from support.web_profile import validate_live_attribution

            validate_live_attribution(recorder.report())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--case", action="append")
    parser.add_argument("--faults", action="store_true", help="select runner self-test cases")
    args = parser.parse_args(argv)
    cases = discover(faults=args.faults)
    names = list(cases) if args.all else args.case
    if not names:
        print("FAIL: no browser cases selected", file=sys.stderr)
        return 1
    failed = 0
    for name in names:
        try:
            if name not in cases:
                raise ValueError(f"unknown browser case: {name}")
            run_case(name, faults=args.faults)
        except Exception as exc:  # noqa: BLE001 - report each case and continue
            print(f"FAIL {name}: {exc}", file=sys.stderr, flush=True)
            failed += 1
        else:
            print(f"PASS {name}", flush=True)
    print(f"{len(names) - failed} passed, {failed} failed")
    return int(bool(failed))


if __name__ == "__main__":
    driver = argparse.ArgumentParser()
    driver.add_argument("name")
    driver.add_argument("url")
    driver.add_argument("root", type=Path)
    driver.add_argument("--faults", action="store_true")
    args = driver.parse_args()
    try:
        drive(args.name, args.url, args.root, faults=args.faults)
    except Exception:  # noqa: BLE001 - report driver failure with case identity
        import traceback

        print(f"Browser case {args.name} failed", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)
