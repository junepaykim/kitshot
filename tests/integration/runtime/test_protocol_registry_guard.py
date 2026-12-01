"""Guard the RPC and worker pipe registries across the runtime module split."""

from __future__ import annotations

import ast
import inspect
import json
import os
import threading
from collections.abc import Iterable, Iterator
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from queue import Queue
from textwrap import dedent
from types import ModuleType

import pytest

from kitshot.persistence.settings import load_paths
from kitshot.platform import procs
from kitshot.platform.pipes import encode
from kitshot.runtime import companion_process, worker_process
from kitshot.runtime.worker_process import WorkerProxy


def _runtime_module(name: str, original: ModuleType) -> ModuleType:
    name = f"kitshot.runtime.{name}"
    return import_module(name) if find_spec(name) is not None else original


rpc = _runtime_module("companion_rpc", companion_process)
server = _runtime_module("companion_server", companion_process)
child = _runtime_module("worker_child", worker_process)
wire = _runtime_module("worker_wire", worker_process)


def _nodes[T: ast.AST](source: object, kind: type[T]) -> Iterator[T]:
    tree = ast.parse(dedent(inspect.getsource(source)))
    return (node for node in ast.walk(tree) if isinstance(node, kind))


def _wire_fields(source: object, field: str) -> Iterator[ast.expr]:
    for message in _nodes(source, ast.Dict):
        for key, value in zip(message.keys, message.values, strict=True):
            if isinstance(key, ast.Constant) and key.value == field:
                yield value


def _call_literals(source: object, **positions: int) -> set[str]:
    """Literal wire names at RPC/command call sites, including the threaded stop send."""
    names = set()
    for call in _nodes(source, ast.Call):
        target, args = call.func, call.args
        if isinstance(target, ast.Attribute) and target.attr == "Thread":
            keywords = {kw.arg: kw.value for kw in call.keywords}
            thread_args = keywords.get("args")
            if "target" not in keywords or not isinstance(thread_args, ast.Tuple):
                continue
            target, args = keywords["target"], thread_args.elts
        if isinstance(target, ast.Attribute) and target.attr in positions:
            arg = args[positions[target.attr]]
            if isinstance(arg, ast.Name) and arg.id in {"method", "cmd"}:
                continue  # forwarding a name supplied by the caller
            assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), ast.unparse(arg)
            names.add(arg.value)
    return names


def _pattern_strings(pattern: ast.pattern) -> set[str]:
    return {
        node.value.value
        for node in ast.walk(pattern)
        if isinstance(node, ast.MatchValue)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }


def _branches(source: object, selector: str) -> set[str]:
    """Only count cases and equality tests on the protocol discriminator."""
    names = set()
    for branch in _nodes(source, ast.Match):
        subject = branch.subject
        if isinstance(subject, ast.IfExp):  # _read_commands guards against a bad JSON line
            subject = subject.body
        if ast.unparse(subject) == selector:
            for case in branch.cases:
                names.update(_pattern_strings(case.pattern))
    for compare in _nodes(source, ast.Compare):
        if ast.unparse(compare.left) == selector and isinstance(compare.ops[0], ast.Eq):
            value = compare.comparators[0]
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                names.add(value.value)
    return names


def _read_cpu_requests(commands: Iterable[str], inbox: Queue) -> None:
    stopped = threading.Event()
    stopped.set()  # the EOF watchdog can return immediately in this synchronous test
    server._read_cpu_requests(commands, inbox, stopped, "session")


def test_companion_rpc_registry() -> None:
    remote = set()
    for source in (rpc.RemoteCompanion, rpc.RemoteFiles, rpc.Requests):
        remote.update(_call_literals(source, call=0, request=0, _await_capacity=0))
    parent = _call_literals(WorkerProxy, request=0)
    dispatched = _branches(server._dispatch, "method")
    assert dispatched - remote == {"fence"}  # the supervisor fences between GPU children
    assert remote | parent == dispatched

    shutdown = _call_literals(companion_process.CompanionChild, request=0)
    assert shutdown == _branches(server.serve_companion, "request.get('method')") == {"shutdown"}
    assert shutdown.isdisjoint(dispatched)

    # The reader recognizes cancellation before the dispatcher can block on SQLite.
    # All methods, including these controls, must still reach the FIFO in wire order.
    reader_cases = set()
    for mapping in _nodes(server._read_cpu_requests, ast.MatchMapping):
        for key, pattern in zip(mapping.keys, mapping.patterns, strict=True):
            if isinstance(key, ast.Constant) and key.value == "method":
                reader_cases.update(_pattern_strings(pattern))
    assert reader_cases == {
        "try_claim", "admit_mask", "retry_publish",
        "abort", "cancel_mask", "cancel_publish",
        "fence", "drain", "shutdown",
    }  # fmt: skip
    methods = sorted(dispatched | shutdown)
    assert reader_cases <= set(methods)

    messages: list[dict] = []
    requests = rpc.Requests(messages.append, "session")
    for method in methods:
        requests.request(method)
    inbox = Queue()
    _read_cpu_requests(map(encode, messages), inbox)
    forwarded = [request["method"] for request, _ in iter(inbox.get_nowait, None)]
    assert forwarded == methods


@pytest.mark.parametrize(
    ("admit", "args", "cancel", "key", "barrier"),
    [
        ("try_claim", {"selected": {"id": 7, "revision": 2}}, "abort", {"claim": "7:3"}, "fence"),
        ("admit_mask", {"ticket": "t"}, "cancel_mask", {"ticket": "t"}, "drain"),
        (
            "retry_publish",
            {"career_id": 1, "interruptible": True},
            "cancel_publish",
            {"career_id": 1},
            "shutdown",
        ),
    ],
)
def test_reader_signals_pending_admission_before_dispatch(
    admit: str, args: dict, cancel: str, key: dict, barrier: str
) -> None:
    inbox = Queue()

    def commands() -> Iterator[str]:
        for method, fields in ((cancel, key), (barrier, {})):
            yield encode({"session": "session", "method": admit, "args": args})
            request, waiting = inbox.get_nowait()
            assert request["method"] == admit and waiting is not None and not waiting.is_set()
            yield encode({"session": "session", "method": method, "args": fields})
            request, token = inbox.get_nowait()
            assert request["method"] == method and token is None
            assert waiting.is_set()  # before EOF, which would also set the event

    _read_cpu_requests(commands(), inbox)
    assert inbox.get_nowait() is None


def test_worker_message_types_have_parent_handlers() -> None:
    sent = set()
    producers = (
        child.ChildLink,
        child.serve_child,
        child._ForwardHandler,
        child._read_commands,
        child._apply_skips,
        child._route_replies,
        wire.line_to_json,
        rpc.Requests,
    )
    for source in producers:
        for value in _wire_fields(source, "type"):
            assert isinstance(value, ast.Constant) and isinstance(value.value, str)
            sent.add(value.value)
    # _observe mirrors companion state. GPU stdout is routed in these two methods.
    selector = "message.get('type')"
    handled = _branches(WorkerProxy._run_child, selector)
    handled |= _branches(WorkerProxy._receive, selector)
    assert {
        "status", "line", "log", "generate-now-finished", "skip-result",
        "cpu-request", "input-closed", "exit",
    } <= sent <= handled  # fmt: skip


def test_worker_commands_have_child_handlers() -> None:
    sent = set()
    for value in _wire_fields(WorkerProxy, "cmd"):
        if isinstance(value, ast.Name) and value.id == "cmd":
            sent.update(_call_literals(WorkerProxy, _send=0, _send_to=1))
        else:
            assert isinstance(value, ast.Constant) and isinstance(value.value, str)
            sent.add(value.value)
    selector = "message.get('cmd')"
    controls = _branches(child._read_commands, selector)
    replies = _branches(child._route_replies, selector)
    assert {"pause", "resume", "generate-now", "wake", "skip", "stop"} <= controls
    assert replies == {"cpu-reply"}
    assert sent == controls | replies


def _run_endpoint(config: Path, command: str, *messages: dict) -> list[dict]:
    session_env = {
        companion_process.SESSION_ENV: "session",
        "KITSHOT_COMPANION_DB": str(load_paths(config).db_path),
    }
    result = procs.run_quiet(
        procs.cli_command(None, command, config=config),
        env={**os.environ, **session_env},
        input="".join(map(encode, messages)),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return [json.loads(line) for line in result.stdout.splitlines()]


def test_worker_exit_is_the_last_message(config_file: Path) -> None:
    messages = _run_endpoint(config_file, "worker", {"cmd": "resume"})
    # EOF drives the real service to a graceful stop after its command reader finishes.
    types = [message["type"] for message in messages]
    assert "status" in types[:-1]
    assert types.count("exit") == 1
    assert messages[-1] == {"type": "exit", "reason": "stopped", "message": None, "job": None}


def test_companion_shutdown_ack_is_the_last_message(config_file: Path) -> None:
    request = {"type": "cpu-request", "session": "session", "args": {}}
    messages = _run_endpoint(
        config_file,
        "companion",
        {**request, "id": 1, "method": "poll"},
        {**request, "id": 2, "method": "shutdown"},
    )
    assert any(m["type"] == "cpu-reply" and m["id"] == 1 for m in messages[:-1])
    assert [m["id"] for m in messages if m["type"] == "drained"] == [2]
    assert messages[-1]["type"] == "drained"
