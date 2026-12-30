"""The Markdown ticket format and the workflow evidence schemas."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from scripts.review_inputs import WorkflowError, ensure_safe, scope_paths, within

TYPES = {"feat", "bug", "debt"}
STATUSES = ("backlog", "in-progress", "verify", "done")
ID = re.compile(r"(?:FEAT|BUG|DEBT)-[0-9]{3,}(?:\.[0-9]+)?")
FILENAME = re.compile(rf"({ID.pattern})-[a-z0-9]+(?:-[a-z0-9]+)*\.md")
HEADER = ("id", "type", "status", "priority", "area", "source", "created")
AC = re.compile(
    r"^([ \t]*[-*][ \t]+\[)([ xX])(\][ \t]+(?:\*\*)?(AC[1-9][0-9]*)\b[^\n]*)$",
    re.MULTILINE,
)
EVIDENCE_HEADING = re.compile(
    r"^##[ \t]+(?:Verification evidence|Workflow evidence|Review evidence|Implementation summary)[ \t]*(?:#+[ \t]*)?$",
    re.IGNORECASE,
)
TOP_HEADING = re.compile(r"^#{1,2}[ \t]+\S")
FENCE = re.compile(r"^ {0,3}([\x60]{3,}|~{3,})(.*)$")
BOX = re.compile(r"^([ \t]*[-*] \[)([ xX])(\] +)(.*)$")


def criteria(body: str, checked: set[str] | None = None) -> str:
    """Number legacy boxes in memory. When saving, change checkmarks only."""
    used = {m[4] for m in AC.finditer(body)}
    result = []
    index = 1
    active = False
    for line in body.splitlines(keepends=True):
        if line.startswith("## "):
            active = line.lower().startswith(
                ("## acceptance criteria", "## automated acceptance", "## manual and live checks")
            )
        if active and (box := BOX.fullmatch(line.rstrip("\n"))):
            match = AC.fullmatch(line.rstrip("\n"))
            if match:
                key = match[4]
            else:
                while f"AC{index}" in used:
                    index += 1
                key = f"AC{index}"
                used.add(key)
                if checked is None:
                    line = line[: box.start(4)] + key + " — " + line[box.start(4) :]
            if checked is not None:
                mark = "x" if key in checked else " "
                line = line[: box.start(2)] + mark + line[box.end(2) :]
        result.append(line)
    return "".join(result)


def stable_links(content: str) -> str:
    # Moving another ticket can change the directory in a relative link.
    return re.sub(
        r"(?<=\]\()(?:[./a-z-]+/)+((?:FEAT|BUG|DEBT)-\d+(?:\.\d+)?-[a-z0-9-]+\.md)", r"\1", content
    )


def _without_bookkeeping(body: str) -> str:
    """Drop all workflow sections while leaving Markdown examples and requirements intact."""
    retained: list[str] = []
    fence = ""
    skipping = False
    for line in body.splitlines(keepends=True):
        if match := FENCE.fullmatch(line.rstrip("\n")):
            marker, info = match.groups()
            if not fence:
                fence = marker
            elif marker.startswith(fence) and not info.strip():
                fence = ""
        elif not fence and TOP_HEADING.match(line):
            if EVIDENCE_HEADING.fullmatch(line.rstrip("\n")):
                skipping = True
                continue
            if skipping:
                while retained and not retained[-1].strip():
                    retained.pop()
                if retained:
                    retained.append("\n")
                skipping = False
        if not skipping:
            retained.append(line)
    return "".join(retained)


@dataclass(frozen=True)
class Ticket:
    path: Path
    text: str
    fields: dict[str, str]
    automated: dict[str, bool]
    manual: dict[str, bool]
    header_end: int

    @property
    def id(self) -> str:
        return self.fields["id"]

    @property
    def status(self) -> str:
        return self.fields["status"]

    def review_text(self) -> str:
        """Keep the original ticket and its requirements without prior conclusions."""
        return self.text[: self.header_end] + criteria(
            _without_bookkeeping(self.text[self.header_end :])
        )

    def content(self) -> str:
        """Strip lifecycle bookkeeping while keeping requirements and other edits."""
        source = self.review_text()
        source = re.sub(r"(?m)^status: [^\n]+", "status: <workflow>", source, count=1)
        source = re.sub(r"(?m)^commit: [^\n]+", "commit: <workflow>", source, count=1)
        return stable_links(AC.sub(lambda match: match[1] + " " + match[3], source)).rstrip() + "\n"

    def transition_text(self, status: str, checked: set[str]) -> str:
        header = re.sub(
            r"(?m)^status: [^\n]+", f"status: {status}", self.text[: self.header_end], count=1
        )
        body = self.text[self.header_end :]
        if status in {"verify", "done"}:
            body = criteria(body, checked)
        return header + body


def parse(path: Path, raw: str, *, archive: bool = False) -> Ticket:
    raw = raw.replace("\r\n", "\n")
    matched = FILENAME.fullmatch(path.name)
    if not matched or not raw.startswith("---\n"):
        raise WorkflowError("Invalid ticket filename or missing Markdown frontmatter")
    header_end = raw.find("\n---\n", 4)
    if header_end == -1:
        raise WorkflowError("Unterminated ticket frontmatter")
    fields: dict[str, str] = {}
    for line in raw[4:header_end].splitlines():
        key, separator, value = line.partition(": ")
        if not separator or key not in (*HEADER, "parent", "commit", "release") or key in fields:
            raise WorkflowError("Invalid or duplicate ticket field")
        value = value.strip()
        if value.startswith(('"', "'")):
            if len(value) < 2 or value[0] != value[-1]:
                raise WorkflowError("Unterminated ticket field")
            value = value[1:-1]
        if not value or any(char < " " for char in value):
            raise WorkflowError("Empty or invalid ticket field")
        fields[key] = value
    if not set(HEADER) <= fields.keys():
        raise WorkflowError("Missing required ticket fields")
    ticket_id = fields["id"]
    if ticket_id != matched[1] or fields["type"] != ticket_id.split("-")[0].lower():
        raise WorkflowError("Ticket ID, type and filename disagree")
    if int(ticket_id.split("-")[1].split(".")[0]) == 0:
        raise WorkflowError("Ticket numbering starts at 001")
    if fields["status"] not in STATUSES or fields["status"] != (
        "done" if archive else path.parent.name
    ):
        raise WorkflowError("Ticket status disagrees with its folder")
    try:
        created = date.fromisoformat(fields["created"])
        if created.isoformat() != fields["created"]:
            raise ValueError
    except ValueError as exc:
        raise WorkflowError("Invalid ticket creation date") from exc
    body = criteria(_without_bookkeeping(raw[header_end + 5 :]))
    if not re.search(r"(?m)^# \S", body):
        raise WorkflowError("Ticket needs a title")
    automated: dict[str, bool] = {}
    manual: dict[str, bool] = {}
    section = automated
    for line in body.splitlines():
        if re.match(r"^#{1,6} ", line):
            title = line.casefold()
            if re.search(r"\b(manual|live)\b", title):
                section = manual
            elif re.search(r"\b(acceptance|automated)\b", title):
                section = automated
        if match := AC.fullmatch(line):
            criterion = match[4]
            if criterion in automated or criterion in manual:
                raise WorkflowError("Duplicate acceptance criterion")
            section[criterion] = match[2].lower() == "x"
    if not automated:
        raise WorkflowError("Ticket needs at least one automated acceptance criterion")
    return Ticket(path, raw, fields, automated, manual, header_end + 5)


def descriptions(ticket: Ticket, acs: set[str]) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    selected: str | None = None
    for line in ticket.content().splitlines():
        if match := AC.fullmatch(line):
            selected = match[4] if match[4] in acs else None
            if selected:
                descriptions[selected] = match[3][1:].strip()
        elif selected and line.startswith(("  ", "\t")) and line.strip():
            descriptions[selected] += "\n" + line
        elif line.strip():
            selected = None
    return descriptions


def strings(values: Any, *, populate: bool = True) -> list[str]:
    if (
        not isinstance(values, (list, tuple))
        or (not values and populate)
        or any(not isinstance(value, str) or not value.strip() for value in values)
    ):
        raise WorkflowError("Expected a list of nonempty strings")
    return list(values)


def label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError("Expected a nonempty identifier")
    ensure_safe(value)
    return value


def waves_for(raw: Any, scope: tuple[str, ...], automated: set[str]) -> list[dict[str, Any]]:
    if (
        not isinstance(raw, (list, tuple))
        or not raw
        or any(not isinstance(wave, dict) for wave in raw)
    ):
        raise WorkflowError("A ticket requires at least one integrated wave")
    seen_waves: set[str] = set()
    all_acs: set[str] = set()
    waves = []
    for wave in raw:
        wave_id = label(wave.get("id"))
        depends_on = strings(wave.get("depends_on", []), populate=False)
        if wave_id in seen_waves or not set(depends_on) <= seen_waves:
            raise WorkflowError(
                "Wave identifiers must be unique and dependencies must precede them"
            )
        if waves and waves[-1]["id"] not in depends_on:
            raise WorkflowError("Each Kitshot wave must depend on the preceding wave")
        tasks = wave.get("tasks")
        if (
            not isinstance(tasks, (list, tuple))
            or not tasks
            or any(not isinstance(task, dict) for task in tasks)
        ):
            raise WorkflowError("A wave requires at least one task")
        task_scopes: list[str] = []
        normalized_tasks = []
        for task in tasks:
            paths = scope_paths(strings(task.get("scope")))
            if any(not any(within(path, base) for base in scope) for path in paths):
                raise WorkflowError("Task path is outside the ticket scope")
            if any(
                within(path, other) or within(other, path)
                for path in paths
                for other in task_scopes
            ):
                raise WorkflowError("Parallel task scopes overlap")
            task_scopes.extend(paths)
            acs = strings(task.get("acs"))
            if not set(acs) <= automated:
                raise WorkflowError("Task refers to an unknown automated AC")
            all_acs.update(acs)
            normalized_tasks.append(
                {
                    "owner": label(task.get("owner")),
                    "scope": list(paths),
                    "inputs": strings(task.get("inputs"), populate=False),
                    "outputs": strings(task.get("outputs")),
                    "acs": acs,
                }
            )
        required = strings(wave.get("required_checks"))
        if len(required) != len(set(required)):
            raise WorkflowError("Required check names must be unique")
        waves.append(
            {
                "id": wave_id,
                "depends_on": depends_on,
                "tasks": normalized_tasks,
                "required_checks": required,
            }
        )
        seen_waves.add(wave_id)
    if all_acs != automated:
        raise WorkflowError("Every automated AC must be assigned to a wave")
    return waves


def checks_for(raw: Any, acs: set[str], root: Path) -> list[dict[str, Any]]:
    """Parse evidence, preserving failed checks so a recorded failure supersedes a pass."""
    if (
        not isinstance(raw, (list, tuple))
        or not raw
        or any(not isinstance(check, dict) for check in raw)
    ):
        raise WorkflowError("No check evidence")
    checks = []
    names: set[str] = set()
    for check in raw:
        name = label(check.get("name"))
        command = label(check.get("command")).replace(str(root), ".")
        output = check.get("output")
        if not isinstance(output, str):
            raise WorkflowError("Check output must be text")
        output = output.replace(str(root), ".")
        ensure_safe(output)
        counts = {key: check.get(key) for key in ("exit_code", "passed", "failed", "skipped")}
        if any(
            type(value) is not int or (key != "exit_code" and value < 0)
            for key, value in counts.items()
        ):
            raise WorkflowError("Invalid exit code or pass/fail/skip counts")
        covered = strings(check.get("acs", []), populate=False)
        if name in names or not set(covered) <= acs:
            raise WorkflowError("Duplicate check or unknown acceptance criterion in check evidence")
        names.add(name)
        checks.append(
            {"name": name, "command": command, "output": output, "acs": covered, **counts}
        )
    return checks


def checks_pass(checks: list[dict[str, Any]], required: set[str], acs: set[str]) -> bool:
    names = {check["name"] for check in checks}
    covered = {ac for check in checks for ac in check["acs"]}
    return (
        required <= names
        and acs <= covered
        and all(check["exit_code"] == check["failed"] == check["skipped"] == 0 for check in checks)
        and all(check["passed"] > 0 for check in checks if check["acs"])
    )
