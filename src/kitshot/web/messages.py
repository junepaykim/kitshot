"""What the pipeline's results say on the page, in the request's language.

The pipeline keeps its own English summaries for logs and the command line; the pages word
the same fields through the message catalog.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from kitshot.core.classify import Why
from kitshot.core.cutoffs import Met, share_text
from kitshot.core.estimate import QueueEstimate
from kitshot.core.problems import UNKNOWN, diagnose, problem_values
from kitshot.i18n import Translator
from kitshot.pipeline.manual import (
    REFUSAL_CODES,
    REFUSALS,
    ActionResult,
    ManualError,
    RemovalResult,
    RemovalUndoResult,
)
from kitshot.pipeline.reclassification import GROUP_COUNT_KEYS, ChangeReport
from kitshot.runtime.contracts import PollerStatus, WorkerStatus

WAITING_FOR_FM = frozenset({"fm_running", "fm_unknown"})


def generate_now_offer(worker: WorkerStatus | None, estimate: QueueEstimate | None) -> str | None:
    """Why Generate now would change something, which its button's tip says (Phase 17e):
    "fm" while the worker waits for FM27 to close, "held" while pictures wait in groups not
    drawn automatically, "both"; None when it would do nothing, so the button is not shown."""
    if worker is None or worker.gpu_fault or worker.generate_now:
        return None
    fm = worker.reason in WAITING_FOR_FM
    held = bool(estimate and estimate.held)
    if fm and held:
        return "both"
    return "fm" if fm else "held" if held else None


def skip_offer(worker: WorkerStatus | None, estimate: QueueEstimate | None) -> bool:
    """Whether Skip is shown (Phase 17m, D8): while a picture is being drawn and the worker
    would draw another one after it; otherwise the skipped picture would come straight back."""
    if worker is None or worker.current is None or worker.state != "running" or not estimate:
        return False
    return (estimate.queued if worker.generate_now else estimate.will_draw) > 0


def manual_summary(result: ActionResult, t: Translator) -> str:
    """ "3 queued, 1 pinned (already have a picture)" and the like."""
    parts = []
    if result.queued:
        parts.append(t("manual.queued", count=len(result.queued)))
    if result.pinned:
        parts.append(t("manual.pinned", count=len(result.pinned)))
    if result.skipped:
        why = "; ".join(sorted({refusal_text(reason, t) for _, reason in result.skipped}))
        parts.append(t("manual.skipped", count=len(result.skipped), why=why))
    return t("manual.join").join(parts) or t("manual.nothing")


def removal_summary(result: RemovalResult, t: Translator) -> tuple[str, list[dict[str, Any]]]:
    skipped = []
    for uid, reason in result.skipped:
        if reason == f"no player {uid} in this career":
            why = t("manual.error.no_player", uid=uid)
        elif reason == REFUSALS["no_picture"]:
            why = t("gallery.remove_no_picture")
        else:
            why = refusal_text(reason, t)
        skipped.append({"uid": uid, "reason": why})
    message = t("gallery.remove_summary", removed=len(result.removed), skipped=len(skipped))
    if skipped:
        message += " " + t("manual.join").join(
            f"{item['uid']}: {item['reason']}" for item in skipped
        )
    if result.removed:
        message += " " + t("msg.reload_hint")
    return message, skipped


def removal_undo_summary(result: RemovalUndoResult, t: Translator) -> str:
    message = t("gallery.undo_summary", restored=len(result.restored), skipped=len(result.skipped))
    if result.restored:
        message += " " + t("msg.reload_hint")
    return message


def sentence(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}."


def report_summary(report: ChangeReport, t: Translator) -> str:
    """The group counts that changed and what happened to the queue, on one line."""
    parts = []
    counts = t("manual.join").join(
        t(
            "report.count",
            name=t("report.tracked") if k == "tracked" else t(f"group.{k}"),
            before=report.before[k],
            after=report.after[k],
        )
        for k in GROUP_COUNT_KEYS
        if report.before[k] != report.after[k]
    )
    if counts:
        parts.append(counts)
    queued = sum(report.enqueue.values())
    queue = [
        t(key, count=n, age=report.age_queued)
        for n, key in (
            # How many of them re-draw a new age look, when any do (Phase 17l).
            (queued, "report.queued_age" if report.age_queued else "report.queued"),
            (report.updated, "report.updated"),
            (report.cancelled, "report.cancelled"),
        )
        if n
    ]
    if queue:
        parts.append(t("report.queue", what=t("manual.join").join(queue)))
    return "; ".join(parts) or t("report.unchanged")


def drawing_key(kind: str, t: Translator, fallback: str) -> str:
    """The sentence for a picture being drawn, one per job kind ("worker.drawing.<kind>"), so
    an upgrade names its group once: "Upgrading {name} to {group}" (Phase 17e). `fallback`
    (with {kind}) for a kind the catalog does not word."""
    key = f"worker.drawing.{kind}"
    return key if kind and t.has(key) else fallback


def worker_sentence(status: WorkerStatus, t: Translator) -> str:
    """Localize the worker's reason and any drawing-device execution observation."""
    execution = zimage_sentence(status, t)
    if (
        execution
        and status.state == "waiting"
        and status.reason
        in ("retrying", "zimage_insufficient_free_memory", "zimage_recheck_memory")
        and status.zimage
        and status.zimage["mode"] == "waiting"
    ):
        return execution
    reason = _worker_reason_sentence(status, t)
    return f"{reason} · {execution}" if execution else reason


def zimage_sentence(status: WorkerStatus, t: Translator) -> str:
    observation = status.zimage
    if not isinstance(observation, Mapping):
        return ""
    if status.current and status.current.admitted_model not in (None, "zimage_turbo"):
        return ""
    mode, reason = observation.get("mode"), observation.get("reason")
    if mode not in ("normal", "reduced", "waiting") or not isinstance(reason, str):
        return ""
    if status.paused or status.state in (
        "idle",
        "paused",
        "stopped",
        "error",
        "gpu-fault",
        "setup",
    ):
        return ""
    if reason == "zimage_oom_retry" and status.reason != "drawing":
        return ""
    if mode == "waiting" and status.reason not in (
        "drawing",
        "retrying",
        "zimage_insufficient_free_memory",
        "zimage_recheck_memory",
    ):
        return ""
    reason_key = f"hardware.zimage.reason.{reason}"
    if not t.has(reason_key):
        return ""
    device, tier = observation.get("device"), observation.get("tier")
    if device is not None and (type(device) is not int or device < 0):
        return ""
    if tier is not None and (type(tier) is not int or tier <= 0):
        return ""
    unknown = t("worker.zimage.unknown")
    return t(
        "worker.zimage.status",
        device=device if device is not None else unknown,
        tier=t("worker.zimage.tier", gb=tier) if tier is not None else unknown,
        mode=t(f"hardware.zimage.mode.{mode}"),
        reason=t(reason_key),
    )


def _worker_reason_sentence(status: WorkerStatus, t: Translator) -> str:
    """What the worker is doing or waiting for, in plain words: its reason code worded by the
    catalog ("worker.reason.<code>"), or its English detail line when it gives none."""
    key = f"worker.reason.{status.reason}"
    if not status.reason or not t.has(key):
        return status.detail
    values = dict(status.values)
    if status.reason == "drawing":
        if status.current and status.current.season_outfit:
            values["kind"] = status.current.display_kind
        key = drawing_key(str(values.get("kind") or ""), t, key)
    if status.reason == "card_blocked":
        problem = values.get("problem_key") or values["problem"]
        values["why"] = t(f"hardware.{problem}", **values)
    if "kind" in values:
        values["kind"] = t(f"kind.{values['kind']}")
    if "group" in values:
        values["group"] = t(f"group.{str(values['group']).lower()}")
    if "groups" in values:
        values["groups"] = ", ".join(
            t(f"group.{g.strip().lower()}") for g in str(values["groups"]).split(",")
        )
    if "cause" in values:
        values["cause"] = t(f"worker.cause.{values['cause']}")
    if "review" in values:
        review = values.pop("review")
        name = values.get("name", "")
        values["then"] = (
            t("worker.then.review" if review else "worker.then.queue", name=name) if name else ""
        )
    try:
        return t(key, **values)
    except (KeyError, IndexError, ValueError):  # a value missing: the English line instead
        return status.detail


WATCHER_TONES = {
    "synced": "ok",
    "settling": "accent",
    "due": "accent",
    "syncing": "accent",
    "not set": "warn",
    "error": "bad",
    "stopped": "bad",
}
"""The save watcher's badge colour by state (Phase 17i); grey for the rest."""


def short_time(stamp: str, today: str | None = None) -> str:
    """ "YYYY-MM-DD HH:MM" as "HH:MM" when it is today, else as it is."""
    today = today or datetime.now().strftime("%Y-%m-%d")
    day, _, time = stamp.partition(" ")
    return time if day == today and time else stamp


@dataclass(frozen=True, slots=True)
class WatcherLine:
    """The save watcher on the Log page (Phase 17i): a badge, then what it is about."""

    badge: str
    tone: str
    text: str
    checked: str | None
    error: str | None
    """An error's own text, folded away under Technical details."""


def watcher_line(status: PollerStatus, t: Translator, today: str | None = None) -> WatcherLine:
    """The watcher's state as a badge and its reason in the page's language
    ("log.watcher.<reason>"); its English line when the reason is unknown."""
    state_key = "log.watcher_state." + status.state.replace(" ", "_")
    badge = t(state_key) if t.has(state_key) else status.state
    values = dict(status.values)
    error = values.pop("error", None)
    if "saved" in values:
        values["saved"] = short_time(str(values["saved"]), today)
    key = f"log.watcher.{status.reason}"
    if status.reason == "no_save" and values.get("folders"):
        key = "log.watcher.no_save_in"
    text = status.detail
    if status.reason and t.has(key):
        try:
            text = t(key, **values)
        except (KeyError, IndexError, ValueError):  # a value missing: the English line instead
            text = status.detail
    return WatcherLine(
        badge=badge,
        tone=WATCHER_TONES.get(status.state, ""),
        text=text,
        checked=status.checked,
        error=str(error) if error else None,
    )


def side_line(side: Mapping[str, Any], t: Translator) -> str:
    """The sidebar's state in a few words (Phase 17d): "Generating · 821 left". The worker's
    reason in short ("worker.short.<code>"), or its state's name when it gives none."""
    state, reason, queued = side.get("state"), side.get("reason"), side.get("queued") or 0
    if not state:
        return ""
    key = f"worker.short.{reason}"
    words = t(key) if reason and t.has(key) else t(f"worker.state.{state}")
    return t("side.left", words=words, count=queued) if queued else words


def seconds_since(iso: str | None, now: datetime | None = None) -> float | None:
    """Seconds from an ISO 8601 time (WorkerStatus.since) to now; None without one."""
    if not iso:
        return None
    try:
        then = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=UTC)
    return max(0.0, ((now or datetime.now(UTC)) - then).total_seconds())


def duration(seconds: float, t: Translator) -> str:
    """ "45 s", "12 min", "2 h 5 min": rounded up to the unit shown."""
    if seconds < 60:
        return t("dur.seconds", count=max(1, math.ceil(seconds)))
    minutes = math.ceil(seconds / 60)
    if minutes < 60:
        return t("dur.minutes", count=minutes)
    hours, rest = divmod(minutes, 60)
    if rest == 0:
        return t("dur.hours", count=hours)
    return t("dur.hours_minutes", hours=hours, minutes=rest)


def clock(seconds: float, t: Translator) -> str:
    """Time gone by, as a ticking clock shows it (Phase 17e): "19 s", "1 min 5 s", "1 h 2 min";
    rounded down, so it never runs ahead (app.js `clockText` words it the same way)."""
    whole = max(0, math.floor(seconds))
    if whole < 60:
        return t("dur.seconds", count=whole)
    minutes = whole // 60
    if minutes < 60:
        return t("dur.minutes_seconds", minutes=minutes, seconds=whole % 60)
    return t("dur.hours_minutes", hours=minutes // 60, minutes=minutes % 60)


def band_name(wording: str | None, t: Translator) -> str:
    """An age wording for people: "앳된 얼굴" for W02; a code the catalog lacks as itself."""
    if not wording:
        return "-"
    key = f"band.{wording}"
    return t(key) if t.has(key) else wording


# --- Phase 12e: errors as what happened and what to do ----------------------------------------


@dataclass(frozen=True, slots=True)
class Problem:
    """An error as a page shows it: what happened, what to do, where to go, and the error's
    own text folded away as the technical details."""

    id: str
    """Ties the folded details to the page part, so a live update keeps them open."""
    title: str
    cause: str
    todo: str
    detail: str
    more: str
    """The label of the folded details."""
    links: tuple[tuple[str, str], ...] = field(default=())


LINKS = {
    "gpu_memory": ("/hardware", "problem.link.autoconfig"),
    "unsupported_card": ("/hardware", "hardware.page_title"),
    "models_missing": ("/#setup", "problem.link.models"),
    "folder": ("/settings#folders", "problem.link.settings"),
    "no_save": ("/settings#folders", "problem.link.settings"),
}


def _problem_cause(kind: str, raw: str, t: Translator) -> str:
    values = problem_values(kind, raw)
    if kind == "no_save" and values:
        return t("problem.cause.no_save_in", **values)
    return t(f"problem.cause.{kind}", **values)


def problem(
    id: str, title: str, raw: str | None, t: Translator, *, log: bool = True
) -> Problem | None:
    """The error's kind (core.problems) worded for the page; None without an error."""
    if not raw:
        return None
    kind = diagnose(raw)
    links = []
    if kind in LINKS:
        href, label = LINKS[kind]
        links.append((href, t(label)))
    if log:
        links.append(("/log", t("problem.link.log")))
    return Problem(
        id=id,
        title=title,
        cause=_problem_cause(kind, raw, t),
        todo=t(f"problem.do.{kind}"),
        detail=raw,
        more=t("problem.details"),
        links=tuple(links),
    )


def problem_line(raw: str, t: Translator) -> str:
    """An error in one plain line, for a message at the top of a page that cannot fold the
    details away: what happened and what to do; the error's text only when its kind is
    unknown."""
    kind = diagnose(raw)
    cause = _problem_cause(kind, raw, t)
    line = f"{cause} {t(f'problem.do.{kind}')}"
    return f"{line} ({raw})" if kind == UNKNOWN else line


def review_problem(id: str, raw: str | None, t: Translator) -> Problem | None:
    """Why a job went to review: failed checks, a graphics fault, or another error."""
    if not raw:
        return None
    if raw.startswith("failed the quality check"):
        title = t("problem.review.qc")
    elif raw.startswith("the graphics driver failed"):
        title = t("problem.review.gpu")
    else:
        return problem(id, t("problem.review.failed"), raw, t, log=False)
    return Problem(id=id, title=title, cause="", todo="", detail=raw, more=t("problem.details"))


CHECK_FAILURES = (
    (re.compile(r"rated (?P<rating>\w+) \(general [\d.]+\)"), "rating"),
    (re.compile(r"content: (?P<tags>.+)"), "content"),
    # Older saved checks can still contain hair and eye colour failures.
    (re.compile(r"hair colour not seen"), "hair"),
    (re.compile(r"eye colour not seen"), "eyes"),
    (re.compile(r"not one girl: (?P<what>.+)"), "people"),
    (re.compile(r"no figure found against the background"), "figure"),
    (re.compile(r"head starts (?P<share>\d+%) down the picture"), "head"),
)


def check_failure_text(raw: str, t: Translator) -> str:
    """Translate a stored candidate failure, falling back to its original text."""
    for pattern, key in CHECK_FAILURES:
        if m := pattern.fullmatch(raw):
            return t(f"review.failure.{key}", **m.groupdict())
    return raw


JOB_REASONS = (
    (re.compile(r"first picture"), "first"),
    (re.compile(r"promoted to A from (?P<old>[A-Ca-c])"), "promoted"),
    (re.compile(r"changed club"), "club"),
    (re.compile(r"season outfit (?P<period>\d+/\d+)"), "season_outfit"),
    (re.compile(r"age band (?P<old>\S+) to (?P<new>\S+)"), "age"),
    (re.compile(r"requested: studio drafts"), "studio"),
    (re.compile(r"requested: new face"), "new_face"),
    (re.compile(r"requested: new picture"), "new_picture"),
    (re.compile(r"requested: retry"), "retry"),
    (re.compile(r"requested: prioritize"), "prioritize"),
    (re.compile(r"requested: generate as (?P<group>[A-Ca-c])"), "generate"),
)
"""The reasons the planner and manual requests store with a job (core.planner,
pipeline.manual), by the catalog key that words them."""


def job_reason_text(raw: str | None, t: Translator) -> str:
    """Why a job was queued, in the page's language; an unknown reason as stored."""
    if not raw:
        return ""
    for pattern, key in JOB_REASONS:
        if m := pattern.fullmatch(raw):
            if key == "season_outfit":
                return t("job_reason.season_outfit", **m.groupdict())
            # The age look's codes as names (W02 → young face); otherwise group letters.
            name = (
                (lambda v: band_name(v, t)) if key == "age" else (lambda v: t(f"group.{v.lower()}"))
            )
            return t(f"job_reason.{key}", **{k: name(v) for k, v in m.groupdict().items()})
    return raw


def refusal_text(reason: str, t: Translator) -> str:
    """Why a player was skipped (manual.REFUSALS), in the page's language."""
    code = REFUSAL_CODES.get(reason)
    return t(f"manual.refusal.{code}") if code else reason


def manual_error_text(exc: ManualError, t: Translator) -> str:
    """A refused request (ManualError) in the page's language; its English text when it has
    no code a catalog words."""
    code = getattr(exc, "code", "")
    values = dict(getattr(exc, "values", {}))
    if code == "picture_changed" and "version" not in values:
        return t("manual.error.selection_changed")
    if code == "portrait_locked" and "name" in values:
        return t("manual.error.portrait_locked", name=values["name"])
    if code in REFUSALS:
        why = t(f"manual.refusal.{code}")
        return t("manual.error.named", name=values["name"], why=why) if "name" in values else why
    if code and t.has(f"manual.error.{code}"):
        return t(f"manual.error.{code}", **values)
    return refusal_text(str(exc), t)


_SETTINGS_ERRORS = (
    (
        re.compile(r"must be between (?P<low>-?[\d.]+) and (?P<high>-?[\d.]+)"),
        "settings.error.range",
    ),
    (re.compile(r"must be one of (?P<choices>.+?), got "), "settings.error.choice"),
    (re.compile(r"first ages must rise strictly"), "settings.error.ages_rise"),
    (re.compile(r"needs at least one wording"), "settings.error.one_wording"),
    (re.compile(r"must be above 0 and at most 1"), "settings.error.scale"),
    (re.compile(r"needs an? (?:int|float|bool|str|list)"), "settings.error.type"),
)


def settings_error_text(message: str, t: Translator) -> str:
    """A settings check's message (persistence.settings.SettingsError) in the page's language,
    for the common checks; the message itself otherwise."""
    for pattern, key in _SETTINGS_ERRORS:
        if match := pattern.search(message):
            return t(key, **match.groupdict())
    return message


def _met_chip(met: Met | None, t: Translator) -> str:
    return t("why.met", attr=met.attr, at=met.at) if met else ""


def _met_sentence(met: Met | None, t: Translator) -> str:
    if met is None:
        return ""
    if met.share is not None:
        share = share_text(met.share)
        return t("why.met_share", attr=met.attr, value=met.value, at=met.at, share=share)
    return t("why.met_full", attr=met.attr, value=met.value, at=met.at)


def why_chip(why: Why, t: Translator, hide: bool = False) -> str:
    """A reason as a short chip: "My league · CA 98+", "Academy" (Phase 17h). `hide`
    (display.hide_abilities) leaves out the CA or PA cut: "My league"."""
    match why.code:
        case "cut":
            where = t(f"why.where.{why.where}") if why.where else t("why.everywhere")
            if hide:
                return where
            met = _met_chip(why.met, t)
            return f"{where} · {met}" if why.where else met
        case "part":
            return t(f"why.part.{why.part}")
        case "part_cut":
            if hide:
                return t(f"why.part.{why.part}")
            return f"{t(f'why.part.{why.part}')} · {_met_chip(why.met, t)}"
        case "my_club_manual":
            if why.part:
                return f"{t(f'why.part.{why.part}')} · {t('why.my_club_manual')}"
            return t("why.my_club_manual")
    return t(f"why.{why.code}")


def why_sentence(why: Why, t: Translator, hide: bool = False) -> str:
    """A reason in full: a chip's tooltip, and a line on the player page. `hide`
    (display.hide_abilities) leaves out the CA or PA value and its cut."""
    match why.code:
        case "cut":
            who = t(f"why.who.{why.who}")
            if hide:
                if why.where is None:
                    return t("why.full.cut_everywhere_hidden", who=who)
                return t("why.full.cut_hidden", who=who, where=t(f"why.full.where.{why.where}"))
            met = _met_sentence(why.met, t)
            if why.where is None:
                return t("why.full.cut_everywhere", who=who, met=met)
            return t("why.full.cut", who=who, where=t(f"why.full.where.{why.where}"), met=met)
        case "part":
            return t(f"why.full.part.{why.part}")
        case "part_cut":
            part = t(f"why.full.part.{why.part}")
            if hide:
                return part
            return t("why.full.part_cut", part=part, met=_met_sentence(why.met, t))
        case "my_club_manual":
            part = t(f"why.part.{why.part}") if why.part else ""
            return t("why.full.my_club_manual", part=part)
        case "pin":
            return t("why.full.pin", group=t(f"group.{why.group}"))
    return t(f"why.full.{why.code}")


def why_chips(row: Mapping[str, Any], t: Translator, hide: bool = False) -> list[tuple[str, str]]:
    """The Players list's Why: each chip with its sentence as the tooltip. Tracking has its own
    tag. With `hide`, two cuts in the same place (CA and PA) are one chip."""
    whys = row.get("why")
    if whys is None:
        return []
    chips = [(why_chip(w, t, hide), why_sentence(w, t, hide)) for w in whys if not w.tracking]
    return list(dict.fromkeys(chips)) if hide else chips


def why_lines(row: Mapping[str, Any], t: Translator, hide: bool = False) -> list[str]:
    """Every reason in full (the player page)."""
    whys = row.get("why")
    if whys is None:
        return []
    lines = [why_sentence(w, t, hide) for w in whys]
    return list(dict.fromkeys(lines)) if hide else lines


def why_tracking(row: Mapping[str, Any], t: Translator) -> str:
    """Why someone is tracked, for the auto-update tag; the term's meaning when no reason
    says (group A, or a row not classified since the records were stored)."""
    for w in row.get("why") or ():
        if w.tracking:
            return why_sentence(w, t)
    return t("term.tracked")
