// Kitshot core: page texts, shared helpers, common form handlers, and What's new.
"use strict";

// The page's own texts, in its language (the message catalog, Phase 12a). "{count}" and the
// like are filled in here; "{count:,}" with a thousands separator, as Python writes it.
const TEXTS = (() => {
  try { return JSON.parse(document.getElementById("texts").textContent); } catch (e) { return {}; }
})();
function text(key, values) {
  let s = TEXTS[key] || key;
  for (const [name, value] of Object.entries(values || {})) {
    const grouped = typeof value === "number" ? value.toLocaleString("en-US") : String(value);
    s = s.split("{" + name + ":,}").join(grouped).split("{" + name + "}").join(String(value));
  }
  return s;
}
const LANG = document.documentElement.lang || undefined;

// Time gone by, as messages.clock words it: "19 s", "1 min 5 s", "1 h 2 min"; rounded down.
function clockText(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  if (s < 60) return text("dur.seconds", { count: s });
  const m = Math.floor(s / 60);
  if (m < 60) return text("dur.minutes_seconds", { minutes: m, seconds: s % 60 });
  return text("dur.hours_minutes", { hours: Math.floor(m / 60), minutes: m % 60 });
}

// The dashboard's clocks (Phase 17e), between the server's updates: the time the picture being
// generated has taken so far (data-since: when it started), and when the queue will be done
// (data-done-in: seconds from when the part arrived), in this PC's own time and the page's
// language. A part kept from the last update keeps its done-at time; a new part brings its own.
function clocks() {
  const now = Date.now();
  document.querySelectorAll("[data-since] [data-elapsed]").forEach((t) => {
    const since = Date.parse(t.closest("[data-since]").dataset.since);
    if (!isNaN(since)) t.textContent = clockText((now - since) / 1000);
  });
  document.querySelectorAll("[data-done-in]").forEach((t) => {
    if (t.dataset.doneAt) return;
    const seconds = parseFloat(t.dataset.doneIn);
    if (!(seconds >= 0)) return;
    const at = new Date(now + seconds * 1000);
    t.dataset.doneAt = at.toISOString();
    const today = at.toDateString() === new Date(now).toDateString();
    const shown = { hour: "numeric", minute: "2-digit" };
    if (!today) shown.weekday = "short";
    let time;
    try { time = new Intl.DateTimeFormat(LANG, shown).format(at); } catch (e) { time = at.toLocaleTimeString(); }
    t.textContent = " · " + text("js.done_at", { time });
  });
}

// The unique ID under a player's name (Phase 17g): a click copies it and says so for a moment.
// The address is this PC's own, a secure context, so the clipboard is there; a copy through a
// hidden text box is the fallback.
async function copyText(value, button) {
  try {
    await navigator.clipboard.writeText(value);
    return true;
  } catch (err) {
    const box = document.createElement("textarea");
    box.value = value;
    box.setAttribute("readonly", "");
    box.style.cssText = "position: fixed; top: 0; left: 0; opacity: 0;";
    (button?.closest("dialog") || document.body).appendChild(box);
    box.select();
    let done = false;
    try { done = document.execCommand("copy"); } catch (err2) { done = false; }
    box.remove();
    if (button) button.focus({ preventScroll: true });
    return done;
  }
}

document.addEventListener("click", async (e) => {
  const button = e.target.closest ? e.target.closest("button[data-copy]") : null;
  if (!button) return;
  const value = button.dataset.copy;
  if (!(await copyText(value, button))) return;
  clearTimeout(button._copied);
  button.textContent = text("js.copied");
  button.classList.add("copied");
  button._copied = setTimeout(() => {
    button.textContent = value;
    button.classList.remove("copied");
  }, 1200);
});

// The pager's page box (Phase 17b): Enter goes to the page typed, kept within 1 and the last.
document.addEventListener("submit", (e) => {
  const form = e.target;
  if (!form.matches || !form.matches("form[data-pager]")) return;
  const field = form.elements.page;
  if (!field) return;
  const last = parseInt(field.max, 10) || 1;
  const now = parseInt(field.defaultValue, 10) || 1;
  const asked = parseInt(field.value, 10);
  const page = isNaN(asked) ? now : Math.min(last, Math.max(1, asked));
  field.value = String(page);
  if (page === now) e.preventDefault();  // already here
});

// Forms with data-confirm ask first.
document.addEventListener("submit", (e) => {
  const msg = e.target.dataset && e.target.dataset.confirm;
  if (msg && !window.confirm(msg)) e.preventDefault();
});

async function postForm(url, form, body, method = "POST") {
  const res = await fetch(url, {
    method, body,
    headers: {
      "X-CSRF-Token": form.querySelector('input[name="csrf_token"]').value,
      "Accept": "application/json",
    },
  });
  const data = await res.json().catch(() => null);
  return { ok: res.ok, status: res.status, data };
}

// Club and manager forms share the JSON success/error contract.
async function submitJsonForm(form, body, url = form.getAttribute("action"), method = "POST") {
  let reply;
  try {
    reply = await postForm(url, form, body, method);
  } catch {
    throw new Error(failText(0));
  }
  if (!reply.ok || !reply.data?.ok) {
    throw new Error(reply.data?.error || reply.data?.message || failText(reply.status));
  }
  return reply.data;
}

function failText(status) {
  return text(status === 403 ? "js.quick_reload" : "js.quick_no_answer");
}

function applyParts(parts) {
  for (const [name, html] of Object.entries(parts || {})) {
    document.querySelectorAll(`[data-part="${CSS.escape(name)}"]`).forEach((el) => { el.innerHTML = html; });
  }
}

document.addEventListener("submit", async (e) => {
  const form = e.target;
  if (e.defaultPrevented || !form.matches('form[method="post"][action^="/update/"]:not([action="/update/install"])')) return;
  e.preventDefault();
  if (form.hasAttribute("aria-busy")) return;
  const action = form.getAttribute("action");
  form.setAttribute("aria-busy", "true");
  const restore = [];
  if (action === "/update/check") {
    document.querySelectorAll('form[action="/update/check"] button[data-busy]:enabled').forEach((button) => {
      const label = button.querySelector(".label") || button;
      const original = label.textContent;
      const aria = button.getAttribute("aria-label");
      button.disabled = true;
      label.textContent = button.dataset.busy;
      button.setAttribute("aria-label", button.dataset.busy);
      restore.push(() => {
        if (!button.isConnected) return;
        button.disabled = false;
        label.textContent = original;
        if (aria === null) button.removeAttribute("aria-label");
        else button.setAttribute("aria-label", aria);
      });
    });
  }
  try {
    const body = new URLSearchParams(new FormData(form));
    const { data, status } = await postForm(action, form, body);
    if (!data || (!data.ok && !data.error)) {
      flash(failText(status), false);
      return;
    }
    applyParts(data.parts);
    flash(data.ok ? data.message : data.error, !!data.ok);
    if (data.ok && action === "/update/reveal") {
      const card = document.getElementById("update");
      if (card) {
        card.scrollIntoView();
        card.classList.add("update-revealed");
      } else {
        location.assign("/#update");
      }
    }
  } catch {
    flash(failText(0), false);
  } finally {
    form.removeAttribute("aria-busy");
    restore.forEach((reset) => reset());
  }
});

// Quick actions on picture cards (Phase 17f): Redraw, New face and Send to Review (Phase 17m)
// from the Gallery and the dashboard's latest pictures, sent without leaving the page; the card
// says what happened (the answer's own short note, else Queued), and keeps saying it through
// live updates (the card is kept until its picture changes). Without the script they are
// ordinary forms.
document.addEventListener("submit", async (e) => {
  const form = e.target;
  if (e.defaultPrevented || !form.matches || !form.matches("form[data-quick]")) return;
  e.preventDefault();
  if (form.hasAttribute("aria-busy")) return;  // one at a time; the button keeps its focus
  const url = (e.submitter && e.submitter.getAttribute("formaction")) || form.getAttribute("action");
  const note = form.parentElement.querySelector(".thumb-note");
  const say = (words, tone, full) => {
    if (!note) return;
    note.textContent = words;
    note.className = "thumb-note badge tone-" + tone;
    note.title = full || words;
  };
  form.setAttribute("aria-busy", "true");
  try {
    const { data, status } = await postForm(url, form, new FormData(form));
    if (data && data.ok) say(data.note || text("js.queued"), "ok", data.message);
    else if (data && data.error) say(data.error, "bad");
    else say(failText(status), "bad");
  } catch (err) {
    say(text("js.quick_no_answer"), "bad");
  } finally {
    form.removeAttribute("aria-busy");
  }
});

// The worker's buttons (Pause, Resume, Generate now, Skip) on the dashboard and the sidebar's
// card: sent without leaving the page, which then updates in place (loading the whole page
// again could leave the window white for a moment, user 2026-11-29). The answer's message
// shows where the page sent back would have shown it. Without the script they are ordinary
// forms.
document.addEventListener("submit", async (e) => {
  const form = e.target;
  if (e.defaultPrevented || !form.matches || !form.matches('form[method="post"][action^="/worker/"]')) return;
  e.preventDefault();
  if (form.hasAttribute("aria-busy")) return;  // one at a time
  form.setAttribute("aria-busy", "true");
  let data = null;
  let status = 0;
  try {
    const body = new URLSearchParams(new FormData(form));
    ({ data, status } = await postForm(form.getAttribute("action"), form, body));
  } catch (err) { /* Kitshot did not answer */ }
  form.removeAttribute("aria-busy");
  if (data && data.ok) flash(data.message, true);
  else if (data && data.error) flash(data.error, false);
  else flash(failText(status), false);
  document.dispatchEvent(new CustomEvent("live:refresh"));
});

// A message under the page's header, in place of the one shown before (none: only that one
// goes away).
function flash(words, ok) {
  const main = document.querySelector("main");
  if (!main) return;
  main.querySelectorAll(":scope > .flash.ok, :scope > .flash.bad").forEach((el) => el.remove());
  if (!words) return;
  const box = document.createElement("div");
  box.className = "flash " + (ok ? "ok" : "bad");
  box.setAttribute("role", ok ? "status" : "alert");
  box.textContent = words;
  const before = main.querySelector(":scope > .flash.setup") || main.querySelector(":scope > .page-head");
  if (before) before.after(box);
  else main.prepend(box);
}

// A time with its date, in this PC's time and the page's language: "Nov 23, 14:05".
function madeText(d) {
  return d.toLocaleString(LANG, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

// Times in the settings history, shown in this PC's local time.
function localTimes(root) {
  // A picture's tooltip: when it was made (Phase 17f).
  root.querySelectorAll("[data-made][title]").forEach((el) => {
    const d = new Date(el.dataset.made);
    if (!isNaN(d)) el.title = text("gallery.made", { time: madeText(d) });
  });
  root.querySelectorAll("time[datetime]").forEach((t) => {
    const d = new Date(t.getAttribute("datetime"));
    if (isNaN(d)) return;
    // data-short: the time for today, the date for an earlier day (under a thumbnail).
    if (t.hasAttribute("data-short")) {
      const today = d.toDateString() === new Date().toDateString();
      t.textContent = today
        ? d.toLocaleTimeString(LANG, { hour: "2-digit", minute: "2-digit" })
        : d.toLocaleDateString(LANG, { month: "short", day: "numeric" });
      t.title = d.toLocaleString(LANG);
      return;
    }
    t.textContent = madeText(d);
  });
}

// What's new (base.html): opens by itself when marked data-auto, or from the version in the
// sidebar. However it closes (button, ×, Esc, a click beside it), this version counts as seen;
// the box "Don't show automatically" is sent only when it was changed.
(function whatsNew() {
  const box = document.getElementById("whats-new");
  if (!box || typeof box.showModal !== "function") return;
  const hide = box.querySelector("[data-wn-hide]");
  let hiddenBefore = hide ? hide.checked : false;
  const token = document.getElementById("csrf");
  box.addEventListener("close", () => {
    const body = new URLSearchParams();
    if (hide && hide.checked !== hiddenBefore) {
      body.append("auto", hide.checked ? "0" : "1");
      hiddenBefore = hide.checked;
    }
    fetch("/whats-new/seen", {
      method: "POST",
      headers: { "X-CSRF-Token": token ? token.value : "" },
      body,
    }).catch(() => {});
  });
  box.addEventListener("click", (e) => {
    if (e.target === box || e.target.closest("[data-wn-close]")) box.close();
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("[data-whats-new-open]")) return;
    e.preventDefault();
    if (!box.open) box.showModal();
  });
  if (box.hasAttribute("data-auto")) box.showModal();
})();
