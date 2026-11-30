// Kitshot: live pages and the sidebar, tick-all, confirmations, the lightbox and settings
// autosave. No libraries, nothing loaded from the web.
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

// Live pages (Phase 12d). The server says when a part of the page has changed (server-sent
// events from /events, one topic per part: "status" on the dashboard, "log" on the Log page);
// the page then fetches that part again. The sidebar's card, dots and review count follow on
// every page. When the career changes (the first sync, or a save of another career), the whole
// page is out of date: it reloads. Without EventSource the part is fetched every 3 s instead.
(function live() {
  const box = document.querySelector("[data-refresh]");
  const topic = box ? box.dataset.topic : null;
  const career = () => {
    const mark = box && box.querySelector("[data-career]");
    return mark ? mark.dataset.career : null;
  };
  let busy = false;
  let again = false;
  let stale = false;

  // A part comes back as sections with ids. A section the server sends as it did last time
  // keeps its elements, so no picture in it is drawn again; the latest pictures keep theirs
  // and only a new one is added. New pictures are decoded before they show.
  const key = (el) => {
    const copy = el.cloneNode(true);  // the ticking clock and the done-at time are not a change
    copy.querySelectorAll("[data-elapsed], [data-done-in]").forEach((t) => { t.textContent = ""; });
    return copy.outerHTML;
  };
  const sent = new Map();
  if (box) Array.from(box.children).forEach((el) => { if (el.id) sent.set(el.id, key(el)); });

  async function refresh() {
    if (!box) return;
    if (document.hidden) { stale = true; return; }
    if (busy) { again = true; return; }
    busy = true;
    try {
      const res = await fetch(box.dataset.refresh, { headers: { "Accept": "text/html" } });
      if (res.ok) {
        const before = career();
        const parts = document.createRange().createContextualFragment(await res.text());
        const wanted = [];
        const fresh = [];
        const after = [];
        let refocus = null;
        for (const el of Array.from(parts.children)) {
          const old = el.id ? box.querySelector(":scope > #" + CSS.escape(el.id)) : null;
          const html = el.id ? key(el) : null;
          if (old && sent.get(el.id) === html) { wanted.push(old); continue; }
          if (el.id) sent.set(el.id, html);
          if (old && old.hasAttribute("data-pictures")) {
            const merged = mergePictures(old, el);
            if (merged) { wanted.push(old); fresh.push(...merged.fresh); after.push(merged.done); continue; }
          }
          // Folded sections the user opened stay open.
          if (old) old.querySelectorAll("details[open][id]").forEach((d) => {
            const twin = el.querySelector("#" + CSS.escape(d.id));
            if (twin) twin.open = true;
          });
          // So does what the user is typing (the guide's folder box).
          if (old) old.querySelectorAll("input[name]:not([type=hidden])").forEach((input) => {
            const twin = el.querySelector(`input[name="${CSS.escape(input.name)}"]`);
            if (!twin || twin.type !== input.type) return;
            if (input.value !== input.defaultValue) twin.value = input.value;
            if (document.activeElement === input) {
              refocus = [twin, input.selectionStart, input.selectionEnd];
            }
          });
          wanted.push(el);
          fresh.push(...el.querySelectorAll("img"));
        }
        await decoded(fresh);
        // A page's own script keeps what the part's elements held (the Log's scroll, Phase 17i).
        document.dispatchEvent(new CustomEvent("live:before"));
        place(box, wanted);
        after.forEach((done) => done());
        document.dispatchEvent(new CustomEvent("live:after"));
        if (refocus) {
          const [input, start, end] = refocus;
          input.focus();
          try { input.setSelectionRange(start, end); } catch (e) { /* not a text box */ }
        }
        localTimes(box);
        clocks();
        if (before !== null && career() !== before) location.reload();
      }
    } catch (e) { /* the server may be restarting */ }
    finally {
      busy = false;
      if (again) { again = false; refresh(); }
    }
  }

  // Children of `parent` in this order, moving or removing only what is out of place.
  function place(parent, wanted) {
    wanted.forEach((el, i) => {
      const at = parent.children[i];
      if (at !== el) parent.insertBefore(el, at || null);
    });
    Array.from(parent.children).slice(wanted.length).forEach((el) => el.remove());
  }

  // Images loaded and decoded before they show, so none flashes in (at most 1.5 s).
  function decoded(images) {
    const all = images.map((img) => {
      img.loading = "eager";
      return img.decode().catch(() => {});
    });
    return Promise.race([Promise.all(all), new Promise((ok) => setTimeout(ok, 1500))]);
  }

  // The latest pictures: keep the cards shown, add a new one at the front, and let the others
  // glide to their new places.
  function mergePictures(oldSection, newSection) {
    const grid = oldSection.querySelector(".thumbs");
    const incoming = newSection.querySelector(".thumbs");
    if (!grid || !incoming) return null;
    const shown = new Map(Array.from(grid.children, (card) => [card.dataset.id, card]));
    const offset = (card) => {  // where a card sits within the grid, whatever moves above it
      const a = card.getBoundingClientRect();
      const g = grid.getBoundingClientRect();
      return { x: a.left - g.left, y: a.top - g.top };
    };
    const was = new Map(Array.from(shown, ([id, card]) => [id, offset(card)]));
    const fresh = [];
    const cards = Array.from(incoming.children, (card) => {
      const kept = shown.get(card.dataset.id);
      if (kept) return kept;
      card.classList.add("fresh");
      card.addEventListener("animationend", function ended(e) {
        if (e.animationName !== "thumb-ring") return;  // the last of its animations
        card.classList.remove("fresh");
        card.removeEventListener("animationend", ended);
      });
      fresh.push(...card.querySelectorAll("img"));
      return card;
    });
    return {
      fresh,
      done() {
        // A card's buttons keep the keyboard's focus while the cards move (Phase 17f).
        const focused = grid.contains(document.activeElement) ? document.activeElement : null;
        place(grid, cards);
        // A note under the cards (the Reload Skin hint, Phase 17i) is as the server sends it.
        oldSection.querySelectorAll(":scope > [data-note]").forEach((n) => n.remove());
        newSection.querySelectorAll(":scope > [data-note]").forEach((n) => oldSection.appendChild(n));
        if (focused && focused.isConnected && document.activeElement !== focused) {
          focused.focus({ preventScroll: true });
        }
        if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
        cards.forEach((card) => {
          const from = was.get(card.dataset.id);
          if (!from) return;
          const to = offset(card);
          const dx = from.x - to.x;
          const dy = from.y - to.y;
          if (!dx && !dy) return;
          card.animate(
            [{ transform: `translate(${dx}px, ${dy}px)` }, { transform: "none" }],
            { duration: 420, easing: "cubic-bezier(.2, .7, .2, 1)" },
          );
        });
      },
    };
  }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && stale) { stale = false; refresh(); }
  });

  // The sidebar on every page (Phase 17d): the state dots, the card's words and its Pause or
  // Resume, Review's count and Log's dot when the last sync went wrong.
  function sidebar(data) {
    const side = document.querySelector(".side");
    if (!side) return;
    if (data.state) {
      side.querySelectorAll(".dot-state").forEach((dot) => {
        dot.className = "dot-state state-" + data.state;
        if (data.label && dot.title) dot.title = data.label;
      });
      const words = side.querySelector("[data-side-text]");
      if (words && data.short) words.textContent = data.short;
      const pause = side.querySelector("[data-side-pause]");
      const resume = side.querySelector("[data-side-resume]");
      if (pause) pause.hidden = Boolean(data.paused || data.fault);
      if (resume) resume.hidden = !data.paused || Boolean(data.fault);
    }
    const warn = side.querySelector("[data-sync-warn]");
    if (warn) warn.hidden = !data.sync_warn;
    const link = side.querySelector('nav a[href="/review"]');
    if (!link) return;
    let count = link.querySelector(".count");
    if (data.review) {
      if (!count) {
        count = document.createElement("span");
        count.className = "count badge badge-count";
        link.appendChild(count);
      }
      count.textContent = Number(data.review).toLocaleString("en-US");
    } else if (count) {
      count.remove();
    }
  }

  // A button of the page's own (the worker's) changed something: fetch the part at once.
  document.addEventListener("live:refresh", () => refresh());

  if (!window.EventSource) {
    if (box) setInterval(refresh, 3000);
    return;
  }
  // The part as the page was drawn: its fingerprint, so the first event only fetches it again
  // if something changed between drawing the page and the stream opening.
  const seen = {};
  if (box && topic) seen[topic] = box.dataset.rev;
  const source = new EventSource("/events");
  ["status", "log", "pictures"].forEach((name) => {
    source.addEventListener(name, (e) => {
      let data;
      try { data = JSON.parse(e.data); } catch (err) { return; }
      if (name === "status") {
        sidebar(data);
        if (data.selection_rev) document.dispatchEvent(new CustomEvent("selection:revision", { detail: data.selection_rev }));
      }
      if (name === topic && seen[name] !== data.rev) refresh();
      seen[name] = data.rev;
    });
  });
})();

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
setInterval(clocks, 1000);
clocks();

// Hover texts for Kitshot's own words (Phase 12): a group chip says what the group is, and so
// do a few terms such as auto-update and pinned (data-tip), and each ⓘ (its hidden .tip, which
// may hold group chips). One floating box, placed by the word inside the window, so no table
// or card cuts it off and it never widens the page; keyboard focus shows it too.
(function hoverTips() {
  const tip = document.createElement("div");
  tip.className = "hover-tip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  document.body.appendChild(tip);
  const target = (node) => node.closest("[data-tip], .info");
  let current = null;
  const hide = () => { current = null; tip.hidden = true; };
  const show = (el) => {
    current = el;
    const source = el.matches(".info") ? el.querySelector(".tip") : null;
    if (source) tip.replaceChildren(...source.cloneNode(true).childNodes);
    else tip.textContent = el.dataset.tip;
    tip.style.visibility = "hidden";
    tip.hidden = false;
    const word = el.getBoundingClientRect();
    const box = tip.getBoundingClientRect();
    const width = document.documentElement.clientWidth;  // without the scroll bar
    const left = Math.min(Math.max(8, word.left - (source ? 8 : 0)), width - box.width - 8);
    let top = word.bottom + 6;
    if (top + box.height > window.innerHeight - 8) top = word.top - box.height - 6;
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = Math.max(8, top) + "px";
    tip.style.visibility = "";
  };
  document.addEventListener("mouseover", (e) => {
    const el = target(e.target);
    if (el && el !== current) show(el);
    else if (!el && current) hide();
  });
  document.addEventListener("focusin", (e) => {
    const el = target(e.target);
    if (el) show(el);
  });
  document.addEventListener("focusout", hide);
  window.addEventListener("scroll", hide, true);
  // A live update can take the word away under the mouse.
  setInterval(() => { if (current && !current.isConnected) hide(); }, 500);
})();

// Players and Review: tick all on the page, count the ticks, and enable the bulk buttons.
// Players' bar (Phase 17g, data-bulk) is tinted while a player is ticked and shows its actions
// and Clear selection only then; its height is --bulk-h, where the column titles stick.
(function ticks() {
  const form = document.getElementById("bulk");
  if (!form) return;
  const boxes = () => Array.from(form.querySelectorAll('input[name="uid"]'));
  const all = form.querySelector("[data-tick-all]");
  const label = form.querySelector("[data-ticked]");
  const buttons = form.querySelectorAll("[data-needs-tick]");
  const bar = form.querySelector("[data-bulk]");
  const clear = form.querySelector("[data-clear-ticks]");
  const update = () => {
    const n = boxes().filter((b) => b.checked).length;
    if (label) label.textContent = text("js.ticked", { count: n });
    buttons.forEach((b) => { b.disabled = n === 0; });
    if (all) all.checked = n > 0 && n === boxes().length;
    if (bar) bar.classList.toggle("ticking", n > 0);
    form.querySelectorAll("[data-when-ticked]").forEach((el) => { el.hidden = n === 0; });
    if (clear) clear.hidden = n === 0;
  };
  if (all) all.addEventListener("change", () => { boxes().forEach((b) => { b.checked = all.checked; }); update(); });
  if (clear) {
    clear.addEventListener("click", () => {
      boxes().forEach((b) => { b.checked = false; });
      update();
      const first = boxes()[0] || all;
      if (first) first.focus({ preventScroll: true });  // the button has just gone
    });
  }
  form.addEventListener("change", update);
  // A page the browser kept (Back) comes back with its ticks.
  window.addEventListener("pageshow", update);
  update();
  if (bar && window.ResizeObserver) {
    new ResizeObserver(() => {
      form.style.setProperty("--bulk-h", bar.getBoundingClientRect().height + "px");
    }).observe(bar);
  }
})();

// Reveal roster ability values only after opting in, including the Why tooltips.
(function playerAbilities() {
  const toggle = document.querySelector("[data-show-player-abilities]");
  const table = document.getElementById("players-table");
  if (!toggle || !table) return;
  const values = table.querySelectorAll("[data-player-ability]");
  const tips = table.querySelectorAll("[data-player-ability-title]");
  const empty = table.querySelector("[data-players-empty]");
  const key = "kitshot.players-show-abilities";
  const update = () => {
    const show = toggle.checked;
    values.forEach((el) => { el.hidden = !show; });
    tips.forEach((el) => {
      if (show) el.title = el.dataset.playerAbilityTitle;
      else el.removeAttribute("title");
    });
    if (empty) empty.colSpan = table.tHead.rows[0].querySelectorAll("th:not([hidden])").length;
  };
  const restore = () => {
    try { toggle.checked = sessionStorage.getItem(key) === "1"; } catch (e) { /* no storage */ }
    update();
  };
  toggle.addEventListener("change", () => {
    try { sessionStorage.setItem(key, toggle.checked ? "1" : "0"); } catch (e) { /* no storage */ }
    update();
  });
  window.addEventListener("pageshow", restore);
  restore();
  toggle.closest("label").hidden = false;
})();

// A table whose box scrolls sideways only when it does not fit (Phase 17g, data-fit): while it
// fits, the box lets the page scroll it, so its column titles can stay at the top (style.css).
document.querySelectorAll(".table-wrap[data-fit]").forEach((wrap) => {
  const table = wrap.querySelector("table");
  if (!table || !window.ResizeObserver) return;
  const check = () => {
    wrap.classList.toggle("fits", table.getBoundingClientRect().width <= wrap.clientWidth + 0.5);
  };
  const watch = new ResizeObserver(check);
  watch.observe(wrap);
  watch.observe(table);
});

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
    document.body.appendChild(box);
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

// The Log page (Phase 17i). Copy report fetches the report and puts it on the clipboard (Open log
// folder is below, with the other Open folder buttons). The log reads oldest first and stays at the bottom while new lines come, unless it was scrolled up:
// then the line at the top stays where it was. "Errors and warnings" hides the other lines.
(function logPage() {
  const head = document.querySelector(".page-head");
  const note = head && head.querySelector("[data-report-note]");
  const say = (words) => {
    if (!note) return;
    note.textContent = words;
    clearTimeout(note._clear);
    note._clear = setTimeout(() => { note.textContent = ""; }, 4000);
  };
  document.querySelectorAll("button[data-copy-report]").forEach((button) => {
    button.hidden = false;
    button.addEventListener("click", async () => {
      button.disabled = true;
      say(text("js.copying"));
      let done = false;
      try {
        const res = await fetch(button.dataset.copyReport, { cache: "no-store" });
        if (res.ok) done = await copyText(await res.text(), button);
      } catch (err) { done = false; }
      button.disabled = false;
      say(text(done ? "js.copied" : "js.copy_failed"));
    });
  });

  const box = document.querySelector(".log-page");
  if (!box) return;
  const log = () => box.querySelector("[data-log]");
  let filter = "all";
  let kept = null;  // where the log was scrolled to, while it is not at the bottom
  const atBottom = (pre) => pre.scrollHeight - pre.scrollTop - pre.clientHeight < 4;
  const toBottom = () => { const pre = log(); if (pre) pre.scrollTop = pre.scrollHeight; };
  function shown() {
    box.dataset.logShow = filter;
    box.querySelectorAll("[data-log-filter]").forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.logFilter === filter));
    });
    const pre = log();
    const none = box.querySelector("[data-log-none]");
    if (none) none.hidden = !(pre && filter === "problems" && Number(pre.dataset.problems) === 0);
  }
  // The first line in view and how far down the box it sits.
  function remember() {
    const pre = log();
    if (!pre || atBottom(pre)) { kept = null; return; }
    const lines = Array.from(pre.querySelectorAll(".ll"));
    const index = lines.findIndex((l) => l.offsetParent && l.offsetTop + l.offsetHeight > pre.scrollTop);
    kept = index < 0 ? { top: pre.scrollTop } : {
      top: pre.scrollTop, index, text: lines[index].textContent, offset: lines[index].offsetTop - pre.scrollTop,
    };
  }
  function restore() {
    const pre = log();
    if (!pre) return;
    if (!kept) { toBottom(); return; }
    const lines = Array.from(pre.querySelectorAll(".ll"));
    // The same line, at or above its old place: older lines leave the top as new ones come.
    for (let i = Math.min(kept.index ?? -1, lines.length - 1); i >= 0; i--) {
      if (lines[i].textContent === kept.text && lines[i].offsetParent) {
        pre.scrollTop = lines[i].offsetTop - kept.offset;
        return;
      }
    }
    pre.scrollTop = kept.top;
  }
  box.addEventListener("click", (e) => {
    const button = e.target.closest("button[data-log-filter]");
    if (!button) return;
    const bottom = !log() || atBottom(log());
    filter = button.dataset.logFilter;
    shown();
    if (bottom) toBottom();
  });
  document.addEventListener("live:before", remember);
  document.addEventListener("live:after", () => { shown(); restore(); });
  shown();
  toBottom();
})();

// Review: a player's candidates side by side, with the picture FM27 shows now (Phase 12i), opened
// by its Compare button. The pictures load when the dialog opens; each opens in the lightbox.
document.addEventListener("click", (e) => {
  const opener = e.target.closest("[data-compare]");
  if (opener) {
    const dialog = document.getElementById(opener.dataset.compare);
    if (!dialog || typeof dialog.showModal !== "function") return;
    e.preventDefault();
    dialog.querySelectorAll("img[data-src]").forEach((img) => {
      img.src = img.dataset.src;
      img.removeAttribute("data-src");
    });
    dialog.showModal();
    return;
  }
  // A click beside the dialog's box, or on Close, closes it.
  const dialog = e.target.closest("dialog.compare");
  if (dialog && (e.target === dialog || e.target.closest("[data-close]"))) dialog.close();
});

// The lightbox (Phase 17b): a link marked data-lightbox opens its picture over the page instead
// of the web browser. The wheel zooms around the pointer (a touchpad pinch arrives as Ctrl+wheel
// and does the same), a drag moves a zoomed picture, and a double-click, 0 or Reset puts it back
// (a double-click on a whole picture zooms in). ← and → step through the links with the same
// data-lightbox value. Esc, × or a click beside the picture closes it, and the link gets the
// focus back. Without the script the link opens the picture itself.
(function lightbox() {
  const box = document.getElementById("lightbox");
  if (!box || typeof box.showModal !== "function") return;
  const stage = box.querySelector(".lb-stage");
  const img = box.querySelector(".lb-img");
  const caption = box.querySelector(".lb-caption");
  const resetButton = box.querySelector("[data-lb-reset]");
  const stepButtons = box.querySelectorAll("[data-lb-step]");
  const MAX = 8;
  const STEP = 1.15;
  let items = [];
  let at = 0;
  let opener = null;
  let scale = 1;
  let x = 0;
  let y = 0;
  let drag = null;
  let moved = false;

  // A zoomed picture always covers the place it had at full view: it moves at most as far as
  // it has grown. So zooming keeps the point under the pointer where it is, and the whole
  // picture is centred again.
  function apply() {
    const spareX = (img.offsetWidth * (scale - 1)) / 2;
    const spareY = (img.offsetHeight * (scale - 1)) / 2;
    x = Math.min(spareX, Math.max(-spareX, x));
    y = Math.min(spareY, Math.max(-spareY, y));
    img.style.transform = scale === 1 ? "" : `translate(${x}px, ${y}px) scale(${scale})`;
    box.classList.toggle("zoomed", scale > 1);
    resetButton.hidden = scale === 1;
  }
  function home() {
    scale = 1;
    x = 0;
    y = 0;
    apply();
  }
  // Zoom by `factor`, keeping the point under (cx, cy) where it is.
  function zoom(factor, cx, cy) {
    let next = Math.min(MAX, Math.max(1, scale * factor));
    if (next < 1.001) next = 1;
    if (next === scale) return;
    const r = img.getBoundingClientRect();
    const ox = r.left + r.width / 2 - x;  // the picture's centre before any move
    const oy = r.top + r.height / 2 - y;
    const k = next / scale;
    x = (cx - ox) * (1 - k) + k * x;
    y = (cy - oy) * (1 - k) + k * y;
    scale = next;
    apply();
  }

  function show(index) {
    at = (index + items.length) % items.length;
    const link = items[at];
    home();
    const src = link.href;
    if (img.getAttribute("src") !== src) {
      box.classList.add("loading");
      img.src = src;
    }
    const inner = link.querySelector("img");
    const words = link.dataset.caption || (inner && inner.alt) || "";
    img.alt = words;
    caption.replaceChildren();
    if (words) {
      let name = document.createTextNode(words);
      if (link.dataset.player) {
        name = document.createElement("a");
        name.href = link.dataset.player;
        name.textContent = words;
      }
      caption.append(name);
    }
    // When it was made, in this PC's time (Phase 17f).
    const made = link.dataset.made ? new Date(link.dataset.made) : null;
    if (made && !isNaN(made)) {
      const when = document.createElement("time");
      when.className = "lb-when";
      when.dateTime = link.dataset.made;
      when.textContent = madeText(made);
      caption.append(when);
    }
    if (items.length > 1) {
      const count = document.createElement("span");
      count.className = "lb-count";
      count.textContent = `${at + 1} / ${items.length}`;
      caption.append(count);
    }
    caption.hidden = !caption.childNodes.length;
    stepButtons.forEach((b) => { b.hidden = items.length < 2; });
  }
  // The picture's shape, so the style fits it to the window, small ones made larger too.
  const loaded = () => {
    const ratio = img.naturalWidth && img.naturalHeight ? img.naturalWidth / img.naturalHeight : 0.75;
    img.style.setProperty("--ratio", String(ratio));
    box.classList.remove("loading");
    apply();
  };
  img.addEventListener("load", loaded);
  img.addEventListener("error", loaded);

  document.addEventListener("click", (e) => {
    const link = e.target.closest("a[data-lightbox]");
    if (!link || e.defaultPrevented || e.button !== 0) return;
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;  // a new tab or window, as asked
    e.preventDefault();
    const group = link.dataset.lightbox;
    const hrefs = new Set();
    items = Array.from(document.querySelectorAll("a[data-lightbox]")).filter((a) => {
      if (a.dataset.lightbox !== group || hrefs.has(a.href)) return false;
      hrefs.add(a.href);  // the same picture twice (the player page's history) counts once
      return true;
    });
    opener = link;
    show(Math.max(0, items.findIndex((a) => a.href === link.href)));
    if (!box.open) box.showModal();
  });

  box.addEventListener("close", () => {
    drag = null;
    box.classList.remove("dragging", "loading");
    img.removeAttribute("src");
    home();
    items = [];
    if (opener && opener.isConnected) opener.focus({ preventScroll: true });
    opener = null;
  });
  // A click beside the picture closes it; a drag that ends there does not.
  box.addEventListener("click", (e) => {
    if (moved) { moved = false; return; }
    if (e.target === box || e.target === stage) box.close();
  });
  box.querySelector("[data-lb-close]").addEventListener("click", () => box.close());
  resetButton.addEventListener("click", home);
  stepButtons.forEach((b) => b.addEventListener("click", () => show(at + Number(b.dataset.lbStep))));
  box.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "0") home();
    else if (e.key === "ArrowLeft" && items.length > 1) show(at - 1);
    else if (e.key === "ArrowRight" && items.length > 1) show(at + 1);
    else return;
    e.preventDefault();
  });

  // A mouse notch is about 100 pixels of deltaY and zooms one step; a touchpad sends many small
  // ones, and a pinch smaller still, so they zoom smoothly.
  box.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (box.classList.contains("loading")) return;
    const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
    const steps = Math.max(-1, Math.min(1, (-e.deltaY * unit) / (e.ctrlKey ? 10 : 100)));
    zoom(Math.pow(STEP, steps), e.clientX, e.clientY);
  }, { passive: false });
  img.addEventListener("dblclick", (e) => {
    if (scale > 1) home();
    else zoom(2.5, e.clientX, e.clientY);
  });

  img.addEventListener("pointerdown", (e) => {
    moved = false;
    if (scale === 1 || e.button !== 0) return;
    e.preventDefault();
    img.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, fromX: e.clientX, fromY: e.clientY, x, y };
    box.classList.add("dragging");
  });
  img.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.fromX;
    const dy = e.clientY - drag.fromY;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    x = drag.x + dx;
    y = drag.y + dy;
    apply();
  });
  const drop = (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    box.classList.remove("dragging");
  };
  img.addEventListener("pointerup", drop);
  img.addEventListener("pointercancel", drop);
  window.addEventListener("resize", () => { if (box.open) apply(); });
})();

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
    const res = await fetch(url, {
      method: "POST",
      body: new FormData(form),
      headers: {
        "X-CSRF-Token": form.querySelector('input[name="csrf_token"]').value,
        "Accept": "application/json",
      },
    });
    let data = null;
    try { data = await res.json(); } catch (err) { /* not an answer from the route */ }
    if (data && data.ok) say(data.note || text("js.queued"), "ok", data.message);
    else if (data && data.error) say(data.error, "bad");
    else say(text(res.status === 403 ? "js.quick_reload" : "js.quick_no_answer"), "bad");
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
    const res = await fetch(form.getAttribute("action"), {
      method: "POST",
      body: new URLSearchParams(new FormData(form)),
      headers: {
        "X-CSRF-Token": form.querySelector('input[name="csrf_token"]').value,
        "Accept": "application/json",
      },
    });
    status = res.status;
    try { data = await res.json(); } catch (err) { /* not an answer from the route */ }
  } catch (err) { /* Kitshot did not answer */ }
  form.removeAttribute("aria-busy");
  if (data && data.ok) flash(data.message, true);
  else if (data && data.error) flash(data.error, false);
  else flash(text(status === 403 ? "js.quick_reload" : "js.quick_no_answer"), false);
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

// Settings: each change is saved as it is made; there is no Apply button. The server keeps
// what every change replaced, so Undo, Redo and the Recent changes list can put it back. The
// Advanced page has one form per tab (Phase 16h); they save as one, one change at a time.
(function autosave() {
  const forms = Array.from(document.querySelectorAll("form[data-autosave]"));
  if (!forms.length) return;
  const token = forms[0].querySelector('input[name="csrf_token"]').value;
  const status = document.querySelector("[data-save-status]");
  const history = document.getElementById("history");
  const undoButton = document.querySelector("[data-undo]");
  const redoButton = document.querySelector("[data-redo]");
  const historyOpener = document.querySelector("[data-history-open]");
  const legend = document.querySelector("[data-changed-legend]");
  const inputs = new Map();
  // A segmented control (Phase 17j) is a radio group: one setting, its first button stands for it.
  const segments = new Map();
  forms.forEach((form) => form.querySelectorAll("[data-key]").forEach((el) => {
    if (el.type === "radio") segments.set(el.name, (segments.get(el.name) || []).concat(el));
    if (el.type !== "radio" || !inputs.has(el.name)) inputs.set(el.name, el);
  }));
  const within = (selector) => forms.flatMap((form) => Array.from(form.querySelectorAll(selector)));
  const read = (el) => {
    if (el.type === "radio") {
      const on = segments.get(el.name).find((r) => r.checked);
      return on ? on.value : "";
    }
    return el.type === "checkbox" ? (el.checked ? "on" : "") : el.value.trim();
  };
  const write = (el, value) => {
    if (el.type === "radio") segments.get(el.name).forEach((r) => { r.checked = r.value === value; });
    else if (el.type === "checkbox") el.checked = value === "on";
    else el.value = value;
  };
  // What the server holds for each field, as the field would show it.
  const saved = new Map(Array.from(inputs, ([name, el]) => [name, read(el)]));
  const dirty = () => Array.from(inputs.values()).filter((el) => read(el) !== saved.get(el.name));
  let saving = null;
  let queued = false;
  let leaving = false;
  let reloading = false;

  const say = (text, kind) => {
    status.textContent = text;
    status.className = "save-status" + (kind ? " " + kind : "");
  };
  const fieldOf = (el) => el.closest("[data-field]");
  const showError = (el, message) => {
    const field = fieldOf(el);
    if (!field) return;
    field.classList.toggle("error", Boolean(message));
    field.querySelector("[data-error]").textContent = message ? " · " + message : "";
  };
  // The Basic page shows no default beside its fields.
  const showChanged = (el, changed) => {
    const field = fieldOf(el);
    if (!field) return;
    field.classList.toggle("changed", changed);
    field.querySelectorAll("[data-dot], [data-use-default]").forEach((x) => { x.hidden = !changed; });
  };
  // The bar says what the dot means only while a setting differs from its default.
  const showLegend = () => {
    if (legend) legend.hidden = !document.querySelector("[data-field].changed");
  };
  // A stepper's − and + (Phase 17j), each turned off at its end.
  const steps = within("[data-step-of]");
  const showSteps = () => steps.forEach((button) => {
    const el = inputs.get(button.dataset.stepOf);
    const n = Number(el.value);
    button.disabled = Number(button.dataset.step) < 0 ? n <= Number(el.min) : n >= Number(el.max);
  });
  steps.forEach((button) => { button.hidden = false; });
  // A preset (Basic page) is a radio group: the choice sent, then the one the values match.
  const chosen = new Map();
  // All −1 / All +1 on a custom age table (Phase 17l): years to move it by, sent with the next
  // save as "shift.age.<table>"; the server moves every used age, as one change to undo.
  const shifts = new Map();
  within("[data-age-shift]").forEach((group) => { group.hidden = false; });
  const unsaved = () => dirty().length > 0 || chosen.size > 0 || shifts.size > 0;
  const radios = (kind) => within(`[data-preset][name="preset.${kind}"]`);
  const showPreset = (kind, name) => {
    radios(kind).forEach((r) => { r.checked = r.value === name; });
    within(`[data-custom="${kind}"]`).forEach((custom) => { custom.hidden = name !== null; });
  };

  const scope = inputs.get("cutoffs.scope");
  const scopedFields = within("[data-min-scope]");
  const tierSummary = document.querySelector('[data-part="tier-summary"]');
  const numbers = () => tierSummary && tierSummary.querySelector("[data-tier-numbers]");
  let committedCounts = numbers()?.innerHTML;
  let estimatesValid = true;
  const showEstimate = () => {
    if (!scope || !tierSummary) return;
    const node = numbers();
    if (!node) return;
    const value = read(scope);
    const canPreview = estimatesValid && value !== saved.get(scope.name)
      && !dirty().some((el) => el !== scope) && !chosen.size && !shifts.size;
    const preview = canPreview && tierSummary.querySelector(`template[data-scope-preview="${value}"]`);
    node.innerHTML = preview ? preview.innerHTML : committedCounts;
  };
  const invalidateEstimate = () => {
    estimatesValid = false;
    showEstimate();
  };
  const showScope = () => {
    if (!scope) return;
    showEstimate();
    const current = read(scope);
    scopedFields.forEach((field) => {
      const off = field.hasAttribute("data-unavailable")
        || (current !== "all" && current !== field.dataset.minScope);
      field.classList.toggle("off", off);
      field.querySelectorAll("input, select, button").forEach((el) => { el.disabled = off; });
    });
  };

  document.addEventListener("selection:revision", (event) => {
    // A sync or an edit in another window can change the population behind the preview.
    // Our own in-flight save sends fresh estimates with its committed result.
    const node = numbers();
    if (node && !saving && event.detail !== node.dataset.selectionRev) invalidateEstimate();
  });

  async function saveDirty() {
    const fields = dirty();
    const picked = new Map(chosen);
    const moved = new Map(shifts);
    if (!fields.length && !picked.size && !moved.size) return true;
    if (fields.some((el) => el !== scope) || picked.size || moved.size) invalidateEstimate();
    say(text("js.saving"));
    const body = new FormData();
    const posted = new Map(fields.map((el) => [el.name, read(el)]));
    posted.forEach((value, name) => body.append(name, value));
    picked.forEach((value, name) => body.append(name, value));
    moved.forEach((years, table) => body.append("shift.age." + table, String(years)));
    // Sent once, whatever the answer: clicks made meanwhile go with the next save.
    moved.forEach((years, table) => {
      const left = (shifts.get(table) || 0) - years;
      if (left) shifts.set(table, left); else shifts.delete(table);
    });
    try {
      const res = await fetch("/settings/save", {
        method: "POST",
        body,
        headers: { "X-CSRF-Token": token, "Accept": "application/json" },
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      fields.forEach((el) => showError(el, data.errors && data.errors[el.name]));
      picked.forEach((_, name) => {
        const radio = within(`[data-preset][name="${name}"]`)[0];
        if (radio) showError(radio, data.errors && data.errors[name]);
      });
      if (!data.ok) {
        invalidateEstimate();
        say(data.error, "bad");
        return false;
      }
      for (const [name, f] of Object.entries(data.fields)) {
        const el = inputs.get(name);
        if (!el) continue;
        const shown = el.type === "checkbox" ? (f.value ? "on" : "") : f.text;
        // Show the value as stored, unless it was edited again while this save was on its way.
        if (read(el) === (posted.get(name) ?? saved.get(name))) write(el, shown);
        saved.set(name, shown);
        showChanged(el, f.changed);
      }
      syncTicks();
      showSteps();
      showScope();
      showLegend();
      picked.forEach((value, name) => {
        if (chosen.get(name) === value) chosen.delete(name);
      });
      Object.entries(data.presets || {}).forEach(([kind, name]) => {
        if (!chosen.has("preset." + kind)) showPreset(kind, name);
      });
      say(data.message, data.changed ? "ok" : "");
      if (data.reload) reloading = true;
      // What each cutoff gives in the latest save, and the counts and lists it changes.
      Object.entries(data.effective || {}).forEach(([key, value]) => {
        document.querySelectorAll(`[data-effective="${CSS.escape(key)}"]`).forEach((el) => { el.textContent = value; });
      });
      Object.entries(data.parts || {}).forEach(([name, html]) => {
        document.querySelectorAll(`[data-part="${CSS.escape(name)}"]`).forEach((el) => { el.innerHTML = html; });
      });
      if (data.parts && "tier-summary" in data.parts) {
        committedCounts = numbers()?.innerHTML;
        estimatesValid = true;
        showEstimate();
      }
      if (history) {
        history.innerHTML = data.history_html;
        localTimes(history);
      }
      if (historyOpener && typeof data.history_count === "number") {
        historyOpener.textContent = text("settings.history", { count: data.history_count });
      }
      undoButton.disabled = !data.can_undo;
      redoButton.disabled = !data.can_redo;
      return true;
    } catch (e) {
      invalidateEstimate();
      say(text("js.no_answer"), "bad");
      return false;
    }
  }
  async function drain() {
    do {
      queued = false;
      if (!await saveDirty() && !queued) return;  // keep failed edits visible for correction/retry
    } while (queued || (reloading && unsaved()));
    if (reloading) {
      leaving = true;
      location.reload();
    }
  }
  function save() {
    queued = true;
    if (!saving) saving = drain().finally(() => { saving = null; });
    return saving;
  }

  // A list of groups shown as tick boxes: the hidden field holds "a, c" and is what is saved.
  const syncTicks = () => {
    within("[data-group-of]").forEach((box) => {
      const field = inputs.get(box.dataset.groupOf);
      if (field) box.checked = field.value.split(/[,\s]+/).includes(box.value);
    });
  };
  forms.forEach((form) => {
    form.addEventListener("change", (e) => {
      const box = e.target.closest("[data-group-of]");
      if (!box) return;
      const name = box.dataset.groupOf;
      const field = inputs.get(name);
      field.value = within(`[data-group-of="${name}"]`)
        .filter((b) => b.checked).map((b) => b.value).join(", ");
    }, true);
    form.addEventListener("change", (e) => {
      if (e.target.name === "cutoffs.scope") showScope();
      if (e.target.matches("[data-preset]")) chosen.set(e.target.name, e.target.value);
    }, true);
    form.addEventListener("change", save);
    form.addEventListener("submit", (e) => { e.preventDefault(); save(); });
    form.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target.matches("input")) { e.preventDefault(); save(); }
    });
    form.addEventListener("click", (e) => {
      const shift = e.target.closest("[data-shift]");
      if (shift) {
        const table = shift.dataset.shift;
        const years = (shifts.get(table) || 0) + Number(shift.dataset.step);
        if (years) shifts.set(table, years); else shifts.delete(table);
        save();
        return;
      }
      const step = e.target.closest("[data-step-of]");
      if (step) {
        // As if the number were typed: one up or down, kept within the limits, then saved.
        const el = inputs.get(step.dataset.stepOf);
        const now = el.value.trim() === "" ? Number(el.dataset.default) : Number(el.value);
        const next = Math.round((Number.isFinite(now) ? now : Number(el.dataset.default)) + Number(step.dataset.step));
        el.value = String(Math.min(Number(el.max), Math.max(Number(el.min), next)));
        showSteps();
        save();
        return;
      }
      const button = e.target.closest("[data-use-default]");
      if (!button) return;
      e.preventDefault();
      const el = fieldOf(button).querySelector("[data-key]");
      write(el, el.dataset.default);
      if (el === scope) showScope();
      syncTicks();
      showSteps();
      save();
    });
    form.addEventListener("input", showSteps);
  });
  showSteps();

  // Undo, Redo, Reset and "undo back to here" wait for a save on its way, so they act on it.
  document.addEventListener("submit", async (e) => {
    const target = e.target;
    if (leaving || !target.matches("form[data-settings-action]")) return;
    e.preventDefault();
    const submitter = e.submitter;
    await save();
    if (unsaved() && !window.confirm(text("js.unsaved_confirm"))) return;
    // Come back to the same tab.
    const next = target.querySelector('input[name="next"]');
    if (next && location.hash && next.value.startsWith(location.pathname)) {
      next.value = location.pathname + location.hash;
    }
    leaving = true;
    // In a task of its own: after a real click the browser is still sending this submit event
    // when a save with nothing to wait for settles, and a form ignores requestSubmit until then.
    setTimeout(() => target.requestSubmit(submitter), 0);
  });
  window.addEventListener("beforeunload", (e) => {
    if (!leaving && (saving || unsaved())) { e.preventDefault(); e.returnValue = ""; }
  });
})();

// Model availability and the active career's queue can change while Settings is open.
(function cutoutStatus() {
  const box = document.querySelector("[data-cutout-status]");
  if (!box) return;
  const control = box.closest(".portrait-style");
  const selected = () => control.querySelector('[name="picture.background"]:checked')?.value === "cutout";
  let timer;
  let busy = false;
  let displayed = box.innerHTML.trim();
  function schedule() {
    clearTimeout(timer);
    if (selected() && !document.hidden) {
      timer = setTimeout(refresh, box.querySelector("[data-cutout-progress]") ? 3000 : 30000);
    }
  }
  async function refresh() {
    clearTimeout(timer);
    if (busy || !selected() || document.hidden) return;
    busy = true;
    try {
      const res = await fetch("/settings/cutout/status", { cache: "no-store" });
      if (res.ok) {
        const html = await res.text();
        if (selected() && html.trim() !== displayed) {
          displayed = html.trim();
          box.innerHTML = html;
        }
      }
    } catch { /* Keep the last status if the app is restarting. */ } finally {
      busy = false;
      schedule();
    }
  }
  control.addEventListener("change", (e) => {
    if (e.target.name === "picture.background") refresh();
  });
  control.addEventListener("click", (e) => {
    const reset = e.target.closest("[data-use-default]");
    if (reset?.closest("[data-field]")?.querySelector('[name="picture.background"]')) {
      setTimeout(refresh, 0);
    }
  });
  document.addEventListener("visibilitychange", refresh);
  schedule();
})();

// Recent changes in a drawer at the right of the Advanced page (Phase 17j). History (N) in the bar
// opens and closes it; × and Esc close it. "Undo" on an entry works from inside it (the settings
// script above waits for a save on its way). It stays open after the page reloads, as after an
// Undo, while the window is open. Without the script it is at the bottom of the page and
// History (N) is a link to it.
(function historyDrawer() {
  const drawer = document.querySelector("[data-history-drawer]");
  const opener = document.querySelector("[data-history-open]");
  if (!drawer || !opener) return;
  const closer = drawer.querySelector("[data-history-close]");
  const KEY = "kitshot.history-open";
  let remembered = false;
  try { remembered = sessionStorage.getItem(KEY) === "1"; } catch (e) { /* no storage */ }
  document.documentElement.classList.add("drawer-on");
  closer.hidden = false;
  const set = (open, focus) => {
    drawer.hidden = !open;
    opener.setAttribute("aria-expanded", String(open));
    opener.classList.toggle("on", open);
    try { sessionStorage.setItem(KEY, open ? "1" : "0"); } catch (e) { /* no storage */ }
    if (focus) (open ? closer : opener).focus();
  };
  opener.addEventListener("click", (e) => {
    e.preventDefault();
    set(drawer.hidden, true);
  });
  closer.addEventListener("click", () => set(false, true));
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || drawer.hidden || document.querySelector("dialog[open]")) return;
    set(false, drawer.contains(document.activeElement));
  });
  set(remembered || location.hash === "#history", false);
})();

// The Advanced settings page's tabs (Phase 16h): one shows at a time and the address keeps it
// (#tab-quality). An anchor from before the tabs (#about, #section-age-b) opens its tab. Without
// the script every tab shows, one under the other.
(function settingsTabs() {
  const nav = document.querySelector("[data-tab-pills]");
  if (!nav) return;
  const panels = Array.from(document.querySelectorAll("[data-tab-panel]"));
  if (!panels.length) return;
  let anchors = {};
  try { anchors = JSON.parse(nav.dataset.anchors || "{}"); } catch (e) { /* none */ }
  document.documentElement.classList.add("tabs-on");
  const names = panels.map((p) => p.dataset.tabPanel);
  const show = (name) => {
    if (!names.includes(name)) name = names[0];
    panels.forEach((p) => { p.hidden = p.dataset.tabPanel !== name; });
    nav.querySelectorAll("[data-tab]").forEach((a) => {
      const on = a.dataset.tab === name;
      a.classList.toggle("on", on);
      if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
  };
  // The tab an address names, and the element to scroll to.
  const target = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!id || id === "history") return null;
    // An old tab's name opens the tab that holds it now (#tab-ages: Appearance, Phase 17l).
    if (id.startsWith("tab-")) {
      const tab = id.slice(4);
      return { tab: names.includes(tab) ? tab : (anchors[tab] || tab), el: null };
    }
    const el = document.getElementById(id);
    const panel = el && el.closest("[data-tab-panel]");
    if (panel) return { tab: panel.dataset.tabPanel, el };
    const top = id.startsWith("section-") ? id.slice(8).split("-")[0] : id;
    return anchors[top] ? { tab: anchors[top], el: null } : null;
  };
  const apply = () => {
    const found = target();
    show(found ? found.tab : names[0]);
    if (found && found.el) found.el.scrollIntoView({ block: "start" });
  };
  nav.addEventListener("click", (e) => {
    const link = e.target.closest("[data-tab]");
    if (!link) return;
    e.preventDefault();
    history.replaceState(null, "", "#tab-" + link.dataset.tab);
    show(link.dataset.tab);
  });
  window.addEventListener("hashchange", apply);
  apply();
})();

// Open folder (Phase 17i, 17k): the server shows one of Kitshot's folders in Explorer, by name,
// and the page stays. Why it could not is said in the note beside the button: the card's
// ([data-notes]) or the page header's.
document.querySelectorAll("form[data-open-folder]").forEach((form) => {
  const scope = form.closest("[data-notes], .page-head");
  const note = scope && scope.querySelector("[data-note]");
  const say = (words) => {
    if (!note) return;
    note.textContent = words;
    clearTimeout(note._clear);
    note._clear = setTimeout(() => { note.textContent = ""; }, 4000);
  };
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await fetch(form.action, {
        method: "POST",
        body: new URLSearchParams(new FormData(form)),
        headers: {
          "X-CSRF-Token": form.querySelector('input[name="csrf_token"]').value,
          "Accept": "application/json",
        },
      });
      let data = null;
      try { data = await res.json(); } catch (err) { /* not an answer from the route */ }
      if (data && !data.ok) say(data.error || text("js.quick_reload"));
      else if (!data) say(text(res.status === 403 ? "js.quick_reload" : "js.quick_no_answer"));
    } catch (err) {
      say(text("js.quick_no_answer"));
    }
  });
});

// FM27's folder (Phase 17k): no Change button. A typed folder applies on Enter, or when the box
// is left for something else on the page; Browse sends the box as where its window starts.
document.querySelectorAll("form[data-folder-apply]").forEach((form) => {
  const box = form.querySelector('input[name="folder"]');
  if (!box) return;
  box.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.isComposing) return;
    e.preventDefault();  // not Browse, the form's first button
    form.requestSubmit();
  });
  box.addEventListener("blur", (e) => {
    if (!document.hasFocus()) return;  // another window: the box is not left yet
    if (e.relatedTarget && form.contains(e.relatedTarget)) return;  // Browse
    if (!box.value.trim() || box.value === box.defaultValue) return;
    form.requestSubmit();
  });
});

// A filter form that applies itself: a list choice at once, the search box on Enter (Gallery).
// Fields left at their default (an empty box, a list's first choice) stay out of the address.
document.querySelectorAll("form[data-autosubmit]").forEach((form) => {
  form.addEventListener("change", (e) => { if (e.target.matches("select")) form.requestSubmit(); });
  form.addEventListener("submit", () => {
    form.querySelectorAll("input[name], select[name]").forEach((el) => {
      el.disabled = el.matches("select") ? el.selectedIndex === 0 : !el.value.trim();
    });
  });
  // Back to a page kept by the browser: the fields work again.
  window.addEventListener("pageshow", () => {
    form.querySelectorAll("[name]").forEach((el) => { el.disabled = false; });
  });
});

// My Club workspace (/club): bulk selection, in-place Apply/Unapply switch & group quick-picker,
// and instant inline policy autosave. Non-JS form submission remains the fallback for all actions.
(function clubWorkspace() {
  const page = document.querySelector("[data-club-page]");
  if (!page) return;
  async function submitClub(form, body) {
    let res;
    try {
      res = await fetch(form.getAttribute("action"), {
        method: "POST", body,
        headers: { "X-CSRF-Token": body.get("csrf_token"), "Accept": "application/json" },
      });
    } catch {
      throw new Error(text("js.quick_no_answer"));
    }
    const data = await res.json().catch(() => null);
    if (!res.ok || !data?.ok) {
      throw new Error(data?.error || text(res.status === 403 ? "js.quick_reload" : "js.quick_no_answer"));
    }
    return data;
  }

  // Toast banner for toggle feedback.
  const toast = page.querySelector("[data-club-toast]");
  const showToast = (msg, tone) => {
    if (!toast || !msg) return;
    toast.textContent = msg;
    toast.className = "club-toast flash " + (tone === "bad" ? "bad" : "ok");
    toast.hidden = false;
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => { toast.hidden = true; }, 4500);
  };

  // Update tab (applied/total) counts and header summary chips from JSON responses.
  const formatCount = (tpl, n) => {
    const grouped = Number(n).toLocaleString("en-US");
    return (tpl || "{count}").split("{count:,}").join(grouped).split("{count}").join(String(n));
  };
  const updateCounts = (data) => {
    if (data.tab_counts) {
      for (const [tab, tc] of Object.entries(data.tab_counts)) {
        const applied = page.querySelector(`[data-tab-applied="${CSS.escape(tab)}"]`);
        const total = page.querySelector(`[data-tab-total="${CSS.escape(tab)}"]`);
        if (applied) applied.textContent = Number(tc.applied).toLocaleString("en-US");
        if (total) total.textContent = Number(tc.total).toLocaleString("en-US");
      }
    }
    if (data.summary_counts) {
      for (const key of ["applied", "queued", "unapplied", "review"]) {
        const chip = page.querySelector(`[data-summary-chip="${key}"]`);
        const tpl = page.dataset["tpl" + key[0].toUpperCase() + key.slice(1)];
        if (chip && tpl && typeof data.summary_counts[key] === "number") {
          chip.textContent = formatCount(tpl, data.summary_counts[key]);
          if (key === "review") chip.classList.toggle("tone-bad", data.summary_counts[key] > 0);
        }
      }
    }
  };

  // Sticky bulk bar (checkboxes live in rows via HTML5 form="club-bulk").
  const bulkForm = document.getElementById("club-bulk");
  if (bulkForm) {
    const boxes = () => Array.from(page.querySelectorAll('input[name="uid"][form="club-bulk"]'));
    const all = bulkForm.querySelector("[data-club-tick-all]");
    const label = bulkForm.querySelector("[data-club-ticked]");
    const buttons = bulkForm.querySelectorAll("[data-club-needs-tick]");
    const clear = bulkForm.querySelector("[data-club-clear-ticks]");
    const updateBulk = () => {
      const list = boxes();
      const n = list.filter((b) => b.checked).length;
      if (label) label.textContent = text("js.ticked", { count: n });
      buttons.forEach((b) => { b.disabled = n === 0; });
      if (all) {
        all.checked = n > 0 && n === list.length;
        all.indeterminate = n > 0 && n < list.length;
      }
      bulkForm.classList.toggle("ticking", n > 0);
      bulkForm.querySelectorAll("[data-club-when-ticked]").forEach((el) => { el.hidden = n === 0; });
      if (clear) clear.hidden = n === 0;
    };
    if (all) {
      all.addEventListener("change", () => {
        boxes().forEach((b) => { b.checked = all.checked; });
        updateBulk();
      });
    }
    if (clear) {
      clear.addEventListener("click", () => {
        boxes().forEach((b) => { b.checked = false; });
        updateBulk();
        const first = boxes()[0] || all;
        if (first) first.focus({ preventScroll: true });
      });
    }
    page.addEventListener("change", (e) => {
      if (e.target && e.target.matches('input[name="uid"][form="club-bulk"]')) updateBulk();
    });
    page.addEventListener("club:row-changed", updateBulk);
    window.addEventListener("pageshow", updateBulk);
    updateBulk();
  }

  const roster = page.querySelector("[data-club-roster]");
  const empty = page.querySelector("[data-club-empty]");
  const oldKit = page.querySelector("[data-club-old-kit]");
  function replaceRow(row, data) {
    const checked = row.querySelector('input[form="club-bulk"]').checked;
    const focused = document.activeElement;
    const hadFocus = row.contains(focused);
    const action = focused?.closest("[data-club-action]")?.dataset.clubAction;
    const neighbor = row.nextElementSibling || row.previousElementSibling;
    if (data.row_html) {
      const fragment = document.createElement("template");
      fragment.innerHTML = data.row_html.trim();
      const next = fragment.content.firstElementChild;
      next.querySelector('input[form="club-bulk"]').checked = checked;
      row.replaceWith(next);
      if (hadFocus) {
        let target;
        if (action) target = next.querySelector(`form[data-club-action="${CSS.escape(action)}"]:not([hidden]) button:enabled`);
        else if (focused.matches('a[href]')) target = next.querySelector(`a[href="${CSS.escape(focused.getAttribute("href"))}"]`);
        else if (focused.matches('[data-copy]')) target = next.querySelector('[data-copy]');
        (target || next.querySelector('input[form="club-bulk"]')).focus({ preventScroll: true });
      }
    } else {
      row.remove();
      if (hadFocus) {
        (neighbor?.querySelector('input[form="club-bulk"]') || page.querySelector('input[name="q"]')).focus({ preventScroll: true });
      }
    }
    empty.hidden = roster.childElementCount > 0;
    page.querySelector("[data-club-row-count]").textContent = data.row_count_label;
    oldKit.innerHTML = data.old_kit_html;
    updateCounts(data);
    page.dispatchEvent(new Event("club:row-changed"));
  }

  // Keep row mutations ordered across the page: counts belong to the same update as the row.
  // A second switch click reads the mode rendered by the first response.
  let rowActions = Promise.resolve();
  const pending = new Set();
  page.addEventListener("submit", (e) => {
    const submitted = e.target.closest("form[data-club-action]");
    if (!submitted || e.defaultPrevented) return;
    e.preventDefault();
    const uid = submitted.closest("[data-club-row]").dataset.uid;
    const action = submitted.dataset.clubAction;
    const key = uid + "/" + action;
    if (action !== "toggle" && pending.has(key)) return;
    pending.add(key);
    rowActions = rowActions.then(async () => {
      const row = roster.querySelector(`[data-uid="${CSS.escape(uid)}"]`);
      const form = row?.querySelector(`form[data-club-action="${CSS.escape(action)}"]:not([hidden])`);
      try {
        if (!form || !form.querySelector("button:enabled")) return;
        row.setAttribute("aria-busy", "true");
        const data = await submitClub(form, new FormData(form));
        replaceRow(row, data);
        showToast(data.message, "ok");
      } catch (err) {
        showToast(err.message, "bad");
      } finally {
        row?.removeAttribute("aria-busy");
        pending.delete(key);
      }
    });
  });

  // Save only the fields edited in this tab. An edit made while a request is pending is
  // compared with the accepted snapshot before sending the next request.
  const policy = page.querySelector("[data-club-policy]");
  const status = policy.querySelector("[data-club-policy-status]");
  const fields = Array.from(policy.querySelectorAll("[data-policy-input]"));
  const read = (el) => el.type === "checkbox" ? (el.checked ? "on" : "off") : el.value;
  const saved = new Map(fields.map((el) => [el.name, read(el)]));
  let saving = false;
  async function savePolicy() {
    if (saving) return;
    saving = true;
    let reload = false;
    try {
      for (;;) {
        const previousRows = rowActions;
        await previousRows;
        if (previousRows !== rowActions) continue;
        const changes = fields.filter((el) => read(el) !== saved.get(el.name));
        if (!changes.length) {
          if (reload) location.reload();
          break;
        }
        const body = new FormData();
        body.set("csrf_token", policy.elements.csrf_token.value);
        body.set("career_id", policy.elements.career_id.value);
        for (const el of changes) body.set(el.name, read(el));
        status.textContent = text("js.saving");
        status.className = "save-status small";
        const data = await submitClub(policy, body);
        for (const el of changes) saved.set(el.name, body.get(el.name));
        status.textContent = data.message;
        status.className = "save-status small ok";
        reload ||= data.reload;
      }
    } catch (err) {
      status.textContent = err.message;
      status.className = "save-status small bad";
    } finally {
      saving = false;
    }
  }
  policy.addEventListener("change", (e) => {
    if (e.target.matches("[data-policy-input]")) savePolicy();
  });
  policy.addEventListener("submit", (e) => { e.preventDefault(); savePolicy(); });

})();

// Times on every page (the settings history, the dashboard's pictures) in this PC's local time.
localTimes(document);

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
