// Kitshot page UI: tooltips, bulk selection ticks, responsive tables, Log page, Compare dialog,
// and the player page's pin.
"use strict";

function initializeUi(name, initialize) {
  try { initialize(); }
  catch (error) { console.error(name + " initialization", error); }
}

// Hover texts for Kitshot's own words (Phase 12): a group chip says what the group is, and so
// do a few terms such as auto-update and pinned (data-tip), and each ⓘ (its hidden .tip, which
// may hold group chips). One floating box, placed by the word inside the window, so no table
// or card cuts it off. Hover or focus shows it. A click or tap keeps it open until dismissed.
initializeUi("Tooltips", function hoverTips() {
  const tip = document.createElement("div");
  tip.id = "hover-tip";
  tip.className = "hover-tip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  document.body.appendChild(tip);
  const target = (node) => node && node.closest ? node.closest("[data-tip], .info") : null;
  let current = null;
  let describedBy = null;
  let pinned = false;
  const hide = () => {
    if (current) {
      if (describedBy) current.setAttribute("aria-describedby", describedBy);
      else current.removeAttribute("aria-describedby");
    }
    current = null;
    pinned = false;
    tip.hidden = true;
  };
  const show = (el) => {
    if (el === current) return;
    hide();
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
    describedBy = el.getAttribute("aria-describedby");
    el.setAttribute("aria-describedby", [describedBy, tip.id].filter(Boolean).join(" "));
  };
  document.addEventListener("mouseover", (e) => {
    const el = target(e.target);
    if (!pinned && el && el !== target(e.relatedTarget)) show(el);
  });
  document.addEventListener("mouseout", (e) => {
    if (current && !pinned && document.activeElement !== current &&
        target(e.target) === current && target(e.relatedTarget) !== current) hide();
  });
  document.addEventListener("focusin", (e) => {
    const el = target(e.target);
    if (el) show(el);
  });
  document.addEventListener("focusout", (e) => { if (current === target(e.target)) hide(); });
  document.addEventListener("click", (e) => {
    const el = target(e.target);
    // Chips inside interactive controls leave activation to the enclosing control.
    if (!el || (!el.matches(".info") && el.closest("a[href], button, label, summary"))) {
      hide();
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    if (pinned && el === current) hide();
    else { show(el); pinned = true; }
  }, true);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && current) {
      if (pinned || current === document.activeElement || current.contains?.(document.activeElement)) {
        e.preventDefault();
        e.stopPropagation();
      }
      hide();
    } else if ((e.key === "Enter" || e.key === " ") && e.target.matches("span.info")) {
      e.preventDefault();
      if (!e.repeat) e.target.click();
    }
  }, true);
  window.addEventListener("scroll", hide, true);
  // A live update can take the word away under the mouse.
  setInterval(() => { if (current && !current.isConnected) hide(); }, 500);
});

// Players and Review: tick all on the page, count the ticks, and enable the bulk buttons.
// Players' bar (Phase 17g, data-bulk) is tinted while a player is ticked and shows its actions
// and Clear selection only then; its height is --bulk-h, where the column titles stick.
initializeUi("Bulk selection", function ticks() {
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
});

// A table whose box scrolls sideways only when it does not fit (Phase 17g, data-fit): while it
// fits, the box lets the page scroll it, so its column titles can stay at the top (style.css).
initializeUi("Responsive tables", () => {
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
});

// The Log page (Phase 17i). Copy report fetches the report and puts it on the clipboard (Open log
// folder is below, with the other Open folder buttons). The log reads oldest first and stays at the bottom while new lines come, unless it was scrolled up:
// then the line at the top stays where it was. "Errors and warnings" hides the other lines.
initializeUi("Log page", function logPage() {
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
});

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

// A player's pin (FEAT-002): applied as soon as a choice is made, so its Set button, there for
// a page without the script, hides.
document.querySelectorAll("form[data-submit-on-change]").forEach((form) => {
  form.querySelectorAll("[data-change-button]").forEach((button) => { button.hidden = true; });
  form.addEventListener("change", (e) => { if (e.target.matches("select")) form.requestSubmit(); });
});

// Players: the row button belongs to its own form, outside the bulk form.
document.addEventListener("submit", async (event) => {
  const form = event.target;
  if (!form.matches("[data-player-queue]")) return;
  event.preventDefault();
  if (form.hasAttribute("aria-busy")) return;
  const button = event.submitter;
  const row = button.closest("tr");
  form.setAttribute("aria-busy", "true");
  button.disabled = true;
  try {
    const data = await submitJsonForm(form, new URLSearchParams(new FormData(form)));
    const result = data.row;
    const state = row.querySelector(".col-state");
    const append = (parent, cls, label, title = "") => {
      const node = document.createElement("span");
      node.className = cls;
      node.textContent = label;
      if (title) node.title = title;
      parent.append(node, " ");
      return node;
    };
    state.replaceChildren();
    if (result.state.length) {
      const [cls, label, href] = result.state;
      const node = document.createElement(href ? "a" : "span");
      node.className = cls;
      node.textContent = label;
      if (href) node.href = href;
      state.append(node);
    }
    const group = row.querySelector(".col-group");
    group.innerHTML = result.group;
    if (result.pin) append(group, "tag", result.pin);
    if (result.tracked) append(group, "tag", result.tracked, result.tracking);
    const why = row.querySelector(".why");
    why.replaceChildren();
    for (const [chip, full] of result.why) append(why, "why-chip", chip, full);
    form.remove();
    state.tabIndex = -1;
    state.focus({ preventScroll: true });
    flash(data.message, true);
  } catch (error) {
    flash(error.message || failText(0), false);
  } finally {
    form.removeAttribute("aria-busy");
    button.disabled = false;
  }
});
