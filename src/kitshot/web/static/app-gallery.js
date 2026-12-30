// Gallery picks survive page navigation. Live wall updates wait until selection closes.
"use strict";

(function gallerySelection() {
  const wall = document.getElementById("wall");
  const form = document.getElementById("gallery-remove");
  const toggle = document.getElementById("gallery-select");
  if (!wall || !form || !toggle) return;
  const controls = form.querySelector(".gallery-bulk-controls");
  const all = form.querySelector("[data-gallery-all]");
  const clear = form.querySelector("[data-gallery-clear]");
  const cancel = form.querySelector("[data-gallery-cancel]");
  const actions = ["remove", "redraw", "face"].map((name) => form.querySelector("[data-gallery-" + name + "]"));
  const count = form.querySelector("[data-gallery-count]");
  const feedback = document.getElementById("gallery-feedback");
  const undo = document.getElementById("gallery-undo");
  const undoButton = undo.querySelector("[data-gallery-undo]");
  const ticks = () => Array.from(wall.querySelectorAll(".gallery-tick"));
  const career = document.body.dataset.viewCareer;
  const storageKey = "kitshot.gallery.picks";
  let picks = new Set();
  let active = false;
  let pending = false;
  let anchor = null;
  let previousClick = null;
  let drag = null;
  let suppressClick = false;
  let undoToken = null;
  let undoTimer = null;
  let undoDeadline = 0;

  function readPicks() {
    try {
      const saved = JSON.parse(sessionStorage.getItem(storageKey));
      if (career && saved?.career === career && Array.isArray(saved.uids)) {
        picks = new Set(saved.uids.filter((uid) => typeof uid === "string" && /^\d{1,10}$/.test(uid)));
      } else {
        picks = new Set();
        sessionStorage.removeItem(storageKey);
      }
    } catch { /* Storage may be unavailable in the desktop browser. */ }
  }
  readPicks();

  function render() {
    // A previously picked person may now have a custom portrait on this page.
    wall.querySelectorAll("[data-gallery-custom-uid]").forEach((card) => {
      picks.delete(card.dataset.galleryCustomUid);
    });
    const inputs = ticks();
    const onPage = inputs.filter((input) => picks.has(input.value)).length;
    const offPage = picks.size - onPage;
    count.textContent = text(offPage ? "gallery.selected_elsewhere" : "gallery.selected",
      { count: picks.size, off_page: offPage });
    toggle.disabled = pending || (!active && !inputs.length);
    all.disabled = pending || onPage === inputs.length;
    clear.disabled = pending || !picks.size;
    actions.forEach((button) => { button.disabled = pending || !picks.size; });
    cancel.disabled = pending;
    undoButton.disabled = pending;
    inputs.forEach((input) => {
      input.checked = picks.has(input.value);
      input.disabled = pending;
    });
    try {
      if (picks.size) sessionStorage.setItem(storageKey, JSON.stringify({career, uids: [...picks]}));
      else sessionStorage.removeItem(storageKey);
    } catch { /* Selection still works on this page. */ }
  }

  function mode(on) {
    if (active === on) return;
    if (!on && drag) finishDrag(true);
    active = on;
    kitshotLive.gallerySelection(on);
    wall.classList.toggle("gallery-selecting", on);
    toggle.setAttribute("aria-pressed", String(on));
    form.hidden = !on;
    controls.hidden = !on;
    if (!on) {
      picks.clear();
      anchor = previousClick = null;
      toggle.focus({ preventScroll: true });
    }
    render();
  }

  function selectAll() {
    ticks().forEach((input) => picks.add(input.value));
    anchor = previousClick = null;
    render();
  }

  wall.classList.add("gallery-enhanced");
  form.hidden = true;
  toggle.hidden = false;
  if (picks.size) mode(true);
  render();
  toggle.addEventListener("click", () => mode(!active));
  cancel.addEventListener("click", () => mode(false));
  all.addEventListener("click", selectAll);
  clear.addEventListener("click", () => {
    picks.clear();
    anchor = previousClick = null;
    render();
  });

  // Capture links before the document-level lightbox/quick-action listeners.
  wall.addEventListener("click", (event) => {
    if (suppressClick && event.detail !== 0) {
      suppressClick = false;
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    const card = event.target.closest(".thumb-card");
    const input = card?.querySelector(".gallery-tick");
    if (!input || (!active && event.target !== input)) return;
    if (event.target !== input || pending) event.preventDefault();
    event.stopPropagation();
    if (pending) return;
    mode(true);
    // A double click previews the picture and leaves the original picks alone.
    if (event.detail === 2 && previousClick?.input === input && event.target !== input) {
      picks = previousClick.picks;
      anchor = previousClick.anchor;
      previousClick = null;
      render();
      return;
    }
    previousClick = {input, picks: new Set(picks), anchor};
    if (event.shiftKey && anchor) {
      const inputs = ticks();
      const a = inputs.indexOf(anchor), b = inputs.indexOf(input);
      if (a >= 0) inputs.slice(Math.min(a, b), Math.max(a, b) + 1)
        .forEach((item) => picks.add(item.value));
    } else if (picks.has(input.value)) {
      picks.delete(input.value);
    } else {
      picks.add(input.value);
    }
    anchor = input;
    render();
  }, true);

  function drawBox() {
    const x = drag.x, y = drag.y;
    const left = Math.min(drag.startX - window.scrollX, x);
    const top = Math.min(drag.startY - window.scrollY, y);
    const right = Math.max(drag.startX - window.scrollX, x);
    const bottom = Math.max(drag.startY - window.scrollY, y);
    Object.assign(drag.box.style, {left: left + "px", top: top + "px",
      width: right - left + "px", height: bottom - top + "px"});
    picks = new Set(drag.before);
    for (const input of ticks()) {
      const rect = input.closest(".thumb-card").getBoundingClientRect();
      if (rect.left < right && rect.right > left && rect.top < bottom && rect.bottom > top) {
        picks.add(input.value);
      }
    }
    render();
  }

  function autoScroll() {
    if (!drag?.box) return;
    const edge = 64;
    const speed = drag.y < edge ? -Math.ceil((edge - drag.y) / 4)
      : drag.y > window.innerHeight - edge ? Math.ceil((drag.y - window.innerHeight + edge) / 4) : 0;
    if (speed) {
      window.scrollBy(0, speed);
      drawBox();
    }
    drag.frame = requestAnimationFrame(autoScroll);
  }

  function finishDrag(cancelled) {
    if (!drag) return;
    const wasDragging = !!drag.box;
    if (wasDragging) {
      cancelAnimationFrame(drag.frame);
      drag.box.remove();
      wall.classList.toggle("gallery-dragging", false);
      if (cancelled) picks = drag.before;
      suppressClick = true;
      anchor = previousClick = null;
    }
    drag = null;
    render();
  }

  wall.addEventListener("pointerdown", (event) => {
    suppressClick = false;
    if (pending || event.button !== 0 || event.pointerType === "touch" ||
        !event.target.closest("#wall-grid") || event.target.closest(".gallery-tick, .thumb-acts")) return;
    drag = {id: event.pointerId, startX: event.clientX + window.scrollX,
      startY: event.clientY + window.scrollY, x: event.clientX, y: event.clientY,
      before: new Set(picks)};
  });
  wall.addEventListener("dragstart", (event) => event.preventDefault());
  document.addEventListener("pointermove", (event) => {
    if (!drag || event.pointerId !== drag.id) return;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (!drag.box) {
      if (Math.hypot(drag.x + window.scrollX - drag.startX, drag.y + window.scrollY - drag.startY) < 6) return;
      mode(true);
      drag.box = document.createElement("div");
      drag.box.classList.add("pick-box");
      document.body.append(drag.box);
      wall.classList.add("gallery-dragging");
      wall.setPointerCapture(event.pointerId);
      drag.frame = requestAnimationFrame(autoScroll);
    }
    event.preventDefault();
    drawBox();
  });
  document.addEventListener("pointerup", (event) => {
    if (drag?.id === event.pointerId) finishDrag(false);
  });
  document.addEventListener("pointercancel", (event) => {
    if (drag?.id === event.pointerId) finishDrag(true);
  });
  wall.addEventListener("lostpointercapture", (event) => {
    if (drag?.id === event.pointerId) finishDrag(true);
  });
  window.addEventListener("blur", () => finishDrag(true));
  document.addEventListener("keydown", (event) => {
    if (pending || document.querySelector("dialog[open]")) return;
    if (event.key === "Escape" && (active || drag)) {
      event.preventDefault();
      if (drag) finishDrag(true);
      else mode(false);
    } else if (ticks().length && (event.ctrlKey || event.metaKey) && event.key?.toLowerCase() === "a" &&
        !event.target.closest?.("input:not(.gallery-tick), textarea, select, [contenteditable]")) {
      event.preventDefault();
      mode(true);
      selectAll();
    }
  });
  document.addEventListener("live:after", render);
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    // Back/forward cache restores the old DOM, so reload the picks from this tab.
    readPicks();
    mode(picks.size > 0);
    render();
    if (undoDeadline <= Date.now()) hideUndo();
  });

  function hideUndo() {
    clearTimeout(undoTimer);
    undoToken = null;
    undoDeadline = 0;
    undo.hidden = true;
  }

  function showFeedback(message, ok) {
    feedback.className = ok ? "flash ok" : "flash bad";
    feedback.textContent = message;
    feedback.hidden = false;
  }

  function bodyForAction() {
    const body = new URLSearchParams(new FormData(form));
    body.delete("uid");
    body.delete("uids");
    return body;
  }

  undo.querySelector("[data-gallery-dismiss]").addEventListener("click", hideUndo);
  undoButton.addEventListener("click", async () => {
    if (pending || !undoToken) return;
    if (Date.now() >= undoDeadline) { hideUndo(); return; }
    const body = bodyForAction();
    body.set("undo_token", undoToken);
    pending = true;
    kitshotLive.gallerySelection(true);
    render();
    try {
      const {ok, status, data} = await postForm("/gallery/undo", form, body);
      if (ok && data?.ok) {
        hideUndo();
        showFeedback(data.message, true);
      } else {
        if (data?.retryable !== true) hideUndo();
        showFeedback(data?.error || data?.message || failText(status), false);
      }
    } catch {
      showFeedback(failText(0), false);
    } finally {
      if (Date.now() >= undoDeadline) hideUndo();
      pending = false;
      kitshotLive.gallerySelection(active);
      render();
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!active || pending) return;
    if (drag) finishDrag(true);
    if (!picks.size) return;
    const url = event.submitter?.getAttribute("formaction") || form.getAttribute("action");
    if (url === "/gallery/remove" && !window.confirm(text("gallery.remove_confirm", { count: picks.size }))) return;
    if (url === "/gallery/remove") hideUndo();
    const body = bodyForAction();
    // Both URL-encoded and multipart forms have a 1000-field parser limit.
    if (picks.size > 900) body.set("uids", [...picks].join(","));
    else picks.forEach((uid) => body.append("uid", uid));
    pending = true;
    render();
    try {
      const data = await submitJsonForm(form, body, url);
      showFeedback(data.message, true);
      pending = false;
      mode(false);
      if (data.undo_token) {
        undoToken = data.undo_token;
        undoDeadline = Date.now() + 45000;
        undo.hidden = false;
        undoTimer = setTimeout(hideUndo, 45000);
      }
    } catch (error) {
      showFeedback(error.message, false);
      pending = false;
      render();
    }
  });
})();
