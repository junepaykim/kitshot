// Gallery selection owns the current page's checkboxes; live updates wait until it closes.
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
  const remove = form.querySelector("[data-gallery-remove]");
  const count = form.querySelector("[data-gallery-count]");
  const feedback = document.getElementById("gallery-feedback");
  const ticks = () => Array.from(wall.querySelectorAll(".gallery-tick"));
  let active = false;
  let pending = false;
  let anchor = null;

  function render() {
    const inputs = ticks();
    const selected = inputs.filter((input) => input.checked).length;
    count.textContent = text("gallery.selected", { count: selected });
    toggle.disabled = pending || !inputs.length;
    all.disabled = pending || selected === inputs.length;
    clear.disabled = remove.disabled = pending || !selected;
    cancel.disabled = pending;
    inputs.forEach((input) => { input.disabled = pending; });
  }

  function mode(on) {
    if (active === on) return;
    active = on;
    kitshotLive.gallerySelection(on);
    wall.classList.toggle("gallery-selecting", on);
    toggle.setAttribute("aria-pressed", String(on));
    form.hidden = !on;
    controls.hidden = !on;
    if (!on) {
      ticks().forEach((input) => { input.checked = false; });
      anchor = null;
      toggle.focus({ preventScroll: true });
    }
    render();
  }

  wall.classList.add("gallery-enhanced");
  form.hidden = true;
  toggle.hidden = false;
  render();
  toggle.addEventListener("click", () => mode(!active));
  cancel.addEventListener("click", () => mode(false));
  all.addEventListener("click", () => {
    ticks().forEach((input) => { input.checked = true; });
    anchor = null;
    render();
  });
  clear.addEventListener("click", () => {
    ticks().forEach((input) => { input.checked = false; });
    anchor = null;
    render();
  });
  // Capture links before the document-level lightbox/quick-action listeners.
  wall.addEventListener("click", (event) => {
    const card = event.target.closest(".thumb-card");
    const input = card?.querySelector(".gallery-tick");
    if (!input || (!active && event.target !== input)) return;
    if (event.target !== input || pending) event.preventDefault();
    event.stopPropagation();
    if (pending) return;
    mode(true);
    if (event.shiftKey && anchor) {
      const inputs = ticks();
      const a = inputs.indexOf(anchor), b = inputs.indexOf(input);
      if (a >= 0) inputs.slice(Math.min(a, b), Math.max(a, b) + 1)
        .forEach((item) => { item.checked = true; });
    } else if (event.target !== input) {
      input.checked = !input.checked;
    }
    anchor = input;
    render();
  }, true);
  document.addEventListener("keydown", (event) => {
    if (active && !pending && event.key === "Escape" && !document.querySelector("dialog[open]")) {
      event.preventDefault();
      mode(false);
    }
  });
  document.addEventListener("live:after", render);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!active || pending) return;
    const selected = ticks().filter((input) => input.checked).length;
    if (!selected || !window.confirm(text("gallery.remove_confirm", { count: selected }))) return;
    const body = new FormData(form);
    pending = true;
    render();
    try {
      const data = await submitJsonForm(form, body);
      feedback.className = "flash ok";
      feedback.textContent = data.message;
      feedback.hidden = false;
      pending = false;
      mode(false);
    } catch (error) {
      feedback.className = "flash bad";
      feedback.textContent = error.message;
      feedback.hidden = false;
      pending = false;
      render();
    }
  });
})();
