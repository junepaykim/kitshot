// Keep a failed submission in this page only. Never collect a second snapshot on send.
"use strict";
(function bugReports() {
  const dialog = document.getElementById("bug-report");
  if (!dialog) return;
  const form = dialog.querySelector("form");
  const fields = form.querySelector("fieldset");
  const { category, description, contact, csrf_token } = form.elements;
  const preview = form.querySelector("pre");
  const note = form.querySelector('[role="status"]');
  const send = form.querySelector('[type="submit"]');
  const copy = form.querySelector("[data-copy-bug]");
  const close = dialog.querySelector("[data-close]");
  let busy = false;
  let received = false;
  let loading = false;

  function say(message, error = false) {
    note.textContent = message;
    note.classList.toggle("bad", error);
  }

  async function open() {
    dialog.showModal();
    if (loading || preview.textContent) return;
    loading = true;
    copy.disabled = send.disabled = true;
    say(text("bug.loading"));
    try {
      const res = await fetch("/log/bug-report/preview", { cache: "no-store" });
      if (!res.ok) throw new Error();
      const data = await res.json();
      preview.textContent = data.report;
      send.disabled = !data.enabled;
      say(data.enabled ? "" : text("bug.unavailable"), !data.enabled);
    } catch {
      say(text("bug.preview_error"), true);
    } finally {
      copy.disabled = loading = false;
    }
  }
  document.querySelectorAll("[data-bug-report]").forEach(button => {
    button.hidden = false;
    button.addEventListener("click", open);
  });
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", e => { if (busy) e.preventDefault(); });
  dialog.addEventListener("close", () => {
    if (received) {
      form.reset();
      fields.hidden = copy.hidden = send.hidden = received = false;
      say("");
    }
    if (!description.value && !contact.value) {
      preview.textContent = "";
      form.querySelector("details").open = false;
    }
    if (dialog.hasAttribute("data-reload")) location.reload();
  });

  copy.addEventListener("click", async () => {
    const value = [category.selectedOptions[0].textContent, description.value,
      contact.value, preview.textContent].filter(Boolean).join("\n\n");
    const ok = await copyText(value, copy);
    if (!busy && !received) say(text(ok ? "js.copied" : "js.copy_failed"), !ok);
  });

  // Pressing Enter in the contact field must not implicitly share diagnostics.
  contact.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.isComposing) e.preventDefault();
  });
  form.addEventListener("submit", async e => {
    e.preventDefault();
    if (busy || received || send.disabled || !preview.textContent) return;
    if (Array.from(description.value.trim()).length < 5) {
      say(text("bug.invalid"), true);
      description.focus();
      return;
    }
    const body = JSON.stringify({category: category.value, description: description.value,
      contact: contact.value, report: preview.textContent});
    busy = fields.disabled = copy.disabled = send.disabled = close.disabled = true;
    send.setAttribute("aria-busy", "true");
    send.textContent = text("bug.sending");
    say("");
    try {
      const res = await fetch(form.action, {method: "POST", body,
        headers: {"Content-Type": "application/json", "X-CSRF-Token": csrf_token.value}});
      if (!res.ok) {
        const errors = {400: "bug.invalid", 413: "bug.large", 429: "bug.limited", 503: "bug.unavailable"};
        say(text(errors[res.status] || "bug.failed"), true);
        return;
      }
      const result = await res.json();
      if (!result.ok || !result.ref) throw new Error();
      fields.hidden = copy.hidden = send.hidden = received = true;
      say(text("bug.sent", {ref: result.ref}));
    } catch {
      say(text("bug.failed"), true);
    } finally {
      busy = fields.disabled = copy.disabled = send.disabled = close.disabled = false;
      send.removeAttribute("aria-busy");
      send.textContent = text("bug.send");
      if (received) close.focus();
    }
  });
})();
