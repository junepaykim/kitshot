// Optional System and manager plugin status reader.
"use strict";

// Each mounted document has one optional System or manager installation check.
const pluginStatusReader = (() => {
  let host, request, intersection;
  const initial = new WeakMap();
  let onScreen = false, settled = false, watching = false;
  function cancel() {
    request?.abort();
    request = null;
  }
  function render(target, output, html) {
    const guide = target.hasAttribute("data-plugin-manager") && output.querySelector("[data-manager-plugin-guide]");
    const focused = document.activeElement;
    const focusSelector = guide && ["summary", "[data-plugin-retry]", "a:not([data-plugin-retry])"]
      .find(selector => guide.querySelector(selector) === focused);
    const retryFocused = !guide && focused && output.querySelector("[data-plugin-retry]") === focused;
    output.innerHTML = html;
    if (!guide) {
      if (retryFocused) output.querySelector("[data-plugin-retry]")?.focus({ preventScroll: true });
      return;
    }
    const next = output.querySelector("[data-manager-plugin-guide]");
    if (next) {
      next.open = guide.open;
      if (focusSelector) (next.querySelector(focusSelector) || next.querySelector("summary"))?.focus({ preventScroll: true });
    }
  }
  async function previewInstall(form, folder, owner, message) {
    // Only the review is automatic. Keep the standalone button out of the way
    // until the user dismisses the review, and let the browser submit confirmation.
    form.hidden = true;
    const body = new FormData(form);
    body.set("action", "install");
    const selected = body.get("fm_install");
    if (selected !== folder.value) {
      message.textContent = message.dataset.stale;
      return;
    }
    const response = await fetch(form.getAttribute("action"), {
      method: "POST", body, signal: owner.signal, redirect: "error",
      headers: { "X-Kitshot-Fragment": "1", ["X-CSRF-Token"]: body.get("csrf_token") },
    });
    const html = await response.text();
    if (owner !== request || !form.isConnected) return;
    if (response.status === 409 || selected !== folder.value) {
      message.textContent = message.dataset.stale;
      return;
    }
    if (response.status !== 200) throw new Error();
    const preview = document.createElement("div");
    preview.innerHTML = html;
    preview.querySelector("[data-plugin-cancel]").addEventListener("click", () => {
      preview.replaceWith(form);
      form.hidden = false;
      form.querySelector("button").focus();
    });
    form.replaceWith(preview);
    message.textContent = "";
  }
  async function update(recheck = false) {
    if (!host || !onScreen || !kitshotView.visible()) { cancel(); return; }
    const target = host;
    let message, owner;
    try {
      message = target.querySelector("[data-plugin-message]");
      const output = target.querySelector("[data-plugin-content]");
      const folder = target.closest("#portrait-plugin")?.querySelector('input[type="text"][name="fm_install"]');
      if (folder && folder.value !== folder.defaultValue) {
        cancel();
        settled = false;
        render(target, output, initial.get(target));
        message.textContent = message.dataset.stale;
        return;
      }
      if (request || settled) return;
      owner = new AbortController();
      request = owner;
      render(target, output, initial.get(target));
      message.textContent = message.dataset.checking;
      const response = await fetch(target.dataset.pluginRead, { cache: "no-store", signal: owner.signal,
        headers: recheck ? { "X-Kitshot-Fragment": "1", "X-Kitshot-Recheck": "1" } : { "X-Kitshot-Fragment": "1" } });
      const html = await response.text();
      if (owner !== request || !target.isConnected) return;
      settled = true;
      if (response.ok) {
        render(target, output, html);
        if (output.querySelector("[data-plugin-folder-problem]")) {
          const disclosure = target.closest("#portrait-plugin")?.querySelector("[data-plugin-folder]");
          if (disclosure) disclosure.open = true;
        }
        const install = folder && output.querySelector("form[data-plugin-install]");
        if (install) await previewInstall(install, folder, owner, message);
        else message.textContent = "";
      } else {
        message.textContent = response.status === 409 ? message.dataset.stale : message.dataset.failed;
      }
    } catch (error) {
      if (target === host && (!owner || owner === request)) {
        settled = true;
        if (message) message.textContent = message.dataset.failed;
        else console.error("Plugin status", error);
      }
    } finally {
      if (owner && owner === request) request = null;
    }
  }
  function mount(next) {
    if (host === next) { update(); return; }
    cancel();
    intersection?.disconnect();
    host = null;
    settled = false;
    if (!next) return;
    if (!initial.has(next)) initial.set(next, next.querySelector("[data-plugin-content]").innerHTML);
    host = next;
    if (!watching) {
      watching = true;
      kitshotView.observe(visible => {
        if (!visible) { cancel(); settled = false; }
        else update();
      });
    }
    onScreen = true;
    if (host.hasAttribute("data-plugin-manager") && typeof IntersectionObserver === "function") {
      onScreen = false;
      intersection = new IntersectionObserver(entries => {
        for (const entry of entries) {
          if (entry.target !== host) continue;
          onScreen = entry.isIntersecting;
          update();
        }
      });
      intersection.observe(host);
    }
    update();
  }
  document.addEventListener("input", e => {
    if (e.target.matches?.('input[name="fm_install"]')) update();
  });
  document.addEventListener("click", e => {
    const link = e.target.closest?.("[data-plugin-retry]");
    if (!link || link.closest("[data-plugin-read]") !== host) return;
    e.preventDefault();
    cancel();
    settled = false;
    update(true);
  });
  return { mount };
})();
