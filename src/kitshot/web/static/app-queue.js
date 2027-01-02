// Whole-save search and queue actions. The forms also work as ordinary GET/POST requests.
"use strict";
(() => {
  const view = document.querySelector("#queue-view");
  if (!view) return;
  const search = document.querySelector("#queue-search");
  const results = document.querySelector("#queue-search-results");
  const group = search?.elements.quick_group;
  const storage = "kitshot.queue.group";
  let pending = false;
  let searchRead = 0;
  let timer;
  let searched = Boolean(search?.elements.quick.value);
  const groupChoices = '#queue-bulk select[name="group"], .queue-row-actions select[name="group"]';
  let editedGroups = new Map();

  function defaultGroup(select) {
    return Array.from(select.options).find(option => option.defaultSelected)?.value;
  }

  function groupKey(select) {
    const form = select.form;
    return form.id === "queue-bulk" ? "bulk" : JSON.stringify([
      form.elements.job.value, form.elements.revision.value,
    ]);
  }

  function picks() {
    return Array.from(view.querySelectorAll('input[type="checkbox"][form="queue-bulk"]:checked'));
  }

  function selection() {
    const selected = picks();
    const all = view.querySelector("[data-queue-all]");
    const ticks = Array.from(view.querySelectorAll('input[type="checkbox"][form="queue-bulk"]'));
    if (all) {
      all.hidden = false;
      all.checked = Boolean(ticks.length && selected.length === ticks.length);
      all.indeterminate = Boolean(selected.length && selected.length < ticks.length);
    }
    view.querySelectorAll("#queue-bulk button").forEach(button => {
      button.disabled = pending || !selected.length;
    });
    const count = view.querySelector("[data-queue-selected]");
    if (count) count.textContent = selected.length ? text("js.ticked", { count: selected.length }) : "";
    kitshotLive.queueSelection(pending || Boolean(selected.length));
  }

  async function find() {
    if (!search || pending) return;
    clearTimeout(timer);
    const read = ++searchRead;
    if (!search.elements.quick.value.trim()) {
      results.replaceChildren();
      searched = false;
      return;
    }
    searched = true;
    try {
      const params = new URLSearchParams(new FormData(search));
      const response = await fetch("/queue/search?" + params);
      if (!response.ok) throw new Error(failText(response.status));
      const html = await response.text();
      if (read !== searchRead || pending) return;
      const fragment = document.createRange().createContextualFragment(html);
      const marker = fragment.querySelector("[data-career]");
      if (marker?.dataset.career !== document.body.dataset.viewCareer) {
        location.reload();
        return;
      }
      marker.remove();
      const focused = results.contains(document.activeElement);
      const uid = document.activeElement.closest?.("[data-quick-uid]")?.dataset.quickUid;
      results.replaceChildren(fragment);
      if (focused) {
        (results.querySelector('[data-quick-uid="' + CSS.escape(uid || "") + '"] button:not(:disabled)')
          || search.elements.quick).focus({ preventScroll: true });
      }
    } catch (error) {
      if (read === searchRead) flash(error.message || failText(0), false);
    }
  }

  if (search) {
    try {
      const remembered = sessionStorage.getItem(storage);
      if (["a", "b", "c"].includes(remembered) && !new URLSearchParams(location.search).has("quick_group")) {
        group.value = remembered;
      }
    } catch { /* session storage unavailable */ }
    group.addEventListener("change", () => {
      try { sessionStorage.setItem(storage, group.value); } catch { /* session storage unavailable */ }
      find();
    });
    search.elements.quick.addEventListener("input", () => {
      searchRead++;
      clearTimeout(timer);
      timer = setTimeout(find, 250);
    });
    search.addEventListener("submit", event => {
      event.preventDefault();
      find();
    });
  }

  view.addEventListener("change", event => {
    if (event.target.matches("[data-queue-all]")) {
      view.querySelectorAll('input[type="checkbox"][form="queue-bulk"]').forEach(tick => {
        tick.checked = event.target.checked;
      });
    }
    if (event.target.matches('[data-queue-all], input[type="checkbox"][form="queue-bulk"]')) selection();
  });

  // Capture the worker forms before the shared worker handler. All actions hold
  // live replacements and other submissions until their response is known.
  document.addEventListener("submit", async event => {
    const form = event.target;
    if (!form.matches("[data-queue-action]")) return;
    event.preventDefault();
    if (pending) return;
    if (form.matches("[data-quick-action]") && (form.elements.group.value !== group.value || form.dataset.search !== search.elements.quick.value.trim())) {
      find();
      return;
    }
    const body = new URLSearchParams(new FormData(form, event.submitter));
    pending = true;
    searchRead++;
    form.setAttribute("aria-busy", "true");
    const buttons = Array.from(document.querySelectorAll("[data-queue-action] button"));
    const enabled = buttons.filter(button => !button.disabled);
    enabled.forEach(button => { button.disabled = true; });
    selection();
    try {
      const { data, status } = await postForm(form.getAttribute("action"), form, body);
      if (data?.ok) {
        flash(data.message, true);
        const choice = form.querySelector('select[name="group"]');
        if (body.get("action") === "group" && choice?.value === body.get("group")) {
          choice.value = defaultGroup(choice);
        }
        if (form.matches("[data-quick-action]")) {
          search.elements.quick.focus({ preventScroll: true });
          search.elements.quick.select();
        }
        picks().forEach(tick => { tick.checked = false; });
      } else flash(data?.error || failText(status), false);
    } catch {
      flash(failText(0), false);
    } finally {
      form.removeAttribute("aria-busy");
      pending = false;
      enabled.forEach(button => { button.disabled = false; });
      selection();
      if (searched) find();
      document.dispatchEvent(new CustomEvent("live:refresh"));
    }
  }, true);

  // Select edits are local until Change group is submitted. Carry them through
  // replacement only while the same queued job revision is still available.
  document.addEventListener("live:before", () => {
    editedGroups = new Map(Array.from(view.querySelectorAll(groupChoices))
      .filter(select => select.value !== defaultGroup(select))
      .map(select => [groupKey(select), select.value]));
  });
  document.addEventListener("live:after", () => {
    view.querySelectorAll(groupChoices).forEach(select => {
      const value = editedGroups.get(groupKey(select));
      if (value !== undefined) select.value = value;
    });
    editedGroups.clear();
    selection();
    if (searched) find();
  });
  selection();
  if (searched) find();
})();
