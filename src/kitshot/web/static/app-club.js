// Kitshot My Club workspace: bulk bar, ordered row actions, and inline policy autosave.
"use strict";

// Keep the shared editor's drop listeners attached when a live fragment updates its preview.
function keepManagerPreviews(page) {
  const previews = new Map(Array.from(page.querySelectorAll(".manager-preview"), (el) => [el.dataset.portraitTarget, el]));
  return () => {
    for (const fresh of page.querySelectorAll(".manager-preview")) {
      const original = previews.get(fresh.dataset.portraitTarget);
      if (!original) { location.reload(); return; }
      if (original === fresh) continue;
      original.dataset.name = fresh.dataset.name;
      original.dataset.locked = fresh.dataset.locked;
      original.replaceChildren(...fresh.childNodes);
      fresh.replaceWith(original);
    }
  };
}

(function managerStudio() {
  const page = document.querySelector("[data-studio-page]");
  if (!page) return;
  const restorePreview = keepManagerPreviews(page);
  const edits = new Map();
  page.addEventListener("input", ({target}) => {
    if (target.closest("#studio-look") && target.name) {
      edits.set(target.name, target.type === "checkbox" ? target.checked : target.value);
    }
  });
  document.addEventListener("live:after", () => {
    restorePreview();
    const form = page.querySelector("#studio-look form");
    for (const [name, value] of edits) {
      const control = form?.elements.namedItem(name);
      if (!control) continue;
      if (control.type === "checkbox") control.checked = value;
      else if (control.tagName !== "SELECT" || Array.from(control.options).some(o => o.value === value)) control.value = value;
    }
  });
  let busy = false;
  page.addEventListener("submit", async event => {
    const form = event.target.closest("[data-studio-action]");
    if (!form) return;
    event.preventDefault();
    if (busy) return;
    busy = true;
    const saved = new Map(edits);
    const message = page.querySelector("[data-studio-message]");
    form.setAttribute("aria-busy", "true");
    try {
      const url = event.submitter?.getAttribute("formaction") || form.action;
      const res = await postForm(url, form, new FormData(form));
      if (!res.ok || !res.data?.ok) throw new Error(res.data?.error || failText(res.status));
      if (form.closest("#studio-look")) {
        for (const [name, value] of saved) {
          if (edits.get(name) === value && name !== "drafts" && name !== "new_face") edits.delete(name);
        }
      }
      message.className = "flash ok";
      message.textContent = res.data.message;
    } catch (error) {
      message.className = "flash bad";
      message.textContent = error.message || text("js.quick_no_answer");
    } finally {
      busy = false;
      form.removeAttribute("aria-busy");
      message.hidden = false;
      document.dispatchEvent(new Event("live:refresh"));
    }
  });
})();

// My Club workspace (/club): bulk selection, in-place Apply/Unapply switch & group quick-picker,
// and instant inline policy autosave. Non-JS form submission remains the fallback for all actions.
(function clubWorkspace() {
  const page = document.querySelector("[data-club-page]");
  if (!page) return;
  async function submitClub(form, body) {
    let res;
    try {
      res = await postForm(form.getAttribute("action"), form, body);
    } catch {
      throw new Error(text("js.quick_no_answer"));
    }
    const { data } = res;
    if (!res.ok || !data?.ok) {
      const error = new Error(data?.error || failText(res.status));
      error.cardHtml = data?.card_html;
      throw error;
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

  page.addEventListener("submit", (e) => {
    const form = e.target.closest("form[data-manager-action]");
    if (!form || e.defaultPrevented) return;
    e.preventDefault();
    const uid = form.closest(".club-manager").dataset.managerUid;
    if (pending.has(uid)) return;
    pending.add(uid);
    const body = new FormData(form);
    rowActions = rowActions.then(async () => {
      try {
        const data = await submitClub(form, body);
        replaceManager(uid, data.card_html);
        showToast(data.message, "ok");
      } catch (err) {
        replaceManager(uid, err.cardHtml);
        showToast(err.message, "bad");
      } finally {
        pending.delete(uid);
        document.dispatchEvent(new Event("live:refresh"));
      }
    });
  });

  function replaceManager(uid, html) {
    const old = page.querySelector(`[data-manager-uid="${CSS.escape(uid)}"]`);
    if (!old || !html) return;
    const fragment = document.createRange().createContextualFragment(html);
    // The live updater remembers its last response by section ID. Let its next
    // refresh reconcile this independently rendered response with the server.
    fragment.firstElementChild.removeAttribute("id");
    old.replaceWith(fragment);
    restoreManagerControls();
  }

  // Retain edited controls through live replacements. Copies on other cards and the
  // Staff tab show the same pending value, and only the last edit to a key is submitted.
  const edits = new Map();
  const read = (el) => el.type === "checkbox" ? (el.checked ? "on" : "off") : el.value;
  const fallbackOriginals = new WeakMap();
  const original = (el) => el.form.elements["original." + el.name] || fallbackOriginals.get(el);
  function reflectEdits() {
    for (const el of page.querySelectorAll("[data-policy-input]")) {
      if (!original(el)) fallbackOriginals.set(el, { value: read(el) });
      const source = edits.get(el.name);
      if (!source || el === source) continue;
      if (el.type === "checkbox") el.checked = source.checked;
      else el.value = source.value;
    }
  }
  reflectEdits();  // Capture initial values before the first edit, as on a live replacement.
  const restorePreview = keepManagerPreviews(page);
  function restoreManagerControls() {
    restorePreview();
    reflectEdits();
  }
  document.addEventListener("live:after", restoreManagerControls);
  function policyStatus(policy, message, tone = "") {
    const status = policy.querySelector("[data-club-policy-status]");
    if (!status) return;
    status.textContent = message;
    status.className = tone ? "save-status small " + tone : "save-status small";
  }
  const failed = new Set();
  let dirtyForms = new Set();
  let saving = false;
  let reload = false;
  async function savePolicy(policy) {
    dirtyForms.add(policy);
    failed.clear();  // A new edit or submit retries pending changes.
    if (saving) return;
    saving = true;
    try {
      for (;;) {
        const previousRows = rowActions;
        await previousRows;
        if (previousRows !== rowActions) continue;
        const dirty = Array.from(edits.values()).filter((el) => read(el) !== original(el).value);
        dirtyForms = new Set(dirty.map((el) => el.form));
        if (!dirtyForms.size) {
          edits.clear();
          if (reload) location.reload();
          break;
        }
        const next = Array.from(dirtyForms).find((form) => !failed.has(form));
        if (!next) break;
        policy = next;
        const changes = dirty.filter((el) => el.form === policy);
        const body = new FormData();
        body.set("csrf_token", policy.elements.csrf_token.value);
        body.set("career_id", policy.elements.career_id.value);
        body.set("next", policy.elements.next.value);
        for (const el of changes) {
          body.set("original." + el.name, original(el).value);
          body.set(el.name, read(el));
        }
        policyStatus(policy, text("js.saving"));
        let data;
        try {
          data = await submitClub(policy, body);
        } catch (err) {
          policyStatus(policy, err.message, "bad");
          failed.add(policy);
          continue;
        }
        reload ||= data.reload;
        for (const el of changes) {
          original(edits.get(el.name)).value = body.get(el.name);
          for (const copy of page.querySelectorAll(`[data-policy-input][name="${CSS.escape(el.name)}"]`)) {
            original(copy).value = body.get(el.name);
          }
        }
        updateCounts(data);
        policyStatus(policy, data.message, "ok");
      }
    } catch (err) {
      console.error(err);
      dirtyForms.add(policy);
      for (const form of dirtyForms) {
        if (!failed.has(form)) policyStatus(form, text("js.quick_reload"), "bad");
      }
    } finally {
      saving = false;
    }
  }
  page.addEventListener("change", (e) => {
    if (!e.target.matches("[data-policy-input]")) return;
    edits.set(e.target.name, e.target);
    reflectEdits();
    savePolicy(e.target.form);
  });
  page.addEventListener("submit", (e) => {
    if (!e.target.matches("[data-club-policy]")) return;
    e.preventDefault();
    for (const el of e.target.querySelectorAll("[data-policy-input]")) {
      if (read(el) !== original(el).value) edits.set(el.name, el);
    }
    savePolicy(e.target);
  });

})();
