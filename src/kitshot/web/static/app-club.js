// Kitshot My Club workspace: bulk bar, ordered row actions, and inline policy autosave.
"use strict";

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
      throw new Error(data?.error || failText(res.status));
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
