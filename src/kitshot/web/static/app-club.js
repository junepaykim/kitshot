// Kitshot My Club workspace: bulk bar, ordered row actions, and inline policy autosave.
"use strict";

// My Club workspace (/club): bulk selection, in-place Apply/Unapply switch & group quick-picker,
// and instant inline policy autosave. Non-JS form submission remains the fallback for all actions.
(function clubWorkspace() {
  const page = document.querySelector("[data-club-page]");
  if (!page) return;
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
  const outstanding = new Map();
  const currentRow = (uid) => roster.querySelector(`[data-uid="${CSS.escape(uid)}"]`);
  // Only the currently disclosed row owns an editor. The region itself is the
  // request identity, so a late response cannot populate another row or reopening.
  let openRow = page.querySelector("[data-club-editor]")?.closest("[data-club-row]");
  const actionsUrl = (uid) => page.dataset.refresh
    + (page.dataset.refresh.includes("?") ? "&" : "?") + "actions=" + encodeURIComponent(uid);
  function closeEditor(restoreFocus = false) {
    if (!openRow) return;
    const link = openRow.querySelector("[data-club-disclosure]");
    openRow.querySelector("[data-club-editor]")?.remove();
    link.setAttribute("aria-expanded", "false");
    link.removeAttribute("aria-controls");
    link.href = actionsUrl(openRow.dataset.uid) + "#" + link.id;
    if (restoreFocus) link.focus({ preventScroll: true });
    openRow = null;
  }
  async function readEditor(row, region) {
    const current = () => openRow === row && region.isConnected;
    const uid = row.dataset.uid;
    const url = actionsUrl(uid);
    region.setAttribute("aria-busy", "true");
    const status = document.createElement("span");
    status.setAttribute("role", "status");
    status.textContent = page.dataset.actionsLoading;
    region.replaceChildren(status);
    try {
      const response = await fetch(url, { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (!current()) return;
      if (String(data.uid) !== uid || String(data.career_id) !== document.body.dataset.viewCareer
          || String(data.managed_club_id ?? "") !== page.dataset.managedClub
          || typeof data.html !== "string") {
        closeEditor(region.contains(document.activeElement));
        return;
      }
      region.innerHTML = data.html;
    } catch {
      if (!current()) return;
      status.textContent = page.dataset.actionsError + " ";
      const retry = document.createElement("button");
      retry.type = "button";
      retry.textContent = page.dataset.actionsRetry;
      retry.addEventListener("click", () => {
        row.querySelector("[data-club-disclosure]").focus({ preventScroll: true });
        readEditor(row, region);
      });
      region.append(retry);
    } finally {
      region.removeAttribute("aria-busy");
    }
  }
  function openEditor(row) {
    const link = row.querySelector("[data-club-disclosure]");
    if (!link || clubChanged) return;
    closeEditor();
    openRow = row;
    const region = document.createElement("div");
    region.className = "club-editor";
    region.id = "club-editor-" + row.dataset.uid;
    region.dataset.clubEditor = "";
    region.setAttribute("role", "region");
    region.setAttribute("aria-labelledby", link.id);
    link.setAttribute("aria-expanded", "true");
    link.setAttribute("aria-controls", region.id);
    row.append(region);
    return readEditor(row, region);
  }
  page.addEventListener("click", (e) => {
    const link = e.target.closest("[data-club-disclosure]");
    if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    const row = link.closest("[data-club-row]");
    if (openRow === row) closeEditor(true);
    else openEditor(row);
  });
  page.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && openRow?.contains(e.target)) {
      e.preventDefault();
      closeEditor(true);
    } else if (e.key === " " && e.target.matches("[data-club-disclosure]")) {
      e.preventDefault();
      e.target.click();
    }
  });
  function liveButton(row, action) {
    const button = row?.querySelector(`button[data-club-action="${CSS.escape(action)}"]:enabled:not([hidden])`);
    return button?.form && !button.form.hidden && !button.closest("[hidden]") ? button : null;
  }
  function replaceRow(row, data) {
    const checked = row.querySelector('input[form="club-bulk"]').checked;
    const focused = document.activeElement;
    const hadFocus = row.contains(focused);
    const action = focused?.closest("[data-club-action]")?.dataset.clubAction;
    const neighbor = row.nextElementSibling || row.previousElementSibling;
    const editorFocused = openRow === row && row.querySelector("[data-club-editor]")?.contains(focused);
    if (openRow === row) closeEditor();
    if (data.row_html) {
      const fragment = document.createElement("template");
      fragment.innerHTML = data.row_html.trim();
      const next = fragment.content.firstElementChild;
      next.querySelector('input[form="club-bulk"]').checked = checked;
      if (outstanding.has(row.dataset.uid)) next.setAttribute("aria-busy", "true");
      const prior = row.querySelector("img.club-pic");
      const image = next.querySelector("img.club-pic");
      if (prior && image && prior.getAttribute("src") === image.getAttribute("src")
        && prior.alt === image.alt) {
        const marker = next.ownerDocument.createComment("");
        image.replaceWith(marker);
        document.adoptNode(next);
        marker.replaceWith(prior);
      }
      row.replaceWith(next);
      row.removeAttribute("aria-busy");
      if (hadFocus) {
        let target;
        if (editorFocused) target = next.querySelector("[data-club-disclosure]");
        else if (action) target = liveButton(next, action);
        else if (focused.matches("[data-club-disclosure]")) target = next.querySelector("[data-club-disclosure]");
        else if (focused.matches('a[href]')) target = next.querySelector(`a[href="${CSS.escape(focused.getAttribute("href"))}"]`);
        else if (focused.matches('[data-copy]')) target = next.querySelector('[data-copy]');
        (target || next.querySelector('input[form="club-bulk"]')).focus({ preventScroll: true });
      }
    } else {
      row.remove();
      row.removeAttribute("aria-busy");
      if (hadFocus) {
        (neighbor?.querySelector('input[form="club-bulk"]') || page.querySelector('input[name="q"]')).focus({ preventScroll: true });
      }
    }
    if (data.row_count_label === undefined) return;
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
  const notice = page.querySelector("[data-club-pending]");
  let policySaving = false;
  let clubChanged = false;
  let refreshRequested = false;
  const busy = () => outstanding.size > 0 || policySaving;
  function requestLatest() {
    if (!notice) return;
    if (clubChanged && refreshRequested) { location.reload(); return; }
    document.dispatchEvent(new CustomEvent("live:refresh"));
  }
  function waiting() {
    if (notice) notice.hidden = false;
  }
  function reconcile() {
    if (!busy()) requestLatest();
  }
  notice?.querySelector("button").addEventListener("click", () => {
    // A request already in flight must finish before its results can be reconciled.
    waiting();
    refreshRequested = true;
    reconcile();
  });
  function mergeLive(data) {
    if (String(data.managed_club_id ?? "") !== page.dataset.managedClub) {
      // The old kit editor belongs to a different club. A same-career transfer
      // needs a deliberate page refresh before its controls can be used again.
      clubChanged = true;
      closeEditor(openRow?.contains(document.activeElement));
      waiting();
      return false;
    }
    clubChanged = false;
    refreshRequested = false;
    if (busy()) { waiting(); return false; }
    if (!data.tab_counts || !data.summary_counts || !data.policy || !data.sorts
      || typeof data.old_kit_html !== "string" || typeof data.row_count_label !== "string") {
      throw new Error("Invalid club counts");
    }
    const template = document.createElement("template");
    const incoming = data.rows.map((html) => {
      template.innerHTML = html.trim();
      const row = template.content.firstElementChild;
      if (template.content.childElementCount !== 1 || !row?.matches("[data-club-row][data-uid]")
        || !row.querySelector('input[form="club-bulk"]')) throw new Error("Invalid club row");
      return row;
    });
    const wanted = new Set(incoming.map((row) => row.dataset.uid));
    if (wanted.size !== incoming.length) throw new Error("Duplicate club row");
    const focus = document.activeElement;
    const scroll = [window.scrollX, window.scrollY];
    // Preserve unchanged elements and all surviving ticks. Move only rows whose
    // position changed. replaceRow restores a valid focused control without scrolling.
    for (const row of Array.from(roster.children)) {
      if (!wanted.has(row.dataset.uid)) replaceRow(row, {});
    }
    incoming.forEach((next, index) => {
      let row = currentRow(next.dataset.uid);
      let comparable = row;
      if (row && row === openRow) {
        comparable = row.cloneNode(true);
        comparable.querySelector("[data-club-editor]")?.remove();
        const disclosure = comparable.querySelector("[data-club-disclosure]");
        disclosure.setAttribute("aria-expanded", "false");
        disclosure.removeAttribute("aria-controls");
        disclosure.setAttribute("href", next.querySelector("[data-club-disclosure]")?.getAttribute("href") || "");
      }
      if (row && comparable.outerHTML !== next.outerHTML) {
        replaceRow(row, { row_html: next.outerHTML });
        row = currentRow(next.dataset.uid);
      }
      row ||= next;
      if (roster.children[index] !== row) {
        const active = document.activeElement;
        const restore = row.contains(active);
        roster.insertBefore(row, roster.children[index] || null);
        if (restore) active.focus({ preventScroll: true });
      }
    });
    if (focus?.isConnected && document.activeElement !== focus) focus.focus({ preventScroll: true });
    empty.hidden = roster.childElementCount > 0;
    page.querySelector("[data-club-row-count]").textContent = data.row_count_label;
    if (oldKit.innerHTML.trim() !== data.old_kit_html.trim()) {
      const focused = oldKit.contains(document.activeElement);
      oldKit.innerHTML = data.old_kit_html;
      if (focused) (oldKit.querySelector("button") || page.querySelector('input[name="q"]')).focus({ preventScroll: true });
    }
    updateCounts(data);
    const heading = document.querySelector(".page-head h1");
    if (heading && heading.textContent !== data.club_name) heading.textContent = data.club_name;
    const date = page.querySelector("[data-club-date]");
    if (date.dateTime !== data.game_date) {
      date.hidden = !data.game_date;
      date.dateTime = data.game_date;
      date.textContent = data.game_date ? madeText(new Date(data.game_date)) : "";
    }
    for (const input of page.querySelectorAll("[data-policy-input]")) {
      const value = data.policy[input.name];
      if (value === undefined) continue;
      const original = input.form.elements["original." + input.name];
      const current = input.type === "checkbox" ? (input.checked ? "on" : "off") : input.value;
      if (current !== original.value) continue; // Keep an unsaved or failed edit.
      original.value = typeof value === "boolean" ? (value ? "on" : "off") : String(value);
      if (input.type === "checkbox") input.checked = value;
      else input.value = original.value;
    }
    if (page.dataset.hideAbilities !== String(data.hide_abilities)) {
      const sort = page.querySelector('select[name="sort"]');
      sort.replaceChildren(...Object.entries(data.sorts).map(([value, label]) => new Option(label, value)));
      sort.value = data.sort;
      page.dataset.hideAbilities = String(data.hide_abilities);
    }
    page.dispatchEvent(new Event("club:row-changed"));
    if (notice.contains(document.activeElement)) {
      page.querySelector('input[name="q"]').focus({ preventScroll: true });
    }
    notice.hidden = true;
    if (window.scrollX !== scroll[0] || window.scrollY !== scroll[1]) window.scrollTo(...scroll);
    return true;
  }
  if (notice && typeof kitshotLive !== "undefined") kitshotLive.clubView(mergeLive);
  page.addEventListener("submit", (e) => {
    if (clubChanged && e.target.method === "post") {
      e.preventDefault();
      e.stopImmediatePropagation();
      waiting();
      notice.querySelector("button").focus();
    }
  }, true);
  page.addEventListener("submit", (e) => {
    const submitted = e.target.closest("form[data-club-form]");
    if (!submitted || e.defaultPrevented) return;
    e.preventDefault();
    const button = e.submitter || document.activeElement;
    const action = button?.dataset?.clubAction;
    if (!action || button.form !== submitted) return;
    const acceptedRow = submitted.closest("[data-club-row]");
    const uid = acceptedRow.dataset.uid;
    if (liveButton(currentRow(uid), action) !== button) return;
    const career = submitted.elements.career_id.value;
    // A disclosure can close while a previously accepted secondary action waits.
    // Keep its exact submitter and fields, but still revalidate after a row replacement.
    const acceptedBody = action === "toggle" ? null : new FormData(submitted, button);
    const key = uid + "/" + action;
    if (action !== "toggle" && pending.has(key)) return;
    if (action !== "toggle") pending.add(key);
    outstanding.set(uid, (outstanding.get(uid) || 0) + 1);
    acceptedRow.setAttribute("aria-busy", "true");
    rowActions = rowActions.then(async () => {
      try {
        if (clubChanged) return;
        const row = currentRow(uid);
        const current = liveButton(row, action);
        const eligible = row?.querySelector("[data-club-disclosure]")?.dataset.clubEligible;
        const closed = acceptedBody && button.isConnected === false
          && !row?.querySelector("[data-club-editor] .club-row-actions")
          && eligible?.split(" ").includes(action);
        const form = current?.form || (closed ? submitted : null);
        if (!form || form.elements.career_id.value !== career) return;
        const data = await submitJsonForm(form, current ? new FormData(form, current) : acceptedBody);
        if (currentRow(uid) !== row) return;
        if (data.career_id !== undefined && String(data.career_id) !== career) return;
        if (!notice || notice.hidden) replaceRow(row, data);
        else if (outstanding.get(uid) > 1) {
          // A queued second click needs the resulting mode, but the pending
          // snapshot owns the final counts and all other roster changes.
          replaceRow(row, { row_html: data.row_html });
        }
        showToast(data.message, "ok");
      } catch (err) {
        showToast(err.message, "bad");
      } finally {
        const remaining = outstanding.get(uid) - 1;
        if (remaining) {
          outstanding.set(uid, remaining);
        } else {
          outstanding.delete(uid);
          currentRow(uid)?.removeAttribute("aria-busy");
        }
        pending.delete(key);
        if (!busy()) requestLatest();
      }
    });
  });

  initClubPolicy(page, {
    rowActions: () => rowActions,
    canSave: () => !clubChanged,
    onSaved: (data) => { if (!notice) updateCounts(data); },
    onBusy: (active) => {
      policySaving = active;
      if (!active) reconcile();
    },
    reload: notice ? () => {} : undefined,
  });
})();

function initClubPolicy(page, { rowActions, onSaved, onError, onBusy, canSave, reload = () => location.reload() }) {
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
  document.addEventListener("live:after", reflectEdits);
  function policyStatus(policy, message, tone = "") {
    const status = policy.querySelector("[data-club-policy-status]");
    if (!status) return;
    status.textContent = message;
    status.className = tone ? "save-status small " + tone : "save-status small";
  }
  const failed = new Set();
  let dirtyForms = new Set();
  let saving = false;
  let needsReload = false;
  async function savePolicy(policy) {
    dirtyForms.add(policy);
    failed.clear();  // A new edit or submit retries pending changes.
    if (saving) return;
    saving = true;
    onBusy?.(true);
    try {
      for (;;) {
        const previousRows = rowActions?.();
        await previousRows;
        if (previousRows !== rowActions?.()) continue;
        if (canSave && !canSave()) break;
        const dirty = Array.from(edits.values()).filter((el) => read(el) !== original(el).value);
        dirtyForms = new Set(dirty.map((el) => el.form));
        if (!dirtyForms.size) {
          edits.clear();
          if (needsReload) { needsReload = false; reload?.(); }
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
          data = await submitJsonForm(policy, body);
        } catch (err) {
          policyStatus(policy, err.message, "bad");
          onError?.(err.message);
          failed.add(policy);
          continue;
        }
        needsReload ||= data.reload;
        for (const el of changes) {
          original(edits.get(el.name)).value = body.get(el.name);
          for (const copy of page.querySelectorAll(`[data-policy-input][name="${CSS.escape(el.name)}"]`)) {
            original(copy).value = body.get(el.name);
          }
        }
        onSaved(data);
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
      onBusy?.(false);
    }
  }
  page.addEventListener("change", (e) => {
    if (!e.target.matches("[data-policy-input]") || (canSave && !canSave())) return;
    edits.set(e.target.name, e.target);
    reflectEdits();
    savePolicy(e.target.form);
  });
  page.addEventListener("submit", (e) => {
    if (!e.target.matches("[data-club-policy]") || e.defaultPrevented) return;
    e.preventDefault();
    for (const el of e.target.querySelectorAll("[data-policy-input]")) {
      if (read(el) !== original(el).value) edits.set(el.name, el);
    }
    savePolicy(e.target);
  });
}

// My Club kit editor (/club): keep each kit's shirt colours within its pattern's counts without
// repeats, redraw the inline SVG previews as choices change, and save or reset over fetch.
(function clubKitEditor() {
  const form = document.querySelector("[data-kit-form]");
  if (!form) return;
  const counts = JSON.parse(form.dataset.kitCounts || "{}");
  const NS = "http://www.w3.org/2000/svg";
  const paint = (c) => `var(--kit-${c})`;

  const field = (part, name) => part.querySelector(`[name="${CSS.escape(part.dataset.kitPart + "." + name)}"]`);
  const shirtSelects = (part) => [1, 2, 3].map((n) => field(part, "shirt" + n));

  // Disable colours past the pattern's most, fill colours up to its fewest, and hide repeats.
  function syncCounts(part) {
    const pattern = field(part, "pattern").value;
    const [fewest, most] = counts[pattern] || [1, 3];
    const selects = shirtSelects(part);
    selects.forEach((sel, i) => {
      sel.disabled = i >= most;
      if (sel.disabled) sel.value = "";
    });
    const taken = () => selects.filter((s) => !s.disabled && s.value).map((s) => s.value);
    selects.forEach((sel, i) => {
      if (i < fewest && !sel.value) {
        const free = Array.from(sel.options).find((o) => o.value && !taken().includes(o.value));
        if (free) sel.value = free.value;
      }
    });
    selects.forEach((sel, i) => {
      sel.required = i < fewest;
      const others = selects.filter((s) => s !== sel && !s.disabled).map((s) => s.value);
      for (const o of sel.options) o.disabled = Boolean(o.value) && others.includes(o.value);
      const empty = Array.from(sel.options).find((o) => !o.value);
      if (empty) empty.disabled = i < fewest;
    });
  }

  function shape(tag, attrs, colour) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (colour) el.style.fill = paint(colour);
    return el;
  }
  const rect = (x, y, width, height, c) => shape("rect", { x, y, width, height }, c);
  const poly = (points, c) => shape("polygon", { points }, c);

  function patternShapes(pattern, cs, sleeves) {
    const [c0, c1, c2] = cs;
    const out = [rect(0, 0, 100, 100, c0)];
    switch (pattern) {
      case "stripes":  // centred on the body colour, cycling through every shirt colour
        for (let i = 0, x = -2; x < 100; i++, x += 8) out.push(rect(x, 0, 8, 100, cs[i % cs.length]));
        break;
      case "hoops":
        for (let i = 0, y = 0; y < 100; i++, y += 10) out.push(rect(0, y, 100, 10, cs[i % 2]));
        break;
      case "sleeves":
        sleeves.forEach((points) => out.push(poly(points, c1)));
        break;
      case "two-tone":
        out.push(rect(50, 0, 50, 100, c1));
        break;
      case "mixed":
        out.push(rect(0, 58, 100, 42, c1));
        break;
      case "pinstripes":
        for (let x = 4; x < 100; x += 6) out.push(rect(x, 0, 1.2, 100, c1));
        break;
      case "thin-hoops":
        for (let y = 10; y < 100; y += 7) out.push(rect(0, y, 100, 1.4, c1));
        break;
      case "checks":
        for (let x = 0; x < 100; x += 10) {
          for (let y = 0; y < 100; y += 10) if ((x + y) % 20) out.push(rect(x, y, 10, 10, c1));
        }
        break;
      case "centre-stripe":
        out.push(rect(41, 0, 18, 100, c1));
        break;
      case "sash":
        if (c2) out.push(poly("18,4 26,4 76,100 68,100", c1), poly("26,4 34,4 84,100 76,100", c2));
        else out.push(poly("18,4 34,4 84,100 68,100", c1));
        break;
      case "band":
        if (c2) out.push(rect(0, 34, 100, 7, c1), rect(0, 41, 100, 7, c2));
        else out.push(rect(0, 34, 100, 14, c1));
        break;
      case "chevron":
        out.push(poly("20,24 50,50 80,24 80,36 50,62 20,36", c1));
        break;
      case "cross":
        out.push(rect(44, 8, 12, 88, c1), rect(0, 34, 100, 12, c1));
        break;
    }
    return out;
  }

  function draw(part) {
    const svg = part.querySelector("[data-kit-preview]");
    if (!svg) return;
    const cs = shirtSelects(part).filter((s) => !s.disabled && s.value).map((s) => s.value);
    if (!cs.length) return;
    const sleeves = Array.from(svg.querySelectorAll("clipPath polygon")).map((p) => p.getAttribute("points"));
    const fill = svg.querySelector("[data-kit-fill]");
    fill.replaceChildren(...patternShapes(field(part, "pattern").value, cs, sleeves));
    const trim = field(part, "trim").value;
    svg.querySelector("[data-kit-collar]").style.stroke = paint(trim || cs[0]);
    const gloves = svg.querySelector('[data-kit-extra="gloves"]');
    if (gloves) {
      const c = field(part, "gloves").value || "black";
      gloves.querySelectorAll("circle").forEach((el) => { el.style.fill = paint(c); });
    }
    const shorts = svg.querySelector('[data-kit-extra="shorts"]');
    if (shorts) {
      const c = field(part, "shorts").value;
      shorts.classList.toggle("kit-unknown", !c);
      shorts.style.fill = c ? paint(c) : "";
    }
  }

  const parts = Array.from(form.querySelectorAll("[data-kit-part]"));
  parts.forEach((part) => { syncCounts(part); draw(part); });
  form.addEventListener("change", (e) => {
    const part = e.target.closest("[data-kit-part]");
    if (!part) return;
    syncCounts(part);
    draw(part);
  });

  const status = form.querySelector("[data-kit-status]");
  const say = (message, tone = "") => {
    if (!status) return;
    status.textContent = message;
    status.className = tone ? "save-status small " + tone : "save-status small";
  };
  let saving = false;
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (saving) return;
    saving = true;
    const body = new FormData(form);
    body.set("action", e.submitter?.value || "save");
    say(text("js.saving"));
    try {
      const data = await submitJsonForm(form, body);
      say(data.message, "ok");
      if (data.reload) location.reload();
    } catch (err) {
      say(err.message, "bad");
    } finally {
      saving = false;
    }
  });
})();
