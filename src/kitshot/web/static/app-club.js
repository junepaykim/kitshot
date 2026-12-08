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
        const data = await submitJsonForm(form, new FormData(form));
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

  initClubPolicy(page, { rowActions: () => rowActions, onSaved: updateCounts });
})();

function initClubPolicy(page, { rowActions, onSaved, onError, reload = () => location.reload() }) {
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
    try {
      for (;;) {
        const previousRows = rowActions?.();
        await previousRows;
        if (previousRows !== rowActions?.()) continue;
        const dirty = Array.from(edits.values()).filter((el) => read(el) !== original(el).value);
        dirtyForms = new Set(dirty.map((el) => el.form));
        if (!dirtyForms.size) {
          edits.clear();
          if (needsReload) reload?.();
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
