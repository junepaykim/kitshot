// Kitshot settings and form helpers: autosave, cutout status, history drawer, tabs, and filter/folder forms.
"use strict";

// A folded group of tick boxes (Basic, FEAT-018) says beside its summary how many are on.
function showFolds() {
  document.querySelectorAll("[data-fold]").forEach((fold) => {
    const count = fold.querySelector("[data-fold-count]");
    if (!count) return;
    const on = fold.querySelectorAll('input[type="checkbox"][data-key]:checked').length;
    count.textContent = count.dataset.format.split("{enabled}").join(String(on));
    count.hidden = on === 0;
  });
}
document.addEventListener("change", (e) => {
  if (e.target.closest && e.target.closest("[data-fold]")) showFolds();
});

// Settings: each change is saved as it is made; there is no Apply button. The server keeps
// what every change replaced, so Undo, Redo and the Recent changes list can put it back. The
// Advanced page has one form per tab (Phase 16h); they save as one, one change at a time.
let settingsPanelSaved;
let settingsReadSettled;
let revealSettingsError;
const settingsEdits = (function autosave() {
  let forms = Array.from(document.querySelectorAll("form[data-autosave]"));
  if (!forms.length) return;
  const panelNav = document.querySelector("[data-tab-pills]");
  const token = forms[0].querySelector('input[name="csrf_token"]').value;
  const status = document.querySelector("[data-save-status]");
  const history = document.getElementById("history");
  const undoButton = document.querySelector("[data-undo]");
  const redoButton = document.querySelector("[data-redo]");
  const historyOpener = document.querySelector("[data-history-open]");
  const legend = document.querySelector("[data-changed-legend]");
  const inputs = new Map();
  // A segmented control (Phase 17j) is a radio group: one setting, its first button stands for it.
  const segments = new Map();
  const within = (selector) => forms.flatMap((form) => Array.from(form.querySelectorAll(selector)));
  const read = (el) => {
    if (el.type === "radio") {
      const on = segments.get(el.name).find((r) => r.checked);
      return on ? on.value : "";
    }
    return el.type === "checkbox" ? (el.checked ? "on" : "") : el.value.trim();
  };
  const write = (el, value) => {
    if (el.type === "radio") segments.get(el.name).forEach((r) => { r.checked = r.value === value; });
    else if (el.type === "checkbox") el.checked = value === "on";
    else el.value = value;
  };
  // What the server holds for each field, as the field would show it.
  const saved = new Map();
  const dirty = () => Array.from(inputs.values()).filter((el) => read(el) !== saved.get(el.name));
  let saving = null;
  let queued = false;
  let leaving = false;
  let reloading = false;

  const say = (text, kind) => {
    status.textContent = text;
    status.className = "save-status" + (kind ? " " + kind : "");
  };
  const fieldOf = (el) => el.closest("[data-field]");
  const showError = (el, message) => {
    const field = fieldOf(el);
    if (!field) return;
    field.classList.toggle("error", Boolean(message));
    field.querySelector("[data-error]").textContent = message ? " · " + message : "";
    // A folded group (Basic, FEAT-018) opens to show a field it holds is wrong.
    const fold = message && field.closest("details");
    if (fold) fold.open = true;
  };
  // The Basic page shows no default beside its fields.
  const showChanged = (el, changed) => {
    const field = fieldOf(el);
    if (!field) return;
    field.classList.toggle("changed", changed);
    field.querySelectorAll("[data-dot], [data-use-default], [data-default-note]").forEach((x) => { x.hidden = !changed; });
  };
  // The bar says what the dot means only while a setting differs from its default.
  const showLegend = (changed) => {
    if (legend) legend.hidden = !(changed ?? document.querySelector("[data-field].changed"));
  };
  // A stepper's − and + (Phase 17j), each turned off at its end.
  let steps = [];
  const showSteps = () => steps.forEach((button) => {
    const el = inputs.get(button.dataset.stepOf);
    const n = Number(el.value);
    button.disabled = Number(button.dataset.step) < 0 ? n <= Number(el.min) : n >= Number(el.max);
  });
  // A preset (Basic page) is a radio group: the choice sent, then the one the values match.
  const chosen = new Map();
  // All −1 / All +1 on a custom age table (Phase 17l): years to move it by, sent with the next
  // save as "shift.age.<table>"; the server moves every used age, as one change to undo.
  const shifts = new Map();
  const unsaved = () => dirty().length > 0 || chosen.size > 0 || shifts.size > 0;
  const radios = (kind) => within(`[data-preset][name="preset.${kind}"]`);
  const showPreset = (kind, name) => {
    radios(kind).forEach((r) => { r.checked = r.value === name; });
    within(`[data-custom="${kind}"]`).forEach((custom) => { custom.hidden = name !== null; });
  };

  let scope;
  let scopedFields;
  let tierSummary;
  const numbers = () => tierSummary && tierSummary.querySelector("[data-tier-numbers]");
  let committedCounts;
  let estimatesValid = true;
  let revisionEvents = 0;
  let observedRevision;
  const affectsEstimates = (el) => el !== scope
    && !["style.palette_mode", "style.face_realism"].includes(el.name);
  const showEstimate = () => {
    if (!scope || !tierSummary) return;
    const node = numbers();
    if (!node) return;
    const value = read(scope);
    const canPreview = estimatesValid && value !== saved.get(scope.name)
      && !dirty().some(affectsEstimates) && !chosen.size && !shifts.size;
    const preview = canPreview && tierSummary.querySelector(`template[data-scope-preview="${value}"]`);
    node.innerHTML = preview ? preview.innerHTML : committedCounts;
  };
  const invalidateEstimate = () => {
    estimatesValid = false;
    showEstimate();
  };
  const showScope = () => {
    if (!scope) return;
    showEstimate();
    const current = read(scope);
    scopedFields.forEach((field) => {
      const off = field.hasAttribute("data-unavailable")
        || (current !== "all" && current !== field.dataset.minScope);
      field.classList.toggle("off", off);
      field.querySelectorAll("input, select, button").forEach((el) => { el.disabled = off; });
    });
  };

  // Derive role controls from the live values, including edits waiting behind a save.
  const showRoleModels = () => {
    const roleModels = document.querySelector("[data-role-models]");
    if (!roleModels) return;
    const modelOverrides = ["style.staff_model", "style.journalist_model"]
      .map((key) => inputs.get(key)).filter(Boolean);
    const customModelCount = roleModels.querySelector("[data-role-model-count]");
    const vramNote = roleModels.querySelector("[data-role-model-vram]");
    const modelTargetHints = Array.from(roleModels.querySelectorAll("[data-role-model-target]"));
    const modelTargetNote = roleModels.querySelector("[data-role-model-target-note]");
    const primary = segments.get("style.model")?.find((el) => el.checked);
    const modelLabel = primary?.dataset.modelLabel;
    const inherited = modelLabel
      ? roleModels.dataset.inheritedLabel.replace("{model}", modelLabel)
      : roleModels.dataset.neutralLabel;
    modelOverrides.forEach((el) => {
      if (el.type === "radio") {
        const label = el.closest(".seg-field")?.querySelector("[data-role-inherit-title]");
        if (label) label.title = inherited;
      } else {
        const option = el.querySelector('option[value="same"]');
        if (option) option.textContent = inherited;
      }
    });
    if (customModelCount) {
      const count = modelOverrides.filter((el) => read(el) !== "same").length;
      customModelCount.textContent = count === 2 ? customModelCount.dataset.double
        : count === 1 ? customModelCount.dataset.single : "";
      customModelCount.hidden = count === 0;
    }
    vramNote.hidden = primary?.value !== "zimage_turbo"
      && !modelOverrides.some((el) => read(el) === "zimage_turbo");
    modelTargetHints.forEach((hint) => {
      const input = inputs.get(hint.dataset.roleModelTarget);
      if (input) hint.hidden = read(input) === "on";
    });
    modelTargetNote.hidden = modelTargetHints.every((hint) => hint.hidden);
  };

  function applySettingsParts(parts) {
    // Storage refreshes after model edits. Carry over a cache folder entered while saving.
    const folderSelector = '[data-part="storage"] input[name="model_folder"]';
    const oldFolder = parts && "storage" in parts && document.querySelector(folderSelector);
    const changed = oldFolder && oldFolder.value !== oldFolder.defaultValue;
    const focused = oldFolder && oldFolder === document.activeElement;
    applyParts(parts);
    if (changed || focused) {
      const folder = document.querySelector(folderSelector);
      if (!folder) return;
      if (changed) folder.value = oldFolder.value;
      if (focused) {
        folder.focus({ preventScroll: true });
        folder.setSelectionRange(oldFolder.selectionStart, oldFolder.selectionEnd);
      }
    }
  }

  document.addEventListener("selection:revision", (event) => {
    // A sync or an edit in another window can change the population behind the preview.
    observedRevision = event.detail;
    revisionEvents++;
    const node = numbers();
    if (node && event.detail !== node.dataset.selectionRev) invalidateEstimate();
  });

  async function saveDirty() {
    const fields = dirty();
    const picked = new Map(chosen);
    const moved = new Map(shifts);
    if (!fields.length && !picked.size && !moved.size) return true;
    const revisionAtSend = revisionEvents;
    const selectionAtSend = numbers()?.dataset.selectionRev;
    const previewsAtSend = estimatesValid;
    if (fields.some(affectsEstimates) || picked.size || moved.size) invalidateEstimate();
    say(text("js.saving"));
    const body = new FormData();
    const posted = new Map(fields.map((el) => [el.name, read(el)]));
    posted.forEach((value, name) => body.append(name, value));
    picked.forEach((value, name) => body.append(name, value));
    moved.forEach((years, table) => body.append("shift.age." + table, String(years)));
    // Sent once, whatever the answer: clicks made meanwhile go with the next save.
    moved.forEach((years, table) => {
      const left = (shifts.get(table) || 0) - years;
      if (left) shifts.set(table, left); else shifts.delete(table);
    });
    try {
      const headers = { "X-CSRF-Token": token, "Accept": "application/json",
        "X-Settings-View": history ? "advanced" : "basic" };
      if (selectionAtSend) headers["X-Settings-Selection"] = selectionAtSend;
      if (panelNav?.dataset.panelUrl) {
        headers["X-Settings-Panels"] = Array.from(document.querySelectorAll("[data-tab-panel]"),
          panel => panel.dataset.tabPanel).join(",");
      }
      if (panelNav?.dataset.historyRev) headers["X-Settings-History"] = panelNav.dataset.historyRev;
      const res = await fetch("/settings/save", {
        method: "POST",
        body,
        headers,
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      fields.forEach((el) => {
        showError(el, read(el) === posted.get(el.name) && data.errors?.[el.name]);
      });
      picked.forEach((_, name) => {
        const radio = within(`[data-preset][name="${name}"]`)[0];
        if (radio) showError(radio, data.errors && data.errors[name]);
      });
      if (!data.ok) {
        invalidateEstimate();
        say(data.error, "bad");
        const invalid = fields.find((el) => data.errors?.[el.name] && read(el) === posted.get(el.name));
        if (invalid) revealSettingsError?.(invalid);
        return false;
      }
      for (const [name, f] of Object.entries(data.fields)) {
        const el = inputs.get(name);
        if (!el) continue;
        const shown = el.type === "checkbox" ? (f.value ? "on" : "") : f.text;
        // Show the value as stored, unless it was edited again while this save was on its way.
        if (read(el) === (posted.get(name) ?? saved.get(name))) write(el, shown);
        saved.set(name, shown);
        showChanged(el, f.changed);
      }
      syncTicks();
      showSteps();
      showScope();
      showRoleModels();
      showLegend(data.changed_any);
      showFolds();
      picked.forEach((value, name) => {
        if (chosen.get(name) === value) chosen.delete(name);
      });
      Object.entries(data.presets || {}).forEach(([kind, name]) => {
        if (!chosen.has("preset." + kind)) showPreset(kind, name);
      });
      say(data.message, data.changed ? "ok" : "");
      if (data.reload) reloading = true;
      // What each cutoff gives in the latest save, and the counts and lists it changes.
      Object.entries(data.effective || {}).forEach(([key, value]) => {
        document.querySelectorAll(`[data-effective="${CSS.escape(key)}"]`).forEach((el) => { el.textContent = value; });
      });
      applySettingsParts(data.parts);
      const fresh = !data.reload && (revisionEvents === revisionAtSend || observedRevision === data.selection_rev);
      if (data.parts && "tier-summary" in data.parts) {
        committedCounts = numbers()?.innerHTML;
        estimatesValid = fresh;
        showEstimate();
      } else if (data.selection_rev && numbers()) {
        const sameView = Boolean(selectionAtSend) && numbers().dataset.selectionRev === selectionAtSend && fresh;
        // A worker can commit while this edit is saved. Acknowledge the new token
        // without re-enabling cached preview HTML until a fresh tier fragment arrives.
        if (sameView) numbers().dataset.selectionRev = data.selection_rev;
        estimatesValid = previewsAtSend && sameView && data.selection_before === selectionAtSend;
        showEstimate();
      }
      if (history && typeof data.history_html === "string") {
        history.innerHTML = data.history_html;
        localTimes(history);
      }
      if (historyOpener && typeof data.history_count === "number") {
        historyOpener.textContent = text("settings.history", { count: data.history_count });
      }
      if (!reloading) settingsPanelSaved?.(data);
      undoButton.disabled = !data.can_undo;
      redoButton.disabled = !data.can_redo;
      return true;
    } catch (e) {
      invalidateEstimate();
      say(text("js.no_answer"), "bad");
      return false;
    }
  }
  async function drain() {
    do {
      queued = false;
      if (!await saveDirty() && !queued) return;  // keep failed edits visible for correction/retry
    } while (queued || (reloading && unsaved()));
    if (reloading) {
      leaving = true;
      location.reload();
    }
  }
  function save() {
    queued = true;
    if (!saving) saving = drain().finally(() => { saving = null; settingsReadSettled?.(); });
    return saving;
  }

  // A list of groups shown as tick boxes: the hidden field holds "a, c" and is what is saved.
  const syncTicks = () => {
    within("[data-group-of]").forEach((box) => {
      const field = inputs.get(box.dataset.groupOf);
      if (field) box.checked = field.value.split(/[,\s]+/).includes(box.value);
    });
  };
  function bind(form) {
    form.addEventListener("change", (e) => {
      const box = e.target.closest("[data-group-of]");
      if (!box) return;
      const name = box.dataset.groupOf;
      const field = inputs.get(name);
      field.value = within(`[data-group-of="${name}"]`)
        .filter((b) => b.checked).map((b) => b.value).join(", ");
    }, true);
    form.addEventListener("change", (e) => {
      if (e.target.name === "cutoffs.scope") showScope();
      showRoleModels();
      if (e.target.matches("[data-preset]")) chosen.set(e.target.name, e.target.value);
    }, true);
    form.addEventListener("change", save);
    form.addEventListener("submit", (e) => { e.preventDefault(); save(); });
    form.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target.matches("input")) { e.preventDefault(); save(); }
    });
    form.addEventListener("click", (e) => {
      const shift = e.target.closest("[data-shift]");
      if (shift) {
        const table = shift.dataset.shift;
        const years = (shifts.get(table) || 0) + Number(shift.dataset.step);
        if (years) shifts.set(table, years); else shifts.delete(table);
        save();
        return;
      }
      const step = e.target.closest("[data-step-of]");
      if (step) {
        // As if the number were typed: one up or down, kept within the limits, then saved.
        const el = inputs.get(step.dataset.stepOf);
        const now = el.value.trim() === "" ? Number(el.dataset.default) : Number(el.value);
        const next = Math.round((Number.isFinite(now) ? now : Number(el.dataset.default)) + Number(step.dataset.step));
        el.value = String(Math.min(Number(el.max), Math.max(Number(el.min), next)));
        showSteps();
        save();
        return;
      }
      const button = e.target.closest("[data-use-default]");
      if (!button) return;
      e.preventDefault();
      const el = fieldOf(button).querySelector("[data-key]");
      write(el, el.dataset.default);
      if (el === scope) showScope();
      showRoleModels();
      syncTicks();
      showSteps();
      save();
    });
    form.addEventListener("input", showSteps);
  }

  const bound = new WeakSet();
  function register() {
    forms = Array.from(document.querySelectorAll("form[data-autosave]"));
    const previous = new Map(inputs);
    inputs.clear();
    segments.clear();
    forms.forEach((form) => form.querySelectorAll("[data-key]").forEach((el) => {
      if (el.type === "radio") segments.set(el.name, (segments.get(el.name) || []).concat(el));
      if (el.type !== "radio" || !inputs.has(el.name)) inputs.set(el.name, el);
    }));
    inputs.forEach((el, name) => {
      if (el !== previous.get(name)) saved.set(name, read(el));
    });
    forms.forEach((form) => {
      if (!bound.has(form)) { bind(form); bound.add(form); }
    });
    steps = within("[data-step-of]");
    steps.forEach((button) => { button.hidden = false; });
    within("[data-age-shift]").forEach((group) => { group.hidden = false; });
    scope = inputs.get("cutoffs.scope");
    scopedFields = within("[data-min-scope]");
    const summary = document.querySelector('[data-part="tier-summary"]');
    if (tierSummary !== summary) {
      tierSummary = summary;
      committedCounts = numbers()?.innerHTML;
      estimatesValid = true;
    }
    showSteps();
    showRoleModels();
  }
  register();

  // Undo, Redo, Reset and "undo back to here" wait for a save on its way, so they act on it.
  document.addEventListener("submit", async (e) => {
    const target = e.target;
    if (leaving || !target.matches("form[data-settings-action]")) return;
    e.preventDefault();
    const submitter = e.submitter;
    // Polling or an autosave can replace the cutout fragment while this click is waiting.
    // Preserve the proposal that was displayed at the instant of confirmation.
    let submission = target;
    if (target.id === "cutout-action" && submitter?.name === "confirm") {
      submission = document.createElement("form");
      submission.method = target.method;
      submission.action = submitter.formAction;
      for (const [name, value] of new FormData(target, submitter)) {
        const field = document.createElement("input");
        field.type = "hidden";
        field.name = name;
        field.value = value;
        submission.append(field);
      }
    }
    await save();
    if (unsaved() && !window.confirm(text("js.unsaved_confirm"))) return;
    // Come back to the same tab.
    const next = submission.querySelector('input[name="next"]');
    if (next && (location.hash || location.search) && next.value.startsWith(location.pathname)) {
      next.value = location.pathname + (location.search || "") + (location.hash || "");
    }
    leaving = true;
    // In a task of its own: after a real click the browser is still sending this submit event
    // when a save with nothing to wait for settles, and a form ignores requestSubmit until then.
    setTimeout(() => {
      if (submission === target) target.requestSubmit(submitter);
      else {
        document.body.append(submission);
        submission.requestSubmit();
      }
    }, 0);
  });
  window.addEventListener("beforeunload", (e) => {
    if (!leaving && (saving || unsaved())) { e.preventDefault(); e.returnValue = ""; }
  });
  return { register, busy: () => Boolean(saving || unsaved()), posting: () => Boolean(saving), showLegend };
})();

// Model availability and the active career's queue can change while Settings is open.
let cutoutOwner;
let cutoutWatching = false;
function registerCutout() {
  const box = document.querySelector("[data-cutout-status]");
  if (cutoutOwner && cutoutOwner.box === box) { cutoutOwner.update(); return; }
  cutoutOwner?.stop();
  cutoutOwner = null;
  if (!box) return;
  const control = box.closest(".portrait-style");
  const selected = () => document.querySelector("[data-cutout-status]") === box && !box.closest("[data-tab-panel]")?.hidden && ["cutout", "gunzo"].includes(control.querySelector('[name="picture.background"]:checked')?.value);
  let timer;
  let request = null;
  let displayed = box.innerHTML.trim();
  function schedule(delay) {
    clearTimeout(timer);
    if (kitshotView.visible() && selected()) {
      timer = setTimeout(refresh, delay ?? (box.querySelector("[data-cutout-progress]") ? 3000 : 30000));
    }
  }
  async function refresh() {
    clearTimeout(timer);
    if (request || !kitshotView.visible() || !selected()) return;
    const current = new AbortController();
    request = current;
    try {
      const res = await fetch("/settings/cutout/status", { cache: "no-store", signal: current.signal });
      if (res.ok) {
        const html = await res.text();
        if (request === current && selected() && html.trim() !== displayed) {
          displayed = html.trim();
          box.innerHTML = html;
        }
      }
    } catch { /* Keep the last status if the app is restarting. */ } finally {
      if (request === current) {
        request = null;
        schedule();
      }
    }
  }
  const stop = () => {
    clearTimeout(timer);
    request?.abort();
    request = null;
  };
  let active = false;
  const update = (resume = false) => {
    const visible = kitshotView.visible() && selected();
    if (!visible) stop();
    else if (!active) {
      if (resume) refresh(); else schedule();
    }
    active = visible;
  };
  const backgroundChanged = () => {
    stop();
    active = false;
    update(true);
  };
  control.addEventListener("change", (e) => {
    if (e.target.name === "picture.background") backgroundChanged();
  });
  control.addEventListener("click", (e) => {
    const reset = e.target.closest("[data-use-default]");
    if (reset?.closest("[data-field]")?.querySelector('[name="picture.background"]')) {
      // Invalidate before the default handler updates the radio on this click.
      stop();
      active = false;
      if (kitshotView.visible()) timer = setTimeout(() => update(true), 0);
    }
  });
  cutoutOwner = { box, stop, update };
  if (!cutoutWatching) {
    cutoutWatching = true;
    let initialized = false;
    kitshotView.observe(() => {
      cutoutOwner?.update(initialized);
      initialized = true;
    });
  }
  update();
}
registerCutout();

// Recent changes in a drawer at the right of the Advanced page (Phase 17j). History (N) in the bar
// opens and closes it; × and Esc close it. "Undo" on an entry works from inside it (the settings
// script above waits for a save on its way). It stays open after the page reloads, as after an
// Undo, while the window is open. Without the script it is at the bottom of the page and
// History (N) is a link to it.
(function historyDrawer() {
  const drawer = document.querySelector("[data-history-drawer]");
  const opener = document.querySelector("[data-history-open]");
  if (!drawer || !opener) return;
  const closer = drawer.querySelector("[data-history-close]");
  const KEY = "kitshot.history-open";
  let remembered = false;
  try { remembered = sessionStorage.getItem(KEY) === "1"; } catch (e) { /* no storage */ }
  document.documentElement.classList.add("drawer-on");
  closer.hidden = false;
  const set = (open, focus) => {
    drawer.hidden = !open;
    opener.setAttribute("aria-expanded", String(open));
    opener.classList.toggle("on", open);
    try { sessionStorage.setItem(KEY, open ? "1" : "0"); } catch (e) { /* no storage */ }
    if (focus) (open ? closer : opener).focus();
  };
  opener.addEventListener("click", (e) => {
    e.preventDefault();
    set(drawer.hidden, true);
  });
  closer.addEventListener("click", () => set(false, true));
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || drawer.hidden || document.querySelector("dialog[open]")) return;
    set(false, drawer.contains(document.activeElement));
  });
  window.addEventListener("hashchange", () => { if (location.hash === "#history") set(true, false); });
  set(remembered || location.hash === "#history", false);
})();

// Only a script-enabled entry opts into the smaller response. Ordinary links, including
// the recovery link after a failed fetch, still reach the complete server-rendered forms.
document.querySelectorAll('.side a[href="/settings"], nav.tabs a[href="/settings/advanced"]').forEach((link) => {
  link.setAttribute("href", link.getAttribute("href") + "?panels=1");
});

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
      headers: { "X-Kitshot-Fragment": "1", "X-CSRF-Token": body.get("csrf_token") },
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
    const message = target.querySelector("[data-plugin-message]");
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
    const owner = new AbortController();
    request = owner;
    render(target, output, initial.get(target));
    message.textContent = message.dataset.checking;
    try {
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
    } catch {
      if (owner === request) {
        settled = true;
        message.textContent = message.dataset.failed;
      }
    } finally {
      if (owner === request) request = null;
    }
  }
  function mount(next) {
    if (host === next) { update(); return; }
    cancel();
    intersection?.disconnect();
    host = next;
    settled = false;
    if (!host) return;
    if (!initial.has(host)) initial.set(host, host.querySelector("[data-plugin-content]").innerHTML);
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

(function settingsTabs() {
  const nav = document.querySelector("[data-tab-pills]");
  if (!nav) return;
  const links = Array.from(nav.querySelectorAll("[data-tab]"));
  const names = links.map((link) => link.dataset.tab);
  const panels = new Map(Array.from(document.querySelectorAll("[data-tab-panel]"), (panel) => [panel.dataset.tabPanel, panel]));
  const endpoint = nav.dataset.panelUrl;
  const feedback = document.querySelector("[data-panel-feedback]");
  const stale = new Set();
  let revision = nav.dataset.selectionRev;
  let historyRevision = nav.dataset.historyRev;
  let deferredRead = false;
  let wanted = names[0];
  let scrollId = "";
  let request;
  let suspended = false;
  const anchors = JSON.parse(nav.dataset.anchors || "{}");
  document.documentElement.classList.add("tabs-on");

  function display(name) {
    panels.forEach((panel, tab) => { panel.hidden = tab !== name; });
    links.forEach((link) => {
      const on = link.dataset.tab === name;
      link.classList.toggle("on", on);
      if (on) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    registerCutout();
    pluginStatusReader.mount(name === "system" ? panels.get(name)?.querySelector("[data-plugin-read]") : null);
  }

  function cancel() {
    request?.abort();
    request = null;
    nav.removeAttribute("aria-busy");
  }

  function editing(panel) {
    if (!panel) return false;
    return settingsEdits.busy() || panel.contains(document.activeElement)
      || Array.from(panel.querySelectorAll('input[name="folder"], input[name="model_folder"], input[name="fm_install"]'))
        .some((input) => input.value !== input.defaultValue);
  }

  function scroll() {
    if (scrollId) document.getElementById(scrollId)?.scrollIntoView({ block: "start" });
  }

  async function activate() {
    const name = wanted;
    const old = panels.get(name);
    if (feedback) feedback.hidden = true;
    display(name);
    if (old && (!stale.has(name) || editing(old))) { scroll(); return; }
    if (!endpoint || suspended || request) return;
    const owner = new AbortController();
    request = owner;
    nav.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(endpoint + name, { cache: "no-store", signal: owner.signal });
      if (!response.ok) throw new Error();
      const html = await response.text();
      if (request !== owner) return;
      if (response.headers.get("X-Settings-Career") !== document.body.dataset.viewCareer) {
        suspended = true;
        location.reload();
        return;
      }
      // A different settings history may also change the language, validation rules
      // or controls of the visible page. Reload its shared bar and the bookmarked tab.
      if (response.headers.get("X-Settings-History") !== historyRevision) {
        if (settingsEdits.busy()) deferredRead = true;
        else { suspended = true; location.reload(); }
        return;
      }
      // A panel absent from an in-flight save's view hint needs a post-save read.
      if (settingsEdits.posting()) { deferredRead = true; return; }
      if (editing(old)) return;
      const fragment = document.createRange().createContextualFragment(html);
      const panel = fragment.firstElementChild;
      if (fragment.childElementCount !== 1 || panel?.dataset.tabPanel !== name) throw new Error();
      if (old) old.replaceWith(panel);
      else document.querySelector(".tab-panels").append(panel);
      panels.set(name, panel);
      stale.delete(name);
      const fresh = response.headers.get("X-Settings-Revision");
      if (fresh !== revision) {
        panels.forEach((_, other) => { if (other !== name) stale.add(other); });
        revision = fresh;
      }
      settingsEdits.register();
      settingsEdits.showLegend(response.headers.get("X-Settings-Changed") === "1");
      registerFolders(panel);
      localTimes(panel);
      display(name);
      scroll();
    } catch {
      if (request === owner && feedback) feedback.hidden = false;
    } finally {
      if (request === owner) cancel();
    }
  }

  function apply() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { id = ""; }
    const legacy = id.startsWith("section-") ? id.slice(8).split("-")[0] : id;
    const tab = id.startsWith("tab-") ? id.slice(4) : "";
    const mounted = id ? document.getElementById(id)?.closest("[data-tab-panel]") : null;
    const name = names.includes(tab) ? tab : (anchors[tab] || mounted?.dataset.tabPanel || anchors[legacy]);
    scrollId = tab || !name ? "" : id;
    const next = names.includes(name) ? name : (id === "history" ? wanted : names[0]);
    if (next !== wanted) cancel();
    wanted = next;
    activate();
  }

  function navigate(link) {
    const hash = "#tab-" + link.dataset.tab;
    if (location.hash !== hash) history.pushState(null, "", hash);
    apply();
  }
  nav.addEventListener("click", (e) => {
    const link = e.target.closest("[data-tab]");
    if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    navigate(link);
  });
  nav.addEventListener("keydown", (e) => {
    const index = links.indexOf(e.target);
    if (index < 0) return;
    const keys = { ArrowLeft: (index + links.length - 1) % links.length,
      ArrowRight: (index + 1) % links.length, Home: 0, End: links.length - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    const link = links[keys[e.key]];
    link.focus();
    navigate(link);
  });
  revealSettingsError = (input) => {
    const panel = input.closest("[data-tab-panel]");
    if (panel?.hidden) {
      navigate(links.find((link) => link.dataset.tab === panel.dataset.tabPanel));
      input.focus();
    }
  };
  window.addEventListener("hashchange", apply);
  if (endpoint) {
    feedback.querySelector("[data-panel-retry]").addEventListener("click", activate);
    settingsReadSettled = () => {
      if (deferredRead && !suspended) {
        deferredRead = false;
        cancel();
        activate();
      }
    };
    settingsPanelSaved = (data) => {
      historyRevision = data.history_rev;
      nav.dataset.historyRev = historyRevision;
      // A save already reconciled every mounted form in place. A read started before
      // that save, however, must be issued again to avoid resurrecting earlier values.
      if (data.changed && request) {
        deferredRead = true;
        cancel();
      }
    };
    document.addEventListener("selection:revision", (e) => {
      if (revision === e.detail) return;
      revision = e.detail;
      // A local save updated the counts, fields and roles together in place.
      if (document.querySelector("[data-tier-numbers]")?.dataset.selectionRev === revision) return;
      panels.forEach((_, tab) => stale.add(tab));
      cancel();
      activate();
    });
    suspended = !kitshotView.visible();
    kitshotView.observe((visible) => {
      if (suspended === !visible) return;
      suspended = !visible;
      if (suspended) cancel(); else activate();
    });
  }
  apply();
})();

// Open folder (Phase 17i, 17k): the server shows one of Kitshot's folders in Explorer, by name,
// and the page stays. Why it could not is said in the note beside the button: the card's
// ([data-notes]) or the page header's. Listened for on the page, so a card drawn again live
// (Settings' Storage card, FEAT-015) keeps it.
document.addEventListener("submit", async (e) => {
  const form = e.target;
  if (e.defaultPrevented || !form.matches || !form.matches("form[data-open-folder]")) return;
  const scope = form.closest("[data-notes], .page-head");
  const note = scope && scope.querySelector("[data-note]");
  const say = (words) => {
    if (!note) return;
    note.textContent = words;
    clearTimeout(note._clear);
    note._clear = setTimeout(() => { note.textContent = ""; }, 4000);
  };
  e.preventDefault();
  try {
    const body = new URLSearchParams(new FormData(form));
    const { data, status } = await postForm(form.action, form, body);
    if (data && !data.ok) say(data.error || text("js.quick_reload"));
    else if (!data) say(failText(status));
  } catch (err) {
    say(text("js.quick_no_answer"));
  }
});

// FM27's folder (Phase 17k): no Change button. A typed folder applies on Enter, or when the box
// is left for something else on the page; Browse sends the box as where its window starts.
function registerFolders(root) {
  root.querySelectorAll("form[data-folder-apply]").forEach((form) => {
    const box = form.querySelector('input[name="folder"]');
    if (!box) return;
    box.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || e.isComposing) return;
      e.preventDefault();  // not Browse, the form's first button
      form.requestSubmit();
    });
    box.addEventListener("blur", (e) => {
      if (!document.hasFocus()) return;  // another window: the box is not left yet
      if (e.relatedTarget && form.contains(e.relatedTarget)) return;  // Browse
      if (!box.value.trim() || box.value === box.defaultValue) return;
      form.requestSubmit();
    });
  });
}
registerFolders(document);

// A filter form that applies itself: a list choice at once, the search box on Enter (Gallery).
// Fields left at their default (an empty box, a list's first choice) stay out of the address.
document.querySelectorAll("form[data-autosubmit]").forEach((form) => {
  form.addEventListener("change", (e) => { if (e.target.matches("select")) form.requestSubmit(); });
  form.addEventListener("submit", () => {
    form.querySelectorAll("input[name], select[name]").forEach((el) => {
      el.disabled = el.matches("select") ? el.selectedIndex === 0 : !el.value.trim();
    });
  });
  // Back to a page kept by the browser: the fields work again.
  window.addEventListener("pageshow", () => {
    form.querySelectorAll("[name]").forEach((el) => { el.disabled = false; });
  });
});

// Commit a first-run model choice before the next live status refresh can replace it.
// The form also works without scripting. Selection and download remain separate actions.
document.addEventListener("change", (e) => {
  if (e.target.matches?.("[data-model-choice]")) e.target.form.requestSubmit();
});
let modelDecisionSubmitting = false;
document.addEventListener("submit", (e) => {
  if (e.defaultPrevented || !e.target.matches?.("form[data-model-decision]")) return;
  if (modelDecisionSubmitting ||
      (e.target.matches("[data-upgrade-select]") &&
       (e.target.querySelector("button.primary").disabled || !e.target.elements.download_token.value))) {
    e.preventDefault();
    return;
  }
  modelDecisionSubmitting = true;
  document.querySelectorAll("form[data-model-decision] button").forEach((button) => {
    // Native form submission still needs the named submitter's value.
    if (button === e.submitter && button.name) return;
    button.disabled = true;
  });
});
globalThis.window?.addEventListener?.("pageshow", (e) => {
  if (e.persisted && modelDecisionSubmitting) location.reload();
});

// Upgrade previews are read-only. The server binds approval to the current role choices,
// cache and missing files. A live refresh that replaces the card discards its preview.
document.addEventListener("submit", async (e) => {
  const form = e.target;
  if (e.defaultPrevented || !form.matches?.("form[data-model-upgrade-preview]")) return;
  e.preventDefault();
  const preview = form.querySelector("button");
  if (preview.disabled || modelDecisionSubmitting) return;
  const card = form.closest("#model-upgrade");
  const details = card.querySelector("[data-upgrade-details]");
  const feedback = card.querySelector("[data-upgrade-feedback]");
  const select = card.querySelector("[data-upgrade-select]");
  const confirm = select.querySelector("button.primary");
  const token = select.elements.download_token;
  preview.disabled = true;
  details.hidden = true;
  feedback.hidden = true;
  confirm.disabled = true;
  token.value = "";
  try {
    const reply = await postForm(form.getAttribute("action"), form, new FormData(form));
    if (!card.isConnected || modelDecisionSubmitting) return;
    const data = reply.data;
    // Compact models require a fresh, server-rendered license review before consent.
    if (data?.requires_terms) {
      const action = form.elements.namedItem("action");
      action.value = "review";
      try {
        form.submit();
      } finally {
        action.value = "preview";
      }
      return;
    }
    const labels = JSON.parse(card.dataset.upgradeLabels);
    const names = (keys) => keys.map((key) => {
      if (!Object.hasOwn(labels, key)) throw new Error("Unknown model");
      return labels[key];
    }).join(", ");
    if (!reply.ok || data?.model_choice !== "zimage_turbo" ||
        !/^[0-9a-f]{64}$/.test(data.download_token) || data.running ||
        typeof data.ready !== "boolean" || typeof data.enough_space !== "boolean" ||
        typeof data.download_size !== "string" || typeof data.cache !== "string") {
      throw new Error("Invalid model preview");
    }
    card.querySelector("[data-upgrade-active]").textContent = names(data.active_models);
    card.querySelector("[data-upgrade-missing]").textContent = names(data.missing_models) || "—";
    card.querySelector("[data-upgrade-size]").textContent = data.download_size;
    card.querySelector("[data-upgrade-cache]").textContent = data.cache;
    card.querySelector("[data-upgrade-ready]").hidden = !data.ready;
    const lowSpace = !data.ready && !data.enough_space;
    card.querySelector("[data-upgrade-space]").hidden = !lowSpace;
    card.querySelector("[data-upgrade-folder]").hidden = !lowSpace;
    token.value = data.download_token;
    confirm.textContent = data.ready ? confirm.dataset.cachedLabel : confirm.dataset.downloadLabel;
    confirm.disabled = lowSpace;
    details.hidden = false;
  } catch {
    if (card.isConnected && !modelDecisionSubmitting) {
      feedback.textContent = card.dataset.upgradeError;
      feedback.hidden = false;
    }
  } finally {
    if (card.isConnected && !modelDecisionSubmitting) preview.disabled = false;
  }
});
document.addEventListener("click", (e) => {
  if (!e.target.matches?.("[data-upgrade-close]")) return;
  const card = e.target.closest("#model-upgrade");
  const select = card.querySelector("[data-upgrade-select]");
  select.elements.download_token.value = "";
  select.querySelector("button.primary").disabled = true;
  card.querySelector("[data-upgrade-details]").hidden = true;
});

// Held portrait history: serialize navigation and writes against the displayed snapshot.
function loadHeldThumbnails(details) {
  if (!details?.open) return;
  details.querySelectorAll("img[data-hold-src]").forEach((img) => {
    img.src = img.dataset.holdSrc;
    delete img.dataset.holdSrc;
  });
}
document.addEventListener("toggle", (e) => {
  if (e.target.matches?.("[data-hold-details]")) loadHeldThumbnails(e.target);
}, true);
document.querySelectorAll("[data-hold-details]").forEach(loadHeldThumbnails);

async function refreshHeldPortraits(card, url, options) {
  if (card.dataset.holdBusy) return;
  card.dataset.holdBusy = "true";
  const feedback = card.querySelector("[data-hold-feedback]");
  feedback.hidden = true;
  const buttons = Array.from(card.querySelectorAll("form[data-hold-form] button:not(:disabled)"));
  buttons.forEach((button) => { button.disabled = true; });
  let failure = text("js.hold_failed");
  try {
    const reply = await fetch(url, options);
    failure = failText(reply.status);
    const data = await reply.json();
    if (!reply.ok || !data.ok || typeof data.html !== "string") {
      failure = data.message || failure;
      throw new Error(failure);
    }
    if (!card.isConnected) return;
    // Parse in the scripting-enabled document. A template's inert document
    // turns noscript fallbacks into live required checkboxes after insertion.
    const container = document.createElement("div");
    container.innerHTML = data.html.trim();
    const replacement = container.firstElementChild;
    if (replacement?.id !== "portrait-storage") throw new Error(text("js.hold_failed"));
    const details = replacement.querySelector("[data-hold-details]");
    if (details) details.open = Boolean(card.querySelector("[data-hold-details]")?.open);
    const position = { x: window.scrollX, y: window.scrollY };
    card.replaceWith(replacement);
    loadHeldThumbnails(details);
    const result = replacement.querySelector("[data-hold-feedback]");
    result.textContent = data.message || "";
    result.hidden = !data.message;
    window.scrollTo(position.x, position.y);
  } catch {
    if (card.isConnected) {
      feedback.textContent = failure;
      feedback.classList.add("error");
      feedback.hidden = false;
    }
  } finally {
    delete card.dataset.holdBusy;
    buttons.forEach((button) => { button.disabled = false; });
  }
}

document.addEventListener("submit", (e) => {
  const form = e.target;
  if (!form.matches?.("form[data-hold-form]") || e.defaultPrevented) return;
  const card = form.closest("#portrait-storage");
  e.preventDefault();
  if (card.dataset.holdBusy) return;
  const body = new FormData(form);
  if (e.submitter?.name) body.set(e.submitter.name, e.submitter.value);
  if (form.dataset.holdConfirm) {
    if (!window.confirm(form.dataset.holdConfirm)) return;
    body.set("confirmed", "yes");
  }
  refreshHeldPortraits(card, form.getAttribute("action"), {
    method: "POST", body,
    headers: { "Accept": "application/json", "X-CSRF-Token": body.get("csrf_token") },
  });
});
document.addEventListener("click", (e) => {
  const link = e.target.closest?.("a[data-hold-page]");
  if (!link?.dataset?.holdPage || e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  const card = link.closest("#portrait-storage");
  e.preventDefault();
  if (card.dataset.holdBusy) return;
  const query = new URLSearchParams({ page: link.dataset.holdPage, scope: link.dataset.holdScope });
  const token = card.querySelector('input[name="csrf_token"]').value;
  refreshHeldPortraits(card, "/storage/portraits/holds?" + query, {
    headers: { "Accept": "application/json", "X-CSRF-Token": token },
  });
});
