// Serialized settings edits, presets and history actions.
"use strict";

let settingsEdits = null;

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
function autosave() {
  let forms = Array.from(document.querySelectorAll("form[data-autosave]"));
  if (!forms.length) return;
  const panelNav = document.querySelector("[data-tab-pills]");
  let panelHooks = {};
  function notifyPanel(name, data) {
    try { panelHooks[name]?.(data); }
    catch (error) { console.error("Settings panel", error); }
  }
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
    if (typeof mountFolders === "function") mountFolders();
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
        if (invalid) notifyPanel("revealError", invalid);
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
      if (!reloading) notifyPanel("saved", data);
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
    if (!saving) saving = drain().finally(() => { saving = null; notifyPanel("settled"); });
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
  return {
    register, busy: () => Boolean(saving || unsaved()), posting: () => Boolean(saving), showLegend,
    setPanelHooks(hooks) { panelHooks = hooks; },
  };
}
try { settingsEdits = autosave(); } catch (error) { settingsEdits = null; console.error("Settings edits", error); }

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
