// My manager's Studio stays mounted while the current portrait and picture tabs refresh.
"use strict";

(function managerWorkspace() {
  const page = document.querySelector("[data-manager-page]");
  if (!page) return;
  const studio = page.querySelector("[data-studio-action]");
  page.classList.add("manager-enhanced");
  const appearance = studio.elements.appearance_prompt;
  const outfit = studio.elements.outfit_prompt;
  let defaults = JSON.parse(page.querySelector("#manager-current").dataset.appearanceDefaults);
  let followsAppearance = studio.hasAttribute("data-auto-appearance");
  let followedPreset = studio.hasAttribute("data-auto-outfit") ? "auto" : null;
  const gender = studio.elements.gender;
  const face = studio.elements.face;
  const draw = studio.querySelector("[data-draw]");
  const flashLine = page.querySelector("[data-manager-flash]");
  function announce(message, ok) {
    flashLine.className = "flash " + (ok ? "ok" : "bad");
    flashLine.hidden = false;
    flashLine.textContent = message;
  }
  const refresh = () => document.dispatchEvent(new Event("live:refresh"));
  try {
    initClubPolicy(page, {
      onSaved(data) { announce(data.message, true); refresh(); },
      onError(message) { announce(message, false); refresh(); },
      reload: null,
    });
  } catch (error) { console.error("Manager policy", error); }

  const modelLabel = page.querySelector("[data-studio-model]");
  const disclosure = studio.querySelector("[data-prompt-preview]");
  const previewToggle = studio.querySelector("[data-preview-toggle]");
  previewToggle.hidden = false;
  previewToggle.addEventListener("click", () => { disclosure.open = !disclosure.open; });
  const output = disclosure.querySelector("[data-preview-output]");
  async function submitStudio(body, url, submit = submitJsonForm) {
    if (followsAppearance) {
      body.delete("appearance_prompt");
      if (!body.get("outfit_prompt").trim()) {
        // With both fields automatic the server supplies an outfit. Keep a cleared outfit empty.
        const suggestion = await submitJsonForm(studio, body, disclosure.dataset.promptPreview);
        body.set("appearance_prompt", suggestion.default_appearance_prompt);
      }
    }
    return submit(studio, body, url);
  }
  let previewRevision = 0;
  let previewTimer;
  let previewModel;
  let previewRealism;
  let previewNeedsRefresh = false;
  function updatePreview(delay = 0, refreshAppearance = false) {
    const revision = ++previewRevision;
    clearTimeout(previewTimer);
    if (!disclosure.open && !(refreshAppearance && followsAppearance)) {
      output.removeAttribute("aria-busy");
      return;
    }
    const expectedModel = previewModel;
    const expectedRealism = previewRealism;
    output.textContent = "…";
    output.setAttribute("aria-busy", "true");
    previewTimer = setTimeout(async () => {
      try {
        const data = await submitStudio(new FormData(studio), disclosure.dataset.promptPreview);
        if (revision !== previewRevision) return;
        if (data.model_key !== expectedModel || data.face_realism !== expectedRealism) {
          previewNeedsRefresh = true;
          refresh();
          return;
        }
        if (followsAppearance && appearance.value !== data.default_appearance_prompt) {
          appearance.value = data.default_appearance_prompt;
        }
        output.textContent = data.assembled_prompt_preview;
      } catch (err) {
        if (revision === previewRevision) output.textContent = err.message;
      } finally {
        if (revision === previewRevision) output.removeAttribute("aria-busy");
      }
    }, delay);
  }
  disclosure.addEventListener("toggle", () => {
    previewToggle.setAttribute("aria-expanded", String(disclosure.open));
    if (disclosure.open) updatePreview();
  });
  studio.addEventListener("change", (event) => {
    if (event.target.name === "gender") {
      if (followsAppearance) appearance.value = defaults[gender.value];
      face.value = "new";
      updatePreview(0, true);
    } else if (event.target.name === "face") updatePreview(0, true);
  });
  function selectFaceForAppearance(active) {
    if (appearance.value !== (active ?? defaults[gender.value])) face.value = "new";
  }
  function appearanceChanged() {
    selectFaceForAppearance(page.querySelector("#manager-current").dataset.activeAppearance);
    updatePreview(150, true);
  }
  appearance.addEventListener("input", () => {
    followsAppearance = false;
    appearanceChanged();
  });
  studio.querySelector("[data-appearance-reset]").addEventListener("click", () => {
    followsAppearance = true;
    if (appearance.value !== defaults[gender.value]) {
      appearance.value = defaults[gender.value];
      appearanceChanged();
    } else {
      updatePreview(0, true);
    }
  });
  const chips = () => Array.from(studio.querySelectorAll("[data-preset-prompt]"));
  function markPreset(selected) {
    const buttons = chips();
    const match = selected || buttons.find((button) => button.dataset.presetPrompt === outfit.value);
    for (const button of buttons) button.setAttribute("aria-pressed", String(button === match));
  }
  function usePreset(button) {
    followedPreset = button.dataset.presetId;
    outfit.value = button.dataset.presetPrompt;
    markPreset(button);
    updatePreview();
  }
  studio.addEventListener("click", (event) => {
    const button = event.target.closest("[data-preset-prompt]");
    if (button) usePreset(button);
  });
  outfit.addEventListener("input", () => {
    followedPreset = null;
    markPreset();
    updatePreview(150);
  });
  studio.querySelector("[data-outfit-clear]").addEventListener("click", () => {
    followedPreset = null;
    outfit.value = "";
    markPreset();
    updatePreview();
  });
  markPreset();

  const opener = studio.querySelector("[data-open-preset]");
  const editor = studio.querySelector("#manager-preset-editor");
  const save = editor.querySelector("[data-save-preset]");
  const cancel = editor.querySelector("[data-cancel-preset]");
  const name = editor.querySelector("[name=name]");
  const status = editor.querySelector("[data-preset-status]");
  const deleteForm = page.querySelector("#manager-delete");
  function editPreset(open) {
    editor.hidden = !open;
    opener.hidden = open;
    opener.setAttribute("aria-expanded", String(open));
    status.textContent = "";
    name.value = "";
  }
  editPreset(false);
  cancel.hidden = false;
  opener.addEventListener("click", () => { editPreset(true); name.focus(); });
  cancel.addEventListener("click", () => { editPreset(false); opener.focus(); });
  editor.addEventListener("keydown", (event) => {
    if (event.isComposing) return;
    if (event.key === "Escape") {
      event.preventDefault();
      cancel.click();
    } else if (event.key === "Enter" && event.target === name) {
      event.preventDefault();
      studio.requestSubmit(save);
    }
  });
  function addPreset(preset, submittedPrompt) {
    const chip = page.querySelector("[data-custom-chip]").content.firstElementChild.cloneNode(true);
    const button = chip.querySelector("[data-preset-prompt]");
    button.textContent = preset.name;
    button.dataset.presetPrompt = preset.prompt;
    button.dataset.presetId = String(preset.id);
    const remove = chip.querySelector("[data-delete-preset]");
    remove.formAction = "/manager/presets/" + preset.id + "/delete";
    remove.setAttribute("aria-label", deleteForm.dataset.deleteLabel + " · " + preset.name);
    opener.before(chip);
    // The server normalizes whitespace. Preserve any newer edit made during the request.
    if (outfit.value === submittedPrompt) usePreset(button);
    else markPreset();
    const refocus = editor.contains(document.activeElement) || document.activeElement === document.body;
    editPreset(false);
    if (refocus) button.focus();
  }

  let chosenTab = page.querySelector("#manager-pictures").dataset.defaultTab;
  function showTab(focus = false) {
    const pictures = page.querySelector("#manager-pictures");
    if (!pictures) return;
    pictures.querySelector("nav").setAttribute("role", "tablist");
    for (const tab of pictures.querySelectorAll("[aria-controls]")) {
      const id = tab.getAttribute("aria-controls");
      const panel = pictures.querySelector("#" + id);
      const active = id === chosenTab;
      tab.setAttribute("role", "tab");
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      tab.classList.toggle("on", active);
      panel.setAttribute("role", "tabpanel");
      panel.tabIndex = 0;
      panel.hidden = !active;
      if (active && focus) tab.focus({ preventScroll: true });
    }
  }
  page.addEventListener("click", (event) => {
    const picker = event.target.closest("[data-import-pick]");
    if (picker) {
      event.preventDefault();
      picker.form.elements.image.click();
      return;
    }
    const tab = event.target.closest('[role="tab"]');
    if (!tab) return;
    event.preventDefault();
    chosenTab = tab.getAttribute("aria-controls");
    showTab(true);
  });
  page.addEventListener("change", (event) => {
    const input = event.target;
    if (input.matches("[data-import-file]") && input.files.length) {
      input.form.requestSubmit(input.form.querySelector("[data-import-pick]"));
    }
  });
  page.addEventListener("keydown", (event) => {
    const tab = event.target.closest('[role="tab"]');
    if (!tab || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const tabs = Array.from(tab.parentElement.querySelectorAll('[role="tab"]'));
    let index = tabs.indexOf(tab);
    if (event.key === "Home") index = 0;
    else if (event.key === "End") index = tabs.length - 1;
    else index = (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    tabs[index].click();
  });

  const preview = page.querySelector(".manager-preview");
  const drawStatus = page.querySelector("[data-draw-status]");
  const pending = new Set();
  let lastSubmission = 0;
  function syncDrawButton() {
    const current = page.querySelector("#manager-current");
    draw.disabled = pending.has(studio.action) || current?.dataset.drawDisabled !== "false";
  }
  let tabFocused = false;
  let focusedAction;
  function actionKey(form) {
    if (form.hasAttribute("data-manager-lock")) return "manager-lock";
    return JSON.stringify([form.action, ...["image_id", "image_digest", "attempt", "index"]
      .map((name) => form.elements.namedItem(name)?.value)]);
  }
  let activeImage;
  let lastPreviewKey;
  function syncDefaults(current, modelChanged) {
    const fresh = JSON.parse(current.dataset.appearanceDefaults);
    const keepChanged = fresh[gender.value] !== defaults[gender.value];
    defaults = fresh;
    if (followsAppearance && face.value === "keep" && keepChanged) {
      appearance.value = defaults[gender.value];
      if (!modelChanged) selectFaceForAppearance(current.dataset.activeAppearance);
    }
    const prompts = JSON.parse(current.dataset.presetPrompts);
    let changed = false;
    let outfitChanged = false;
    for (const chip of chips()) {
      const updated = prompts[chip.dataset.presetId];
      if (updated === undefined || updated === chip.dataset.presetPrompt) continue;
      chip.dataset.presetPrompt = updated;
      changed = true;
      if (followedPreset === chip.dataset.presetId) {
        outfit.value = updated;
        outfitChanged = true;
      }
    }
    if (changed) markPreset(chips().find((chip) => chip.dataset.presetId === followedPreset));
    return outfitChanged;
  }
  function syncCards() {
    const current = page.querySelector("#manager-current");
    syncDrawButton();
    // A replacement owns its own response. Studio and its focus remain outside the fragment.
    try {
      if (typeof pluginStatusReader !== "undefined") pluginStatusReader.mount(current?.querySelector("[data-plugin-read]"));
    } catch (error) { console.error("Plugin status", error); }
    if (!current) return;
    const active = current.dataset;
    const [, model, , , realism] = JSON.parse(active.previewContext);
    const modelChanged = previewModel !== undefined && model !== previewModel;
    previewModel = model;
    previewRealism = realism;
    modelLabel.textContent = active.staffModelName;
    modelLabel.title = active.staffModel;
    modelLabel.setAttribute("aria-label", active.staffModel);
    const previousFace = face.value;
    const outfitChanged = syncDefaults(current, modelChanged);
    if (activeImage !== active.activeImage) {
      activeImage = active.activeImage;
      if ((active.activeAppearance !== undefined && appearance.value !== active.activeAppearance)
          || (active.activeGender && gender.value !== active.activeGender)) face.value = "new";
    }
    const previewKey = active.previewContext + "|" + active.appearanceDefaults;
    const contextChanged = lastPreviewKey !== undefined && previewKey !== lastPreviewKey;
    if (lastPreviewKey === undefined && followsAppearance && face.value === "new") {
      updatePreview(0, true);
    } else if (contextChanged || previousFace !== face.value || outfitChanged || previewNeedsRefresh) {
      updatePreview(0, contextChanged || previewNeedsRefresh);
    }
    previewNeedsRefresh = false;
    lastPreviewKey = previewKey;
    drawStatus.replaceChildren(current.querySelector("[data-draw-state]").content.cloneNode(true));
    const fresh = current.querySelector(".manager-preview");
    if (fresh !== preview) {
      // The custom portrait editor attached its drop listeners to the original element.
      Object.assign(preview.dataset, fresh.dataset);
      preview.replaceChildren(...fresh.childNodes);
      fresh.replaceWith(preview);
    }
    showTab(tabFocused);
    if (focusedAction && !focusedAction.button.isConnected) {
      const form = Array.from(page.querySelectorAll("form[data-manager-action]"))
        .find((item) => actionKey(item) === focusedAction.key && !item.closest("[hidden]"));
      (form?.querySelector("button:enabled") || current).focus({ preventScroll: true });
    }
    focusedAction = null;
  }
  document.addEventListener("live:before", () => {
    const button = document.activeElement;
    tabFocused = button.matches('#manager-pictures [role="tab"]');
    const form = button.matches("button") && button.closest("form[data-manager-action]");
    focusedAction = form ? { button, key: actionKey(form) } : null;
  });
  document.addEventListener("live:after", syncCards);
  syncCards();

  // Keep a second submit from reaching a freshly replaced form while its request is pending.
  page.addEventListener("submit", async (event) => {
    const form = event.target;
    if (event.defaultPrevented || !(form === studio || form === deleteForm || form.matches("[data-manager-action]"))) return;
    event.preventDefault();
    let button = event.submitter || form.querySelector("button");
    // An implicit submit can pick the first submit button even inside the hidden preset editor.
    if (form === studio && (!event.submitter || (button === save && editor.hidden))) button = draw;
    if (!button || button.disabled) return;
    const url = button.hasAttribute("formaction") ? button.formAction : form.action;
    if (pending.has(url)) return;
    pending.add(url);
    const saving = button === save;
    const removing = form === deleteForm;
    const action = saving || removing ? null : kitshotLive.managerAction();
    const submission = ++lastSubmission;
    const showMessage = () => submission === lastSubmission && (!action || action.mounted());
    let card;
    async function submitCard(target, fields, endpoint) {
      let reply;
      try {
        reply = await postForm(endpoint, target, fields);
      } catch {
        throw new Error(failText(0));
      }
      card = reply.data;
      if (!reply.ok || !card?.ok) throw new Error(card?.error || card?.message || failText(reply.status));
      return card;
    }
    const restoreLockFocus = form.hasAttribute("data-manager-lock") && document.activeElement === button;
    const body = new FormData(form);
    if (form.matches("[data-portrait-import]")) form.elements.image.value = "";
    button.disabled = true;
    if (saving) {
      cancel.disabled = true;
      name.readOnly = true;
      status.textContent = "";
    }
    try {
      let message;
      if (saving) {
        const data = await submitJsonForm(form, body, url);
        addPreset(data.preset, body.get("outfit_prompt"));
        message = save.dataset.message;
      } else if (removing) {
        await submitJsonForm(form, undefined, url.replace(/\/delete$/, ""), "DELETE");
        button.closest(".manager-chip").remove();
        markPreset();
        if (document.activeElement === document.body) opener.focus();
        message = deleteForm.dataset.message;
      } else {
        const data = button === draw
          ? await submitStudio(body, url, submitCard)
          : await submitCard(form, body, url);
        message = data.message;
        if (button === draw && outfit.value === body.get("outfit_prompt")) followedPreset = null;
      }
      if (showMessage()) announce(message, true);
    } catch (err) {
      if (showMessage()) announce(err.message, false);
      if (saving) status.textContent = err.message;
    } finally {
      if (action) await action.finish(card);
      else refresh();  // Presets supply no replacement card.
      pending.delete(url);
      button.disabled = false;
      if (saving) {
        cancel.disabled = false;
        name.readOnly = false;
      }
      if (button === draw) syncDrawButton();
      if (restoreLockFocus && !button.isConnected && document.activeElement === document.body) {
        page.querySelector("[data-manager-lock] button:enabled")?.focus({ preventScroll: true });
      }
    }
  });
})();
