// My manager's Studio stays mounted while the current portrait and picture tabs refresh.
"use strict";

(function managerWorkspace() {
  const page = document.querySelector("[data-manager-page]");
  if (!page) return;
  const studio = page.querySelector("[data-studio-action]");
  const prompt = studio.elements.prompt;
  const draw = studio.querySelector("[data-draw]");
  const flashLine = page.querySelector("[data-manager-flash]");
  function announce(message, ok) {
    flashLine.className = "flash " + (ok ? "ok" : "bad");
    flashLine.hidden = false;
    flashLine.textContent = message;
  }
  const refresh = () => document.dispatchEvent(new Event("live:refresh"));
  initClubPolicy(page, {
    onSaved(data) { announce(data.message, true); refresh(); },
    onError(message) { announce(message, false); refresh(); },
    reload: null,
  });

  const chips = () => Array.from(studio.querySelectorAll("[data-preset-prompt]"));
  function markPreset(selected) {
    const buttons = chips();
    const match = selected || buttons.find((button) => button.dataset.presetPrompt === prompt.value);
    for (const button of buttons) button.setAttribute("aria-pressed", String(button === match));
  }
  function usePreset(button) {
    prompt.value = button.dataset.presetPrompt;
    markPreset(button);
  }
  studio.addEventListener("click", (event) => {
    const button = event.target.closest("[data-preset-prompt]");
    if (button) usePreset(button);
  });
  prompt.addEventListener("input", () => markPreset());
  studio.querySelector("[data-prompt-reset]").addEventListener("click", () => {
    const active = studio.querySelector('[data-preset-prompt][aria-pressed="true"]');
    prompt.value = active ? active.dataset.presetPrompt : prompt.dataset.saved;
    markPreset(active);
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
    const remove = chip.querySelector("[data-delete-preset]");
    remove.formAction = "/manager/presets/" + preset.id + "/delete";
    remove.setAttribute("aria-label", deleteForm.dataset.deleteLabel + " · " + preset.name);
    opener.before(chip);
    // The server normalizes whitespace. Preserve any newer edit made during the request.
    if (prompt.value === submittedPrompt) usePreset(button);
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
    const tab = event.target.closest('[role="tab"]');
    if (!tab) return;
    event.preventDefault();
    chosenTab = tab.getAttribute("aria-controls");
    showTab(true);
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
  function syncDrawButton() {
    const current = page.querySelector("#manager-current");
    draw.disabled = pending.has(studio.action) || current?.dataset.drawDisabled !== "false";
  }
  let tabFocused = false;
  function syncCards() {
    const current = page.querySelector("#manager-current");
    syncDrawButton();
    if (!current) return;
    prompt.dataset.saved = current.dataset.savedPrompt;
    drawStatus.replaceChildren(current.querySelector("[data-draw-state]").content.cloneNode(true));
    const fresh = current.querySelector(".manager-preview");
    if (fresh !== preview) {
      // The custom portrait editor attached its drop listeners to the original element.
      Object.assign(preview.dataset, fresh.dataset);
      preview.replaceChildren(...fresh.childNodes);
      fresh.replaceWith(preview);
    }
    showTab(tabFocused);
  }
  document.addEventListener("live:before", () => {
    tabFocused = document.activeElement.matches('#manager-pictures [role="tab"]');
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
    const body = new FormData(form);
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
        addPreset(data.preset, body.get("prompt"));
        message = save.dataset.message;
      } else if (removing) {
        await submitJsonForm(form, undefined, url.replace(/\/delete$/, ""), "DELETE");
        button.closest(".manager-chip").remove();
        if (document.activeElement === document.body) opener.focus();
        message = deleteForm.dataset.message;
      } else {
        message = (await submitJsonForm(form, body)).message;
      }
      announce(message, true);
    } catch (err) {
      announce(err.message, false);
      if (saving) status.textContent = err.message;
    } finally {
      pending.delete(url);
      button.disabled = false;
      if (saving) {
        cancel.disabled = false;
        name.readOnly = false;
      }
      if (button === draw) syncDrawButton();
      refresh();
    }
  });
})();
