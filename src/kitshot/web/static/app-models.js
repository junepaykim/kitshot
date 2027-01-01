// Model selection and upgrade previews.
"use strict";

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
  const downloadField = select.elements.download_token;
  preview.disabled = true;
  details.hidden = true;
  feedback.hidden = true;
  confirm.disabled = true;
  downloadField.value = "";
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
    downloadField.value = data.download_token;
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
