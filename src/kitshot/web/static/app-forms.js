// Shared native form enhancements and club/manager policy edits.
"use strict";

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
const boundFolders = new WeakSet();
function registerFolders(root) {
  root.querySelectorAll("form[data-folder-apply]").forEach((form) => {
    const box = form.querySelector('input[name="folder"]');
    if (!box || boundFolders.has(box)) return;
    boundFolders.add(box);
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
function mountFolders(root = document) {
  try { registerFolders(root); }
  catch (error) { console.error("Folder forms", error); }
}
mountFolders();
document.addEventListener("live:after", () => mountFolders());

// A filter form that applies itself: a list choice at once, the search box on Enter (Gallery).
// Fields left at their default (an empty box, a list's first choice) stay out of the address.
const boundFilters = new WeakSet();
function registerFilters() {
  document.querySelectorAll("form[data-autosubmit]").forEach((form) => {
    if (boundFilters.has(form)) return;
    boundFilters.add(form);
    form.addEventListener("change", (e) => { if (e.target.matches("select")) form.requestSubmit(); });
    form.addEventListener("submit", () => {
      form.querySelectorAll("input[name], select[name]").forEach((el) => {
        el.disabled = el.matches("select") ? el.selectedIndex === 0 : !el.value.trim();
      });
    });
  });
}
function mountFilters() {
  try { registerFilters(); }
  catch (error) { console.error("Filter forms", error); }
}
mountFilters();
document.addEventListener("live:after", mountFilters);
// Back to a page kept by the browser: the fields work again.
window.addEventListener("pageshow", () => {
  document.querySelectorAll("form[data-autosubmit] [name]").forEach((el) => { el.disabled = false; });
});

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

// Only a script-enabled entry opts into the smaller response. Ordinary links, including
// the recovery link after a failed fetch, still reach the complete server-rendered forms.
document.querySelectorAll('.side a[href="/settings"], nav.tabs a[href="/settings/advanced"]').forEach((link) => {
  link.setAttribute("href", link.getAttribute("href") + "?panels=1");
});
