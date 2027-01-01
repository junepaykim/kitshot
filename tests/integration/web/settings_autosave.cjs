// Exercise the shipped script with controlled form events and delayed fetch responses.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const tick = () => new Promise(setImmediate);

function page({ storage = new Map(), hash = "", club = null, models = null, basic = false, personality = "2" } = {}) {
  const timers = [];
  const listeners = [];
  const clicks = [];
  const docListeners = { submit: [], keydown: [], "selection:revision": [] };
  const form = {
    addEventListener(type, fn) {
      if (type === "change") listeners.push(fn);
      if (type === "click") clicks.push(fn);
    },
    querySelector() { return { value: "token" }; },
    querySelectorAll(selector) {
      if (selector === "[data-key]") {
        return [mode, cutoff, theme, ...seg, ...palette, ...realism, ...scope, candidates, photo, ...roleInputs];
      }
      if (selector === "[data-min-scope]") return scopeFields;
      if (selector === "[data-step-of]") return [minus, plus];
      if (selector === "[data-age-shift]") return [shiftGroup];
      if (selector.includes('name="preset.quality"')) return [preset];
      return [];
    },
  };
  const fields = [];
  function fieldBox(first, fold = null) {
    const fieldError = {};
    const indicators = ["data-dot", "data-use-default", "data-default-note"].map(attr => ({ attr, hidden: true }));
    const box = {
      indicators,
      changed: false,
      fieldError,
      classList: { toggle(name, on) { if (name === "changed") box.changed = on; } },
      querySelectorAll: (s) => indicators.filter(x => s.includes("[" + x.attr + "]")),
      querySelector: (s) => (s === "[data-key]" ? first() : s === "[data-error]" ? fieldError : {}),
      closest: (s) => (s === "details" ? fold : null),
    };
    fields.push(box);
    return box;
  }
  const field = fieldBox(() => ({}));
  function input(name, value, radio = false, inputField = field) {
    return {
      name, value, type: radio ? "radio" : "text", closest: (s) => s === "[data-field]" ? inputField : null,
      matches: (s) => radio && s === "[data-preset]",
      focus() { document.activeElement = this; },
      change(next) {
        this.value = next;
        if (radio) this.checked = true;
        for (const fn of listeners) fn({ target: this });
      },
    };
  }
  const photoField = fieldBox(() => photo);
  const photo = input("no_photo.enabled", "on", false, photoField);
  photo.type = "checkbox";
  photo.checked = false;
  photo.dataset = { default: "off" };
  const photoReset = { closest: (s) => s === "[data-use-default]" ? photoReset : s === "[data-field]" ? photoField : null };
  const togglePhoto = (checked) => {
    photo.checked = checked;
    for (const fn of listeners) fn({ target: photo });
  };
  const mode = input("cutoffs.mode", "auto");
  const cutoff = input("cutoffs.everywhere.a_ca", "165");
  const preset = input("preset.quality", "medium", true);
  const theme = input("display.theme", "auto");  // Settings' field; the sidebar has none (17d)
  // A row of buttons (Phase 17j): one radio per value, all named as the setting.
  function segments(name, values, initial, defaultValue = initial) {
    const field = fieldBox(() => radios[0]);
    const radios = values.map((value) => ({
      name, value, type: "radio", checked: value === initial, dataset: { default: defaultValue },
      closest: (s) => s === "[data-field]" ? field : null, matches: () => false,
    }));
    return radios;
  }
  const weights = ["0", "1", "2", "4"];
  if (!weights.includes(personality)) weights.push(personality);
  const seg = segments("personality.weight", weights, personality, "2");
  const palette = segments("style.palette_mode", ["faithful", "stylized", "free"], "faithful");
  const realism = segments("style.face_realism", ["realistic", "standard"], "realistic");
  const scope = ["my_club", "my_league", "all"].map((value) => ({
    name: "cutoffs.scope", value, type: "radio", checked: value === "all",
    closest: () => null, matches: () => false,
  }));
  const scopeFields = [["my_league", false], ["all", false], ["all", true]].map(([minScope, unavailable]) => {
    const control = { disabled: unavailable };
    return {
      dataset: { minScope }, hasAttribute: () => unavailable, control,
      classList: { toggle() {} }, querySelectorAll: () => [control],
    };
  });
  const choose = (radios, value) => {
    radios.forEach((r) => { r.checked = r.value === value; });
    for (const fn of listeners) fn({ target: radios.find((r) => r.value === value) });
  };
  const chooseScope = (value) => choose(scope, value);
  const choosePalette = (value) => choose(palette, value);
  const chooseRealism = (value) => choose(realism, value);
  const pick = (value) => choose(seg, value);
  const roleInputs = [];
  const modelFold = { open: false };
  const modelCount = { dataset: { single: models?.single, double: models?.double } };
  const vram = {};
  const modelTargetNote = {};
  const modelTargets = ["staff.enabled", "media.press_officers", "media.journalists"].map((name) => {
    const setting = input(name, "on");
    setting.type = "checkbox";
    setting.checked = models?.[name] ?? true;
    const hint = { dataset: { roleModelTarget: name } };
    return { setting, hint, change(checked) {
      setting.checked = checked;
      for (const fn of listeners) fn({ target: setting });
    } };
  });
  const roleSelect = (key, selected) => {
    const field = fieldBox(() => setting, modelFold);
    const setting = input(key, selected ?? "same", false, field);
    setting.type = "select-one";
    setting.options = ["same", "zimage_turbo", "realvis", "animagine"].map((value) => ({ value }));
    setting.querySelector = (s) => s === 'option[value="same"]' ? setting.options[0] : null;
    return setting;
  };
  const staffModel = roleSelect("style.staff_model", models?.staff);
  const journalistModel = roleSelect("style.journalist_model", models?.journalist);
  const playerModel = segments("style.model", ["zimage_turbo", "realvis", "animagine"], models?.player ?? "realvis");
  if (models) {
    playerModel.forEach((radio) => { radio.dataset.modelLabel = models.labels[radio.value]; });
    roleInputs.push(...playerModel, staffModel, journalistModel, ...modelTargets.map(({ setting }) => setting));
  }
  const portraitStyle = {
    dataset: { inheritedLabel: models?.inherit, neutralLabel: models?.neutral },
    querySelector: (s) => ({
      "[data-role-model-count]": modelCount,
      "[data-role-model-vram]": vram,
      "[data-role-model-target-note]": modelTargetNote,
    })[s],
    querySelectorAll: (s) => s === "[data-role-model-target]" ? modelTargets.map(({ hint }) => hint) : [],
  };
  const segField = seg[0].closest("[data-field]");
  const useDefault = { closest: (s) => (s === "[data-use-default]" ? useDefault : s === "[data-field]" ? segField : null) };
  // A stepper: − and + beside a number with its limits.
  const candidates = {
    name: "groups.a.candidates", value: "3", type: "number", min: "1", max: "8", dataset: { default: "3" },
    closest: (s) => s === "[data-field]" ? field : null, matches: () => false,
  };
  const stepper = (step) => {
    const b = { hidden: true, disabled: false, dataset: { stepOf: "groups.a.candidates", step } };
    b.closest = (s) => (s === "[data-step-of]" ? b : null);
    return b;
  };
  const minus = stepper("-1");
  const plus = stepper("1");
  // All −1 / All +1 on a custom age table (Phase 17l): shown by the script.
  const shiftGroup = { hidden: true };
  const shifter = (step) => {
    const b = { dataset: { shift: "b", step } };
    b.closest = (s) => (s === "[data-shift]" ? b : null);
    return b;
  };
  const allDown = shifter("-1");
  const allUp = shifter("1");
  const click = (target) => { for (const fn of clicks) fn({ target, preventDefault() {} }); };
  const status = {};
  const numbers = { innerHTML: "3", dataset: { selectionRev: "original" } };
  const summary = {
    querySelector(selector) {
      if (selector === "[data-tier-numbers]") return numbers;
      const scope = selector.match(/data-scope-preview="(\w+)"/)?.[1];
      return scope ? { innerHTML: { all: "3", my_league: "2", my_club: "1" }[scope] } : null;
    },
    set innerHTML(confirmed) { numbers.innerHTML = confirmed; },
  };
  const buttons = {};
  const legend = { hidden: true };
  const opener = {
    textContent: "History (2)", classList: { toggle(name, on) { opener.on = on; } },
    setAttribute(k, v) { opener[k] = v; }, addEventListener(type, fn) { opener.click = fn; }, focus() {},
  };
  const closer = { hidden: true, addEventListener(type, fn) { closer.click = fn; }, focus() {} };
  const drawer = { hidden: false, querySelector: (s) => (s === "[data-history-close]" ? closer : null), contains: () => false };
  const history = { innerHTML: "", querySelectorAll: () => [] };
  const notice = { innerHTML: "" };
  const cacheFolder = () => ({
    value: "D:\\models", defaultValue: "D:\\models", selectionStart: 0, selectionEnd: 0,
    focus() { document.activeElement = this; },
    setSelectionRange(start, end) { [this.selectionStart, this.selectionEnd] = [start, end]; },
  });
  let folder = cacheFolder();
  const storagePart = {
    html: "",
    set innerHTML(html) {
      this.html = html;
      folder = cacheFolder();
      document.activeElement = null;
    },
  };
  const texts = { textContent: JSON.stringify({ "settings.history": "History ({count:,})" }) };
  const document = {
    documentElement: { classList: { add() {} } }, body: { appendChild() {} }, createElement: () => ({ setAttribute() {} }),
    addEventListener(type, fn) { if (docListeners[type]) docListeners[type].push(fn); },
    getElementById: (id) => ({ texts, history: basic ? null : history }[id] || null),
    querySelectorAll(s) {
      if (s === "form[data-autosave]") return [form];
      if (s === '[data-part="tier-summary"]') return [summary];
      if (s === '[data-part="storage"]') return [storagePart];
      if (s === '[data-part="role-model-status"]') return [notice];
      return [];
    },
    querySelector(s) {
      if (s === "[data-club-page]") return club;
      if (s === "[data-role-models]") return models ? portraitStyle : null;
      if (s === '[data-part="storage"] input[name="model_folder"]') return models ? folder : null;
      if (s === "form[data-autosave]") return form;
      if (s === '[data-part="tier-summary"]') return summary;
      if (s === "[data-save-status]") return status;
      if (s === "[data-changed-legend]") return legend;
      if (s === "[data-field].changed") return fields.find((f) => f.changed) || null;
      if (s === "[data-history-open]") return opener;
      if (s === "[data-history-drawer]") return drawer;
      return ["[data-undo]", "[data-redo]"].includes(s) ? buttons : null;
    },
  };
  let reloads = 0;
  const requests = [];
  const window = { addEventListener() {}, confirm: () => true };
  const fetch = (url, options) => new Promise((resolve, reject) => {
    if (url === "/events?view=1&once=1") {
      resolve({ ok: true, json: async () => ({}) });
      return;
    }
    const values = Object.fromEntries(options.body);
    requests.push({
      values, headers: options.headers, reject,
      reply(data) {
        const fields = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, { value: v, text: v }]));
        resolve({ ok: true, json: async () => ({ ok: true, fields, ...data }) });
      },
    });
  });
  class FormData extends Map { append(key, value) { this.set(key, value); } }
  const sessionStorage = { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => { storage.set(k, v); } };
  const context = vm.createContext({
    window, document, fetch, FormData, AbortController, CSS: { escape: (s) => s }, setInterval() {}, setTimeout(fn) { timers.push(fn); }, sessionStorage,
    location: { pathname: basic ? "/settings/basic" : "/settings/advanced", hash, reload() { reloads++; } },
  });
  for (const scriptPath of process.argv.slice(2)) {
    const name = require("node:path").basename(scriptPath);
    if (name === "app-club.js" && !club) continue;
    if (club && (name.startsWith("app-settings") || name === "app-plugin.js")) continue;
    if (basic && (name === "app-settings-history.js" || name === "app-plugin.js")) continue;
    vm.runInContext(fs.readFileSync(scriptPath, "utf8"), context, { filename: scriptPath });
  }
  return {
    photo, photoField, togglePhoto, resetPhoto: () => click(photoReset),
    mode, cutoff, preset, theme, requests, status, scopeFields, chooseScope, choosePalette, chooseRealism,
    numbers, history, reloads: () => reloads,
    pickModel: (value) => choose(playerModel, value),
    chosenModel: () => playerModel.find((r) => r.checked).value,
    staffModel, journalistModel, modelFold, modelCount, vram, modelTargets, modelTargetNote,
    notice, storagePart, folder: () => folder, focused: () => document.activeElement,
    seg, pick, checked: () => seg.filter((r) => r.checked).map((r) => r.value).join(),
    reset: () => click(useDefault), candidates, minus, plus, step: click, legend, opener, closer, drawer,
    shiftGroup, allDown, allUp, runTimers: () => timers.splice(0).forEach((fn) => fn()),
    key: (key) => docListeners.keydown.forEach((fn) => fn({ key })),
    submit: (event) => docListeners.submit.forEach((fn) => fn(event)),
    revision: (rev) => docListeners["selection:revision"].forEach((fn) => fn({ detail: rev })),
  };
}

async function clubPolicySavesEditsInOrder() {
  const matches = (selector) => selector === "[data-policy-input]";
  const tier = { name: "cutoffs.my_club.first_team", value: "a", matches };
  const photos = { name: "facepacks.ignore_at_my_club", type: "checkbox", checked: false, matches };
  const cardManager = { name: "staff.include_human_manager", type: "checkbox", checked: false, matches };
  const staffManager = { ...cardManager };
  const credentials = { csrf_token: "token", career_id: "7", next: "/club?tab=all" };
  const listeners = {};
  function dispatch(type, target) {
    const event = { target, preventDefault() { this.defaultPrevented = true; } };
    for (const listener of listeners[type]) listener(event);
  }
  function policy(field, initial) {
    const elements = Object.fromEntries(Object.entries(credentials).map(([k, value]) => [k, { value }]));
    if (initial !== undefined) elements["original." + field.name] = { value: initial };
    const form = {
      elements,
      getAttribute: () => "/club/policy",
      querySelector: (selector) => selector === "[data-club-policy-status]" ? form.status : elements.csrf_token,
      querySelectorAll: () => [field],
      matches: (selector) => selector === "[data-club-policy]",
      closest: () => null,
      change() { dispatch("change", field); },
      submit() { dispatch("submit", form); },
      status: {},
    };
    field.form = form;
    return form;
  }
  const clubWide = policy(photos);  // A missing hidden original falls back to the initial checkbox value.
  const tab = policy(tier, "a");
  const managerCard = policy(cardManager, "off");
  const staffTab = policy(staffManager, "off");
  const inputs = [photos, tier, cardManager, staffManager];
  const applied = {}, total = {}, queued = {};
  const club = {
    dataset: { tplQueued: "{count:,} queued" },
    querySelector: (selector) => ({
      '[data-tab-applied="all"]': applied,
      '[data-tab-total="all"]': total,
      '[data-summary-chip="queued"]': queued,
    }[selector] || null),
    querySelectorAll(selector) {
      if (selector === "[data-policy-input]") return inputs;
      return inputs.filter((field) => selector === `[data-policy-input][name="${field.name}"]`);
    },
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
  };
  const p = page({ club });

  // A preparation error leaves both pending forms visibly unsaved and allows a retry.
  delete clubWide.elements.next;
  photos.checked = true;
  clubWide.change();
  tier.value = "-";
  tab.change();
  await tick();
  for (const form of [clubWide, tab]) {
    assert.equal(form.status.className, "save-status small bad");
    assert.equal(form.status.textContent, "js.quick_reload");
  }
  assert.equal(p.requests.length, 0);
  clubWide.elements.next = { value: credentials.next };
  photos.checked = false;
  clubWide.change();
  tab.submit();
  await tick();
  assert.deepEqual(p.requests[0].values, { ...credentials, ["original." + tier.name]: "a", [tier.name]: "-" });

  // Restore the tier and change the other form while the first save is in flight.
  tier.value = "a";
  tab.change();
  photos.checked = true;
  clubWide.change();
  await tick();
  assert.equal(p.requests.length, 1);
  p.requests[0].reply({
    reload: true, tab_counts: { all: { applied: 1, total: 4 } }, summary_counts: { queued: 1 },
  });
  await tick();
  assert.equal(p.reloads(), 0);
  assert.deepEqual([applied.textContent, total.textContent, queued.textContent], ["1", "4", "1 queued"]);
  assert.deepEqual(p.requests[1].values, { ...credentials, ["original." + photos.name]: "off", [photos.name]: "on" });
  // A failed club-wide save leaves its edit available for retry while the tier still saves.
  p.requests[1].reply({ ok: false, error: "retry" });
  await tick();
  assert.equal(clubWide.status.textContent, "retry");
  assert.equal(p.reloads(), 0);
  assert.deepEqual(p.requests[2].values, { ...credentials, ["original." + tier.name]: "-", [tier.name]: "a" });
  p.requests[2].reply({
    reload: false, message: "Tier saved", tab_counts: { all: { applied: 2, total: 4 } }, summary_counts: { queued: 2 },
  });
  await tick();
  assert.deepEqual([applied.textContent, total.textContent, queued.textContent], ["2", "4", "2 queued"]);
  assert.equal(tab.status.textContent, "Tier saved");
  assert.equal(clubWide.status.textContent, "retry");
  assert.equal(p.requests.length, 3);
  assert.equal(p.reloads(), 0);

  // Only retry the outstanding change. The first success still requires a reload.
  clubWide.submit();
  await tick();
  assert.deepEqual(p.requests[3].values, p.requests[1].values);
  assert.equal(p.reloads(), 0);
  p.requests[3].reply({ reload: false, message: "Photos saved" });
  await tick();
  assert.equal(clubWide.status.textContent, "Photos saved");
  assert.equal(p.requests.length, 4);
  assert.equal(p.reloads(), 1);

  // An edit in either copy is reflected immediately. Reverse it during the first save.
  cardManager.checked = true;
  managerCard.change();
  assert.equal(staffManager.checked, true);
  await tick();
  const key = cardManager.name;
  assert.deepEqual(p.requests[4].values, { ...credentials, ["original." + key]: "off", [key]: "on" });
  staffManager.checked = false;
  staffTab.change();
  assert.equal(cardManager.checked, false);
  p.requests[4].reply({});
  await tick();
  assert.deepEqual(p.requests[5].values, { ...credentials, ["original." + key]: "on", [key]: "off" });
  p.requests[5].reply({});
  await tick();
  assert.equal(managerCard.elements["original." + key].value, "off");
  assert.equal(staffTab.elements["original." + key].value, "off");
  assert.equal(p.requests.length, 6);
}

async function roleModelsSaveSerially(words) {
  const p = page({ models: words, basic: true });
  const primary = "style.model";
  const staff = "style.staff_model";
  const journalist = "style.journalist_model";
  const press = "media.press_officers";
  const inherited = (which) => words.inherit.replace("{model}", words.labels[which]);
  const [staffInherit] = p.staffModel.options;
  const [journalistInherit] = p.journalistModel.options;
  assert.equal(staffInherit.textContent, inherited("realvis"));
  assert.equal(journalistInherit.textContent, inherited("realvis"));
  assert.equal(p.modelCount.hidden, true);
  assert.equal(p.modelTargetNote.hidden, true);
  assert.equal(p.vram.hidden, true);

  p.pickModel("zimage_turbo");
  assert.deepEqual(p.requests[0].values, { [primary]: "zimage_turbo" });
  assert.equal(p.vram.hidden, false);
  assert.equal(staffInherit.textContent, inherited("zimage_turbo"));
  p.staffModel.change("realvis");
  p.journalistModel.change("zimage_turbo");
  p.modelTargets[1].change(false);
  p.pickModel("realvis");
  assert.equal(p.requests.length, 1);
  assert.equal(p.modelCount.textContent, words.double);
  assert.equal(staffInherit.textContent, inherited("realvis"));
  assert.equal(p.vram.hidden, false); // the Journalist choice still needs the Z-Image help
  assert.equal(p.modelTargets[1].hint.hidden, false);
  assert.equal(p.modelTargetNote.hidden, false);

  const draft = p.folder();
  draft.value = "E:\\my typed folder";  // a separate form in the Storage fragment
  draft.focus();
  draft.setSelectionRange(5, 7);
  p.requests[0].reply({
    fields: {
      [primary]: { text: "zimage_turbo", changed: true },
      [staff]: { text: "same", changed: false },
      [journalist]: { text: "same", changed: false },
      [press]: { value: true, changed: false },
    },
    parts: { "role-model-status": words.missing, storage: "older Storage" },
  });
  await tick();
  assert.equal(p.chosenModel(), "realvis");
  assert.equal(p.staffModel.value, "realvis");
  assert.equal(p.journalistModel.value, "zimage_turbo");
  assert.equal(p.modelTargets[1].setting.checked, false);
  assert.equal(staffInherit.textContent, inherited("realvis"));
  assert.equal(p.modelCount.textContent, words.double);
  assert.equal(p.notice.innerHTML, words.missing);
  assert.equal(p.storagePart.html, "older Storage");
  assert.equal(p.folder().value, draft.value);
  assert.equal(p.focused(), p.folder());
  assert.deepEqual([p.folder().selectionStart, p.folder().selectionEnd], [5, 7]);
  assert.deepEqual(p.requests[1].values, {
    [primary]: "realvis", [staff]: "realvis", [journalist]: "zimage_turbo", [press]: "",
  });

  p.journalistModel.change("same");
  p.requests[1].reply({
    fields: {
      [primary]: { text: "realvis" },
      [staff]: { text: "realvis", changed: true },
      [journalist]: { text: "zimage_turbo", changed: true },
      [press]: { value: false, changed: true },
    },
    parts: { "role-model-status": words.missing, storage: "saved Storage" },
  });
  await tick();
  assert.equal(p.vram.hidden, true);
  assert.equal(p.modelCount.textContent, words.single); // explicit pin equals the primary
  assert.deepEqual(p.requests[2].values, { [journalist]: "same" });
  p.requests[2].reply({ parts: { "role-model-status": "", storage: "current Storage" } });
  await tick();
  assert.equal(p.notice.innerHTML, "");
  assert.equal(p.storagePart.html, "current Storage");
  assert.equal(p.folder().value, draft.value);
  assert.equal(p.modelFold.open, false);

  p.staffModel.change("invalid");
  p.staffModel.change("realvis");
  p.requests[3].reply({ ok: false, error: words.bad, errors: { [staff]: words.bad } });
  await tick();
  assert.equal(p.modelFold.open, false); // the error applied to a superseded value
  assert.equal(p.staffModel.value, "realvis");
  p.staffModel.change("invalid");
  p.requests[4].reply({ ok: false, error: words.bad, errors: { [staff]: words.bad } });
  await tick();
  assert.equal(p.modelFold.open, true);
  assert.match(p.staffModel.closest("[data-field]").fieldError.textContent, new RegExp(words.bad));
  assert.equal(p.status.textContent, words.bad);
  assert.equal(p.notice.innerHTML, "");

  p.staffModel.change("same");
  const submitted = [];
  const next = { value: "/settings/basic" };
  const submitHistory = (action) => p.submit({
    target: {
      matches: (query) => query === "form[data-settings-action]",
      querySelector: () => next,
      requestSubmit: (button) => submitted.push(button),
    },
    submitter: action, preventDefault() {},
  });
  submitHistory("undo");
  await tick();
  assert.deepEqual(submitted, []);
  p.requests[5].reply({});
  await tick();
  await tick();
  p.runTimers();
  assert.deepEqual(submitted, ["undo"]);
  assert.equal(next.value, "/settings/basic");
  assert.equal(p.modelCount.hidden, true);

  const undone = page({ models: { ...words, staff: "realvis" }, basic: true });
  assert.equal(undone.modelCount.textContent, words.single);
  const reset = [];
  undone.submit({
    target: {
      matches: (query) => query === "form[data-settings-action]",
      querySelector: () => null,
      requestSubmit: (button) => reset.push(button),
    },
    submitter: "defaults", preventDefault() {},
  });
  await tick();
  undone.runTimers();
  assert.deepEqual(reset, ["defaults"]);
  const defaults = page({ models: words, basic: true });
  assert.equal(defaults.modelCount.hidden, true);
  assert.equal(defaults.staffModel.value, "same");
  assert.equal(defaults.journalistModel.value, "same");
}

async function sparseHistoryAction(action) {
  const p = page({ hash: "#tab-cutoffs", personality: "3" });
  assert.equal(p.checked(), "3");
  p.pick("4");
  p.cutoff.focus();
  p.cutoff.change("187");
  const submitted = [], next = {value:"/settings/advanced"};
  p.submit({
    target: { matches: (s) => s === "form[data-settings-action]", querySelector: () => next,
      requestSubmit(button) { submitted.push(button); } },
    submitter: action, preventDefault() {},
  });
  p.runTimers();
  assert.deepEqual(submitted, []);
  assert.equal(p.requests.length, 1);
  assert.deepEqual(p.requests[0].values, { "personality.weight": "4" });
  p.requests[0].reply({ selection_rev: "worker-write", parts: {},
    fields: { "personality.weight": { value: 4, text: "4", changed: true } } });
  await tick();
  assert.equal(p.focused(), p.cutoff);
  assert.equal(p.cutoff.value, "187");
  assert.deepEqual(p.requests[1].values, {"cutoffs.everywhere.a_ca":"187"});
  assert.equal(p.requests[1].headers["X-Settings-Selection"], "worker-write");
  p.runTimers();
  assert.deepEqual(submitted, []);
  p.requests[1].reply({selection_rev:"saved", parts:{"tier-summary":"fresh counts"}});
  await tick(); p.runTimers();
  assert.equal(p.focused(), p.cutoff);
  assert.equal(p.cutoff.value, "187");
  assert.equal(p.requests.length, 2);
  assert.equal(p.reloads(), 0);
  assert.deepEqual(submitted, [action]);
  assert.equal(next.value, "/settings/advanced#tab-cutoffs");
}

async function main() {
  for (const action of ["undo", "redo", "defaults"]) await sparseHistoryAction(action);
  const raced = page();
  raced.pick("1");
  raced.requests[0].reply({selection_rev:"unconfirmed", parts:{}});
  await tick();
  raced.pick("0");
  assert.equal(raced.requests[1].headers["X-Settings-Selection"], "unconfirmed");
  raced.requests[1].reply({selection_before:"unconfirmed",selection_rev:"next",parts:{}});
  await tick();
  raced.chooseScope("my_club");
  assert.notEqual(raced.numbers.innerHTML, "1", "a later sparse save cannot bless older previews");
  raced.requests[2].reply({parts:{"tier-summary":"fresh totals"},selection_rev:"fresh"});
  await tick();
  raced.chooseScope("my_league");
  assert.equal(raced.numbers.innerHTML, "2");
  raced.requests[3].reply({parts:{"tier-summary":"final totals"},selection_rev:"final"});
  await tick();

  const sparse = page();
  sparse.history.innerHTML = "existing history";
  sparse.notice.innerHTML = "missing";
  sparse.pick("1");
  assert.equal(sparse.requests[0].headers["X-Settings-View"], "advanced");
  assert.equal(sparse.requests[0].headers["X-Settings-Selection"], "original");
  sparse.requests[0].reply({selection_before: "original", selection_rev: "same-population"});
  await tick();
  assert.equal(sparse.history.innerHTML, "existing history");
  assert.equal(sparse.notice.innerHTML, "missing");
  assert.equal(sparse.numbers.dataset.selectionRev, "same-population");
  sparse.chooseScope("my_club");
  assert.equal(sparse.numbers.innerHTML, "1");
  sparse.revision("other-window");
  sparse.requests[1].reply({parts: {"tier-summary": "old total", "role-model-status": ""},
    selection_before: "same-population", selection_rev: "old-response"});
  await tick();
  assert.equal(sparse.notice.innerHTML, "");
  sparse.chooseScope("all");
  assert.equal(sparse.numbers.innerHTML, "old total"); // no previews from that old response
  sparse.requests[2].reply({parts: {"tier-summary": "new total"}, selection_rev: "other-window"});
  await tick();
  sparse.chooseScope("my_league");
  assert.equal(sparse.numbers.innerHTML, "2");

  const basic = page({basic: true});
  basic.pick("0");
  assert.equal(basic.requests[0].headers["X-Settings-View"], "basic");
  basic.step(basic.allUp);
  basic.preset.change("high");
  basic.requests[0].reply({selection_before:"original",selection_rev:"r1"});
  await tick();
  assert.deepEqual(basic.requests[1].values, {"preset.quality":"high","shift.age.b":"1"});
  basic.step(basic.allDown);
  basic.requests[1].reply({presets:{quality:"high"},parts:{}});
  await tick();
  assert.deepEqual(basic.requests[2].values, {"shift.age.b":"-1"});
  basic.requests[2].reply({});
  await tick();
  assert.equal(basic.requests.length, 3);

  await clubPolicySavesEditsInOrder();
  await roleModelsSaveSerially({
    labels: { realvis: "Low-spec photo", zimage_turbo: "Photo", animagine: "Anime" },
    neutral: "Same as players", inherit: "Same as players ({model})", single: "1 custom choice",
    double: "2 custom choices", missing: "Missing model files", bad: "Unknown model",
  });
  await roleModelsSaveSerially({
    labels: { realvis: "실사·저사양", zimage_turbo: "실사", animagine: "애니" },
    neutral: "선수 모델과 동일", inherit: "선수 모델과 동일 ({model})", single: "직접 선택 1개",
    double: "직접 선택 2개", missing: "모델 파일을 내려받아야 합니다", bad: "모델을 확인하세요",
  });
  const appearance = page();
  appearance.choosePalette("stylized");
  assert.deepEqual(appearance.requests[0].values, { "style.palette_mode": "stylized" });
  appearance.requests[0].reply({ parts: {} });
  await tick();
  appearance.chooseScope("my_club");
  assert.equal(appearance.numbers.innerHTML, "1");  // the palette kept the cached counts
  const combined = page();
  combined.choosePalette("stylized");
  combined.chooseRealism("standard");
  combined.chooseScope("my_club");
  assert.equal(combined.numbers.innerHTML, "1");  // pending realism still permits cached scope counts
  combined.requests[0].reply({ parts: {} });
  await tick();
  assert.deepEqual(combined.requests[1].values, {
    "style.face_realism": "standard", "cutoffs.scope": "my_club",
  });
  const syncing = page();
  syncing.choosePalette("free");
  syncing.revision("new save");
  syncing.requests[0].reply({ parts: {} });
  await tick();
  syncing.chooseScope("my_club");
  assert.equal(syncing.numbers.innerHTML, "3");  // the concurrent sync invalidated them
  const otherTab = page();
  otherTab.revision("new save");
  otherTab.chooseScope("my_club");
  assert.equal(otherTab.numbers.innerHTML, "3");  // invalidated until the server replies
  otherTab.requests[0].reply({ parts: { "tier-summary": "updated" } });
  await tick();
  assert.equal(otherTab.numbers.innerHTML, "updated");
  const scoped = page();
  const disabled = () => scoped.scopeFields.map((field) => field.control.disabled);
  scoped.chooseScope("my_club");
  assert.deepEqual(disabled(), [true, true, true]);
  assert.equal(scoped.numbers.innerHTML, "1");
  assert.deepEqual(scoped.requests[0].values, { "cutoffs.scope": "my_club" });
  scoped.chooseScope("my_league");
  assert.deepEqual(disabled(), [false, true, true]);
  assert.equal(scoped.numbers.innerHTML, "2");
  scoped.requests[0].reply({ parts: { "tier-summary": "committed 1" } });
  await tick();
  assert.deepEqual(disabled(), [false, true, true]);
  assert.equal(scoped.numbers.innerHTML, "2");
  scoped.requests[1].reply({ parts: { "tier-summary": "committed 2" } });
  await tick();
  assert.equal(scoped.numbers.innerHTML, "committed 2");
  scoped.chooseScope("all");
  assert.deepEqual(disabled(), [false, false, true]);
  assert.equal(scoped.numbers.innerHTML, "3");
  scoped.requests[2].reply({ ok: false, error: "retry" });
  await tick();
  assert.equal(scoped.numbers.innerHTML, "committed 2");
  scoped.cutoff.change("170");
  scoped.chooseScope("my_club");
  assert.equal(scoped.numbers.innerHTML, "committed 2");
  scoped.requests[3].reply({ parts: { "tier-summary": "committed 3" } });
  await tick();
  assert.equal(scoped.numbers.innerHTML, "1");
  const p = page();
  p.mode.change("manual");
  p.cutoff.change("170");
  assert.equal(p.requests.length, 1);
  p.requests[0].reply({ reload: true });
  await tick();
  assert.deepEqual(p.requests[1].values, { "cutoffs.everywhere.a_ca": "170" });
  p.cutoff.value = "175";  // still being typed, no change event before the response
  p.requests[1].reply({});
  await tick();
  assert.equal(p.reloads(), 0);
  assert.deepEqual(p.requests[2].values, { "cutoffs.everywhere.a_ca": "175" });
  p.requests[2].reply({});
  await tick();
  assert.equal(p.reloads(), 1);

  const q = page();
  q.mode.change("manual");
  q.cutoff.change("250");
  q.requests[0].reply({ reload: true });
  await tick();
  q.requests[1].reply({ ok: false, error: "out of range" });
  await tick();
  assert.equal(q.status.textContent, "out of range");
  assert.equal(q.reloads(), 0);
  assert.equal(q.cutoff.value, "250");
  q.cutoff.change("180");
  q.preset.change("high");
  q.requests[2].reply({ presets: { quality: "medium" } });
  await tick();
  assert.equal(q.preset.checked, true);
  q.requests[3].reject(new Error("offline"));
  await tick();
  assert.equal(q.reloads(), 0);
  q.cutoff.change("181");
  assert.deepEqual(q.requests[4].values, { "cutoffs.everywhere.a_ca": "181", "preset.quality": "high" });
  q.requests[4].reply({ presets: { quality: "high" } });
  await tick();
  assert.equal(q.reloads(), 1);

  const r = page();
  r.cutoff.change("175");
  r.theme.change("dark");
  assert.equal(r.requests.length, 1);
  r.requests[0].reply({});
  await tick();
  assert.deepEqual(r.requests[1].values, { "display.theme": "dark" });
  r.requests[1].reply({ reload: true });
  await tick();
  assert.equal(r.reloads(), 1);

  // Phase 17j. Recent changes: a drawer that History (N) opens, Esc closes, and that stays open
  // in the next page (after an Undo).
  const storage = new Map();
  const s = page({ storage, hash: "#tab-quality" });
  assert.equal(s.drawer.hidden, true);
  assert.equal(s.closer.hidden, false);
  s.opener.click({ preventDefault() {} });
  assert.equal(s.drawer.hidden, false);
  assert.equal(s.opener["aria-expanded"], "true");
  s.key("Escape");
  assert.equal(s.drawer.hidden, true);
  assert.equal(s.opener["aria-expanded"], "false");
  s.opener.click({ preventDefault() {} });
  assert.equal(storage.get("kitshot.history-open"), "1");

  // A row of buttons saves the value picked; one picked while that save is on its way wins.
  s.pick("0");
  assert.deepEqual(s.requests[0].values, { "personality.weight": "0" });
  s.pick("1");
  s.requests[0].reply({ history_count: 3, fields: { "personality.weight": { value: 0, text: "0", changed: true } } });
  await tick();
  assert.equal(s.checked(), "1");
  assert.equal(s.opener.textContent, "History (3)");
  assert.equal(s.legend.hidden, false);  // a setting differs: the dot is explained
  assert.deepEqual(s.requests[1].values, { "personality.weight": "1" });
  s.requests[1].reply({ fields: { "personality.weight": { value: 1, text: "1", changed: true } } });
  await tick();
  assert.equal(s.checked(), "1");
  // ↺ puts the default back and saves it; with nothing changed the legend goes.
  s.reset();
  assert.equal(s.checked(), "2");
  assert.deepEqual(s.requests[2].values, { "personality.weight": "2" });
  s.requests[2].reply({ fields: { "personality.weight": { value: 2, text: "2", changed: false } } });
  await tick();
  assert.equal(s.legend.hidden, true);

  const toggles = page();
  toggles.togglePhoto(true);
  assert.deepEqual(toggles.requests[0].values, { "no_photo.enabled": "on" });
  toggles.requests[0].reply({ fields: { "no_photo.enabled": { value: true, changed: true } } });
  await tick();
  assert.equal(toggles.photo.checked, true);
  assert.equal(toggles.photoField.changed, true);
  assert(toggles.photoField.indicators.every(x => !x.hidden));
  toggles.resetPhoto();
  assert.deepEqual(toggles.requests[1].values, { "no_photo.enabled": "" });
  toggles.requests[1].reply({ fields: { "no_photo.enabled": { value: false, changed: false } } });
  await tick();
  assert.equal(toggles.photo.checked, false);
  assert.equal(toggles.photoField.changed, false);
  assert(toggles.photoField.indicators.every(x => x.hidden));

  const custom = page({ personality: "3" });
  assert.deepEqual(custom.seg.map((r) => r.value), ["0", "1", "2", "4", "3"]);
  assert.equal(custom.checked(), "3");
  custom.pick("4");
  custom.pick("3");
  custom.requests[0].reply({ fields: { "personality.weight": { value: 4, text: "4", changed: true } } });
  await tick();
  assert.equal(custom.checked(), "3");
  assert.deepEqual(custom.requests[1].values, { "personality.weight": "3" });
  custom.requests[1].reply({ fields: { "personality.weight": { value: 3, text: "3", changed: true } } });
  await tick();
  custom.reset();
  assert.equal(custom.checked(), "2");
  assert.deepEqual(custom.requests[2].values, { "personality.weight": "2" });
  custom.requests[2].reply({ fields: { "personality.weight": { value: 2, text: "2", changed: false } } });
  await tick();

  // A stepper: + and − save one more or one less, within the limits; each turns off at its end.
  assert.equal(s.plus.hidden, false);
  assert.equal(s.minus.hidden, false);
  s.step(s.plus);
  assert.equal(s.candidates.value, "4");
  assert.deepEqual(s.requests[3].values, { "groups.a.candidates": "4" });
  s.requests[3].reply({});
  await tick();
  s.candidates.value = "7";
  s.step(s.plus);
  assert.equal(s.candidates.value, "8");
  assert.equal(s.plus.disabled, true);
  s.requests[4].reply({});
  await tick();
  s.step(s.plus);
  assert.equal(s.candidates.value, "8");
  await tick();
  assert.equal(s.requests.length, 5);  // nothing new to save
  s.candidates.value = "2";
  s.step(s.minus);
  s.step(s.minus);
  assert.equal(s.candidates.value, "1");
  assert.equal(s.minus.disabled, true);
  assert.deepEqual(s.requests[5].values, { "groups.a.candidates": "1" });
  s.requests[5].reply({});
  await tick();

  // "Undo" on an entry in the drawer waits for a save on its way, then comes back to the tab.
  s.cutoff.change("170");
  const submitted = [];
  const next = { value: "/settings/advanced" };
  s.submit({
    target: { matches: (q) => q === "form[data-settings-action]", querySelector: () => next, requestSubmit(b) { submitted.push(b); } },
    submitter: "undo-through", preventDefault() {},
  });
  await tick();
  assert.deepEqual(submitted, []);
  s.requests[6].reply({});
  await tick();
  await tick();
  assert.deepEqual(submitted, []);  // in a task of its own: the click's submit is still on its way
  s.runTimers();
  assert.deepEqual(submitted, ["undo-through"]);
  assert.equal(next.value, "/settings/advanced#tab-quality");
  const u = page({ storage });
  assert.equal(u.drawer.hidden, false);
  assert.equal(u.opener["aria-expanded"], "true");

  // Phase 17l. All −1 / All +1: each click is a year more to move the table by, sent with the
  // next save as one value; clicks made while a save is on its way go with the next one.
  const v = page();
  assert.equal(v.shiftGroup.hidden, false);
  v.step(v.allDown);
  assert.deepEqual(v.requests[0].values, { "shift.age.b": "-1" });
  v.step(v.allDown);
  v.step(v.allDown);
  v.requests[0].reply({});
  await tick();
  assert.deepEqual(v.requests[1].values, { "shift.age.b": "-2" });
  v.step(v.allUp);
  v.step(v.allDown);  // back where it was: nothing to send
  v.requests[1].reply({});
  await tick();
  assert.equal(v.requests.length, 2);
  // A refused shift is not sent again with the next edit.
  v.step(v.allUp);
  assert.deepEqual(v.requests[2].values, { "shift.age.b": "1" });
  v.requests[2].reply({ ok: false, error: "refused" });
  await tick();
  v.cutoff.change("170");
  assert.deepEqual(v.requests[3].values, { "cutoffs.everywhere.a_ca": "170" });
}

main().catch((err) => { console.error(err); process.exitCode = 1; });
