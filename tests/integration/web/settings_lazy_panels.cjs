// Exercise the shipped loader and autosave owner together with controlled network ordering.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const tick = () => new Promise(setImmediate);
const names = ["cutoffs", "quality", "targets", "appearance", "system"];

class Element {
  constructor(dataset = {}) {
    this.dataset = dataset;
    this.attrs = {};
    this.handlers = new Map();
    this.classList = { add() {}, toggle() {} };
  }
  addEventListener(name, cb) {
    if (!this.handlers.has(name)) this.handlers.set(name, []);
    this.handlers.get(name).push(cb);
  }
  emit(name, fields = {}) {
    const event = { target: this, preventDefault() {}, ...fields };
    for (const cb of this.handlers.get(name) || []) cb(event);
  }
  setAttribute(k, v) { this.attrs[k] = v; }
  removeAttribute(k) { delete this.attrs[k]; }
  getAttribute(k) { return this.attrs[k]; }
  querySelectorAll() { return []; }
  querySelector() { return null; }
  contains() { return false; }
  matches() { return false; }
  closest() { return null; }
  focus() { document.activeElement = this; }
  scrollIntoView() { this.scrolled = (this.scrolled || 0) + 1; }
}

const links = names.map((tab) => {
  const link = new Element({ tab });
  link.closest = (sel) => sel === "[data-tab]" ? link : null;
  return link;
});
const nav = new Element({ panelUrl: "/settings/advanced/panels/", selectionRev: "r0", historyRev: "h0",
  anchors: JSON.stringify({ ages: "appearance", about: "system", "portrait-plugin": "system", media: "targets" }) });
nav.querySelectorAll = () => links;
const document = new Element(), window = new Element(), history = new Element(), location = {
  pathname: "/settings/advanced", search: "?panels=1", hash: process.argv[3] === "blank" ? "" : "#tab-quality", reload() { this.reloads = (this.reloads || 0) + 1; },
};
const addresses = [];
history.pushState = (_, __, hash) => { location.hash = hash; addresses.push(hash); };
document.documentElement = new Element();
document.body = new Element({ viewCareer: "1" });
const store = new Map(), mounted = new Map();
const notice = new Element(), retry = new Element(), legend = new Element(), drawer = new Element(), opener = new Element();
const side = new Element(), level = new Element();
side.attrs.href = "/settings"; level.attrs.href = "/settings/advanced";
notice.querySelector = () => retry;
drawer.querySelector = () => new Element();
const controls = {
  "[data-tab-pills]": nav, "[data-panel-feedback]": notice, "[data-changed-legend]": legend,
  "[data-save-status]": new Element(), "[data-undo]": new Element(), "[data-redo]": new Element(),
  "[data-history-drawer]": drawer, "[data-history-open]": opener,
  ".tab-panels": { append: (panel) => mounted.set(panel.dataset.tabPanel, panel) },
};
document.querySelector = (s) => {
  if (s === "[data-cutout-status]") return mounted.get("quality")?.cutout || null;
  if (s === "[data-role-models]") return mounted.get("quality")?.roles || null;
  return controls[s] || null;
};
document.querySelectorAll = (s) => {
  if (s === "[data-tab-panel]") return [...mounted.values()];
  if (s === "form[data-autosave]") return [...mounted.values()].flatMap((p) => p.forms);
  if (s.startsWith('.side a[href="/settings"]')) return [side, level];
  return [];
};
const panelKeys = { cutoffs: "cutoffs.league_max_age", quality: "groups.a.candidates", targets: "staff.enabled",
  appearance: "body.tall_from_cm", system: "display.theme" };
const fieldStore = new Map();
function radioGroup(panel, name, values, initial) {
  const group = new Element(), field = new Element(), error = new Element();
  const radios = values.map((value) => Object.assign(new Element({ default: initial }), {
    type: "radio", name, value, checked: value === initial,
    closest: (s) => ({
      "[data-tab-panel]": panel, "[data-field]": field, ".seg-field": group,
    })[s] || null,
  }));
  field.querySelector = (s) => s === "[data-key]" ? radios[0] : s === "[data-error]" ? error : null;
  const reset = new Element();
  reset.closest = (s) => s === "[data-field]" ? field : s === "[data-use-default]" ? reset : null;
  return {
    name, radios, error, group,
    value: () => radios.find((radio) => radio.checked)?.value,
    choose(value) {
      radios.forEach((radio) => { radio.checked = radio.value === value; });
      panel.form.emit("change", { target: radios.find((radio) => radio.checked) });
    },
    reset() { panel.form.emit("click", { target: reset }); },
  };
}
function panelFor(name) {
  const panel = new Element({ tabPanel: name }), form = new Element(), input = new Element(), field = new Element();
  const error = new Element();
  Object.assign(input, { type: "text", name: panelKeys[name], value: fieldStore.get(name) || "saved" });
  input.closest = (s) => s === "[data-field]" ? field : s === "[data-tab-panel]" ? panel : null;
  field.querySelector = () => error;
  panel.form = form;
  panel.forms = [form];
  panel.input = input;
  panel.error = error;
  panel.contains = (node) => node === input;
  const fields = [input];
  if (name === "targets") Object.assign(input, { type: "checkbox", checked: true });
  if (name === "quality") {
    const roles = new Element({ inheritedLabel: "Use {model}", neutralLabel: "Use primary" });
    const labels = { realvis: "RealVis", zimage_turbo: "Z-Image-Turbo", animagine: "Animagine" };
    const player = radioGroup(panel, "style.model", Object.keys(labels), "realvis");
    player.radios.forEach((radio) => { radio.dataset.modelLabel = labels[radio.value]; });
    const hint = new Element({ roleModelTarget: "staff.enabled" });
    const note = new Element(), vram = new Element();
    const overrides = ["style.staff_model", "style.journalist_model"].map((key) => {
      const override = radioGroup(panel, key, ["same", ...Object.keys(labels)], "same");
      override.inherited = { title: "Use primary", textContent: "Same" };
      override.group.querySelector = (s) => s === "[data-role-inherit-title]" ? override.inherited : null;
      return override;
    });
    const cutout = Object.assign(new Element(), { innerHTML: "ready" });
    cutout.closest = (s) => s === "[data-tab-panel]" ? panel : roles;
    roles.querySelectorAll = (s) => s === "[data-role-model-target]" ? [hint] : [];
    roles.querySelector = (s) => ({
      "[data-role-model-vram]": vram, "[data-role-model-target-note]": note,
      '[name="picture.background"]:checked': { value: "cutout" },
    })[s] || null;
    const [staff, journalist] = overrides;
    Object.assign(panel, { roles, hint, note, vram, cutout, player, staff, journalist });
    fields.push(...[player, ...overrides].flatMap((control) => control.radios));
  }
  if (name === "appearance") {
    panel.personality = radioGroup(panel, "personality.weight", ["0", "1", "2", "4"], "2");
    fields.push(...panel.personality.radios);
  }
  if (name === "system") {
    const databaseForm = new Element(), databaseField = new Element(), databaseError = new Element();
    const fold = new Element();
    fold.open = false;
    const databaseInput = Object.assign(new Element(), {
      type: "text", name: "newgen.fallback_min_unique_id", value: "1000000",
      closest: (s) => s === "[data-field]" ? databaseField : s === "[data-tab-panel]" ? panel : null,
    });
    databaseField.querySelector = () => databaseError;
    databaseField.closest = (s) => s === "details" ? fold : null;
    databaseForm.querySelectorAll = (s) => s === "[data-key]" ? [databaseInput] : [];
    databaseForm.querySelector = () => ({ value: "csrf" });
    panel.forms.push(databaseForm);
    Object.assign(panel, { databaseForm, databaseInput, databaseError, fold });
  }
  form.querySelectorAll = (s) => s === "[data-key]" ? fields : [];
  form.querySelector = () => ({ value: "csrf" });
  panel.replaceWith = (fresh) => mounted.set(name, fresh);
  return panel;
}
const anchorToTab = { about: "system", "section-media": "targets", "portrait-plugin": "system" };
const anchorHits = [];
document.getElementById = (id) => {
  const name = anchorToTab[id];
  if (!name || !mounted.has(name)) return null;
  return { closest: () => mounted.get(name), scrollIntoView: () => anchorHits.push(id) };
};
document.createRange = () => ({ createContextualFragment(name) {
  return { firstElementChild: panelFor(name), childElementCount: 1 };
} });
mounted.set("cutoffs", panelFor("cutoffs"));
const requests = [], observers = [];
let visible = true;
function fetch(url, options) {
  return new Promise((resolve) => {
    requests.push({ url, options, answer(name, { career = "1", rev = "r0", ok = true, changed = false } = {}) {
      const headers = new Map([["X-Settings-Career", career], ["X-Settings-Revision", rev], ["X-Settings-History", "h0"], ["X-Settings-Changed", changed ? "1" : "0"]]);
      resolve({ ok, headers, text: async () => name });
    }, save(data) { resolve({ ok: true, json: async () => data }); } });
  });
}
const timers = new Map();
let timerId = 0;
function setTimer(fn, delay) { timers.set(++timerId, { fn, delay }); return timerId; }
function clearTimer(id) { timers.delete(id); }
function runTimers(delay) {
  for (const [id, timer] of [...timers]) if (timer.delay === delay) { timers.delete(id); timer.fn(); }
}
const timerCount = (delay) => [...timers.values()].filter((timer) => timer.delay === delay).length;
const context = vm.createContext({
  window, document, location, history, fetch, AbortController, FormData, setTimeout: setTimer, clearTimeout: clearTimer,
  text: (key) => key, CSS: { escape: (s) => s }, localTimes() {}, applyParts() {},
  sessionStorage: { getItem: (k) => store.get(k), setItem: (k, v) => store.set(k, v) },
  kitshotView: { visible: () => visible, observe(fn) { observers.push(fn); fn(visible); } },
});
for (const name of ["app-forms.js", "app-plugin.js", "app-settings.js", "app-settings-panels.js", "app-settings-history.js"]) {
  vm.runInContext(fs.readFileSync(require("node:path").join(require("node:path").dirname(process.argv[2]), name), "utf8"), context);
}
const current = () => [...mounted.values()].filter((p) => !p.hidden).map((p) => p.dataset.tabPanel);
const reads = () => requests.filter((r) => r.url.includes("/panels/"));
const saves = () => requests.filter((r) => r.url === "/settings/save");
const hash = (value) => { location.hash = value; window.emit("hashchange"); };
const click = (name) => nav.emit("click", { target: links[names.indexOf(name)] });
const last = () => reads().at(-1);
const edit = (name, value) => {
  const { input, form } = mounted.get(name);
  if (input.type === "checkbox") input.checked = value === "on"; else input.value = value;
  form.emit("change", { target: input });
};
const saveReply = (name, value, extra = {}) => ({
  ok: true, changed: true, changed_any: true, history_rev: "h0", can_undo: true, fields: { [panelKeys[name]]: { value: name === "targets" ? value === "on" : value, text: value, changed: true } }, ...extra,
});

(async () => {
  const action = process.argv[3];
  if (action === "blank") {
    const selected = () => links.filter((link) => link.attrs["aria-current"] === "page").map((link) => link.dataset.tab);
    assert.deepEqual(current(), ["cutoffs"]);
    assert.deepEqual(selected(), ["cutoffs"]);
    assert.equal(reads().length, 0);
    assert.equal(addresses.length, 0);
    assert.equal(document.handlers.get("submit").length >= 2, true); // handlers after tab bootstrap
    click("targets");
    last().answer("targets");
    await tick();
    assert.deepEqual(current(), ["targets"]);
    assert.deepEqual(selected(), ["targets"]);
    for (const fragment of ["", "#tab-targets", "#missing", "#%E0%A4%A", ""]) {
      hash(fragment);
      const expected = fragment === "#tab-targets" ? "targets" : "cutoffs";
      assert.deepEqual(current(), [expected]);
      assert.deepEqual(selected(), [expected]);
    }
    assert.deepEqual(addresses, ["#tab-targets"]);
    assert.equal(reads().length, 1);
    assert.equal(mounted.get("cutoffs").form.handlers.get("change").length, 3);
    return;
  }
  if (action) {
    // A fresh page for each navigation: the real handler sets leaving once it submits.
    assert.ok(["undo", "redo", "defaults"].includes(action));
    last().answer("quality");
    await tick();
    edit("quality", "3");
    click("cutoffs");
    edit("cutoffs", "21");
    const form = new Element(), next = { value: "/settings/advanced" };
    const button = { name: "action", value: action };
    form.matches = (selector) => selector === "form[data-settings-action]";
    form.querySelector = () => next;
    const submissions = [];
    form.requestSubmit = (submitter) => submissions.push([submitter.value, next.value]);
    document.emit("submit", { target: form, submitter: button });
    assert.equal(saves().length, 1);
    runTimers(0); assert.deepEqual(submissions, []);
    assert.deepEqual(Object.fromEntries(saves()[0].options.body), { "groups.a.candidates": "3" });
    saves()[0].save(saveReply("quality", "3"));
    await tick();
    assert.equal(saves().length, 2);
    assert.deepEqual(Object.fromEntries(saves()[1].options.body), { "cutoffs.league_max_age": "21" });
    runTimers(0); assert.deepEqual(submissions, []);
    saves()[1].save(saveReply("cutoffs", "21"));
    await tick(); runTimers(0);
    assert.deepEqual(submissions, [[action, "/settings/advanced?panels=1#tab-cutoffs"]]);
    return;
  }
  assert.equal(side.attrs.href, "/settings?panels=1");
  assert.equal(level.attrs.href, "/settings/advanced?panels=1");
  assert.equal(reads().length, 1);
  const first = last();
  assert.ok(first.url.endsWith("/quality"));
  hash("#tab-ages");
  const ages = last();
  assert.ok(first.options.signal.aborted);
  ages.answer("appearance");
  await tick();
  first.answer("quality");
  await tick();
  assert.deepEqual(current(), ["appearance"]);
  assert.equal(mounted.has("quality"), false);

  hash("#about");
  last().answer("", { ok: false });
  await tick();
  assert.equal(notice.hidden, false);
  retry.emit("click");
  last().answer("system");
  await tick();
  assert.deepEqual(current(), ["system"]);
  assert.equal(anchorHits.at(-1), "about");
  hash("#portrait-plugin");
  assert.equal(anchorHits.at(-1), "portrait-plugin");
  hash("#section-media");
  last().answer("targets");
  await tick();
  assert.equal(anchorHits.at(-1), "section-media");
  const targetReads = reads().length;
  hash("#history");
  assert.equal(drawer.hidden, false);
  assert.equal(reads().length, targetReads);

  click("cutoffs");
  edit("cutoffs", "20");
  click("quality");  // the read starts before the first save commits
  const beforeSave = last();
  click("targets");  // cached target stays editable while the first save is pending
  edit("targets", "");
  click("quality");
  const staleQuality = last();
  assert.equal(saves().length, 1);
  saves()[0].save(saveReply("cutoffs", "20"));
  await tick();
  assert.equal(staleQuality.options.signal.aborted, true);
  assert.equal(saves().length, 2);
  assert.deepEqual(Object.fromEntries(saves()[1].options.body), { "staff.enabled": "" });
  beforeSave.answer("quality");
  staleQuality.answer("quality");
  saves()[1].save(saveReply("targets", ""));
  await tick();
  last().answer("quality", { changed: true });
  await tick();
  assert.deepEqual(current(), ["quality"]);
  assert.equal(legend.hidden, false);
  assert.equal(mounted.get("targets").input.checked, false);
  const quality = mounted.get("quality");
  const { player, staff, journalist, vram } = quality;
  const inheritedTitles = () => [staff, journalist].map((role) => role.inherited.title);
  assert.deepEqual(inheritedTitles(), ["Use RealVis", "Use RealVis"]);
  assert.deepEqual([staff, journalist].map((role) => role.inherited.textContent), ["Same", "Same"]);
  assert.equal(quality.hint.hidden, false);
  assert.equal(quality.note.hidden, false);
  assert.equal(timerCount(30000), 1);
  assert.equal(observers.length, 2); // one shared view observer and one cutout owner
  click("targets");
  assert.equal(timerCount(30000), 0);
  edit("targets", "on");
  click("quality");
  assert.equal(quality.hint.hidden, true);
  assert.equal(quality.note.hidden, true);
  assert.equal(timerCount(30000), 1);
  saves().at(-1).save(saveReply("targets", "on"));
  await tick();
  click("targets"); click("quality"); click("quality");
  assert.equal(timerCount(30000), 1);
  runTimers(30000);
  const mask = requests.filter((req) => req.url === "/settings/cutout/status");
  assert.equal(mask.length, 1);
  click("targets");
  assert.ok(mask[0].options.signal.aborted);
  mask[0].answer("obsolete");
  await tick();
  assert.equal(quality.cutout.innerHTML, "ready");
  assert.equal(timerCount(30000), 0);
  click("quality");
  assert.equal(quality.roles.handlers.get("change").length, 1);
  assert.equal(quality.roles.handlers.get("click").length, 1);
  assert.equal(observers.length, 2);
  assert.equal(timerCount(30000), 1);
  // Back/forward restoration and keyboard navigation reuse the registered forms.
  const beforeRevisits = reads().length;
  for (const name of names) {
    hash("#tab-" + name);
    assert.deepEqual(current(), [name]);
    for (const form of mounted.get(name).forms) assert.equal(form.handlers.get("change").length, 3);
  }
  nav.emit("keydown", { target: links[4], key: "Home" });
  assert.deepEqual(current(), ["cutoffs"]);
  assert.equal(document.activeElement, links[0]);
  nav.emit("keydown", { target: links[0], key: "ArrowRight" });
  assert.equal(addresses.at(-1), "#tab-quality");
  assert.equal(reads().length, beforeRevisits);

  // The lazy Quality panel keeps the inherited titles current while a model save is pending.
  const personality = mounted.get("appearance").personality;
  player.choose("zimage_turbo");
  const firstModelSave = saves().at(-1);
  assert.deepEqual(Object.fromEntries(firstModelSave.options.body), { [player.name]: "zimage_turbo" });
  assert.deepEqual(inheritedTitles(), ["Use Z-Image-Turbo", "Use Z-Image-Turbo"]);
  assert.equal(vram.hidden, false);
  staff.choose("realvis");
  journalist.choose("zimage_turbo");
  player.choose("animagine");
  click("appearance");
  personality.choose("4");
  assert.equal(saves().at(-1), firstModelSave);
  assert.deepEqual(inheritedTitles(), ["Use Animagine", "Use Animagine"]);
  firstModelSave.save({ ok: true, fields: { [player.name]: { text: "zimage_turbo", changed: true } } });
  await tick();
  assert.deepEqual(inheritedTitles(), ["Use Animagine", "Use Animagine"]);
  assert.equal(personality.value(), "4");
  const queued = { [player.name]: "animagine", [staff.name]: "realvis",
    [journalist.name]: "zimage_turbo", [personality.name]: "4" };
  assert.deepEqual(Object.fromEntries(saves().at(-1).options.body), queued);
  saves().at(-1).save({ ok: true, fields: Object.fromEntries(Object.entries(queued).map(
    ([key, text]) => [key, { text, changed: true }],
  )) });
  await tick();
  click("quality");
  assert.equal(staff.value(), "realvis");
  assert.equal(journalist.value(), "zimage_turbo");
  assert.equal(vram.hidden, false);

  player.reset();
  assert.deepEqual(inheritedTitles(), ["Use RealVis", "Use RealVis"]);
  assert.deepEqual(Object.fromEntries(saves().at(-1).options.body), { [player.name]: "realvis" });
  saves().at(-1).save({ ok: true, fields: { [player.name]: { text: "realvis", changed: false } } });
  await tick();

  journalist.choose("animagine");
  click("targets");
  saves().at(-1).save({ ok: false, errors: { [journalist.name]: "invalid" }, error: "invalid" });
  await tick();
  assert.deepEqual(current(), ["quality"]);
  assert.equal(journalist.value(), "animagine");
  assert.equal(journalist.error.textContent, " · invalid");
  assert.deepEqual(inheritedTitles(), ["Use RealVis", "Use RealVis"]);
  assert.equal(vram.hidden, true);
  journalist.reset();
  assert.deepEqual(Object.fromEntries(saves().at(-1).options.body), { [journalist.name]: "same" });
  saves().at(-1).save({ ok: true, fields: { [journalist.name]: { text: "same", changed: false } } });
  await tick();
  assert.equal(journalist.error.textContent, "");

  // A validation reply for a now-hidden dirty field returns focus to that field.
  edit("quality", "bad");
  click("targets");
  saves().at(-1).save({ ok: false, errors: { "groups.a.candidates": "invalid" }, error: "invalid" });
  await tick();
  assert.deepEqual(current(), ["quality"]);
  assert.equal(mounted.get("quality").input.value, "bad");
  assert.equal(mounted.get("quality").error.textContent, " · invalid");
  assert.equal(document.activeElement, mounted.get("quality").input);
  edit("quality", "fixed");
  saves().at(-1).save(saveReply("quality", "fixed"));
  await tick();

  click("system");
  document.emit("selection:revision", { detail: "r1" });
  const stale = last();
  visible = false; observers.forEach((fn) => fn(false));
  assert.equal(stale.options.signal.aborted, true);
  visible = true; observers.forEach((fn) => fn(true));
  const fresh = last();
  stale.answer("system");
  fresh.answer("system", { rev: "r1", changed: true });
  await tick();
  assert.deepEqual(current(), ["system"]);
  click("appearance");
  last().answer("appearance", { rev: "r2", career: "2" });
  await tick();
  assert.equal(location.reloads, 1);
  console.log("Five panel IDs, zero reads for five cached restorations; one POST per edit during a pending save.");
  // Both System forms use the same serialized saves and history owner.
  click("system");
  const system = mounted.get("system");
  const beforeSystem = saves().length;
  edit("system", "dark");
  system.databaseInput.value = "2000000";
  system.databaseForm.emit("change", { target: system.databaseInput });
  assert.equal(saves().length, beforeSystem + 1);
  assert.deepEqual(Object.fromEntries(saves().at(-1).options.body), { "display.theme": "dark" });
  saves().at(-1).save(saveReply("system", "dark"));
  await tick();
  assert.equal(saves().length, beforeSystem + 2);
  assert.deepEqual(Object.fromEntries(saves().at(-1).options.body), { "newgen.fallback_min_unique_id": "2000000" });
  saves().at(-1).save({
    ok: true, changed: true, changed_any: true, can_undo: true,
    fields: { "newgen.fallback_min_unique_id": { value: "2000000", text: "2000000", changed: true } },
  });
  await tick();
  assert.equal(controls["[data-undo]"].disabled, false);
  assert.equal(system.fold.open, false);
})().catch((err) => { console.error(err); process.exitCode = 1; });
