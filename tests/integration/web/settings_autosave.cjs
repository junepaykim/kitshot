// Exercise the shipped script with controlled form events and delayed fetch responses.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const tick = () => new Promise(setImmediate);

function page({ storage = new Map(), hash = "", club = null } = {}) {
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
      if (selector === "[data-key]") return [mode, cutoff, theme, ...seg, ...scope, candidates];
      if (selector === "[data-min-scope]") return scopeFields;
      if (selector === "[data-step-of]") return [minus, plus];
      if (selector === "[data-age-shift]") return [shiftGroup];
      if (selector.includes('name="preset.quality"')) return [preset];
      return [];
    },
  };
  const fields = [];
  function fieldBox(first) {
    const box = {
      changed: false,
      classList: { toggle(name, on) { if (name === "changed") box.changed = on; } },
      querySelectorAll: () => [],
      querySelector: (s) => (s === "[data-key]" ? first() : {}),
    };
    fields.push(box);
    return box;
  }
  const field = fieldBox(() => ({}));
  function input(name, value, radio = false) {
    return {
      name, value, type: radio ? "radio" : "text", closest: (s) => s === "[data-field]" ? field : null,
      matches: (s) => radio && s === "[data-preset]",
      change(next) {
        this.value = next;
        if (radio) this.checked = true;
        for (const fn of listeners) fn({ target: this });
      },
    };
  }
  const mode = input("cutoffs.mode", "auto");
  const cutoff = input("cutoffs.everywhere.a_ca", "165");
  const preset = input("preset.quality", "medium", true);
  const theme = input("display.theme", "auto");  // Settings' field; the sidebar has none (17d)
  // A row of buttons (Phase 17j): one radio per value, all named as the setting.
  const segField = fieldBox(() => seg[0]);
  const seg = ["0", "1", "2"].map((value) => ({
    name: "personality.weight", value, type: "radio", checked: value === "2", dataset: { default: "2" },
    closest: (s) => s === "[data-field]" ? segField : null, matches: () => false,
  }));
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
  const chooseScope = (value) => {
    scope.forEach((r) => { r.checked = r.value === value; });
    for (const fn of listeners) fn({ target: scope.find((r) => r.value === value) });
  };
  const pick = (value) => {
    seg.forEach((r) => { r.checked = r.value === value; });
    for (const fn of listeners) fn({ target: seg.find((r) => r.value === value) });
  };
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
  const texts = { textContent: JSON.stringify({ "settings.history": "History ({count:,})" }) };
  const document = {
    documentElement: { classList: { add() {} } }, body: { appendChild() {} }, createElement: () => ({ setAttribute() {} }),
    addEventListener(type, fn) { if (docListeners[type]) docListeners[type].push(fn); },
    getElementById: (id) => ({ texts, history }[id] || null),
    querySelectorAll(s) {
      if (s === "form[data-autosave]") return [form];
      if (s === '[data-part="tier-summary"]') return [summary];
      return [];
    },
    querySelector(s) {
      if (s === "[data-club-page]") return club;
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
    const values = Object.fromEntries(options.body);
    requests.push({
      values, reject,
      reply(data) {
        const fields = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, { value: v, text: v }]));
        resolve({ ok: true, json: async () => ({ ok: true, fields, ...data }) });
      },
    });
  });
  class FormData extends Map { append(key, value) { this.set(key, value); } }
  const sessionStorage = { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => { storage.set(k, v); } };
  const context = vm.createContext({
    window, document, fetch, FormData, CSS: { escape: (s) => s }, setInterval() {}, setTimeout(fn) { timers.push(fn); }, sessionStorage,
    location: { pathname: "/settings/advanced", hash, reload() { reloads++; } },
  });
  for (const scriptPath of process.argv.slice(2)) {
    vm.runInContext(fs.readFileSync(scriptPath, "utf8"), context, { filename: scriptPath });
  }
  return {
    mode, cutoff, preset, theme, requests, status, scopeFields, chooseScope, numbers, reloads: () => reloads,
    seg, pick, checked: () => seg.filter((r) => r.checked).map((r) => r.value).join(),
    reset: () => click(useDefault), candidates, minus, plus, step: click, legend, opener, closer, drawer,
    shiftGroup, allDown, allUp, runTimers: () => timers.splice(0).forEach((fn) => fn()),
    key: (key) => docListeners.keydown.forEach((fn) => fn({ key })),
    submit: (event) => docListeners.submit.forEach((fn) => fn(event)),
    revision: (rev) => docListeners["selection:revision"].forEach((fn) => fn({ detail: rev })),
  };
}

async function clubPolicySavesEditsInOrder() {
  const listeners = {};
  const matches = (selector) => selector === "[data-policy-input]";
  const tier = { name: "cutoffs.my_club.first_team", value: "a", matches };
  const photos = { name: "facepacks.ignore_at_my_club", type: "checkbox", checked: false, matches };
  const policy = {
    elements: { csrf_token: { value: "token" }, career_id: { value: "7" } },
    getAttribute: () => "/club/policy",
    querySelector: () => ({}),
    querySelectorAll: () => [tier, photos],
    addEventListener(type, fn) { listeners[type] = fn; },
  };
  const club = {
    querySelector: (selector) => selector === "[data-club-policy]" ? policy : null,
    addEventListener() {},
  };
  const p = page({ club });
  const credentials = { csrf_token: "token", career_id: "7" };

  tier.value = "-";
  listeners.change({ target: tier });
  await tick();
  assert.deepEqual(p.requests[0].values, { ...credentials, [tier.name]: "-" });

  // Restore the initial tier and change the checkbox before the first response arrives.
  tier.value = "a";
  listeners.change({ target: tier });
  photos.checked = true;
  listeners.change({ target: photos });
  await tick();
  assert.equal(p.requests.length, 1);
  p.requests[0].reply({ reload: true });
  await tick();
  assert.equal(p.reloads(), 0);
  assert.deepEqual(p.requests[1].values, { ...credentials, [tier.name]: "a", [photos.name]: "on" });
  p.requests[1].reply({ reload: true });
  await tick();
  assert.equal(p.requests.length, 2);
  assert.equal(p.reloads(), 1);
}

async function main() {
  await clubPolicySavesEditsInOrder();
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
