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
      if (selector === "[data-key]") return [mode, cutoff, theme, ...seg, ...palette, ...scope, candidates];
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
  function segments(name, values, initial) {
    const field = fieldBox(() => radios[0]);
    const radios = values.map((value) => ({
      name, value, type: "radio", checked: value === initial, dataset: { default: initial },
      closest: (s) => s === "[data-field]" ? field : null, matches: () => false,
    }));
    return radios;
  }
  const seg = segments("personality.weight", ["0", "1", "2"], "2");
  const palette = segments("style.palette_mode", ["faithful", "stylized", "free"], "faithful");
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
  const pick = (value) => choose(seg, value);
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
    mode, cutoff, preset, theme, requests, status, scopeFields, chooseScope, choosePalette,
    numbers, reloads: () => reloads,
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

async function main() {
  await clubPolicySavesEditsInOrder();
  const appearance = page();
  appearance.choosePalette("stylized");
  assert.deepEqual(appearance.requests[0].values, { "style.palette_mode": "stylized" });
  appearance.requests[0].reply({ parts: {} });
  await tick();
  appearance.chooseScope("my_club");
  assert.equal(appearance.numbers.innerHTML, "1");  // the palette kept the cached counts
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
