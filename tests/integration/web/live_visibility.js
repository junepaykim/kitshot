// Offline lifecycle checks against the shipped scripts. Network completions stay under test
// control even after abort(), as a response or image decode can already be queued in a view.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(dataset = {}) {
    this.dataset = dataset;
    this.events = new Map();
    this.nodes = new Map();
    this.children = [];
  }
  addEventListener(name, cb) {
    if (!this.events.has(name)) this.events.set(name, []);
    this.events.get(name).push(cb);
  }
  dispatchEvent(e) { for (const cb of this.events.get(e.type) || []) cb(e); }
  fire(type, detail, target = this) { this.dispatchEvent({ type, detail, target }); }
  querySelector(s) { return this.nodes.get(s) || null; }
  querySelectorAll(s) {
    const node = this.nodes.get(s);
    return node ? [node] : [];
  }
  insertBefore(node, before) {
    const existing = this.children.indexOf(node);
    if (existing >= 0) this.children.splice(existing, 1);
    this.children.splice(before ? this.children.indexOf(before) : this.children.length, 0, node);
    node.remove = () => this.children.splice(this.children.indexOf(node), 1);
  }
  closest() { return null; }
  matches() { return false; }
  hasAttribute() { return false; }
  cloneNode() { return this; }
}

function fakeClock() {
  let now = 0, id = 0;
  const tasks = new Map();
  function add(fn, delay, repeat) {
    tasks.set(++id, { fn, delay, at: now + delay, repeat });
    return id;
  }
  return {
    tasks,
    setTimeout: (fn, delay) => add(fn, delay, false),
    setInterval: (fn, delay) => add(fn, delay, true),
    clear: (id) => tasks.delete(id),
    advance(ms) {
      const end = now + ms;
      for (;;) {
        const next = [...tasks].sort((a, b) => a[1].at - b[1].at)[0];
        if (!next || next[1].at > end) break;
        const [id, task] = next;
        now = task.at;
        if (task.repeat) task.at += task.delay;
        else tasks.delete(id);
        task.fn();
      }
      now = end;
    },
    delays: () => [...tasks.values()].map((t) => t.delay).sort((a, b) => a - b),
  };
}
const flush = () => new Promise((resolve) => setImmediate(resolve));
const status = (career = 1, rev = "s0") => ({
  career, rev, selection_rev: "selection-" + rev, state: "idle", short: "sidebar-" + rev,
});
const part = "/gallery/part";
const cutout = "/settings/cutout/status";
const poll = "/events?view=1&mode=pictures&once=1";

function view({ hosted = false, initial, sse = true, settings = false, career = "1", topic = "pictures" } = {}) {
  const window = new Element(), document = new Element(), clock = fakeClock();
  const box = new Element({ topic, refresh: part, rev: "p0" });
  const side = new Element(), sideText = new Element(), selections = [];
  const control = new Element(), cutoutBox = new Element(), form = new Element(), field = new Element();
  const feedback = new Element(), retry = new Element();
  feedback.hidden = true;
  feedback.nodes.set("button", retry);
  document.nodes.set("[data-live-error]", feedback);
  const state = { clocks: 0, reloads: 0, sources: [], requests: [] };
  document.getElementById = () => null;
  document.visibilityState = "visible";
  Object.defineProperty(document, "hidden", { get() { return this.visibilityState !== "visible"; } });
  document.body = new Element({ viewCareer: career });
  if (!settings && topic) document.nodes.set("[data-refresh]", box);
  document.nodes.set(".side", side);
  side.nodes.set("[data-side-text]", sideText);
  document.addEventListener("selection:revision", (event) => selections.push(event.detail));
  // A response stands for one gallery card. The element has the same lifecycle as a parsed
  // section, including image readiness that can settle after it was detached.
  const fragments = new Map();
  document.createRange = () => ({
    createContextualFragment(key) { return { children: [fragments.get(key)] }; },
  });
  if (settings) {
    cutoutBox.closest = () => control;
    cutoutBox.innerHTML = "idle";
    cutoutBox.querySelector = () => cutoutBox.innerHTML === "progress" ? {} : null;
    control.querySelector = () => ({ value: "cutout" });
    document.nodes.set("[data-cutout-status]", cutoutBox);
    document.nodes.set("form[data-autosave]", form);
    for (const s of ["[data-save-status]", "[data-undo]", "[data-redo]"]) document.nodes.set(s, new Element());
    form.nodes.set('input[name="csrf_token"]', { value: "token" });
    Object.assign(field, { name: "field", type: "text", value: "initial" });
    form.nodes.set("[data-key]", field);
  }
  if (hosted) window.chrome = { webview: {} };
  if (initial !== undefined) window.kitshotNativeVisible = initial;
  class Source extends Element {
    constructor(url) {
      super();
      this.url = url;
      assert.equal(url, "/events?view=1&mode=" + (settings ? "settings" : topic || "sidebar"));
      state.sources.push(this);
      this.closed = false;
    }
    event(topic, body) { this.dispatchEvent({ type: topic, data: JSON.stringify(body) }); }
    close() { this.closed = true; }
  }
  if (sse) window.EventSource = Source;
  const ctx = vm.createContext({
    window, document, EventSource: window.EventSource, AbortController, FormData,
    location: { reload() { state.reloads++; } }, CSS: { escape: (s) => s },
    CustomEvent: class { constructor(type, init) { this.type = type; Object.assign(this, init); } },
    fetch(url, options) {
      return new Promise((resolve, reject) => state.requests.push({
        url, options, reject,
        answer(body, headers = {}) {
          resolve({ ok: true, text: async () => body, json: async () => body,
            headers: { get: (name) => headers[name] ?? null } });
        },
        fail(status) { resolve({ ok: false, status }); },
        interrupted() { resolve({ ok: true, text: async () => { throw new Error("body interrupted"); } }); },
      }));
    },
    clocks() { state.clocks++; }, localTimes() {}, text: (key) => key, applyParts() {},
    setTimeout: clock.setTimeout, setInterval: clock.setInterval,
    clearTimeout: clock.clear, clearInterval: clock.clear,
  });
  for (const name of ["app-live.js", "app-forms.js", "app-settings.js", "app-settings-panels.js"]) {
    vm.runInContext(fs.readFileSync("src/kitshot/web/static/" + name, "utf8"), ctx, { filename: name });
  }
  return {
    ...{ window, document, box, sideText, selections, field, form, cutoutBox, clock, state, feedback, retry },
    select(active) { vm.runInContext("kitshotLive.gallerySelection(" + active + ")", ctx); },
    source: () => state.sources.at(-1),
    active: () => state.sources.filter((s) => !s.closed).length,
    calls: (url) => state.requests.filter((r) => r.url === url),
    native(show) { window.kitshotNativeVisible = show; window.fire("kitshot:native-visibility", show); },
    browser(show) { document.visibilityState = show ? "visible" : "hidden"; document.fire("visibilitychange"); },
    card(key, decode, portrait = key) {
      const el = new Element();
      el.outerHTML = el.id = key;
      if (decode) el.nodes.set("img[data-live-current]", {
        decode, style: {}, dataset: {liveCurrent: portrait}, src: "/pictures/" + portrait, alt: "Current",
        get isConnected() {
          return box.children.some((section) => section.querySelector("img[data-live-current]") === this);
        },
        replaceWith(kept) { el.nodes.set("img[data-live-current]", kept); },
      });
      fragments.set(key, el);
      return el;
    },
  };
}

async function subscriptions() {
  for (const initial of [undefined, false]) {
    const v = view({ hosted: true, initial });
    v.clock.advance(65000);
    assert.deepEqual([v.state.sources.length, v.state.clocks], [0, 0]);
    assert.deepEqual(v.clock.delays(), []);
    v.native(false);
    v.native(true);
    v.native(true);
    v.window.fire("pageshow");
    assert.equal(v.active(), 1);
    assert.deepEqual(v.clock.delays(), [1000]);
    v.native(false);
    assert.equal(v.document.visibilityState, "visible");
    v.browser(false);
    v.browser(true);
    assert.equal(v.active(), 0);
    v.native(true);
    v.window.fire("pagehide");
    v.native(true);
    assert.equal(v.active(), 0);
    v.window.fire("pageshow");
    v.window.fire("pageshow");
    assert.equal(v.active(), 1);
    assert.equal(v.state.sources.length, 3);
  }
  const tab = view();
  tab.browser(false);
  assert.equal(tab.active(), 0);
  tab.browser(true);
  assert.equal(tab.active(), 1);
  const v = view({ sse: false, hosted: true, initial: false });
  assert.equal(v.calls(poll).length, 0);
  v.native(true);
  assert.deepEqual(v.clock.delays(), [1000, 3000]);
  const old = v.calls(poll)[0];
  v.native(false);
  const ticks = v.state.clocks;
  v.clock.advance(65000);
  assert.deepEqual([v.state.clocks, v.calls(poll).length], [ticks, 1]);
  v.native(true);
  v.native(true);
  old.answer({ status: status(2) });
  v.calls(poll)[1].answer({ status: status(), pictures: { rev: "new" } });
  await flush();
  assert.equal(v.state.reloads, 0);
  assert.equal(v.calls(part).length, 1);
  assert.equal(v.sideText.textContent, "sidebar-s0");
  v.clock.advance(3000);
  assert.equal(v.calls(poll).length, 3);
}

async function changesWhileHidden() {
  for (const original of ["", "1"]) {
    const v = view({ career: original });
    v.native(false);
    v.source().event("status", status(2));
    assert.equal(v.state.reloads, 0);
    v.native(true);
    v.source().event("status", status(2));
    v.source().event("pictures", { rev: "p2" });
    v.source().event("status", status(2));
    assert.equal(v.state.reloads, 1);
    assert.equal(v.calls(part).length, 0);
  }
  const v = view();
  const old = v.source();
  old.event("pictures", { rev: "p0" });
  assert.equal(v.calls(part).length, 0);
  let decoded;
  const oldCard = v.card("old", () => new Promise((resolve) => { decoded = resolve; }));
  old.event("pictures", { rev: "p1" });
  v.calls(part)[0].answer("old");
  await flush();
  assert.ok(decoded);
  assert.deepEqual(v.box.children, [oldCard]);
  assert.equal(oldCard.nodes.get("img[data-live-current]").style.opacity, "0");
  v.native(false);
  assert.equal(oldCard.nodes.get("img[data-live-current]").style.opacity, "");
  v.native(true);
  old.event("status", status(2));
  const fresh = v.source();
  fresh.event("status", status(1, "new"));
  fresh.event("pictures", { rev: "p2" });
  fresh.event("pictures", { rev: "p2" });
  const newCard = v.card("new");
  v.calls(part)[1].answer("new");
  await flush();
  decoded();
  await flush();
  assert.deepEqual(v.box.children, [newCard]);
  assert.equal(v.calls(part).length, 2);
  assert.equal(v.sideText.textContent, "sidebar-new");
  assert.deepEqual(v.selections, ["selection-new"]);
  assert.equal(v.state.reloads, 0);
}

async function settingsTimers() {
  const v = view({ settings: true, hosted: true, initial: true });
  assert.deepEqual(v.clock.delays(), [1000, 30000]);
  v.clock.advance(30000);
  const oldCutout = v.calls(cutout)[0];
  v.field.value = "posted";
  v.form.fire("change", undefined, v.field);
  const saving = v.calls("/settings/save")[0];
  assert.equal(saving.options.body.get("field"), "posted");
  v.field.value = "still editing";
  v.native(false);
  assert.equal(v.document.visibilityState, "visible");
  const ticks = v.state.clocks;
  oldCutout.answer("stale");
  await flush();
  v.clock.advance(65000);
  assert.equal(v.state.clocks, ticks);
  assert.equal(v.cutoutBox.innerHTML, "idle");
  assert.deepEqual(v.clock.delays(), []);
  assert.equal(v.state.requests.length, 2);
  v.native(true);
  v.native(true);
  v.source().event("status", status(1, "edited"));
  assert.deepEqual(v.selections, ["selection-edited"]);
  assert.equal(v.calls("/settings/save").length, 1);
  saving.answer({ ok: true, message: "saved", fields: { field: { text: "posted" } } });
  v.calls(cutout)[1].answer("progress");
  await flush();
  assert.equal(v.document.querySelector("[data-save-status]").textContent, "saved");
  assert.equal(v.field.value, "still editing");
  assert.equal(v.state.reloads, 0);
  assert.deepEqual(v.clock.delays(), [1000, 3000]);
  v.clock.advance(3000);
  const pending = v.calls(cutout)[2];
  v.browser(false);
  assert.deepEqual(v.clock.delays(), []);
  v.browser(true);
  v.calls(cutout)[3].answer("idle");
  await flush();
  pending.answer("progress");
  await flush();
  assert.equal(v.cutoutBox.innerHTML, "idle");
  assert.deepEqual(v.clock.delays(), [1000, 30000]);
}

module.exports = { view, flush, status, part, poll };
if (require.main === module) (async () => {
  await subscriptions();
  await changesWhileHidden();
  await settingsTimers();
})().catch((error) => { console.error(error); process.exitCode = 1; });
