// Run the shipped Gallery, live-update and shared POST scripts with a tiny DOM fixture.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const flush = () => new Promise(setImmediate);

class Element {
  constructor(id) {
    this.id = id;
    this.dataset = {};
    this.nodes = new Map();
    this.children = [];
    this.listeners = new Map();
    this.attributes = new Map();
    const classes = new Set();
    this.classList = {
      add: (name) => classes.add(name),
      toggle: (name, on) => on ? classes.add(name) : classes.delete(name),
      contains: (name) => classes.has(name),
    };
  }
  addEventListener(name, fn) {
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(fn);
  }
  dispatchEvent(event) {
    for (const fn of this.listeners.get(event.type) || []) fn(event);
  }
  querySelector(selector) {
    if (selector.startsWith(":scope > #")) return this.children.find((e) => e.id === selector.slice(10));
    return this.nodes.get(selector) || null;
  }
  querySelectorAll(selector) {
    const node = this.nodes.get(selector);
    return node ? [node] : [];
  }
  closest(selector) { return this.nodes.get(selector) || null; }
  setAttribute(name, value) { this.attributes.set(name, value); }
  getAttribute(name) { return this.attributes.get(name) || null; }
  hasAttribute(name) { return this.attributes.has(name); }
  cloneNode() { return this; }
  focus() {}
  insertBefore(node, before) {
    node.remove();
    this.children.splice(before ? this.children.indexOf(before) : this.children.length, 0, node);
    node.parent = this;
  }
  remove() {
    if (this.parent) this.parent.children.splice(this.parent.children.indexOf(this), 1);
    this.parent = null;
  }
}

function event(type, target, options = {}) {
  return {
    type, target, ...options, defaultPrevented: false, stopped: false,
    preventDefault() { this.defaultPrevented = true; },
    stopPropagation() { this.stopped = true; },
  };
}

(async () => {
  const doc = new Element(), win = new Element(), wall = new Element("wall");
  const form = new Element("gallery-remove"), toggle = new Element("gallery-select");
  const feedback = new Element("gallery-feedback");
  const requests = [], fragments = new Map(), prompts = [];
  const csrf = "synthetic-csrf";
  const names = new Map([["wall", wall], ["gallery-remove", form], ["gallery-select", toggle],
    ["gallery-feedback", feedback]]);
  doc.getElementById = (id) => names.get(id);
  doc.documentElement = {lang: "en"};
  doc.body = {dataset: {viewCareer: "1"}};
  doc.nodes.set("[data-refresh]", wall);
  wall.dataset = {topic: "pictures", refresh: "/gallery/part", rev: "initial"};
  form.setAttribute("action", "/gallery/remove");
  form.nodes.set('input[name="csrf_token"]', {value: csrf});
  for (const selector of [".gallery-bulk-controls", "[data-gallery-all]", "[data-gallery-clear]",
    "[data-gallery-cancel]", "[data-gallery-remove]", "[data-gallery-count]"]) {
    form.nodes.set(selector, new Element());
  }
  function card(uid, custom = false) {
    const card = new Element(), link = new Element(), input = new Element();
    link.nodes.set(".thumb-card", card);
    input.nodes.set(".thumb-card", card);
    input.value = uid;
    input.checked = false;
    if (!custom) card.nodes.set(".gallery-tick", input);
    return {card, link, input};
  }
  const cards = [card("10"), card("20", true), card("30"), card("40")];
  const ticks = cards.filter((c) => c.card.querySelector(".gallery-tick")).map((c) => c.input);
  wall.querySelectorAll = (selector) => selector === ".gallery-tick" ? ticks : [];
  const initial = new Element("wall-grid");
  initial.outerHTML = "initial";
  wall.insertBefore(initial, null);
  doc.createRange = () => ({
    createContextualFragment: (key) => ({children: [fragments.get(key)]}),
  });
  let source, confirm = false;
  class Source extends Element {
    constructor() { super(); source = this; }
    pictures(rev) { this.dispatchEvent({type: "pictures", data: JSON.stringify({rev})}); }
    close() {}
  }
  win.EventSource = Source;
  win.confirm = (message) => { prompts.push(message); return confirm; };
  names.set("texts", {textContent: JSON.stringify({
    "gallery.selected": "{count} selected",
    "gallery.remove_confirm": "Remove {count} pictures?",
  })});
  class Form {
    constructor(owner) {
      assert.equal(owner, form);
      this.values = [["career_id", "1"], ...ticks.filter((t) => t.checked && !t.disabled)
        .map((t) => ["uid", t.value])];
    }
  }
  const context = vm.createContext({
    document: doc, window: win, EventSource: Source, AbortController, FormData: Form,
    CSS: {escape: String}, CustomEvent: class { constructor(type) { this.type = type; } },
    setInterval() {}, clearInterval() {}, localTimes() {},
    fetch(url, options) {
      return new Promise((resolve) => requests.push({
        url, options, answer: (body) => resolve({ok: true, text: async () => body, json: async () => body}),
      }));
    },
  });
  // Only the clocks require additional DOM nodes, and the document returns none.
  for (const name of ["app-core.js", "app-live.js", "app-gallery.js"]) {
    vm.runInContext(fs.readFileSync("src/kitshot/web/static/" + name, "utf8"), context);
  }
  const click = (target, options) => {
    const e = event("click", target, options);
    target.dispatchEvent?.(e);
    return e;
  };
  function cardClick(target, options) {
    // Native checkbox activation toggles checked before the click listener runs.
    if (ticks.includes(target)) target.checked = !target.checked;
    const e = event("click", target, options);
    wall.dispatchEvent(e);
    return e;
  }
  const checked = () => ticks.filter((t) => t.checked).map((t) => t.value);
  const button = (name) => form.querySelector("[data-gallery-" + name + "]");
  const active = () => toggle.getAttribute("aria-pressed") === "true";
  const parts = () => requests.filter((r) => r.url === "/gallery/part");
  function answer(request, revision) {
    const section = new Element("wall-grid");
    section.outerHTML = revision;
    fragments.set(revision, section);
    request.answer(revision);
    return section;
  }

  source.pictures("before-selection");
  assert.equal(parts().length, 1);
  click(toggle);
  assert.ok(active());
  assert.equal(form.hidden, false);
  const stale = answer(parts()[0], "before-selection");
  await flush();
  assert.notEqual(wall.children[0], stale, "in-flight response cannot replace selected grid");
  source.pictures("during-selection");
  assert.equal(parts().length, 1);
  const selected = cardClick(cards[0].link);
  assert.ok(selected.defaultPrevented && selected.stopped);
  assert.deepEqual(checked(), ["10"]);
  assert.equal(cardClick(cards[1].link).defaultPrevented, false);
  cardClick(cards[3].link, {shiftKey: true});
  assert.deepEqual(checked(), ["10", "30", "40"]);
  click(button("clear"));
  assert.deepEqual(checked(), []);
  click(button("all"));
  assert.deepEqual(checked(), ["10", "30", "40"]);
  doc.dispatchEvent(event("keydown", doc, {key: "Escape"}));
  assert.equal(active(), false);
  assert.deepEqual(checked(), []);
  assert.equal(parts().length, 2);
  const reconciled = answer(parts()[1], "after-selection");
  await flush();
  assert.equal(wall.children[0], reconciled);

  cardClick(cards[0].input);
  assert.ok(active());
  assert.deepEqual(checked(), ["10"]);
  assert.equal(button("count").textContent, "1 selected");
  form.dispatchEvent(event("submit", form));
  assert.equal(prompts.at(-1), "Remove 1 pictures?");
  assert.equal(requests.filter((r) => r.url === "/gallery/remove").length, 0);
  confirm = true;
  form.dispatchEvent(event("submit", form));
  const post = requests.at(-1);
  assert.equal(post.url, "/gallery/remove");
  assert.equal(post.options.method, "POST");
  assert.ok(Object.entries(post.options.headers).some(([key, value]) =>
    key.toLowerCase() === "x-csrf-token" && value === csrf));
  assert.deepEqual(post.options.body.values, [["career_id", "1"], ["uid", "10"]]);
  source.pictures("removal");
  assert.equal(parts().length, 2);
  post.answer({ok: true, message: "Removed"});
  await flush();
  assert.equal(active(), false);
  assert.equal(feedback.textContent, "Removed");
  assert.equal(parts().length, 3);
  const committed = answer(parts()[2], "removed");
  await flush();
  assert.equal(wall.children[0], committed);
  console.log("Gallery selection, confirmation, POST and live reconciliation passed.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
