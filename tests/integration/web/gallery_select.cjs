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
    this.style = {};
    this.childNodes = [];
    this.offsetWidth = 100;
    this.offsetHeight = 100;
    const classes = new Set();
    this.classList = {
      add: (name) => classes.add(name),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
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
  setPointerCapture() {}
  replaceChildren() { this.childNodes = []; }
  append(node) { this.childNodes.push(node); }
  getBoundingClientRect() { return this.rect; }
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
  const undo = new Element("gallery-undo");
  undo.nodes.set("[data-gallery-undo]", new Element());
  undo.nodes.set("[data-gallery-dismiss]", new Element());
  const lightbox = new Element("lightbox");
  for (const name of [".lb-stage", ".lb-img", ".lb-caption", "[data-lb-reset]", "[data-lb-close]"])
    lightbox.nodes.set(name, new Element());
  lightbox.showModal = () => { lightbox.open = true; };
  const saved = new Map();
  const timers = new Map();
  let nextTimer = 0, animation, now = 1000;
  const requests = [], fragments = new Map(), prompts = [];
  const csrf = "synthetic-csrf";
  const names = new Map([["wall", wall], ["gallery-remove", form], ["gallery-select", toggle],
    ["gallery-feedback", feedback], ["gallery-undo", undo], ["lightbox", lightbox]]);
  doc.getElementById = (id) => names.get(id);
  doc.documentElement = {lang: "en"};
  doc.body = new Element();
  doc.body.dataset.viewCareer = "1";
  doc.createElement = () => new Element();
  doc.createTextNode = (words) => words;
  win.scrollX = win.scrollY = 0;
  win.innerHeight = 500;
  win.scrollBy = (_, y) => { win.scrollY += y; };
  doc.nodes.set("[data-refresh]", wall);
  wall.dataset = {topic: "pictures", refresh: "/gallery/part", rev: "initial"};
  form.setAttribute("action", "/gallery/remove");
  form.nodes.set('input[name="csrf_token"]', {value: csrf});
  for (const selector of [".gallery-bulk-controls", "[data-gallery-all]", "[data-gallery-clear]",
    "[data-gallery-cancel]", "[data-gallery-remove]", "[data-gallery-redraw]", "[data-gallery-face]", "[data-gallery-count]"]) {
    form.nodes.set(selector, new Element());
  }
  form.querySelector("[data-gallery-redraw]").setAttribute("formaction", "/gallery/new-picture");
  form.querySelector("[data-gallery-face]").setAttribute("formaction", "/gallery/new-face");
  function card(uid, custom = false) {
    const card = new Element(), link = new Element(), input = new Element();
    link.nodes.set(".thumb-card", card);
    input.nodes.set(".thumb-card", card);
    link.nodes.set("#wall-grid", wall);
    link.nodes.set("a[data-lightbox]", link);
    link.nodes.set(".gallery-selecting .thumb-card:has(.gallery-tick)", custom ? null : card);
    card.nodes.set("a[data-lightbox]", link);
    link.dataset.lightbox = "wall";
    link.href = "/pictures/" + uid;
    const left = Number(uid) * 10;
    card.rect = {left, right: left + 90, top: 100, bottom: 200};
    input.value = uid;
    input.checked = false;
    if (!custom) card.nodes.set(".gallery-tick", input);
    else card.dataset.galleryCustomUid = uid;
    return {card, link, input};
  }
  const cards = [card("10"), card("20", true), card("30"), card("40")];
  const ticks = cards.filter((c) => c.card.querySelector(".gallery-tick")).map((c) => c.input);
  wall.querySelectorAll = (selector) => {
    if (selector === ".gallery-tick") return ticks;
    if (selector === "[data-gallery-custom-uid]") return cards.filter((c) => c.card.dataset.galleryCustomUid).map((c) => c.card);
    return [];
  };
  doc.querySelectorAll = (selector) => selector === "a[data-lightbox]" ? cards.map((c) => c.link) : [];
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
    "gallery.selected_elsewhere": "{count} selected ({off_page} elsewhere)",
    "gallery.remove_confirm": "Remove {count} pictures?",
  })});
  class Form {
    constructor(owner) {
      assert.equal(owner, form);
      this.values = [["career_id", "1"], ...ticks.filter((t) => t.checked && !t.disabled)
        .map((t) => ["uid", t.value])];
    }
    [Symbol.iterator]() { return this.values[Symbol.iterator](); }
  }
  const context = vm.createContext({
    document: doc, window: win, EventSource: Source, AbortController, FormData: Form,
    CSS: {escape: String}, CustomEvent: class { constructor(type) { this.type = type; } },
    URLSearchParams, Date: class extends Date { static now() { return now; } },
    sessionStorage: {
      getItem: (key) => saved.get(key) || null,
      setItem: (key, value) => saved.set(key, value),
      removeItem: (key) => saved.delete(key),
    },
    setTimeout(fn, ms) { timers.set(++nextTimer, {fn, ms}); return nextTimer; },
    clearTimeout(id) { timers.delete(id); },
    requestAnimationFrame(fn) { animation = fn; return 1; }, cancelAnimationFrame() { animation = null; },
    setInterval() {}, clearInterval() {}, localTimes() {},
    fetch(url, options) {
      return new Promise((resolve, reject) => requests.push({
        url, options, answer: (body, status = 200) =>
          resolve({ok: status < 400, status, text: async () => body, json: async () => body}),
        reject,
      }));
    },
  });
  // Only the clocks require additional DOM nodes, and the document returns none.
  for (const name of ["app-core.js", "app-live.js", "app-gallery.js", "app-lightbox.js"]) {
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
  assert.deepEqual([...post.options.body], [["career_id", "1"], ["uid", "10"]]);
  source.pictures("removal");
  assert.equal(parts().length, 2);
  post.answer({ok: true, message: "Removed", undo_token: "synthetic-undo"});
  await flush();
  assert.equal(active(), false);
  assert.equal(feedback.textContent, "Removed");
  assert.equal(parts().length, 3);
  const committed = answer(parts()[2], "removed");
  await flush();
  assert.equal(wall.children[0], committed);
  assert.equal(undo.hidden, false);
  assert.ok([...timers.values()].some((timer) => timer.ms === 45000));
  click(undo.querySelector("[data-gallery-undo]"));
  const restore = requests.at(-1);
  assert.equal(restore.url, "/gallery/undo");
  assert.equal(restore.options.body.get("undo_token"), "synthetic-undo");
  assert.equal(restore.options.headers["X-CSRF-Token"], csrf);
  const originalTimer = [...timers.values()].find((timer) => timer.ms === 45000);
  now += 10000;
  restore.reject(new Error("network error"));
  await flush();
  assert.equal(undo.hidden, false);
  assert.equal(undo.querySelector("[data-gallery-undo]").disabled, false);
  click(undo.querySelector("[data-gallery-undo]"));
  assert.equal(requests.at(-1).options.body.get("undo_token"), "synthetic-undo");
  requests.at(-1).answer({ok: false, error: "Folder missing", retryable: true}, 409);
  await flush();
  assert.equal(feedback.textContent, "Folder missing");
  assert.equal(undo.hidden, false);
  assert.deepEqual([...timers.values()].filter((timer) => timer.ms === 45000), [originalTimer]);
  click(undo.querySelector("[data-gallery-undo]"));
  assert.equal(requests.at(-1).options.body.get("undo_token"), "synthetic-undo");
  requests.at(-1).answer({ok: true, message: "Restored"});
  await flush();
  assert.equal(undo.hidden, true);
  answer(parts().at(-1), "restored");
  await flush();

  // Start a rubber-band outside selection mode and cross a custom card.
  wall.dispatchEvent(event("pointerdown", cards[0].link, {
    button: 0, pointerId: 7, pointerType: "mouse", clientX: 95, clientY: 90,
  }));
  doc.dispatchEvent(event("pointermove", cards[2].link, {
    pointerId: 7, clientX: 395, clientY: 205,
  }));
  assert.ok(active());
  assert.deepEqual(checked(), ["10", "30"]);
  const beforeDragUpdate = parts().length;
  source.pictures("during-drag");
  assert.equal(parts().length, beforeDragUpdate);
  doc.dispatchEvent(event("pointerup", cards[2].link, {pointerId: 7}));
  assert.ok(cardClick(cards[2].link).defaultPrevented);
  assert.deepEqual(checked(), ["10", "30"]);
  // Edge scrolling keeps the drag live; Escape cancels it without leaving selection mode.
  wall.dispatchEvent(event("pointerdown", cards[0].link, {
    button: 0, pointerId: 8, pointerType: "mouse", clientX: 95, clientY: 90,
  }));
  doc.dispatchEvent(event("pointermove", cards[3].link, {
    pointerId: 8, clientX: 495, clientY: 490,
  }));
  animation();
  assert.ok(win.scrollY > 0);
  doc.dispatchEvent(event("keydown", doc, {key: "Escape"}));
  assert.ok(active());
  assert.deepEqual(checked(), ["10", "30"]);
  win.scrollY = 0;
  doc.dispatchEvent(event("keydown", doc, {key: "a", ctrlKey: true}));
  assert.deepEqual(checked(), ["10", "30", "40"]);
  click(button("clear"));
  doc.dispatchEvent(event("keydown", doc, {key: "a", metaKey: true}));
  assert.deepEqual(checked(), ["10", "30", "40"]);
  wall.dispatchEvent(event("pointerdown", cards[0].link, {
    button: 0, pointerId: 9, pointerType: "mouse", clientX: 100, clientY: 100,
  }));
  doc.dispatchEvent(event("pointerup", cards[0].link, {pointerId: 9}));
  cardClick(cards[0].link, {detail: 1, button: 0});
  cardClick(cards[0].link, {detail: 2, button: 0});
  doc.dispatchEvent(event("dblclick", cards[0].link, {button: 0}));
  assert.equal(lightbox.open, true);
  assert.deepEqual(checked(), ["10", "30", "40"]);
  lightbox.open = false;

  // A new page shares the stored UIDs but has a different set of checkboxes.
  ticks.splice(0, 2);
  const stored = JSON.parse(saved.get("kitshot.gallery.picks"));
  assert.deepEqual(stored.uids.sort(), ["10", "30", "40"]);
  // A previously selected portrait has become custom on the new page.
  stored.uids.push("20");
  saved.set("kitshot.gallery.picks", JSON.stringify(stored));
  const rerun = () => vm.runInContext(fs.readFileSync("src/kitshot/web/static/app-gallery.js", "utf8"), context);
  // The same fixture can exercise initialization without dispatching duplicate listeners.
  for (const element of [wall, form, toggle, doc, win, ...form.nodes.values(), ...undo.nodes.values()]) {
    if (element.listeners) element.listeners.clear();
  }
  rerun();
  assert.equal(button("count").textContent, "3 selected (2 elsewhere)");
  form.dispatchEvent(event("submit", form, {submitter: button("redraw")}));
  const redraw = requests.at(-1);
  assert.equal(redraw.url, "/gallery/new-picture");
  assert.deepEqual(redraw.options.body.getAll("uid").sort(), ["10", "30", "40"]);
  redraw.answer({ok: true, message: "Queued redraw"});
  await flush();
  assert.equal(feedback.textContent, "Queued redraw");
  click(toggle);
  click(button("all"));
  form.dispatchEvent(event("submit", form, {submitter: button("face")}));
  const face = requests.at(-1);
  assert.equal(face.url, "/gallery/new-face");
  face.answer({ok: true, message: "Queued face"});
  await flush();
  assert.equal(feedback.textContent, "Queued face");
  click(toggle);
  click(button("all"));
  form.dispatchEvent(event("submit", form));
  requests.at(-1).answer({ok: true, message: "Removed again", undo_token: "another-undo"});
  await flush();
  // Redraw and New face leave a prior removal token available.
  for (const name of ["redraw", "face"]) {
    click(toggle);
    click(button("all"));
    form.dispatchEvent(event("submit", form, {submitter: button(name)}));
    requests.at(-1).answer({ok: true, message: "Queued"});
    await flush();
    assert.equal(undo.hidden, false);
  }
  click(undo.querySelector("[data-gallery-undo]"));
  requests.at(-1).answer({ok: false, error: "Invalid undo"}, 409);
  await flush();
  assert.equal(undo.hidden, true);
  assert.equal(feedback.textContent, "Invalid undo");
  const beforeInvalidClick = requests.length;
  click(undo.querySelector("[data-gallery-undo]"));
  assert.equal(requests.length, beforeInvalidClick);

  click(toggle);
  click(button("all"));
  form.dispatchEvent(event("submit", form));
  requests.at(-1).answer({ok: true, message: "Removed for expiry", undo_token: "expiry-undo"});
  await flush();
  const expiry = [...timers.values()].find((timer) => timer.ms === 45000);
  assert.ok(expiry && !undo.hidden);
  now += 44000;
  click(undo.querySelector("[data-gallery-undo]"));
  const late = requests.at(-1);
  now += 1000;
  late.reject(new Error("late network failure"));
  await flush();
  assert.equal(undo.hidden, true, "deadline still applies if the timer has not fired");
  expiry.fn();
  assert.equal(undo.hidden, true);
  const beforeExpiredClick = requests.length;
  click(undo.querySelector("[data-gallery-undo]"));
  assert.equal(requests.length, beforeExpiredClick);
  click(toggle);
  click(button("all"));
  assert.ok(saved.has("kitshot.gallery.picks"));
  // A cross-page selection with more than 1000 distinct IDs is one form field.
  const large = ["40", ...Array.from({length: 1000}, (_, i) => String(2000 + i))];
  saved.set("kitshot.gallery.picks", JSON.stringify({career: "1", uids: large}));
  for (const element of [wall, form, toggle, doc, win, ...form.nodes.values(), ...undo.nodes.values()]) {
    if (element.listeners) element.listeners.clear();
  }
  rerun();
  form.dispatchEvent(event("submit", form, {submitter: button("redraw")}));
  const largePost = requests.at(-1);
  assert.equal(largePost.url, "/gallery/new-picture");
  assert.deepEqual(largePost.options.body.getAll("uid"), []);
  assert.deepEqual(largePost.options.body.getAll("uids"), [large.join(",")]);
  assert.equal(largePost.options.headers["X-CSRF-Token"], csrf);
  largePost.answer({ok: true, message: "Queued large batch"});
  await flush();
  assert.equal(feedback.textContent, "Queued large batch");
  click(toggle);
  click(button("all"));
  assert.ok(saved.has("kitshot.gallery.picks"));
  doc.body.dataset.viewCareer = "2";
  rerun();
  assert.equal(saved.has("kitshot.gallery.picks"), false);
  assert.deepEqual(checked(), []);
  console.log("Gallery selection, drag, cross-page picks, queue, undo and live reconciliation passed.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
