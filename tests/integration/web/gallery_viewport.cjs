// Run from the repository root: node tests/integration/web/gallery_viewport.cjs
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const tick = () => new Promise(setImmediate);
const shipped = fs.readFileSync("src/kitshot/web/static/app-live.js", "utf8");

class Node extends EventTarget {
  constructor(id) {
    super();
    this.id = id;
    this.children = [];
    this.dataset = {};
    this.attributes = new Map();
  }
  querySelector(s) {
    if (s.startsWith(":scope > #")) return this.children.find((n) => n.id === s.slice(10));
    if (s === ".thumbs") return this.grid;
    if (s === ".thumb-pic img") return this.image;
    if (s === ".thumb-pic") return this.frame;
    return null;
  }
  querySelectorAll(s) {
    const children = this.children.flatMap((n) => n.querySelectorAll(s));
    return s === "img[data-gallery-src]" && this.dataset.gallerySrc ? [this] : children;
  }
  insertBefore(node, at) {
    node.remove();
    node.parentElement = this;
    this.children.splice(at ? this.children.indexOf(at) : this.children.length, 0, node);
  }
  remove() {
    if (!this.parentElement) return;
    const siblings = this.parentElement.children;
    siblings.splice(siblings.indexOf(this), 1);
    this.parentElement = null;
  }
  contains(child) { return child === this || this.children.some((n) => n.contains(child)); }
  getAttribute(s) { return this.attributes.get(s) ?? null; }
  setAttribute(s, value) { this.attributes.set(s, value); }
  removeAttribute(s) { this.attributes.delete(s); }
  hasAttribute(s) { return s === "data-pictures" && this.id === "wall-grid"; }
  cloneNode() { return this; }
}

function setup({ observer = true } = {}) {
  const doc = new Node(), win = new Node(), wall = new Node("wall");
  const observed = [], assignments = [], requests = [], parts = new Map();
  let scrollTop = 0;
  win.innerWidth = 800; win.innerHeight = 400;
  doc.body = new Node(); doc.body.dataset.viewCareer = "1";
  wall.dataset = {topic: "pictures", refresh: "/gallery/part", rev: "base"};
  doc.querySelector = (s) => ["[data-refresh]", "[data-gallery-viewport]"].includes(s) ? wall : null;
  doc.createRange = () => ({createContextualFragment: (key) => ({children: parts.get(key)})});
  win.matchMedia = () => ({matches: true});
  function card(id, rev) {
    const item = new Node(), frame = new Node(), image = new Node();
    item.dataset.id = id;
    frame.setAttribute("data-caption", rev + " " + id);
    image.setAttribute("alt", rev + " " + id);
    item.insertBefore(frame, null); frame.insertBefore(image, null);
    image.dataset.gallerySrc = "/" + id + "?size=192";
    if (!id.startsWith("custom")) image.dataset.gallerySrcset = "/" + id + "?size=192 1x, /" + id + "?size=384 2x";
    image.loading = "lazy"; image.hidden = true;
    for (const attr of ["src", "srcset"]) Object.defineProperty(image, attr, {
      set(value) { assignments.push([id, attr, value]); },
    });
    image.decode = () => { throw new Error("gallery admission forced decode"); };
    frame.getBoundingClientRect = () => {
      const grid = wall.children[0]?.grid;
      const index = grid?.children.indexOf(item) ?? -1;
      const top = Math.floor(index / 4) * 200 - scrollTop, left = (index % 4) * 200;
      return {top, bottom: top + 200, height: 200, left, right: left + 200};
    };
    item.frame = frame; item.image = image;
    Object.defineProperty(frame, "isConnected", {get: () => wall.contains(frame)});
    frame.focus = () => { doc.activeElement = frame; };
    return item;
  }
  function section(ids, rev) {
    const s = new Node("wall-grid");
    s.outerHTML = rev;
    s.grid = new Node(); s.insertBefore(s.grid, null);
    for (const id of ids) s.grid.insertBefore(card(id, rev), null);
    return s;
  }
  const ids = Array.from({length: 60}, (_, i) => i % 3 === 0 ? "custom-" + i : String(i));
  const initial = section(ids, "base"); wall.insertBefore(initial, null);
  let owner;
  class Source extends EventTarget { constructor() { super(); owner = this; } close() {} }
  win.EventSource = Source;
  class Intersections {
    constructor(cb, options) {
      assert.equal(options.rootMargin, "160px 0px");
      this.callback = cb; this.targets = new Set(); observed.push(this);
    }
    observe(frame) {
      assert.ok(!this.targets.has(frame), "observed the same deferred card twice");
      this.targets.add(frame);
    }
    unobserve(frame) { this.targets.delete(frame); }
    disconnect() { this.targets.clear(); }
    entries(frames) {
      this.callback(frames.map((target) => ({target, isIntersecting: true})), this);
    }
    layout(scrollY, height) {
      scrollTop = scrollY; win.innerHeight = height;
      const grid = wall.querySelector(":scope > #wall-grid")?.grid;
      if (!grid) return;
      const entries = [...this.targets].map((target) => {
        const rowTop = Math.floor(grid.children.indexOf(target.parentElement) / 4) * 200 - scrollY;
        return {target, isIntersecting: rowTop < height + 160 && rowTop + 200 > -160};
      });
      this.callback(entries, this);
    }
  }
  if (observer) win.IntersectionObserver = Intersections;
  vm.runInNewContext(shipped, {
    window: win, document: doc, EventSource: Source, AbortController, CustomEvent,
    CSS: {escape: String}, setInterval() {}, clearInterval() {}, clocks() {}, localTimes() {},
    fetch: () => new Promise((resolve) => requests.push((key) => resolve({ok:true, text: async () => key}))),
  });
  async function merge(ids, rev) {
    const s = ids.length ? section(ids, rev) : null;
    parts.set(rev, s ? [s] : []);
    owner.dispatchEvent(new MessageEvent("pictures", {data: JSON.stringify({rev})}));
    requests.at(-1)(rev); await tick();
  }
  return {doc, win, wall, initial, ids, observed, assignments, merge};
}

(async () => {
  const v = setup(), io = v.observed[0], grid = v.initial.grid;
  const urls = () => v.assignments.filter((a) => a[1] === "src").map((a) => a[0]);
  assert.deepEqual(urls(), v.ids.slice(0, 8)); // visible rows start before the first callback
  assert.equal(io.targets.size, 52);
  io.layout(0, 400);
  assert.deepEqual(urls(), v.ids.slice(0, 12)); // rows 1–2 visible, 3 within 160px
  const first = grid.children[0], kept = grid.children[1];
  assert.equal(first.image.hidden, false);
  assert.equal(first.image.loading, "eager");
  assert.equal(grid.children[12].image.loading, "lazy");
  assert.equal(grid.children[12].image.hidden, true);
  io.layout(0, 600); // resize
  assert.deepEqual(urls(), v.ids.slice(0, 16));
  const removed = grid.children[59].frame;
  kept.frame.focus();
  await v.merge(["fresh", v.ids[1], v.ids[0], ...v.ids.slice(2, 59), "59-v2"], "changed");
  assert.equal(v.wall.children[0], v.initial);
  assert.equal(grid.children[1], kept);
  assert.equal(v.doc.activeElement, kept.frame);
  assert.equal(grid.children[2], first);
  assert.equal(kept.image.getAttribute("alt"), "changed " + v.ids[1]);
  assert.equal(first.frame.getAttribute("data-caption"), "changed " + v.ids[0]);
  assert.equal(grid.children.at(-2).image.getAttribute("alt"), "changed " + v.ids[58]);
  assert.ok(!io.targets.has(removed));
  io.entries([removed]);
  assert.ok(!urls().includes(v.ids[59]));
  io.layout(0, 400);
  assert.ok(urls().includes("fresh") && !urls().includes("59-v2"));
  assert.equal(grid.children.at(-1).image.loading, "lazy");
  for (let pos = 400; pos < 3400; pos += 400) io.layout(pos, 400);
  assert.equal(io.targets.size, 0);
  assert.deepEqual(new Set(urls()), new Set(grid.children.map((c) => c.dataset.id)));
  assert.equal(urls().length, new Set(urls()).size);
  const responsive = v.assignments.filter((a) => a[0] === "1");
  assert.deepEqual(responsive, [["1", "srcset", "/1?size=192 1x, /1?size=384 2x"], ["1", "src", "/1?size=192"]]);
  assert.equal(v.assignments.filter((a) => a[0] === "custom-0").length, 1);
  // A native image error or a late load must not rearm admission.
  kept.image.dispatchEvent(new Event("error")); kept.image.dispatchEvent(new Event("load"));
  const count = v.assignments.length;
  v.doc.dispatchEvent(new Event("live:after")); io.layout(0, 400);
  assert.equal(count, v.assignments.length);
  io.layout(2800, 400);  // simulate navigation before the scroll position is restored
  await v.merge(["filter-result"], "filter");
  const target = grid.children[0].frame;
  v.win.dispatchEvent(new Event("pagehide"));
  assert.equal(io.targets.size, 0);
  io.entries([target]);
  assert.ok(!urls().includes("filter-result"));
  v.win.dispatchEvent(new Event("pageshow"));
  const restored = v.observed.at(-1);
  io.entries([target]); // old observer after restore
  assert.ok(!urls().includes("filter-result"));
  restored.layout(0, 400);
  assert.ok(urls().includes("filter-result"));
  await v.merge([], "empty");
  assert.equal(restored.targets.size, 0);
  assert.equal(v.wall.children.length, 0);
  const fallback = setup({observer: false});
  assert.equal(fallback.assignments.filter((a) => a[1] === "src").length, 60);
  assert.ok(fallback.initial.grid.children.every((c) => !c.image.hidden && c.image.loading === "lazy"));
  console.log("Gallery viewport: 60 mixed cards, scroll/resize, version changes, live merge, focus, disposal and fallback passed.");
})().catch((e) => { console.error(e); process.exitCode = 1; });
