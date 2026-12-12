// Deterministic source ownership and interaction checks for the actual Review and lightbox
// scripts. The default command exercises both arms; --print-prototype exports the candidate.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const staticDir = path.join(__dirname, "../../../src/kitshot/web/static");
const original = fs.readFileSync(path.join(staticDir, "app-ui.js"), "utf8");
function prototype(source) {
  source = source.replaceAll("\r\n", "\n");
  // Rebuild the measured experimental arm from the shipping script. Stop if its
  // ownership code changes, so the experiment cannot silently test an obsolete patch.
  function change(old, replacement) {
    assert.equal(source.split(old).length, 2, "Source changed; inspect the comparison experiment");
    source = source.replace(old, replacement);
  }
  change('dialog.querySelectorAll("img[data-src]")', 'dialog.querySelectorAll("img[data-src]:not([src])")');
  change('      img.removeAttribute("data-src");\n', '');
  change("// A player's pin", `// Native close events do not bubble. A queued close may arrive after an immediate reopen.
document.addEventListener("close", (e) => {
  const dialog = e.target;
  if (dialog.matches?.("dialog.compare") && !dialog.open) {
    dialog.querySelectorAll("img[data-src][src]").forEach((img) => img.removeAttribute("src"));
  }
}, true);

// A player's pin`);
  return source;
}
const mode = process.argv[2];
if (mode === "--print-prototype") {
  process.stdout.write(prototype(original));
  return;
}
const release = mode === "--release-on-close";
if (mode && !release) throw Error("Expected --print-prototype or --release-on-close");
const tasks = [], assigned = [], modals = [];
let document;

class Element {
  constructor(...selectors) {
    this.selectors = new Set(selectors);
    this.dataset = {};
    this.attrs = new Map();
    this.listeners = new Map();
    this.childNodes = [];
    this.isConnected = true;
    this.style = { setProperty() {} };
    this.classList = { toggle() {}, add() {}, remove() {}, contains() { return false; } };
  }
  matches(selector) { return this.selectors.has(selector); }
  closest(selector) { return this.matches(selector) ? this : this.parent?.closest(selector) || null; }
  getAttribute(k) { return this.attrs.get(k) ?? null; }
  setAttribute(k, v) { this.attrs.set(k, v); }
  removeAttribute(k) { this.attrs.delete(k); if (k === "data-src") delete this.dataset.src; }
  get src() { return this.getAttribute("src"); }
  set src(value) { this.setAttribute("src", value); assigned.push({ node: this, url: value }); }
  append(...nodes) { for (const node of nodes) { this.childNodes.push(node); node.parent = this; } }
  appendChild(node) { this.append(node); }
  replaceChildren(...nodes) { this.childNodes = []; this.append(...nodes); }
  querySelectorAll(selector) {
    return this.childNodes.flatMap((node) => [...(node.matches(selector) ? [node] : []), ...node.querySelectorAll(selector)]);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  addEventListener(type, fn, capture) {
    const list = this.listeners.get(type) || [];
    list.push({ fn, capture: capture === true });
    this.listeners.set(type, list);
  }
  focus() { document.activeElement = this; }
  showModal() {
    assert.ok(!this.open);
    this.opener = document.activeElement;
    this.open = true;
    modals.push(this);
    this.focus();
  }
  close() {
    assert.equal(modals.pop(), this);
    this.open = false;
    this.opener.focus();
    tasks.push(() => send(this, "close", {}, false)); // native close is queued and non-bubbling
  }
}

function send(target, type, data = {}, bubbles = true) {
  const event = { target, button: 0, ...data, preventDefault() { this.defaultPrevented = true; },
    stopPropagation() { this.stopped = true; } };
  const trail = [];
  for (let at = target; at; at = at.parent) trail.push(at);
  function invoke(node, capture) {
    for (const handler of node.listeners.get(type) || []) if (handler.capture === capture) handler.fn(event);
  }
  for (const node of trail.slice().reverse()) { invoke(node, true); if (event.stopped) return event; }
  for (const node of (bubbles ? trail : [target])) { invoke(node, false); if (event.stopped) break; }
  return event;
}
function flush() { while (tasks.length) tasks.shift()(); }
function add(parent, ...selectors) { const node = new Element(...selectors); parent.append(node); return node; }

document = new Element();
document.body = add(document);
document.createElement = () => new Element();
document.createTextNode = (textContent) => Object.assign(new Element(), { textContent });
const byId = new Map();
document.getElementById = (id) => byId.get(id);
const bulk = add(document.body);
byId.set("bulk", bulk);
const bulkButton = add(bulk, "[data-needs-tick]");
const viewer = add(document.body);
byId.set("lightbox", viewer);
const stage = add(viewer, ".lb-stage"), viewedImage = add(stage, ".lb-img");
const caption = add(viewer, ".lb-caption"), innerClose = add(viewer, "[data-lb-close]");
add(viewer, "[data-lb-reset]");
for (const step of [-1, 1]) add(viewer, "[data-lb-step]").dataset.lbStep = String(step);

const names = ["Lee <A> & Co.", '김 "B"', "O’Neil"];
const people = names.map((name, i) => {
  const uid = 700 + i;
  const tick = add(bulk, 'input[name="uid"]');
  const opener = add(bulk, "[data-compare]");
  const group = "compare-" + uid;
  opener.dataset.compare = group;
  const dialog = add(bulk, "dialog.compare");
  byId.set(group, dialog);
  const closer = add(dialog, "[data-close]");
  const thumbs = [], images = [], links = [];
  const labels = [...(i === 1 ? [] : ["현재 사진"]), "후보 1", "후보 2", "후보 3"];
  const reasons = labels.map((label, n) => n ? label + " · missing contrast" : label);
  for (const [index, label] of labels.entries()) {
    const url = "/fixture/" + uid + "/" + index;
    const thumbnail = add(bulk, "a[data-lightbox]");
    thumbnail.dataset.lightbox = "review-" + uid;
    thumbnail.href = url;
    const thumb = add(thumbnail, "img");
    thumb.setAttribute("src", url + "?size=192");
    thumbs.push(thumb);

    const link = add(dialog, "a[data-lightbox]");
    Object.assign(link.dataset, { lightbox: group, caption: name + " · " + label, player: "/players/" + uid });
    link.href = url;
    const img = add(link, "img");
    img.alt = label;
    img.setAttribute("data-src", url);
    img.dataset.src = url;
    img.matches = (selector) => {
      if (selector === "img[data-src]") return img.dataset.src !== undefined;
      if (selector === "img[data-src]:not([src])") return img.dataset.src !== undefined && !img.src;
      if (selector === "img[data-src][src]") return img.dataset.src !== undefined && Boolean(img.src);
      return selector === "img";
    };
    const why = add(dialog, "figcaption");
    why.textContent = reasons[index];
    images.push(img);
    links.push(link);
  }
  return { name, uid, tick, opener, dialog, closer, thumbs, images, labels, links, reasons };
});
const context = vm.createContext({ document, window: new Element(), setInterval() {}, text: (s) => s });
vm.runInContext(release ? prototype(original) : original, context, { filename: "app-ui.js" });
vm.runInContext(fs.readFileSync(path.join(staticDir, "app-lightbox.js"), "utf8"), context, { filename: "app-lightbox.js" });

const refs = () => people.flatMap((p) => p.images).filter((img) => img.src).length;
const open = (p) => {
  p.opener.focus();
  assert.ok(send(p.opener, "click").defaultPrevented);
  assert.equal(modals.at(-1), p.dialog);
  assert.deepEqual(p.images.map((img) => img.src), p.links.map((link) => link.href));
  assert.deepEqual(p.images.map((img) => img.alt), p.labels);
  assert.deepEqual(p.dialog.querySelectorAll("figcaption").map((el) => el.textContent), p.reasons);
};
function escape() {
  const top = modals.at(-1);
  if (!send(top, "keydown", { key: "Escape" }).defaultPrevented && !send(top, "cancel").defaultPrevented) top.close();
}
const opened = new Set(), after = [], during = [];
assert.equal(refs(), 0);
assert.equal(assigned.length, 0);
for (const [index, person] of [people[0], people[1], people[2], people[0]].entries()) {
  open(person);
  if (index) {
    const previous = people[(index - 1) % people.length];
    send(previous.images.at(-1), "error");  // another person's delayed load failure
    assert.deepEqual(person.images.map((img) => img.src), person.links.map((link) => link.href));
    assert.equal(modals.at(-1), person.dialog);
  }
  opened.add(person);
  during.push(refs());
  assert.equal(refs(), release ? person.images.length : [...opened].reduce((n, p) => n + p.images.length, 0));
  const first = person.links[0];
  first.focus();
  assert.ok(send(first, "click").defaultPrevented);
  assert.equal(modals.at(-1), viewer);
  assert.equal(viewedImage.src, first.href);
  assert.equal(caption.childNodes[0].textContent, first.dataset.caption);
  assert.equal(caption.childNodes[0].href, "/players/" + person.uid);
  send(viewer, "keydown", { key: "ArrowRight" });
  assert.equal(viewedImage.src, person.links[1].href);
  assert.equal(viewedImage.alt, person.links[1].dataset.caption);
  // A broken nested image still permits both keyboard directions and close.
  send(viewedImage, "error");
  send(viewer, "keydown", { key: "ArrowLeft" });
  if (index % 2) escape(); else send(innerClose, "click");
  flush();
  assert.equal(viewedImage.src, null);
  assert.equal(modals.at(-1), person.dialog);
  assert.equal(document.activeElement, first);
  assert.deepEqual(person.images.map((img) => img.src), person.links.map((link) => link.href));
  if (index === 1) escape();
  else send(index === 2 ? person.dialog : person.closer, "click");
  flush();
  assert.equal(document.activeElement, person.opener);
  assert.equal(modals.length, 0);
  send(person.images.at(-1), "error"); // a delayed response from the closed comparison
  send(viewedImage, "load");
  assert.equal(viewedImage.src, null);
  after.push(refs());
  assert.equal(refs(), release ? 0 : [...opened].reduce((n, p) => n + p.images.length, 0));
}
assert.deepEqual(after, release ? [0, 0, 0, 0] : [4, 7, 11, 11]);
const loads = assigned.filter((req) => people.some((p) => p.images.includes(req.node))).length;
assert.equal(loads, release ? 15 : 11); // assignments; HTTP/cache behavior is measured separately
// Reopen the same person before the browser delivers its old close event.
open(people[0]);
people[0].dialog.close();
open(people[0]);
flush();
assert.deepEqual(people[0].images.map((img) => img.src), people[0].links.map((a) => a.href));
people[0].dialog.close();
flush();
for (const person of people) {
  assert.deepEqual(person.thumbs.map((img) => img.src), person.links.map((a) => a.href + "?size=192"));
}
people[1].tick.checked = true;
send(people[1].tick, "change");
assert.equal(bulkButton.disabled, false);
people[1].tick.checked = false;
send(people[1].tick, "change");
assert.equal(bulkButton.disabled, true);
console.log(JSON.stringify({ release, before: 0, during, after, comparisonSourceAssignments: loads }));
if (!release) {
  require("node:child_process").execFileSync(process.execPath, [__filename, "--release-on-close"], { stdio: "inherit" });
}
