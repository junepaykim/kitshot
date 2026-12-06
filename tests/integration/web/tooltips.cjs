// Exercise the shipped tooltip listeners with the browser's capture, bubble and default actions.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const listeners = {};
const document = {
  documentElement: { clientWidth: 640 },
  body: { appendChild(el) { document.tip = el; } },
  createElement: (tag) => element(tag),
  getElementById: () => null,
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener(type, handler, capture = false) {
    (listeners[type] ||= []).push({ handler, capture });
  },
};
const window = { innerHeight: 480, addEventListener() {} };
vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), { document, window, setInterval() {} });

function element(tag, parent = null) {
  return {
    tag, parent, style: {}, dataset: {}, attributes: {},
    matches(selector) {
      if (selector === ".info") return this.className === "info";
      if (selector === "span.info") return tag === "span" && this.className === "info";
      if (selector === "[data-tip]") return this.dataset.tip !== undefined;
      return selector === tag;
    },
    closest(selector) {
      if (selector.split(", ").some((s) => this.matches(s))) return this;
      return parent && parent.closest(selector);
    },
    contains(node) {
      for (let el = node; el; el = el.parent) if (el === this) return true;
      return false;
    },
    setAttribute(key, value) { this.attributes[key] = value; },
    getAttribute(key) { return this.attributes[key] ?? null; },
    removeAttribute(key) { delete this.attributes[key]; },
    getBoundingClientRect: () => ({ left: 20, top: 10, bottom: 34, width: 24, height: 24 }),
    click() { return dispatch("click", this); },
  };
}

const option = element("span");
const label = element("label", option);
const radio = element("input", label);
radio.checked = false;
const info = element("button", option);
const svg = element("svg", info);
info.className = "info";
info.querySelector = () => ({ cloneNode: () => ({ childNodes: ["Stylized tooltip"] }) });
const term = element("span");
term.dataset.tip = "Term definition";
const tip = document.tip;
tip.replaceChildren = (...nodes) => { tip.textContent = nodes.join(""); };
assert.equal(tip.getAttribute("role"), "tooltip");
assert.ok(tip.id);
assert.equal(tip.hidden, true);

let optionClicks = 0;
function dispatch(type, target, extra = {}) {
  const event = {
    target, ...extra, defaultPrevented: false, stopped: false,
    preventDefault() { this.defaultPrevented = true; },
    stopPropagation() { this.stopped = true; },
  };
  if (type === "focusin") document.activeElement = target;
  if (type === "focusout") document.activeElement = event.relatedTarget;
  for (const item of listeners[type] || []) if (item.capture) item.handler(event);
  if (!event.stopped) {
    if (type === "click" && option === target.closest("span")) optionClicks++;
    for (const item of listeners[type] || []) if (!item.capture) item.handler(event);
  }
  if (type === "click" && !event.defaultPrevented) {
    if (target.closest("label") === label) radio.checked = true;
    const details = target.closest("summary")?.parent;
    if (details?.matches("details")) details.open = !details.open;
  }
  return event;
}

// Group chips in a disclosure's summary leave the click to the disclosure.
const details = element("details");
details.open = false;
const summary = element("summary", details);
const chip = element("span", summary);
chip.dataset.tip = "Group details";
dispatch("mouseover", chip);
assert.equal(tip.hidden, false);
const disclosureClick = chip.click();
assert.equal(disclosureClick.defaultPrevented, false);
assert.equal(disclosureClick.stopped, false);
assert.equal(details.open, true);

dispatch("mouseover", svg);
assert.equal(tip.hidden, false);
assert.equal(tip.textContent, "Stylized tooltip");
assert.equal(info.getAttribute("aria-describedby"), tip.id);
dispatch("mouseout", svg, { relatedTarget: info });
assert.equal(tip.hidden, false);  // crossing the glyph stays on the same trigger
dispatch("mouseout", info);
assert.equal(tip.hidden, true);
assert.equal(info.getAttribute("aria-describedby"), null);

term.setAttribute("aria-describedby", "existing-help");
dispatch("focusin", term);
assert.equal(term.getAttribute("aria-describedby"), "existing-help " + tip.id);
assert.equal(tip.textContent, "Term definition");
dispatch("focusout", term, { relatedTarget: info });
assert.equal(tip.hidden, true);
assert.equal(term.getAttribute("aria-describedby"), "existing-help");
let drawerEscapes = 0;
document.addEventListener("keydown", (event) => { if (event.key === "Escape") drawerEscapes++; });
function checkEscape(consumed) {
  assert.equal(tip.hidden, false);
  const previous = drawerEscapes;
  const event = dispatch("keydown", document.activeElement, { key: "Escape" });
  assert.equal(event.defaultPrevented, consumed);
  assert.equal(event.stopped, consumed);
  assert.equal(tip.hidden, true);
  assert.equal(drawerEscapes, consumed ? previous : previous + 1);
}

dispatch("focusin", info);
checkEscape(true);
assert.equal(info.getAttribute("aria-describedby"), null);
dispatch("focusin", element("button", term));
checkEscape(true);  // focus inside the trigger

dispatch("focusin", element("button"));  // focus stays in the drawer
dispatch("mouseover", term);
checkEscape(false);
term.click();  // pinned, with focus still in the drawer
checkEscape(true);

// A tap can synthesize hover and move focus before delivering a single click.
// The first click keeps that tip open; the second dismisses it even while focused.
for (const pointerType of ["mouse", "touch"]) {
  dispatch("mouseover", svg);
  dispatch("focusin", info);
  const first = dispatch("click", svg, { pointerType });
  assert.equal(first.defaultPrevented, true);
  dispatch("mouseout", svg);
  assert.equal(tip.hidden, false);
  dispatch("click", svg, { pointerType });
  assert.equal(tip.hidden, true);
  assert.equal(info.getAttribute("aria-describedby"), null);
  assert.equal(radio.checked, false);
  assert.equal(optionClicks, 0);
}

// Existing inline icons can be nested in labels. Keyboard activation and touch
// must consume the event there too. Clicking the actual label still selects it.
const inline = element("span", label);
inline.className = "info";
inline.querySelector = info.querySelector;
dispatch("focusin", inline);
dispatch("keydown", inline, { key: " " });
assert.equal(tip.hidden, false);
dispatch("click", inline, { pointerType: "touch" });
assert.equal(tip.hidden, true);
assert.equal(radio.checked, false);
label.click();
assert.equal(radio.checked, true);
assert.equal(optionClicks, 1);
