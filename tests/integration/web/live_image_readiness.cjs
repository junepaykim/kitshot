// Run from the repository root: node tests/integration/web/live_image_readiness.cjs
"use strict";
const assert = require("node:assert/strict");
const { view, flush, status, part } = require("./live_visibility.js");
const { workspace } = require("./manager_card_updates.cjs");

function completion() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { resolve, reject, decode() { return promise; } };
}

async function portraits() {
  const v = view({topic: "status"});
  const hooks = [];
  for (const event of ["live:before", "live:after"]) v.document.addEventListener(event, () => hooks.push(event));
  v.box.querySelector = (selector) => selector === ":scope > #now" ? v.box.children[0] : null;
  async function accept(key, pending, portrait = key) {
    const card = v.card(key, pending.decode, portrait);
    card.id = "now";
    v.source().event("status", status(1, key));
    v.calls(part).at(-1).answer(key);
    await flush();
    assert.equal(v.box.children[0], card);
    return card.nodes.get("img[data-live-current]");
  }
  const old = completion(), later = completion(), broken = completion();
  const first = await accept("drawing", old);
  assert.equal(v.sideText.textContent, "sidebar-drawing");
  assert.equal(first.style.opacity, "0");
  const retained = await accept("same-picture-new-label", { decode() { throw Error("duplicate decode"); } }, "drawing");
  assert.equal(retained, first);
  assert.deepEqual(v.clock.delays(), [1000,1500]);
  const next = await accept("finished", later);
  assert.equal(first.style.opacity, "");
  old.resolve(); await flush();
  assert.equal(next.style.opacity, "0");
  assert.equal(v.sideText.textContent, "sidebar-finished");
  v.clock.advance(1499);
  assert.equal(next.style.opacity, "0");
  v.clock.advance(1);
  assert.equal(next.style.opacity, "");
  later.resolve(); await flush();
  const missing = await accept("broken", broken);
  broken.reject(new Error("404")); await flush();
  assert.equal(missing.style.opacity, "");
  assert.deepEqual(v.clock.delays(), [1000]);
  const away = completion(), awayImage = await accept("leaving", away);
  v.window.fire("pagehide");
  assert.equal(awayImage.style.opacity, "");
  assert.deepEqual(v.clock.delays(), []);
  away.resolve(); await flush();
  v.window.fire("pageshow");
  const switching = completion(), oldCareer = await accept("switching", switching);
  v.source().event("status", status(2));
  assert.equal(v.state.reloads, 1);
  assert.equal(oldCareer.style.opacity, "");
  switching.resolve(); await flush();
  assert.deepEqual(hooks, Array.from({ length: 6 }, () => ["live:before", "live:after"]).flat());
}

async function manager() {
  const v = workspace();
  const pending = completion();
  const current = { style: {}, decode: pending.decode };
  const hiddenImage = { loading: "lazy", decode() { throw new Error("hidden history was decoded"); } };
  const field = v.studio.fields.appearance_prompt;
  field.value = "saved Studio edit"; field.send("input");
  v.submit();
  v.posts[0].reply(v.card("pending", "42", "1", {image: current, hiddenImage}));
  await flush();
  assert.equal(v.revision(), "pending");
  assert.equal(v.flash().textContent, "pending");
  assert.equal(v.panels().querySelector("#history").hidden, true);
  assert.equal(hiddenImage.loading, "lazy");
  assert.equal(current.style.opacity, "0");
  v.selectHistory();
  assert.equal(v.panels().querySelector("#history").hidden, false);
  assert.equal(v.panels().querySelector("#history").querySelector("img"), hiddenImage);
  v.submit("unlock");
  assert.equal(v.posts.length, 2);
  v.posts[1].reply(v.card("latest")); await flush();
  pending.resolve(); await flush();
  assert.equal(v.revision(), "latest");
  assert.ok(v.onHistory());
  assert.equal(field.value, "saved Studio edit");
  assert.deepEqual(v.hooks(), [2, 2]);
}

async function cards(topic) {
  const v = view({ topic });
  const sectionId = topic === "status" ? "recent" : "wall-grid";
  const hooks = [];
  v.window.matchMedia = () => ({ matches: true });
  v.box.querySelector = (selector) => selector === ":scope > #" + sectionId ? v.box.children[0] : null;
  for (const ev of ["live:before", "live:after"]) v.document.addEventListener(ev, () => hooks.push(ev));
  function section(rev, ids) {
    const section = v.card(rev);
    section.id = sectionId;
    section.hasAttribute = (attr) => attr === "data-pictures";
    const grid = new section.constructor();
    grid.getBoundingClientRect = () => ({ left: 0, top: 0 });
    section.nodes.set(".thumbs", grid);
    for (const id of ids) {
      const card = new section.constructor({id});
      card.classList = { add() {}, remove() {} };
      card.getBoundingClientRect = () => ({ left: 0, top: 0 });
      card.image = { loading: "lazy", decode() { throw new Error("offscreen thumbnail decoded"); } };
      card.nodes.set("img", card.image);
      card.button = { get isConnected() { return grid.children.includes(card); },
        focus() { v.document.activeElement = this; } };
      grid.insertBefore(card, null);
    }
    grid.contains = (node) => grid.children.some((child) => child.button === node);
    const insert = grid.insertBefore.bind(grid);
    grid.insertBefore = (card, at) => {
      if (card.button === v.document.activeElement) v.document.activeElement = null;
      insert(card, at);
    };
    return grid;
  }
  function event(rev) {
    v.source().event(topic, topic === "status" ? status(1, rev) : {rev});
  }
  const grid = section("first", ["a", "b", "c"]);
  event("first"); v.calls(part)[0].answer("first"); await flush();
  const [a, b, c] = grid.children;
  c.button.focus();
  // This older fetch returns after a newer revision was announced. Only the latest may commit.
  section("superseded", ["wrong"]);
  event("superseded"); event("last");
  v.calls(part)[1].answer("superseded"); await flush();
  assert.deepEqual(grid.children, [a, b, c]);
  const incoming = section("last", ["c", "d", "a"]);
  const added = incoming.children[1];
  v.calls(part)[2].answer("last"); await flush();
  assert.deepEqual(grid.children, [c, added, a]);
  assert.equal(v.document.activeElement, c.button);
  assert.equal(added.image.loading, "lazy");
  assert.equal(v.box.children[0].nodes.get(".thumbs"), grid);
  assert.deepEqual(hooks, ["live:before", "live:after", "live:before", "live:after"]);
}

(async () => {
  await portraits();
  await manager();
  for (const topic of ["status", "pictures"]) await cards(topic);
  console.log("Live image readiness passed for status, gallery, manager, navigation and career switch.");
})().catch((err) => { console.error(err); process.exitCode = 1; });
