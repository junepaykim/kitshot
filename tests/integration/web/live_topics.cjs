// Drive the shipped visible-view subscription and fallback through the same lifecycle fixture.
"use strict";
const assert = require("node:assert/strict");
const { view, flush, status, part } = require("./live_visibility.js");

(async () => {
  for (const mode of ["status", "pictures", "log", "manager", "sidebar", "settings"]) {
    const fragment = !["sidebar", "settings"].includes(mode);
    const v = view({ topic: fragment ? mode : null, settings: mode === "settings" });
    assert.equal(v.active(), 1);
    const src = v.source();
    assert.equal(src.url, "/events?view=1&mode=" + mode);
    src.event("status", status(1, mode === "status" ? "p0" : "s0"));
    if (fragment && mode !== "status") src.event(mode, { rev: "p0" });
    assert.equal(v.calls(part).length, 0, "initial revision " + mode);
    const unrelated = mode === "manager" ? "pictures" : "manager";
    src.event(unrelated, { rev: "unrelated" });
    assert.equal(v.calls(part).length, 0);
    if (mode === "settings") {
      src.event("status", { ...status(1, "edited"), selection_rev: "new selection" });
      assert.equal(v.selections.at(-1), "new selection");
    }
    v.browser(false);
    assert.equal(v.active(), 0);
    src.event("status", status(2));
    assert.equal(v.state.reloads, 0);
    v.browser(true);
    assert.equal(v.active(), 1);
    v.source().event("status", status(2));
    assert.equal(v.state.reloads, 1);
    v.browser(false);
  }

  const log = view({ topic: "log" });
  const gallery = view({ topic: "pictures" });
  log.source().event("pictures", { rev: "changed" });
  gallery.source().event("pictures", { rev: "changed" });
  gallery.source().event("pictures", { rev: "changed" });
  assert.equal(log.calls(part).length, 0);
  assert.equal(gallery.calls(part).length, 1);
  const card = gallery.card("changed");
  gallery.calls(part)[0].answer("changed");
  await flush();
  gallery.source().event("pictures", { rev: "changed" });
  assert.deepEqual(gallery.box.children, [card]);
  assert.equal(gallery.calls(part).length, 1);
  log.browser(false);
  assert.equal(gallery.active(), 1);

  const v = view({ sse: false, topic: "log" });
  const url = "/events?view=1&mode=log&once=1";
  v.calls(url)[0].answer({ status: status(), log: { rev: "p0" }, pictures: { rev: "other" } });
  await flush();
  assert.equal(v.calls(part).length, 0);
  v.clock.advance(3000);
  v.calls(url)[1].answer({ status: status(), log: { rev: "after-render" } });
  await flush();
  assert.equal(v.calls(part).length, 1);
  v.browser(false);
  assert.deepEqual(v.clock.delays(), []);
})().catch((error) => { console.error(error); process.exitCode = 1; });
