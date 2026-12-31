// Drive the shipped visible-view subscription and fallback through the same lifecycle fixture.
"use strict";
const assert = require("node:assert/strict");
const { view, flush, status, part } = require("./live_visibility.js");

(async () => {
  for (const mode of ["status", "pictures", "log", "manager", "club", "sidebar", "settings"]) {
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

  const club = view({ topic: "club" });
  const clubPath = "/club?tab=all&sort=name";
  club.box.dataset.refresh = clubPath;
  club.source().event("club", { rev: "changed" });
  assert.equal(club.calls(clubPath).length, 1);
  assert.equal(club.calls(clubPath)[0].options.headers.Accept, "application/json");
  club.browser(false);

  const log = view({ topic: "log" });
  const gallery = view({ topic: "pictures" });
  log.source().event("pictures", { rev: "changed" });
  gallery.source().event("pictures", { rev: "changed" });
  gallery.source().event("pictures", { rev: "changed" });
  assert.equal(log.calls(part).length, 0);
  assert.equal(gallery.calls(part).length, 1);
  assert.equal(gallery.calls(part)[0].options.headers.Accept, "text/html");
  const card = gallery.card("changed");
  gallery.calls(part)[0].answer("changed");
  await flush();
  gallery.source().event("pictures", { rev: "changed" });
  assert.deepEqual(gallery.box.children, [card]);
  assert.equal(gallery.calls(part).length, 1);
  log.browser(false);
  assert.equal(gallery.active(), 1);

  // No second event is needed for either transport or response-body failures.
  for (const failure of ["http", "connection", "body"]) {
    const retrying = view();
    const next = retrying.card("recovered");
    retrying.source().event("pictures", { rev: "changed" });
    const first = retrying.calls(part)[0];
    if (failure === "http") first.fail(503);
    else if (failure === "connection") first.reject(new Error("disconnected"));
    else first.interrupted();
    await flush();
    retrying.clock.advance(999);
    assert.equal(retrying.calls(part).length, 1);
    retrying.clock.advance(1);
    assert.equal(retrying.calls(part).length, 2);
    retrying.calls(part)[1].answer("recovered");
    await flush();
    assert.deepEqual(retrying.box.children, [next]);
    assert.equal(retrying.feedback.hidden, true);
    assert.equal(retrying.state.sources.length, 1);
  }

  const bounded = view();
  const latest = bounded.card("latest");
  bounded.source().event("pictures", { rev: "latest" });
  for (const [index, delay] of [1000, 2000, 4000].entries()) {
    bounded.calls(part)[index].fail(503);
    await flush();
    bounded.source().event("pictures", { rev: "latest" });
    bounded.clock.advance(delay - 1);
    assert.equal(bounded.calls(part).length, index + 1);
    bounded.clock.advance(1);
    assert.equal(bounded.calls(part).length, index + 2);
  }
  bounded.calls(part)[3].fail(503);
  await flush();
  assert.equal(bounded.feedback.hidden, false);
  bounded.source().event("pictures", { rev: "latest" });
  bounded.clock.advance(65000);
  assert.equal(bounded.calls(part).length, 4);
  assert.equal(bounded.feedback.hidden, false);
  bounded.retry.fire("click");
  bounded.retry.fire("click");
  assert.equal(bounded.calls(part).length, 5);
  assert.equal(bounded.feedback.hidden, false);
  bounded.calls(part)[4].answer("latest");
  await flush();
  assert.deepEqual(bounded.box.children, [latest]);
  assert.equal(bounded.feedback.hidden, true);

  const coalesced = view();
  const current = coalesced.card("current");
  coalesced.source().event("pictures", { rev: "old" });
  coalesced.calls(part)[0].fail(503);
  await flush();
  coalesced.source().event("pictures", { rev: "new" });
  coalesced.document.fire("live:refresh");
  coalesced.source().event("pictures", { rev: "newest" });
  coalesced.clock.advance(1000);
  assert.equal(coalesced.calls(part).length, 2);
  coalesced.calls(part)[1].answer("current");
  await flush();
  assert.deepEqual(coalesced.box.children, []);
  assert.equal(coalesced.calls(part).length, 3);
  coalesced.calls(part)[2].answer("current");
  await flush();
  assert.deepEqual(coalesced.box.children, [current]);
  coalesced.source().event("pictures", { rev: "newest" });
  assert.equal(coalesced.calls(part).length, 3);

  const followup = view();
  followup.card("first");
  const second = followup.card("second");
  let merged = 0;
  followup.document.addEventListener("live:after", () => {
    if (++merged === 1) followup.document.fire("live:refresh");
  });
  followup.source().event("pictures", { rev: "first" });
  followup.calls(part)[0].answer("first");
  await flush();
  assert.equal(followup.calls(part).length, 2);
  followup.calls(part)[1].answer("second");
  await flush();
  assert.deepEqual(followup.box.children, [second]);

  // Selection and hide each cancel both a retry timer and an obsolete in-flight read.
  for (const cancel of ["selection", "hide"]) {
    const page = view();
    const stale = page.card("stale"), fresh = page.card("fresh");
    const enter = () => cancel === "selection" ? page.select(true) : page.native(false);
    const exit = () => cancel === "selection" ? page.select(false) : page.native(true);
    page.source().event("pictures", { rev: "old" });
    page.calls(part)[0].fail(503);
    await flush();
    enter();
    page.clock.advance(7000);
    assert.equal(page.calls(part).length, 1);
    exit();
    page.source().event("pictures", { rev: "old" });
    const late = page.calls(part)[1];
    enter();
    assert.equal(late.options.signal.aborted, true);
    late.answer("stale");
    await flush();
    assert.ok(!page.box.children.includes(stale));
    exit();
    page.source().event("pictures", { rev: "latest" });
    // Selection exit forces a read before the new event; that read may be superseded.
    page.calls(part)[2].answer("fresh");
    await flush();
    assert.equal(page.calls(part).length, cancel === "selection" ? 4 : 3);
    if (cancel === "selection") {
      assert.deepEqual(page.box.children, []);
      page.calls(part)[3].answer("fresh");
      await flush();
    }
    assert.deepEqual(page.box.children, [fresh]);
    assert.equal(page.feedback.hidden, true);
  }

  const permanent = view();
  permanent.source().event("pictures", { rev: "permanent" });
  permanent.calls(part)[0].fail(403);
  await flush();
  permanent.clock.advance(65000);
  permanent.source().event("pictures", { rev: "permanent" });
  assert.equal(permanent.calls(part).length, 1);
  assert.equal(permanent.feedback.hidden, false);
  permanent.retry.fire("click");
  permanent.calls(part)[1].answer("irrelevant", { "X-View-Career": "2" });
  await flush();
  assert.equal(permanent.state.reloads, 1);
  assert.equal(permanent.feedback.hidden, true);
  assert.deepEqual(permanent.box.children, []);

  const switched = view();
  switched.source().event("pictures", { rev: "old-career" });
  switched.calls(part)[0].fail(503);
  await flush();
  switched.source().event("status", status(2));
  switched.clock.advance(7000);
  assert.equal(switched.state.reloads, 1);
  assert.equal(switched.calls(part).length, 1);
  assert.equal(switched.feedback.hidden, true);

  const replacement = view();
  replacement.source().event("pictures", { rev: "blocked" });
  replacement.calls(part)[0].fail(404);
  await flush();
  assert.equal(replacement.feedback.hidden, false);
  replacement.source().event("pictures", { rev: "replacement" });
  assert.equal(replacement.feedback.hidden, true);
  assert.equal(replacement.calls(part).length, 2);
  replacement.card("replacement");
  replacement.calls(part)[1].answer("replacement");
  await flush();
  assert.equal(replacement.feedback.hidden, true);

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
