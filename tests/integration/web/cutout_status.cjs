// Run the shipped browser code with fragments from the real settings routes.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const tick = () => new Promise(setImmediate);
const script = ["app-forms.js", "app-settings.js", "app-settings-panels.js"].map(name =>
  fs.readFileSync(path.join(__dirname, "../../../src/kitshot/web/static", name), "utf8")).join("\n");
const { idle, progress, download, panel: qualityHTML } = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const progressElement = /<[a-z][^>]*\sdata-cutout-progress(?=[\s=>])[^>]*>/i;

function node(dataset = {}) {
  const listeners = new Map();
  return {
    dataset, hidden: false, classList: { add() {}, toggle() {} },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    emit(type, fields = {}) {
      const event = { target: this, preventDefault() {}, ...fields };
      for (const fn of listeners.get(type) || []) fn(event);
    },
    querySelectorAll: () => [], querySelector: () => null, closest: () => null,
    contains: () => false, setAttribute() {}, removeAttribute() {},
  };
}

function page(level) {
  const window = node(), document = node(), form = node(), feedback = node();
  const nav = node({ anchors: "{}", panelUrl: "/settings/advanced/panels/", selectionRev: "r0", historyRev: "h0" });
  const location = { hash: level === "basic" ? "" : "#tab-quality" };
  const history = { pushState(_, __, hash) { location.hash = hash; } };
  let background = "cutout", swaps = 0;
  function quality(html) {
    const panel = node({ tabPanel: "quality" }), box = node(), control = node();
    Object.assign(panel, { box, control });
    box.innerHTML = html;
    control.querySelector = (s) => s === '[name="picture.background"]:checked' ? { value: background } : null;
    box.closest = (s) => s === ".portrait-style" ? control : s === "[data-tab-panel]" && level === "advanced" ? panel : null;
    box.querySelector = (s) => s === "[data-cutout-progress]" && progressElement.test(box.innerHTML) ? {} : null;
    panel.replaceWith = fresh => {
      assert.equal(panels[1], panel);
      panels[1] = fresh;
      swaps++;
    };
    return panel;
  }
  const panels = [node({ tabPanel: "cutoffs" }), quality(idle)];
  const links = panels.map((p) => {
    const link = node({ tab: p.dataset.tabPanel });
    link.closest = (s) => s === "[data-tab]" ? link : null;
    return link;
  });
  nav.querySelectorAll = (s) => s === "[data-tab]" ? links : [];
  document.documentElement = node();
  document.body = node({ viewCareer: "1" });
  const submissions = [];
  document.body.append = () => {};
  document.createElement = (tag) => {
    if (tag === "input") return {};
    assert.equal(tag, "form");
    const fields = [];
    return {
      append: field => fields.push(field),
      querySelector: () => fields.find(field => field.name === "next"),
      requestSubmit() { submissions.push({ action: this.action, fields }); },
    };
  };
  class FormData {
    constructor(target, submitter) {
      assert.equal(target, actionForm);
      const token = panels[1].box.innerHTML.match(/name="cutout_download_token" value="([0-9a-f]{64})"/)[1];
      this.fields = [["csrf_token", "csrf"], ["next", "/settings/basic"],
        ["cutout_download_token", token], [submitter.name, submitter.value]];
    }
    [Symbol.iterator]() { return this.fields[Symbol.iterator](); }
  }
  const actionForm = { id: "cutout-action", method: "post", matches: s => s === "form[data-settings-action]" };
  document.getElementById = () => null;
  form.querySelector = () => ({ value: "token" });
  feedback.querySelector = () => node();
  document.querySelector = (s) => s === "[data-cutout-status]" ? panels[1].box
    : s === "[data-tab-pills]" && level === "advanced" ? nav
    : s === "[data-panel-feedback]" ? feedback : null;
  document.querySelectorAll = (s) => s === "[data-tab-panel]" ? panels : s === "form[data-autosave]" ? [form] : [];
  document.createRange = () => ({ createContextualFragment(html) {
    assert.equal(html, qualityHTML);
    assert.match(html, /<section[^>]*data-tab-panel="quality"/);
    const content = html.match(/<div[^>]*\sdata-cutout-status\b[^>]*>([\s\S]*?)<\/div>/)[1];
    return { firstElementChild: quality(content), childElementCount: 1 };
  } });
  let now = 0, sequence = 0, visible = true;
  const timers = new Map(), observers = [], requests = [], panelRequests = [];
  function advance(ms) {
    const end = now + ms;
    for (;;) {
      const next = [...timers.entries()].sort((a,b) => a[1].at-b[1].at)[0];
      if (!next || next[1].at > end) break;
      now = next[1].at;
      timers.delete(next[0]);
      next[1].fn();
    }
    now = end;
  }
  function fetch(url, options) {
    assert.equal(options.cache, "no-store");
    if (url === nav.dataset.panelUrl + "quality") {
      return new Promise(resolve => panelRequests.push(() => resolve({
        ok: true, text: async () => qualityHTML,
        headers: new Map([["X-Settings-Career","1"], ["X-Settings-History","h0"], ["X-Settings-Revision","r1"]]),
      })));
    }
    assert.equal(url, "/settings/cutout/status");
    return new Promise((resolve, reject) => requests.push({
      signal: options.signal, fail: reject,
      reply(html) { resolve({ ok: true, text: async () => html }); },
      delayedBody() {
        let finish;
        const body = new Promise(done => { finish = done; });
        resolve({ ok: true, text: () => body });
        return finish;
      },
      rejectHTTP() { resolve({ ok: false }); },
    }));
  }
  vm.runInNewContext(script, { window, document, location, history, AbortController, FormData, fetch, localTimes() {},
    setTimeout(fn, delay) { timers.set(++sequence, { at:now+delay,fn }); return sequence; },
    clearTimeout(id) { timers.delete(id); },
    kitshotView: { visible: () => visible, observe(fn) { observers.push(fn); fn(visible); } },
  });
  return {
    requests, timers, advance, observers, panelRequests, submissions, swaps: () => swaps,
    downloadClick() {
      document.emit("submit", { target: actionForm, submitter: {
        formAction: "/settings/cutout/download",
        name: "confirm", value: "download",
      } });
    },
    box: () => panels[1].box,
    tab(index) { nav.emit("click", {target:links[index]}); },
    revision() { document.emit("selection:revision", {detail:"r1"}); },
    background(next) { background = next; panels[1].control.emit("change",{target:{name:"picture.background"}}); },
    reset(next) {
      const field = node(), button = node();
      field.querySelector = () => ({});
      button.closest = s => s === "[data-use-default]" ? button : s === "[data-field]" ? field : null;
      panels[1].control.emit("click", { target: button });
      background = next; // The form's delegated default handler runs later in the click.
      advance(0);
    },
    visible(next) { visible = next; for (const fn of observers) fn(visible); },
  };
}

async function schedule(level) {
  const w = page(level);
  w.advance(29999);
  assert.equal(w.requests.length, 0);
  w.advance(1);
  assert.equal(w.requests.length, 1);
  w.advance(60000);
  assert.equal(w.requests.length, 1, "one request while waiting");
  w.requests[0].reply(progress); await tick();
  assert.equal(w.box().innerHTML, progress);
  w.advance(2999); assert.equal(w.requests.length, 1);
  w.advance(1); assert.equal(w.requests.length, 2);
  w.requests[1].fail(Error("offline")); await tick();
  assert.equal(w.box().innerHTML, progress);
  w.advance(3000); w.requests[2].rejectHTTP(); await tick();
  w.advance(3000); w.requests[3].reply(idle); await tick();
  w.advance(29999); assert.equal(w.requests.length, 4);
  w.advance(1);
  w.visible(false); assert.ok(w.requests[4].signal.aborted);
  w.requests[4].reply(progress); await tick();
  assert.equal(w.box().innerHTML, idle);
  w.advance(60000); assert.equal(w.requests.length, 5);
  w.visible(true); assert.equal(w.requests.length, 6);
  w.background("studio"); assert.ok(w.requests[5].signal.aborted);
  w.requests[5].reply(progress); await tick();
  w.advance(60000); assert.equal(w.requests.length, 6);
  assert.equal(w.box().innerHTML, idle);
  w.background("gunzo"); assert.equal(w.requests.length, 7);
  w.requests[6].reply(progress); await tick();
  assert.equal(w.timers.size, 1);
  if (level !== "advanced") return;

  w.advance(3000); w.tab(0);
  assert.ok(w.requests[7].signal.aborted);
  w.requests[7].reply(idle); await tick();
  w.advance(60000); assert.equal(w.requests.length, 8);
  w.tab(1); w.tab(1); assert.equal(w.timers.size, 1);
  w.advance(3000); assert.equal(w.requests.length, 9, "one progress refresh on tab return");
  const old = w.box(), late = w.requests[8].delayedBody();
  await tick();
  w.revision(); assert.equal(w.panelRequests.length, 1);
  w.panelRequests[0](); await tick();
  assert.equal(w.swaps(), 1, "the shipped tab loader called replaceWith after a revision change");
  assert.notEqual(w.box(), old);
  assert.ok(w.requests[8].signal.aborted);
  assert.equal(w.box().innerHTML.trim(), idle.trim());
  w.advance(30000); assert.equal(w.requests.length, 10);
  w.requests[9].reply(progress); await tick();
  late(idle); await tick();
  assert.equal(old.innerHTML, progress);
  assert.equal(w.box().innerHTML, progress);
  assert.equal(w.observers.length, 2, "one tab loader and one cutout owner across replacements");
  assert.equal(w.timers.size, 1);
}

async function rapidReselection(level, reset, staleFirst) {
  const w = page(level);
  const change = reset ? w.reset : w.background;
  w.advance(30000);
  const prior = w.requests[0], late = prior.delayedBody();
  await tick();
  change("studio"); change("gunzo");
  assert.ok(prior.signal.aborted);
  assert.equal(w.requests.length, 2, "fresh request on reselection before the stale one settles");
  const stale = idle + "<!-- stale -->";
  if (staleFirst) {
    late(stale); await tick();
    assert.equal(w.box().innerHTML, idle);
    assert.equal(w.timers.size, 0, "stale completion cannot schedule a timer");
  }
  w.requests[1].reply(progress); await tick();
  if (!staleFirst) { late(stale); await tick(); }
  assert.equal(w.box().innerHTML, progress);
  assert.equal(w.timers.size, 1);
  w.advance(3000); assert.equal(w.requests.length, 3);
}

async function approvalSurvivesRefresh() {
  const w = page("basic");
  w.advance(30000);
  w.requests[0].reply(download); await tick();
  const token = download.match(/name="cutout_download_token" value="([0-9a-f]{64})"/)[1];
  w.downloadClick();
  // The live fragment may be replaced while the submit handler awaits the autosave.
  w.box().innerHTML = progress;
  await tick();
  w.advance(0);
  assert.equal(w.submissions.length, 1);
  const submitted = w.submissions[0];
  assert.equal(submitted.action, "/settings/cutout/download");
  assert.equal(submitted.fields.find(f => f.name === "cutout_download_token").value, token);
  assert.equal(submitted.fields.find(f => f.name === "confirm").value, "download");
  assert.equal(submitted.fields.find(f => f.name === "csrf_token").value, "csrf");
}

(async () => {
  await approvalSurvivesRefresh();
  for (const level of ["basic", "advanced"]) {
    await schedule(level);
    for (const reset of [false, true]) {
      for (const staleFirst of [false, true]) await rapidReselection(level, reset, staleFirst);
    }
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
