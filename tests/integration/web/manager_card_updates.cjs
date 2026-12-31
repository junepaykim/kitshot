// Drive the shipped Studio submit listener, live event subscription and fragment merger.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { fixture, Element } = require("./manager_role_models.cjs");
const flush = () => new Promise(setImmediate);

function workspace({ initialActions } = {}) {
  const requests = [], posts = [], sources = [], parts = new Map();
  let before = 0, after = 0, reloads = 0, serial = 0;
  let context, doc, root, box, originalPreview, makeCard;
  const forms = new Map();
  function identify(node, id, html) {
    node.id = id;
    node.outerHTML = html;
    node.cloneNode = () => node;
    node.remove = () => {
      box.children = box.children.filter((el) => el !== node);
    };
    return node;
  }
  function pictureSection(name, hiddenImage) {
    const pictures = identify(new Element({ dataset: { defaultTab: "drafts" } }), "manager-pictures", name);
    pictures.children.set("nav", new Element());
    const tabs = ["drafts", "history"].map((id) => {
      const tab = new Element();
      tab.classList.toggle = () => {};
      tab.getAttribute = () => id;
      tab.matches = (s) => s === '#manager-pictures [role="tab"]';
      tab.closest = (s) => s === '[role="tab"]' ? tab : null;
      tab.focus = () => { doc.activeElement = tab; };
      const panel = new Element();
      if (id === "history" && hiddenImage) panel.children.set("img", hiddenImage);
      pictures.children.set("#" + id, panel);
      return tab;
    });
    pictures.querySelectorAll = (s) => s === "[aria-controls]" ? tabs : s === "img" && hiddenImage ? [hiddenImage] : [];
    return pictures;
  }
  function mountActions(node, actions) {
    node.focus = () => { doc.activeElement = node; };
    node.actionForms = actions.map(({ attempt, hidden = false, disabled = false, lock }) => {
      const form = new Element(), button = new Element();
      if (lock) form.setAttribute("data-manager-lock", "");
      form.action = "/manager/42/" + (lock || "choose_draft");
      form.elements = { namedItem: (key) => key === "attempt" ? {value: attempt} : null };
      form.matches = (s) => s === "[data-manager-action]";
      form.closest = (s) => s === "[hidden]" && hidden ? node : null;
      form.querySelector = (s) => s === "button" || (s === "button:enabled" && !button.disabled) ? button : null;
      button.disabled = disabled;
      button.matches = (s) => s === "button";
      button.closest = (s) => s === "form[data-manager-action]" ? form : null;
      button.focus = () => { doc.activeElement = button; };
      Object.defineProperty(button, "isConnected", { get: () => box.children.includes(node) });
      return form;
    });
  }
  function card(rev, uid = "42", career = "1", options = {}) {
    const key = "html-" + ++serial;
    const node = identify(makeCard(options.model || "animagine", "initial anime suggestion"),
      "manager-current", rev + "-" + uid + "-" + career);
    mountActions(node, options.actions || [{ attempt: "2" }]);
    Object.assign(node.dataset, { managerUid: uid, career });
    if (options.image) {
      Object.defineProperty(options.image, "isConnected", { get() { return box.children.includes(node); } });
      node.querySelectorAll = (s) => s === "img[data-live-current]" ? [options.image] : [];
    }
    parts.set(key, { children: [node, pictureSection(rev, options.hiddenImage)] });
    return { ok: true, message: rev, card_html: key, manager_rev: rev, manager_uid: +uid, career_id: +career };
  }
  const studio = fixture({ installLive(env) {
    ({ context, document: doc, page: root, preview: originalPreview, makeCard } = env);
    const window = new Element();
    doc.hidden = false;
    doc.body = new Element({ dataset: { viewCareer: "1" } });
    doc.dispatchEvent = (e) => doc.send(e.type, e);
    const initial = card("base", "42", "1", { actions: initialActions });
    box = {
      dataset: { topic: "manager", refresh: "/manager/part?uid=42&career_id=1", rev: "base" },
      children: parts.get(initial.card_html).children.slice(),
      querySelector(selector) {
        if (selector === "[data-career]") return this.children[0];
        const id = selector.split("#")[1];
        return this.children.find((node) => node.id === id);
      },
      insertBefore(node, at) {
        this.children = this.children.filter((el) => el !== node);
        this.children.splice(at ? this.children.indexOf(at) : this.children.length, 0, node);
      },
    };
    const queryAll = root.querySelectorAll.bind(root);
    root.querySelectorAll = (s) => s === "form[data-manager-action]" ? box.children[0].actionForms : queryAll(s);
    const query = root.querySelector.bind(root);
    root.querySelector = (s) => {
      if (s === "#manager-current" || s === "#manager-pictures") return box.querySelector(s);
      if (s === "[data-manager-lock] button:enabled") {
        return box.children[0].actionForms.find(form => form.hasAttribute("data-manager-lock"))?.querySelector("button:enabled");
      }
      return query(s);
    };
    doc.children.set("[data-refresh]", box);
    doc.createRange = () => ({ createContextualFragment: (key) => parts.get(key) || { children: [] } });
    doc.addEventListener("live:before", () => before++);
    doc.addEventListener("live:after", () => after++);
    class Source extends Element {
      constructor() { super(); sources.push(this); }
      close() { this.closed = true; }
    }
    window.EventSource = Source;
    Object.assign(context, {
      window, EventSource: Source, AbortController, CSS: { escape: String },
      CustomEvent: class { constructor(type, opts) { this.type = type; Object.assign(this, opts); } },
      location: { reload() { reloads++; } }, setInterval() {}, clearInterval() {},
      clocks() {}, localTimes() {}, failText: () => "Request failed",
      fetch(path, options) {
        return new Promise((resolve) => requests.push({ path, options,
          fail(status) { resolve({ ok: false, status }); },
          reply(data) { resolve({ ok: true, text: async () => data.card_html,
            headers: { get: () => data.manager_rev } }); },
        }));
      },
      postForm(url, form, body) {
        return new Promise((resolve, reject) => posts.push({ url, body, reject,
          reply(data, ok = true) { resolve({ data, ok, status: ok ? 200 : 409 }); },
        }));
      },
    });
    vm.runInContext(fs.readFileSync("src/kitshot/web/static/app-live.js", "utf8"), context);
  }});
  return {
    studio, posts, requests, card, doc,
    panels: () => box.children[1], current: () => box.children[0], revision: () => box.dataset.rev,
    flash: () => root.querySelector("[data-manager-flash]"),
    preview: originalPreview,
    hooks: () => [before, after], reloads: () => reloads,
    event(rev) { sources.at(-1).send("manager", { data: JSON.stringify({ rev }) }); },
    status(career) { sources.at(-1).send("status", { data: JSON.stringify({ career, rev: "status" }) }); },
    submitForm(form) {
      root.send("submit", { target: form, submitter: form.querySelector("button"), preventDefault() {} });
    },
    submit(action = "keep") {
      if (!forms.has(action)) {
        const button = new Element(), form = new Element();
        form.elements = {};
        form.action = "/manager/42/" + action;
        form.matches = (s) => s === "[data-manager-action]";
        forms.set(action, { button, form });
      }
      const { button, form } = forms.get(action);
      root.send("submit", { target: form, submitter: button, preventDefault() {} });
    },
    show(visible) {
      doc.hidden = !visible;
      doc.send("visibilitychange");
    },
    selectHistory() {
      const tab = box.children[1].querySelectorAll("[aria-controls]")[1];
      root.send("click", { target: tab, preventDefault() {} });
    },
    onHistory() { return doc.activeElement === box.children[1].querySelectorAll("[aria-controls]")[1]; },
    navigate(uid) {
      const data = card("other", uid);
      box.children = parts.get(data.card_html).children;
      box.dataset.refresh = "/manager/part?uid=" + uid + "&career_id=1";
    },
  };
}

module.exports = { workspace, flush };
if (require.main === module) (async () => {
  for (const scenario of ["matched", "hidden", "absent", "disabled", "studio"]) {
    const page = workspace();
    const oldForm = page.current().actionForms[0];
    const oldButton = oldForm.querySelector("button");
    const studioField = page.studio.fields.appearance_prompt;
    if (scenario === "studio") page.doc.activeElement = studioField;
    else oldButton.focus();
    page.submitForm(oldForm);
    assert.equal(oldButton.disabled, true);
    const actions = [{attempt: "1"}];  // Same URL, different draft key.
    if (scenario !== "absent") actions.push({
      attempt: "2", hidden: scenario === "hidden", disabled: scenario === "disabled",
    });
    page.posts[0].reply(page.card("changed", "42", "1", {actions}));
    await flush();
    const current = page.current();
    const expected = scenario === "studio" ? studioField : scenario === "matched"
      ? current.actionForms[1].querySelector("button") : current;
    assert.equal(oldButton.isConnected, false, scenario);
    assert.equal(oldButton.disabled, false, scenario);
    assert.equal(page.doc.activeElement, expected, scenario);
    assert.deepEqual(page.hooks(), [1, 1], scenario);
    page.event("changed");
    assert.equal(page.requests.length, 0, scenario);
    page.event("next");
    assert.equal(page.requests.length, 1, scenario);  // Available immediately for the next revision.
    page.requests[0].reply(page.card("next"));
    await flush();
    assert.equal(page.revision(), "next", scenario);
    assert.deepEqual(page.hooks(), [2, 2], scenario);
  }

  // A focused lock button becomes its inverse in the replacement. Chromium can
  // move focus to the body when the submitted button is disabled.
  const locked = workspace({ initialActions: [{ lock: "unlock" }] });
  const unlock = locked.current().actionForms[0];
  unlock.querySelector("button").focus();
  locked.submitForm(unlock);
  locked.doc.activeElement = locked.doc.body;
  locked.posts[0].reply(locked.card("unlocked", "42", "1", { actions: [{ lock: "keep" }] }));
  await flush();
  const keep = locked.current().actionForms[0];
  assert.equal(keep.action, "/manager/42/keep");
  assert.equal(locked.doc.activeElement, keep.querySelector("button"));

  const v = workspace();
  const appearance = v.studio.fields.appearance_prompt;
  appearance.value = "dirty studio text";
  appearance.send("input");
  v.selectHistory();
  v.submit(); v.submit(); v.event("selected");
  assert.deepEqual([v.posts.length, v.requests.length], [1, 0]);
  v.posts[0].reply(v.card("selected", "42", "1", { model: "realvis" }));
  await flush();
  v.event("selected");
  assert.deepEqual(v.hooks(), [1, 1]);
  assert.equal(v.requests.length, 0);
  assert.equal(appearance.value, "dirty studio text");
  assert.match(v.studio.label.textContent, /RealVisXL/);
  assert.equal(v.current().querySelector(".manager-preview"), v.preview);
  assert.ok(v.onHistory());
  assert.equal(v.flash().textContent, "selected");
  assert.equal(v.revision(), "selected");

  // A stale selection is an accessible error, but its committed card is usable.
  v.submit("choose");
  v.posts[1].reply({ ...v.card("committed"), ok: false, error: "Picture changed" }, false);
  await flush();
  assert.equal(v.flash().textContent, "Picture changed");
  assert.equal(v.flash().className, "flash bad");
  assert.deepEqual(v.hooks(), [2, 2]);
  assert.equal(v.requests.length, 0);

  for (const kind of ["missing", "bad markup", "wrong manager", "wrong career", "network"]) {
    const q = workspace();
    q.submit(); q.event("updated");
    const data = q.card("updated");
    if (kind === "network") q.posts[0].reject(new Error("disconnected"));
    else q.posts[0].reply(kind === "missing" ? null : {
      ...data, ...(kind === "bad markup" ? { card_html: "invalid" } :
        kind === "wrong manager" ? { manager_uid: 7 } : { career_id: 7 }),
    });
    await flush();
    q.event("updated");
    assert.equal(q.requests.length, 1, kind);
    q.requests[0].reply(q.card("updated"));
    await flush(); q.event("updated");
    assert.deepEqual([q.requests.length, q.posts.length, ...q.hooks()], [1, 1, 1, 1], kind);
  }

  const r = workspace();
  r.event("older");  // GET already in flight when the action starts.
  r.submit();
  r.posts[0].reply(r.card("action"));
  await flush();
  r.requests[0].reply(r.card("older"));
  await flush();
  assert.deepEqual(r.hooks(), [1, 1]);
  assert.match(r.current().outerHTML, /^action-/);
  r.submit(); r.event("different");
  r.posts[1].reply(r.card("older-action"));
  await flush();
  assert.deepEqual(r.hooks(), [1, 1]);
  assert.equal(r.requests.length, 2);
  r.requests[1].reply(r.card("different"));
  await flush(); r.event("different");
  assert.deepEqual(r.hooks(), [2, 2]);
  assert.equal(r.requests.length, 2);

  // A committed action supersedes an older failed read and owns its one POST.
  const recovering = workspace();
  recovering.studio.fields.appearance_prompt.value = "unsaved studio edit";
  recovering.studio.fields.appearance_prompt.send("input");
  recovering.event("missed");
  recovering.requests[0].fail(503);
  await flush();
  recovering.submit();
  recovering.event("committed");
  recovering.posts[0].reply(recovering.card("committed"));
  await flush();
  recovering.studio.timers();
  await flush();
  assert.equal(recovering.revision(), "committed");
  assert.equal(recovering.studio.fields.appearance_prompt.value, "unsaved studio edit");
  assert.deepEqual([recovering.requests.length, recovering.posts.length, ...recovering.hooks()], [1, 1, 1, 1]);

  // An explicit refresh deferred by an action survives even when the action
  // returned a valid card, and a failed follow-up GET never repeats that action.
  recovering.submit("unlock");
  recovering.doc.send("live:refresh");
  recovering.posts[1].reply(recovering.card("action"));
  await flush();
  assert.equal(recovering.requests.length, 2);
  recovering.requests[1].fail(503);
  await flush();
  recovering.studio.timers();
  assert.equal(recovering.requests.length, 3);
  recovering.requests[2].reply(recovering.card("latest"));
  await flush();
  assert.equal(recovering.revision(), "latest");
  assert.equal(recovering.posts.length, 2);
  assert.equal(recovering.studio.fields.appearance_prompt.value, "unsaved studio edit");

  const matchingRead = workspace();
  matchingRead.event("older");
  matchingRead.event("newer");
  matchingRead.requests[0].reply(matchingRead.card("newer"));
  await flush();
  assert.equal(matchingRead.revision(), "newer");
  assert.deepEqual([matchingRead.requests.length, ...matchingRead.hooks()], [1, 1, 1]);

  // The browser cannot infer commit order from the POST completion order.
  const parallel = workspace();
  parallel.submit("keep"); parallel.submit("unlock"); parallel.event("latest");
  parallel.posts[1].reply(parallel.card("later-submit"));
  await flush();
  parallel.posts[0].reply(parallel.card("earlier-submit"));
  await flush();
  assert.deepEqual([parallel.requests.length, ...parallel.hooks()], [1, 0, 0]);
  parallel.requests[0].reply(parallel.card("latest"));
  await flush();
  assert.deepEqual(parallel.hooks(), [1, 1]);
  assert.equal(parallel.flash().textContent, "later-submit");

  // Equality tokens can return to their original value during a POST.
  const reverted = workspace();
  reverted.submit(); reverted.event("base");
  reverted.posts[0].reply(reverted.card("temporarily-new")); await flush();
  assert.equal(reverted.requests.length, 1);
  reverted.requests[0].reply(reverted.card("base")); await flush();
  assert.deepEqual(reverted.hooks(), [0, 0]);
  assert.equal(reverted.revision(), "base");

  const decoding = workspace();
  let decoded;
  decoding.submit();
  const image = { style: {}, decode: () => new Promise((resolve) => { decoded = resolve; }) };
  decoding.posts[0].reply(decoding.card("delayed", "42", "1", { image }));
  await flush();
  assert.equal(decoding.revision(), "delayed");
  assert.equal(image.style.opacity, "0");
  decoding.event("newer");
  assert.deepEqual([decoding.requests.length, ...decoding.hooks()], [1, 1, 1]);
  decoding.requests[0].reply(decoding.card("newer")); await flush();
  decoded(); await flush();
  assert.equal(decoding.revision(), "newer");
  assert.equal(image.style.opacity, "");
  assert.deepEqual(decoding.hooks(), [2, 2]);

  const hidden = workspace();
  hidden.submit(); hidden.show(false);
  hidden.posts[0].reply(hidden.card("away")); await flush();
  assert.deepEqual([hidden.requests.length, ...hidden.hooks()], [0, 0, 0]);
  hidden.show(true); hidden.event("away");
  assert.equal(hidden.requests.length, 1);
  hidden.requests[0].reply(hidden.card("away")); await flush();
  assert.deepEqual(hidden.hooks(), [1, 1]);

  const nav = workspace();
  nav.submit(); nav.navigate("43");
  nav.posts[0].reply(nav.card("wrong")); await flush();
  assert.deepEqual(nav.hooks(), [0, 0]);
  assert.equal(nav.current().dataset.managerUid, "43");
  assert.equal(nav.flash().textContent, "");
  const career = workspace();
  career.submit(); career.status(2); career.posts[0].reply(career.card("old-career")); await flush();
  assert.equal(career.reloads(), 1);
  assert.deepEqual(career.hooks(), [0, 0]);
  console.log("Manager cards: matching action + event 1 POST / 0 GET / 1 merge; invalid/transport 1 POST / 1 GET; overlapping actions 2 POST / 1 GET; hidden 0 GET until restore.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
