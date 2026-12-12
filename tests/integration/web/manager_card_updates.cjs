// Drive the shipped Studio submit listener, live event subscription and fragment merger.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { fixture, Element } = require("./manager_role_models.cjs");
const flush = () => new Promise(setImmediate);

function workspace() {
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
  function pictureSection(name) {
    const pictures = identify(new Element({ dataset: { defaultTab: "drafts" } }), "manager-pictures", name);
    pictures.children.set("nav", new Element());
    const tabs = ["drafts", "history"].map((id) => {
      const tab = new Element();
      tab.classList.toggle = () => {};
      tab.getAttribute = () => id;
      tab.matches = (s) => s === '#manager-pictures [role="tab"]';
      tab.closest = (s) => s === '[role="tab"]' ? tab : null;
      tab.focus = () => { doc.activeElement = tab; };
      pictures.children.set("#" + id, new Element());
      return tab;
    });
    pictures.querySelectorAll = (s) => s === "[aria-controls]" ? tabs : [];
    return pictures;
  }
  function card(rev, uid = "42", career = "1", options = {}) {
    const key = "html-" + ++serial;
    const node = identify(makeCard(options.model || "animagine", "initial anime suggestion"),
      "manager-current", rev + "-" + uid + "-" + career);
    Object.assign(node.dataset, { managerUid: uid, career });
    if (options.decode) node.querySelectorAll = (s) => s === "img" ? [{ decode: options.decode }] : [];
    parts.set(key, { children: [node, pictureSection(rev)] });
    return { ok: true, message: rev, card_html: key, manager_rev: rev, manager_uid: +uid, career_id: +career };
  }
  const studio = fixture({ installLive(env) {
    ({ context, document: doc, page: root, preview: originalPreview, makeCard } = env);
    const window = new Element();
    doc.hidden = false;
    doc.body = new Element({ dataset: { viewCareer: "1" } });
    doc.dispatchEvent = (e) => doc.send(e.type, e);
    const initial = card("base");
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
    const query = root.querySelector.bind(root);
    root.querySelector = (s) => s === "#manager-current" || s === "#manager-pictures" ? box.querySelector(s) : query(s);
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
    current: () => box.children[0], revision: () => box.dataset.rev,
    flash: () => root.querySelector("[data-manager-flash]"),
    preview: originalPreview,
    hooks: () => [before, after], reloads: () => reloads,
    event(rev) { sources.at(-1).send("manager", { data: JSON.stringify({ rev }) }); },
    status(career) { sources.at(-1).send("status", { data: JSON.stringify({ career, rev: "status" }) }); },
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

(async () => {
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
  decoding.posts[0].reply(decoding.card("delayed", "42", "1", {
    decode: () => new Promise((resolve) => { decoded = resolve; }),
  }));
  await flush();
  decoding.event("newer"); decoded(); await flush();
  assert.deepEqual([decoding.requests.length, ...decoding.hooks()], [1, 0, 0]);
  decoding.requests[0].reply(decoding.card("newer")); await flush();
  assert.deepEqual(decoding.hooks(), [1, 1]);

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
