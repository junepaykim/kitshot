// Exercise the shipped delegated submit handlers with a controlled transport.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = ["app-forms.js", "app-club.js"].map(name =>
  readFileSync(path.join(__dirname, "../../../src/kitshot/web/static", name), "utf8")).join("\n");
const turn = () => new Promise(resolve => setImmediate(resolve));

function events() {
  const listeners = new Map();
  return {
    addEventListener(name, handler) {
      if (!listeners.has(name)) listeners.set(name, []);
      listeners.get(name).push(handler);
    },
    dispatchEvent(e) {
      for (const handler of listeners.get(e.type) || []) handler(e);
    },
  };
}

function workspace() {
  const rows = new Map(), fragments = new Map(), posts = [];
  const document = events(), page = events(), window = events();
  document.querySelectorAll = () => [];
  const toast = {}, empty = {}, banner = {}, count = {}, chip = { textContent: "Applied 0" };
  const tab = { textContent: "0" }, label = {}, all = events(), bulkButton = {}, bulk = events();
  const status = {}, search = { focus() { document.activeElement = search; } };
  const policy = {
    action: "/club/policy",
    elements: Object.fromEntries(Object.entries({
      csrf_token: "token", career_id: "42", next: "/club", "original.group": "a",
    }).map(([k, value]) => [k, { value }])),
    querySelector: () => status,
    matches: (s) => s === "[data-club-policy]",
    querySelectorAll: () => [policyInput],
    closest: () => null,
  };
  const policyInput = { form: policy, name: "group", value: "a", matches: s => s === "[data-policy-input]" };
  const roster = {
    querySelector(s) { return rows.get(s.match(/^\[data-uid="([^"]+)"\]$/)[1]); },
    get childElementCount() { return rows.size; },
  };
  Object.assign(bulk, {
    querySelector: (s) => ({ "[data-club-tick-all]": all, "[data-club-ticked]": label })[s],
    querySelectorAll: (s) => s === "[data-club-needs-tick]" ? [bulkButton] : [],
    classList: { toggle() {} },
  });
  page.dataset = { tplApplied: "Applied {count}" };
  page.querySelector = (s) => ({
    "[data-club-toast]": toast, "[data-club-roster]": roster, "[data-club-empty]": empty,
    "[data-club-row-count]": count, "[data-club-old-kit]": banner, 'input[name="q"]': search,
    '[data-summary-chip="applied"]': chip, '[data-tab-applied="first_team"]': tab,
  })[s];
  page.querySelectorAll = (s) => s.startsWith("[data-policy-input]") ? [policyInput] :
    Array.from(rows.values(), r => r.box);
  Object.assign(document, {
    querySelector: (s) => s === "[data-club-page]" ? page : null,
    getElementById: () => bulk,
    createElement: () => ({
      content: {},
      set innerHTML(key) { this.content.firstElementChild = fragments.get(key); },
    }),
  });

  function makeRow(uid, mode = "apply", career = "42") {
    const attrs = new Map();
    const row = {
      dataset: { uid }, buttons: {}, attrs,
      setAttribute: (k, v) => attrs.set(k, v), removeAttribute: (k) => attrs.delete(k),
      contains: el => !!el && el.row === row,
      replaceWith(next) { rows.set(uid, next); },
      remove() { rows.delete(uid); },
      get nextElementSibling() { return [...rows.values()][[...rows.keys()].indexOf(uid) + 1]; },
      get previousElementSibling() { return [...rows.values()][[...rows.keys()].indexOf(uid) - 1]; },
      querySelector(s) {
        if (s === 'input[form="club-bulk"]') return this.box;
        const action = s.match(/data-club-action="([^"]+)"/)?.[1];
        const button = this.buttons[action];
        return button && !button.disabled && !button.hidden ? button : null;
      },
    };
    row.box = { row, checked: false, focus() { document.activeElement = this; } };
    function form(path, fields) {
      return {
        action: path,
        elements: Object.fromEntries(Object.entries({
          csrf_token: "token", career_id: career, next: "/club?tab=all", ...fields,
        }).map(([k, value]) => [k, { value }])),
        closest(s) { return s === "[data-club-row]" ? row : s === "form[data-club-form]" ? this : null; },
        matches: () => false,
      };
    }
    const toggle = form("/club/player/" + uid + "/toggle", {});
    const groups = form(toggle.action, { mode: "apply" });
    const quick = form("/club/action", { uid });
    function add(action, owner, name, value) {
      const button = {
        row, form: owner, dataset: { clubAction: action }, name, value,
        closest: (s) => s === "[data-club-action]" ? button : null,
        matches: (s) => s === "button[data-club-action]:enabled:not([hidden])" && !button.disabled && !button.hidden,
        focus() { document.activeElement = button; },
      };
      row.buttons[action] = button;
    }
    add("toggle", toggle, "mode", mode);
    add("auto", toggle, "mode", "auto");
    for (const group of ["a", "b", "c"]) add("group-" + group, groups, "group", group);
    for (const action of ["new-face", "new-picture", "flag"]) add(action, quick, "action", action);
    return row;
  }
  for (const uid of ["a", "b"]) rows.set(uid, makeRow(uid));
  vm.runInNewContext(script, {
    document, window, Event, CSS: { escape: String }, setTimeout() {}, clearTimeout() {},
    text: (key, args) => key === "js.ticked" ? String(args.count) : key,
    FormData: class extends URLSearchParams {
      constructor(form, submitter) {
        super(Object.entries(form?.elements || {}).map(([k, el]) => [k, el.value]));
        if (submitter) {
          assert.equal(submitter.form, form, "submitter must belong to the live form");
          this.append(submitter.name, submitter.value);
        }
      }
    },
    submitJsonForm(form, body) {
      return new Promise((resolve, reject) => posts.push({ form, body, resolve, reject }));
    },
  });
  function submit(uid, action, keyboard = false) {
    const button = rows.get(uid).buttons[action];
    const form = button.form;
    if (keyboard) button.focus();
    const event = {
      type: "submit", target: form, submitter: keyboard === "focus-only" ? null : button,
      preventDefault() { this.defaultPrevented = true; },
    };
    page.dispatchEvent(event);
    assert.equal(event.defaultPrevented, true);
  }
  function reply(post, next, number) {
    const key = "response-" + number;
    if (next) fragments.set(key, next);
    post.resolve({
      row_html: next && key, row_count_label: String(number), old_kit_html: "kit-" + number,
      message: "saved-" + number, summary_counts: { applied: number },
      tab_counts: { first_team: { applied: number, total: 2 } },
    });
  }
  const busy = uid => rows.get(uid)?.attrs.get("aria-busy") === "true";
  return { rows, posts, document, page, search, label, bulkButton, policyInput, status,
    toast, empty, banner, count, chip, tab, makeRow, submit, reply, busy };
}

test("two members acknowledge immediately; JSON results and policy save remain ordered", async () => {
  const w = workspace();
  w.rows.get("b").box.checked = true;
  w.submit("a", "toggle");
  w.submit("b", "toggle", "focus-only");
  w.policyInput.value = "b";
  w.page.dispatchEvent({ type: "change", target: w.policyInput });
  assert.ok(w.busy("a") && w.busy("b"));
  await turn();
  assert.equal(w.posts.length, 1);
  assert.equal(w.chip.textContent, "Applied 0");
  w.reply(w.posts[0], w.makeRow("a", "unapply"), 1);
  await turn();
  assert.equal(w.posts.length, 2);
  assert.ok(!w.busy("a") && w.busy("b"));
  assert.equal(w.chip.textContent, "Applied 1");
  const next = w.makeRow("b", "unapply");
  w.reply(w.posts[1], next, 2);
  await turn();
  assert.equal(w.posts.length, 3);
  assert.deepEqual(w.posts.map(p => p.form.action), ["/club/player/a/toggle", "/club/player/b/toggle", "/club/policy"]);
  assert.ok(!w.busy("b") && next.box.checked);
  assert.equal(w.document.activeElement, next.buttons.toggle);
  assert.equal(w.label.textContent, "1");
  assert.equal(w.bulkButton.disabled, false);
  assert.equal(w.tab.textContent, "2");
  assert.equal(w.banner.innerHTML, "kit-2");
  assert.equal(w.posts[2].body.get("group"), "b");
  assert.equal(w.posts[2].body.get("original.group"), "a");
  w.posts[2].resolve({ message: "policy saved" });
  await turn();
  assert.equal(w.status.textContent, "policy saved");
});

test("two toggles read successive modes; duplicate non-toggle work coalesces", async () => {
  const w = workspace();
  w.submit("a", "toggle"); w.submit("a", "toggle", true);
  w.submit("b", "new-face"); w.submit("b", "new-face", true);
  await turn();
  w.reply(w.posts[0], w.makeRow("a", "unapply"), 1);
  await turn();
  assert.ok(w.busy("a") && w.busy("b"));
  assert.equal(w.posts[1].form, w.rows.get("a").buttons.toggle.form);
  assert.deepEqual(w.posts.map(p => p.body.get("mode")), ["apply", "unapply"]);
  w.reply(w.posts[1], w.makeRow("a", "apply"), 0);
  await turn();
  assert.ok(!w.busy("a") && w.busy("b"));
  w.reply(w.posts[2], w.makeRow("b"), 1);
  await turn();
  assert.equal(w.posts.length, 3);
  assert.ok(!w.busy("b"));
  assert.equal(w.rows.get("a").buttons.toggle.value, "apply");
  assert.ok(w.posts.every(p => p.body.get("csrf_token") === "token"));
});

test("rejected requests clear their row and allow later accepted work", async () => {
  const w = workspace();
  w.submit("a", "new-face"); w.submit("b", "toggle");
  await turn();
  w.posts[0].reject(new Error("stale career"));
  await turn();
  assert.equal(w.toast.textContent, "stale career");
  assert.match(w.toast.className, /bad/);
  assert.ok(!w.busy("a") && w.busy("b"));
  assert.equal(w.chip.textContent, "Applied 0");
  w.reply(w.posts[1], w.makeRow("b"), 1);
  w.submit("a", "new-face");
  await turn();
  assert.equal(w.posts.length, 3);
  w.reply(w.posts[2], w.makeRow("a"), 2);
  await turn();
  assert.equal(w.chip.textContent, "Applied 2");
  assert.ok(!w.busy("a") && !w.busy("b"));
});

for (const variant of ["filtered", "hidden", "hidden form", "disabled", "removed form", "changed career"]) {
  test("queued follow-up checks the current form after replacement: " + variant, async () => {
    const w = workspace();
    const old = w.rows.get("a");
    w.submit("a", "toggle", true); w.submit("a", "auto", true);
    await turn();
    const next = w.makeRow("a", "unapply", variant === "changed career" ? "43" : "42");
    if (variant === "hidden") next.buttons.auto.hidden = true;
    if (variant === "hidden form") next.buttons.auto.form.hidden = true;
    if (variant === "disabled") next.buttons.auto.disabled = true;
    if (variant === "removed form") {
      delete next.buttons.auto;
      delete next.buttons.toggle;  // both belonged to the removed mode form
    }
    w.reply(w.posts[0], variant === "filtered" ? null : next, 1);
    await turn();
    assert.equal(w.posts.length, 1);
    assert.ok(!w.busy("a") && !old.attrs.has("aria-busy"));
    if (variant === "filtered") {
      assert.ok(!w.rows.has("a"));
      assert.equal(w.document.activeElement, w.rows.get("b").box);
    }
  });
}

module.exports = { workspace, turn };
