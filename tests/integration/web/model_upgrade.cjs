const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync(process.argv[2], "utf8");

function page() {
  const listeners = new Map();
  const document = {
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener(name, fn) {
      if (!listeners.has(name)) listeners.set(name, []);
      listeners.get(name).push(fn);
    },
  };
  const fields = new Map();
  for (const name of ["details", "feedback", "active", "missing", "size", "cache", "ready", "space", "folder"]) {
    fields.set("[data-upgrade-" + name + "]", {});
  }
  const confirm = { disabled: true, dataset: { cachedLabel: "Switch", downloadLabel: "Download and switch" } };
  const select = {
    matches: (s) => s === "form[data-model-decision]" || s === "[data-upgrade-select]",
    querySelector: () => confirm,
    elements: { download_token: { value: "" } },
  };
  fields.set("[data-upgrade-select]", select);
  const card = {
    isConnected: true,
    dataset: {
      upgradeLabels: JSON.stringify({ zimage_turbo: "Photo", realvis: "Low-spec photo", animagine: "Anime" }),
      upgradeError: "Review again",
    },
    querySelector: (s) => fields.get(s),
  };
  const preview = { disabled: false };
  const form = {
    matches: (s) => s === "form[data-model-upgrade-preview]",
    closest: () => card,
    querySelector: () => preview,
    getAttribute: () => "/setup/models",
  };
  const requests = [];
  const postForm = (url, posted, body) => {
    assert.equal(url, "/setup/models");
    assert.equal(posted, form);
    assert.equal(body.form, form);
    return new Promise((resolve) => requests.push(resolve));
  };
  vm.runInNewContext(source, { document, postForm, FormData: class {
    constructor(form) { this.form = form; }
  } });
  function submit(target) {
    const event = { target, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    const done = Promise.all(listeners.get("submit").map((fn) => fn(event)));
    return { event, done };
  }
  return { card, fields, preview, confirm, form, select, requests, submit, listeners };
}

const plan = {
  model_choice: "zimage_turbo",
  download_token: "a".repeat(64),
  active_models: ["zimage_turbo", "realvis"],
  missing_models: ["zimage_turbo"],
  download_size: "32.9 GB",
  cache: "D:\Synthetic\hub",
  ready: false,
  enough_space: true,
  running: false,
};

async function main() {
  const p = page();
  const pending = p.submit(p.form);
  assert(pending.event.defaultPrevented);
  assert(p.preview.disabled);
  assert(p.confirm.disabled);
  await p.submit(p.form).done;
  assert.equal(p.requests.length, 1);
  p.requests.shift()({ ok: true, data: plan });
  await pending.done;
  assert.equal(p.fields.get("[data-upgrade-active]").textContent, "Photo, Low-spec photo");
  assert.equal(p.fields.get("[data-upgrade-missing]").textContent, "Photo");
  assert.equal(p.fields.get("[data-upgrade-size]").textContent, "32.9 GB");
  assert.equal(p.fields.get("[data-upgrade-cache]").textContent, plan.cache);
  assert.equal(p.select.elements.download_token.value, plan.download_token);
  assert(!p.confirm.disabled);
  assert.equal(p.confirm.textContent, "Download and switch");

  // Closing a read-only preview clears its approval token.
  for (const fn of p.listeners.get("click")) {
    fn({ target: { matches: (s) => s === "[data-upgrade-close]", closest: (s) => s === "#model-upgrade" ? p.card : null } });
  }
  assert(p.confirm.disabled);
  assert.equal(p.select.elements.download_token.value, "");
  assert(p.fields.get("[data-upgrade-details]").hidden);
  assert(p.submit(p.select).event.defaultPrevented);

  const low = p.submit(p.form);
  p.requests.shift()({ ok: true, data: { ...plan, enough_space: false } });
  await low.done;
  assert(p.confirm.disabled);
  assert(!p.fields.get("[data-upgrade-folder]").hidden);
  assert(!p.fields.get("[data-upgrade-space]").hidden);

  const stale = p.submit(p.form);
  p.requests.shift()({ ok: true, data: null });
  await stale.done;
  assert(p.confirm.disabled);
  assert.equal(p.select.elements.download_token.value, "");
  assert.equal(p.fields.get("[data-upgrade-feedback]").textContent, "Review again");
  assert(!p.fields.get("[data-upgrade-feedback]").hidden);

  const cached = p.submit(p.form);
  p.requests.shift()({ ok: true, data: { ...plan, ready: true, missing_models: [], download_size: "0 MB" } });
  await cached.done;
  assert(!p.confirm.disabled);
  assert(!p.fields.get("[data-upgrade-ready]").hidden);
  assert.equal(p.confirm.textContent, "Switch");
  assert(!p.submit(p.select).event.defaultPrevented);
  assert(p.submit(p.select).event.defaultPrevented);

  const terms = page();
  const action = { value: "preview" };
  let submitted;
  terms.form.elements = { namedItem: () => action };
  terms.form.submit = () => { submitted = action.value; };
  const review = terms.submit(terms.form);
  terms.requests.shift()({ ok: true, data: { ...plan, requires_terms: true } });
  await review.done;
  assert.equal(submitted, "review");
  assert.equal(action.value, "preview");
  assert(terms.confirm.disabled);
  assert.equal(terms.select.elements.download_token.value, "");

  const replaced = page();
  const inFlight = replaced.submit(replaced.form);
  replaced.card.isConnected = false;
  replaced.requests.shift()({ ok: true, data: plan });
  await inFlight.done;
  assert(replaced.confirm.disabled);
  assert.equal(replaced.select.elements.download_token.value, "");
}

main().catch((err) => { console.error(err); process.exitCode = 1; });
