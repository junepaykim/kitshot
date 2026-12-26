// Run the shipped Studio script with mounted fields and controlled preview replies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const script = fs.readFileSync(process.argv[2] || "src/kitshot/web/static/app-manager.js", "utf8");
const tick = () => new Promise(setImmediate);

class Element {
  constructor({ value = "", dataset = {}, attributes = [] } = {}) {
    this.value = value;
    this.dataset = dataset;
    this.attributes = new Map(attributes);
    this.children = new Map();
    this.childNodes = [];
    this.listeners = new Map();
    this.classList = { add() {} };
    this.textContent = "";
  }

  addEventListener(type, callback) {
    const listeners = this.listeners.get(type) ?? [];
    listeners.push(callback);
    this.listeners.set(type, listeners);
  }

  send(type, fields = {}) {
    for (const listener of this.listeners.get(type) ?? []) listener({ target: this, ...fields });
  }

  setAttribute(name, value) { this.attributes.set(name, value); }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  querySelector(selector) { return this.children.get(selector) ?? null; }
  querySelectorAll() { return []; }
  matches() { return false; }
  replaceChildren(...children) { this.childNodes = children; }
}

function fixture({ automatic = false, installLive } = {}) {
  const timers = new Map();
  const requests = [];
  let nextTimer = 0;
  let refreshes = 0;
  const names = { animagine: "Animagine XL 4.0", realvis: "RealVisXL V5.0", zimage_turbo: "Z-Image-Turbo" };
  const label = new Element();
  const output = new Element();
  const disclosure = new Element({ dataset: { promptPreview: "/manager/42/preview" } });
  disclosure.open = false;
  disclosure.children.set("[data-preview-output]", output);
  const preview = new Element();
  const editor = new Element();
  for (const selector of ["[data-save-preset]", "[data-cancel-preset]", "[name=name]", "[data-preset-status]"]) {
    editor.children.set(selector, new Element());
  }
  const studio = new Element({ attributes: automatic ? [["data-auto-appearance", ""]] : [] });
  studio.elements = {
    appearance_prompt: new Element({ value: "initial anime suggestion" }),
    outfit_prompt: new Element({ value: "navy jacket" }),
    gender: new Element({ value: "woman" }),
    face: new Element({ value: "keep" }),
    drafts: new Element({ value: "8" }),
    csrf_token: new Element({ value: "synthetic-token" }),
  };
  for (const selector of ["[data-draw]", "[data-appearance-reset]", "[data-outfit-clear]", "[data-open-preset]"]) {
    studio.children.set(selector, new Element());
  }
  const previewToggle = new Element();
  studio.children.set("[data-preview-toggle]", previewToggle);
  studio.children.set("[data-prompt-preview]", disclosure);
  studio.children.set("#manager-preset-editor", editor);
  const page = new Element();
  const pictures = new Element({ dataset: { defaultTab: "drafts" } });
  pictures.children.set("nav", new Element());
  page.children.set("#manager-pictures", pictures);
  page.children.set(".manager-preview", preview);
  page.children.set("[data-studio-action]", studio);
  page.children.set("[data-studio-model]", label);
  for (const selector of ["[data-manager-flash]", "#manager-delete", "[data-draw-status]"]) {
    page.children.set(selector, new Element());
  }
  const document = new Element();
  document.activeElement = studio.elements.appearance_prompt;
  document.children.set("[data-manager-page]", page);
  document.dispatchEvent = (event) => { if (event.type === "live:refresh") refreshes++; };

  function makeCard(model, suggestion, realism = "realistic") {
    const current = new Element({
      dataset: {
        drawDisabled: "false",
        activeImage: "17",
        activeAppearance: "initial anime suggestion",
        activeGender: "woman",
        previewContext: JSON.stringify([2, model, "face", "faithful", realism]),
        staffModel: "New drafts use the Staff model (" + names[model] + ").",
        staffModelName: names[model],
        appearanceDefaults: JSON.stringify({ woman: suggestion, man: "male suggestion" }),
        presetPrompts: "{}",
      },
    });
    const fresh = new Element();
    fresh.replaceWith = (node) => current.children.set(".manager-preview", node);
    current.children.set(".manager-preview", fresh);
    current.children.set("[data-draw-state]", { content: { cloneNode: () => ({}) } });
    return current;
  }
  function putCard(model, suggestion, realism) {
    page.children.set("#manager-current", makeCard(model, suggestion, realism));
  }
  putCard("animagine", "initial anime suggestion");

  const context = vm.createContext({
    document,
    Event: class { constructor(type) { this.type = type; } },
    FormData: class extends Map {
      constructor(form) {
        super(Object.entries(form.elements).map(([key, field]) => [key, field.value]));
      }
    },
    initClubPolicy() {},
    setTimeout(callback) { timers.set(++nextTimer, callback); return nextTimer; },
    clearTimeout(id) { timers.delete(id); },
    submitJsonForm(form, body, url) {
      assert.equal(form, studio);
      assert.equal(url, "/manager/42/preview");
      return new Promise((resolve) => requests.push({ body: Object.fromEntries(body), resolve }));
    },
  });

  if (installLive) installLive({ context, document, page, studio, makeCard, pictures, preview });
  vm.runInContext(script, context);

  return {
    label, output, fields: studio.elements, disclosure, previewToggle, requests,
    refreshCount: () => refreshes,
    timers() {
      const pending = [...timers.values()];
      timers.clear();
      for (const callback of pending) callback();
    },
    swap(model, suggestion = "fresh suggestion", realism = "realistic") {
      document.send("live:before");
      putCard(model, suggestion, realism);
      document.send("live:after");
    },
  };
}

function resolve(request, model, prompt, realism = "realistic") {
  request.resolve({
    model_key: model,
    face_realism: realism,
    assembled_prompt_preview: prompt,
    default_appearance_prompt: model + " automatic appearance",
  });
}

module.exports = { fixture, Element };
if (require.main === module) (async function () {
  const p = fixture();
  assert.equal(p.label.textContent, "Animagine XL 4.0");
  assert.equal(p.label.title, "New drafts use the Staff model (Animagine XL 4.0).");
  assert.equal(p.label.attributes.get("aria-label"), p.label.title);
  assert.equal(p.previewToggle.hidden, false);
  p.previewToggle.send("click");
  assert.equal(p.disclosure.open, true);
  p.disclosure.send("toggle");
  assert.equal(p.previewToggle.attributes.get("aria-expanded"), "true");
  p.timers();
  assert.equal(p.requests.length, 1);

  p.fields.appearance_prompt.value = "freckles and grey eyes";
  p.fields.appearance_prompt.send("input");
  p.fields.outfit_prompt.value = "silver coat";
  p.fields.outfit_prompt.send("input");
  p.fields.gender.value = "man";
  p.fields.face.value = "keep";
  p.timers();
  assert.equal(p.requests.length, 2);
  p.swap("realvis");
  assert.equal(p.label.textContent, "RealVisXL V5.0");
  assert.equal(p.label.title, "New drafts use the Staff model (RealVisXL V5.0).");
  assert.equal(p.label.attributes.get("aria-label"), p.label.title);
  p.timers();
  assert.equal(p.requests.length, 3);
  assert.deepEqual(p.requests[2].body, {
    appearance_prompt: "freckles and grey eyes", outfit_prompt: "silver coat",
    gender: "man", face: "keep", drafts: "8", csrf_token: "synthetic-token",
  });
  resolve(p.requests[2], "realvis", "fresh RealVisXL preview");
  await tick();
  resolve(p.requests[1], "animagine", "stale edited preview");
  resolve(p.requests[0], "animagine", "stale opening preview");
  await tick();
  assert.equal(p.output.textContent, "fresh RealVisXL preview");
  assert.equal(p.output.hasAttribute("aria-busy"), false);
  assert.equal(p.fields.appearance_prompt.value, "freckles and grey eyes");
  assert.equal(p.fields.outfit_prompt.value, "silver coat");
  assert.equal(p.fields.face.value, "keep");

  // An unchanged fragment, such as one after a Journalist edit, sends no preview POST.
  p.swap("realvis");
  p.timers();
  assert.equal(p.requests.length, 3);

  // The server changed model before the matching card arrived, then changed back.
  p.fields.outfit_prompt.value = "new coat";
  p.fields.outfit_prompt.send("input");
  p.timers();
  resolve(p.requests[3], "zimage_turbo", "unmatched model preview");
  await tick();
  assert.equal(p.refreshCount(), 1);
  assert.notEqual(p.output.textContent, "unmatched model preview");
  p.swap("realvis");
  p.timers();
  assert.equal(p.requests.length, 5);
  resolve(p.requests[4], "realvis", "refreshed with the latest coat");
  await tick();
  assert.equal(p.output.textContent, "refreshed with the latest coat");
  assert.equal(p.fields.outfit_prompt.value, "new coat");

  const cleared = fixture({ automatic: true });
  cleared.disclosure.open = true;
  cleared.fields.outfit_prompt.value = "";
  cleared.fields.outfit_prompt.send("input");
  cleared.timers();
  assert.equal("appearance_prompt" in cleared.requests[0].body, false);
  resolve(cleared.requests[0], "animagine", "legacy automatic suggestion");
  await tick();
  assert.equal(cleared.requests[1].body.outfit_prompt, "");
  assert.equal(cleared.requests[1].body.appearance_prompt, "animagine automatic appearance");
  resolve(cleared.requests[1], "animagine", "empty outfit preview");
  await tick();
  assert.equal(cleared.output.textContent, "empty outfit preview");

  const automatic = fixture({ automatic: true });
  automatic.swap("zimage_turbo", "photo suggestion");
  automatic.timers();
  assert.match(automatic.label.textContent, /Z-Image-Turbo/);
  assert.equal(automatic.fields.face.value, "keep");
  assert.equal(automatic.fields.appearance_prompt.value, "photo suggestion");
  assert.equal(automatic.requests.length, 1);
  assert.equal("appearance_prompt" in automatic.requests[0].body, false);
  resolve(automatic.requests[0], "zimage_turbo", "automatic preview");
  await tick();
  assert.equal(automatic.fields.appearance_prompt.value, "zimage_turbo automatic appearance");
  automatic.swap("zimage_turbo", "photo suggestion", "standard");
  automatic.timers();
  assert.equal(automatic.requests.length, 2);
  assert.equal("appearance_prompt" in automatic.requests[1].body, false);
  resolve(automatic.requests[1], "zimage_turbo", "standard auto", "standard");
  await tick();
  assert.equal(automatic.output.textContent, "standard auto");
  automatic.fields.appearance_prompt.value = "";
  automatic.fields.appearance_prompt.send("input");
  automatic.disclosure.open = true;
  automatic.swap("zimage_turbo", "photo suggestion", "realistic");
  automatic.timers();
  assert.equal(automatic.requests[2].body.appearance_prompt, "");
  resolve(automatic.requests[2], "zimage_turbo", "custom empty");
  await tick();
  assert.equal(automatic.fields.appearance_prompt.value, "");
  console.log("manager role model tests passed");
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
