// Run the shipped My Club kit editor against a form with home and goalkeeper previews.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

function kitPart(name, firstColour, extra) {
  const fields = {};
  for (const [field, value] of Object.entries({
    pattern: "plain", shirt1: firstColour, shirt2: "", shirt3: "", trim: "", [extra]: "",
  })) {
    const control = {
      name: name + "." + field,
      value,
      options: ["", "purple", "yellow", "orange"].map((value) => ({ value })),
      closest: (selector) => selector === "[data-kit-part]" ? part : null,
    };
    fields['[name="' + control.name + '"]'] = control;
  }
  const preview = {
    "[data-kit-fill]": {
      replaceChildren(...shapes) { part.redraws++; part.shapes = shapes; },
    },
    "[data-kit-collar]": { style: {} },
    '[data-kit-extra="shorts"]': name === "home" ? { style: {}, classList: { toggle() {} } } : null,
    '[data-kit-extra="gloves"]': name === "gk" ? { querySelectorAll: () => [{ style: {} }] } : null,
    querySelector: (selector) => preview[selector],
    querySelectorAll: () => [],
  };
  const part = {
    dataset: { kitPart: name },
    redraws: 0,
    controls: Object.values(fields),
    querySelector: (selector) => selector === "[data-kit-preview]" ? preview : fields[selector],
  };
  return part;
}

const home = kitPart("home", "purple", "shorts");
const keeper = kitPart("gk", "orange", "gloves");
const status = {};
const listeners = {};
const form = {
  dataset: { kitCounts: '{"plain":[1,1],"sash":[2,3]}' },
  action: "/club/kit",
  controls: [
    { name: "csrf_token", value: "form-token" },
    { name: "career_id", value: "42" },
    { name: "next", value: "/club" },
    ...home.controls, ...keeper.controls,
  ],
  querySelector: (selector) => selector === "[data-kit-status]" ? status : null,
  querySelectorAll: (selector) => selector === "[data-kit-part]" ? [home, keeper] : [],
  addEventListener(type, handler) { (listeners[type] ||= []).push(handler); },
};
const requests = [];
let reloads = 0;
vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), {
  document: {
    querySelector: (selector) => selector === "[data-kit-form]" ? form : null,
    createElementNS: () => ({ style: {}, setAttribute() {} }),
  },
  CSS: { escape: (name) => name },
  FormData: class extends Map {
    constructor(form) {
      super(form.controls.filter((c) => !c.disabled).map(({ name, value }) => [name, value]));
    }
  },
  submitJsonForm(target, body) {
    assert.equal(target, form);
    return new Promise((resolve) => requests.push({ action: target.action, body, resolve }));
  },
  text: (key) => key,
  location: { reload() { reloads++; } },
});

function submit(value) {
  const event = { preventDefault() { this.defaultPrevented = true; } };
  if (value !== undefined) event.submitter = { value };
  const pending = Promise.all(listeners.submit.map((handler) => handler(event)));
  assert.equal(event.defaultPrevented, true);
  return pending;
}

async function exercise() {
  const [pattern, firstShirt, secondShirt] = home.controls;
  const initialRedraws = [home.redraws, keeper.redraws];
  pattern.value = "sash";
  for (const handler of listeners.change) handler({ target: pattern });
  const changeRedraws = [home.redraws - initialRedraws[0], keeper.redraws - initialRedraws[1]];
  assert.equal(keeper.shapes[0].style.fill, "var(--kit-orange)");
  assert.equal(secondShirt.value, "yellow");
  assert.equal(secondShirt.required, true);
  assert.equal(firstShirt.options.find((option) => option.value === "yellow").disabled, true);
  assert.equal(home.shapes[1].style.fill, "var(--kit-yellow)");

  const actions = [];
  const messages = [];
  for (const [value, expected, reload] of [["save", "save", true], ["reset", "reset", true], [undefined, "save", false]]) {
    const start = requests.length;
    const pending = submit(value);
    assert.equal(status.textContent, "js.saving");
    const batch = requests.slice(start);
    actions.push(batch.map(({ body }) => body.get("action")));
    for (const request of batch) {
      assert.equal(request.action, "/club/kit");
      assert.equal(request.body.get("action"), expected);
      assert.equal(request.body.get("csrf_token"), "form-token");
      assert.equal(request.body.get("career_id"), "42");
      assert.equal(request.body.get("home.shirt2"), "yellow");
      assert.equal(request.body.get("gk.shirt1"), "orange");
      assert.equal(request.body.has("gk.shirt2"), false);
      request.resolve({ message: expected, reload });
    }
    await pending;
    messages.push(status.textContent);
  }

  const start = requests.length;
  const held = submit("save");
  const second = submit("reset");
  const inflight = requests.slice(start);
  for (const request of inflight) request.resolve({ message: "finished" });
  await Promise.all([held, second]);
  console.log(JSON.stringify({ actions, inflight: inflight.length, changeRedraws, reloads }));
  assert.deepEqual(actions, [["save"], ["reset"], ["save"]]);
  assert.deepEqual(initialRedraws, [1, 1]);
  assert.deepEqual(changeRedraws, [1, 0]);
  assert.deepEqual(inflight.map(({ body }) => body.get("action")), ["save"]);
  assert.deepEqual(messages, ["save", "reset", "save"]);
  assert.equal(reloads, 2);
}

exercise().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
