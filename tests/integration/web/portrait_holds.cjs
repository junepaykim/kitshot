// Exercise delegated held-history actions with a minimal DOM and controlled replies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { Element } = require("./manager_role_models.cjs");
const document = new Element();
const window = new Element();
const requests = [];
let current, confirmed = false, confirmations = 0, scrolls = 0;
const tick = () => new Promise(setImmediate);

function makeCard(open, count) {
  const card = new Element();
  card.id = "portrait-storage";
  card.isConnected = true;
  card.count = count;
  const feedback = new Element();
  const details = new Element();
  const image = new Element({dataset: {holdSrc: "/pictures/1?size=96"}});
  details.open = open;
  details.matches = selector => selector === "[data-hold-details]";
  details.querySelectorAll = () => image.dataset.holdSrc ? [image] : [];
  card.children.set("[data-hold-details]", count ? details : null);
  card.children.set("[data-hold-feedback]", feedback);
  card.children.set('input[name="csrf_token"]', {value: "token"});
  const button = {disabled: false, name: "choice", value: "album"};
  card.querySelectorAll = () => [button];
  card.replaceWith = replacement => { card.isConnected = false; current = replacement; };
  return {card, details, image, feedback, button};
}

current = makeCard(false, 2).card;
let replacement;
document.createElement = tag => {
  assert.equal(tag, "div", "keep required noscript inputs inert on refresh");
  return {firstElementChild: replacement};
};
document.getElementById = () => null;
document.documentElement = new Element();
window.confirm = () => { confirmations++; return confirmed; };
window.scrollX = 0;
window.scrollY = 200;
window.scrollTo = (x, y) => { assert.equal(y, 200); scrolls++; };
class FormData extends Map {
  constructor(form) { super(Object.entries(form.fields)); }
}
const context = vm.createContext({
  document, window, FormData, URLSearchParams,
  text: () => "Try again", failText: () => "Request failed",
  fetch: (url, options) => new Promise((resolve, reject) => requests.push({
    url, options, reject,
    reply(data, ok = true) { resolve({ok, status: ok ? 200 : 409, json: async () => data}); },
  })),
});
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);
function submit(bulk = false) {
  const form = new Element({dataset: bulk ? {holdConfirm: "Resolve 2 people after 30 days?"} : {}});
  form.matches = selector => selector === "form[data-hold-form]";
  form.closest = () => current;
  form.fields = {csrf_token: "token", owner: "42"};
  form.setAttribute("action", "/storage/portraits/hold" + (bulk ? "/bulk" : ""));
  form.getAttribute = name => form.attributes.get(name);
  let prevented = false;
  document.send("submit", {target: form, submitter: {name: "choice", value: "album"},
    preventDefault() { prevented = true; }});
  assert.ok(prevented);
}
function page(scope, number) {
  const link = new Element({dataset: {holdPage: String(number), holdScope: scope}});
  link.closest = selector => selector === "a[data-hold-page]" ? link : selector === "#portrait-storage" ? current : null;
  document.send("click", {target: link, preventDefault() {}});
}
async function main() {
  const first = current;
  const details = first.querySelector("[data-hold-details]");
  assert.equal(details.open, false);
  details.open = true;
  document.send("toggle", {target: details});
  assert.equal(details.querySelectorAll().length, 0);
  submit();
  submit();
  page("all", 2);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].options.headers["X-CSRF-Token"], "token");
  assert.equal(requests[0].options.body.get("owner"), "42");
  assert.equal(requests[0].options.body.get("choice"), "album");
  replacement = makeCard(false, 1).card;
  requests[0].reply({ok: true, message: "Resolved", html: "<card>"});
  await tick();
  assert.equal(current.count, 1);
  assert.equal(current.querySelector("[data-hold-details]").open, true);
  assert.equal(current.querySelector("[data-hold-feedback]").textContent, "Resolved");
  assert.equal(scrolls, 1);

  page("active_career", 1);
  assert.match(requests[1].url, /\/storage\/portraits\/holds\?page=1&scope=active_career/);
  replacement = makeCard(false, 1).card;
  requests[1].reply({ok: true, html: "<card>"});
  await tick();
  assert.equal(current.querySelector("[data-hold-details]").open, true);
  page("all", 2);
  requests[2].reply({ok: false, message: "Try again"}, false);
  await tick();
  assert.equal(current.querySelector("[data-hold-feedback]").hidden, false);
  assert.equal(current.querySelectorAll()[0].disabled, false);
  submit(true);
  assert.equal(confirmations, 1);
  assert.equal(requests.length, 3);
  confirmed = true;
  submit(true);
  assert.equal(confirmations, 2);
  assert.equal(requests[3].options.body.get("confirmed"), "yes");
  replacement = makeCard(false, 0).card;
  requests[3].reply({ok: true, message: "Released", html: "<card>"});
  await tick();
  assert.equal(current.count, 0);
  assert.equal(current.querySelector("[data-hold-details]"), null);
  assert.equal(current.querySelector("[data-hold-feedback]").textContent, "Released");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
