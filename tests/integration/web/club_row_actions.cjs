// Grouped native submitters feed the existing ordered queue. Import its controlled DOM
// and transport so the BUG-038 pending, removal, policy and focus tests run here too.
const assert = require("node:assert/strict");
const test = require("node:test");
const { workspace, turn } = require("./club_row_pending.cjs");

test("eight named submitters send only their own fields from the current row", async () => {
  const w = workspace();
  const actions = ["toggle", "group-a", "group-b", "group-c", "new-picture", "new-face", "flag", "auto"];
  w.rows.get("a").box.checked = true;
  w.rows.get("b").box.checked = true;
  for (const [index, action] of actions.entries()) {
    const button = w.rows.get("a").buttons[action];
    button.focus();
    w.submit("a", action, index % 2 !== 0);
    assert.ok(w.busy("a"));
    await turn();
    assert.equal(w.posts.length, index + 1);
    const { form, body } = w.posts[index];
    const group = action.startsWith("group-");
    const quick = ["new-picture", "new-face", "flag"].includes(action);
    assert.equal(form.action, quick ? "/club/action" : "/club/player/a/toggle");
    const expected = { csrf_token: "token", career_id: "42", next: "/club?tab=all" };
    if (quick) Object.assign(expected, { uid: "a", action });
    else if (group) Object.assign(expected, { mode: "apply", group: action.slice(-1) });
    else expected.mode = action === "auto" ? "auto" : "apply";
    assert.deepEqual([...body].sort(), Object.entries(expected).sort());
    const replacement = w.makeRow("a", "unapply");
    w.reply(w.posts[index], replacement, index + 1);
    await turn();
    assert.equal(w.document.activeElement, replacement.buttons[action]);
    assert.equal(w.label.textContent, "2");
    assert.equal(w.tab.textContent, String(index + 1));
    assert.equal(w.banner.innerHTML, "kit-" + (index + 1));
    assert.ok(!w.busy("a"));
  }
});

test("group changes resolve the specific replacement button, including its enabled state", async () => {
  const w = workspace();
  const first = w.rows.get("a");
  assert.equal(first.buttons["group-a"].form, first.buttons["group-b"].form);
  w.submit("a", "toggle");
  w.submit("a", "group-a", true);
  w.submit("a", "group-b", true);
  w.submit("a", "group-c", true);
  await turn();
  const replacement = w.makeRow("a", "unapply");
  replacement.buttons["group-a"].disabled = true;
  replacement.buttons["group-c"].hidden = true;
  w.reply(w.posts[0], replacement, 1);
  await turn();
  assert.equal(w.posts.length, 2);
  assert.equal(w.posts[1].form, replacement.buttons["group-b"].form);
  assert.deepEqual(w.posts[1].body.getAll("group"), ["b"]);
  const last = w.makeRow("a");
  delete last.buttons["group-c"];
  w.reply(w.posts[1], last, 2);
  await turn();
  assert.equal(w.posts.length, 2);
  assert.ok(!w.busy("a"));
});

test("submit without an identifiable eligible button cannot choose a sibling action", async () => {
  const w = workspace(), row = w.rows.get("a");
  const form = row.buttons["new-face"].form;
  const other = w.rows.get("b").buttons["new-face"];
  other.focus();
  for (const submitter of [null, other]) {
    const event = { type: "submit", target: form, submitter, preventDefault() { this.defaultPrevented = true; } };
    w.page.dispatchEvent(event);
    assert.equal(event.defaultPrevented, true);
  }
  row.buttons.flag.disabled = true;
  w.submit("a", "flag", true);
  await turn();
  assert.ok(!w.busy("a"));
  assert.equal(w.posts.length, 0);
});
