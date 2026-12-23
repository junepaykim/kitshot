import test from "node:test";
import assert from "node:assert/strict";
import worker, { ReportLimit } from "./worker.mjs";

const data = {schema: 1, category: "render", app_version: "0.6.4", contact: "example",
  description: "Render failed\n\n</details>\n\n![image](https://example.invalid)",
  report: "Kitshot report, sample\n\n~~~\n@someone"};
const ip = "192.0.2.1";
function request(body = data, type = "application/json") {
  return new Request("https://example.invalid/reports", {
    method: "POST", headers: {"CF-Connecting-IP": ip, "Content-Type": type},
    body: typeof body === "string" ? body : JSON.stringify(body)
  });
}
function environment() {
  const map = new Map();
  const limit = new ReportLimit({storage: {
    get: k => map.get(k), put: (k,v) => map.set(k,v), setAlarm: () => {}, deleteAll: () => map.clear()
  }});
  return {ACCEPTING_REPORTS: "true", GITHUB_TOKEN: "test-key",
    LIMITS: {idFromName: source => { assert.equal(source, ip); return "opaque"; }, get: () => limit}};
}
test("reject malformed, oversize and disabled requests before calling GitHub", async t => {
  const fetch = t.mock.method(globalThis, "fetch", () => { throw Error(); });
  const env = environment();
  for (const [req, status] of [
    [request("bad"), 400], [request({...data, description: "short".slice(0, 3)}), 400],
    [request({...data, extra: true}), 400], [request({...data, schema: 2}), 400],
    [request({...data, category: "unknown"}), 400], [request(data, "text/plain"), 415],
    [request("한".repeat(22000)), 413], [new Request("https://example.invalid/reports"), 405]
  ]) assert.equal((await worker.fetch(req, env)).status, status);
  env.ACCEPTING_REPORTS = "false";
  assert.equal((await worker.fetch(request(), env)).status, 503);
  assert.equal(fetch.mock.callCount(), 0);
});
test("private destination, non-rendered user content, no IP forwarding and opaque receipt", async t => {
  const env = environment();
  const api = "https://api.github.com/repos/junepaykim/kitshot-reports";
  let privateRepo = false;
  const fetch = t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url === api) return Response.json({private: privateRepo, has_issues: true, full_name: api.split("repos/")[1]});
    assert.equal(url, api + "/issues");
    assert.equal(options.redirect, "manual");
    assert.equal(options.headers.Authorization, "Bearer test-key");
    assert.ok(!JSON.stringify(options).includes(ip));
    const issue = JSON.parse(options.body);
    assert.deepEqual(issue.labels, ["user-report", "render"]);
    assert.ok(issue.body.includes("\n    </details>") && issue.body.includes("\n    ![image]"));
    return Response.json({number: 42, secret: "test-key"}, {status: 201});
  });
  assert.equal((await worker.fetch(request(), env)).status, 503);
  assert.equal(fetch.mock.callCount(), 1);
  privateRepo = true;
  const result = await worker.fetch(request(), env);
  assert.equal(result.status, 201);
  assert.deepEqual(await result.json(), {ok: true, ref: "R-42"});
  fetch.mock.mockImplementation(() => { throw Error("secret"); });
  assert.equal((await worker.fetch(request(), env)).status, 502);
  assert.equal((await worker.fetch(request(), env)).status, 429);
  assert.equal(fetch.mock.callCount(), 4);
});
test("rolling windows expire and alarms clear idle counters", async t => {
  let now = 0;
  t.mock.method(Date, "now", () => now);
  const limit = environment().LIMITS.get();
  for (let i = 0; i < 10; i++) {
    assert.equal((await limit.fetch()).status, 204);
    if (i === 2) assert.equal((await limit.fetch()).status, 429);
    now += 200000;
  }
  assert.equal((await limit.fetch()).status, 429);
  now = 86400000;
  assert.equal((await limit.fetch()).status, 204);
  await limit.alarm();
  assert.equal((await limit.fetch()).status, 204);
});
