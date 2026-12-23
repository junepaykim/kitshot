// Only this Worker has the GitHub credential. Never log requests, headers or upstream responses.
const repo = "junepaykim/kitshot-reports";
const api = "https://api.github.com/repos/" + repo;
const categories = new Set(["setup", "sync", "render", "plugin", "ui", "other"]);
const day = 86_400_000;
const maxBytes = 65536;

export class ReportLimit {
  constructor(ctx) {
    this.storage = ctx.storage;
  }

  async fetch() {
    // One object per source. Storage input gates serialize concurrent updates.
    const now = Date.now();
    const times = (await this.storage.get("times") || []).filter(t => now - t < day);
    if (times.length >= 10 || times.filter(t => now - t < 600_000).length >= 3) {
      return new Response(null, { status: 429 });
    }
    await this.storage.put("times", [...times, now]);
    await this.storage.setAlarm(now + day);
    return new Response(null, { status: 204 });
  }

  async alarm() {
    await this.storage.deleteAll();
  }
}

function reply(status, ref) {
  return Response.json(ref ? {ok: true, ref} : {ok: false},
    {status, headers: {"Cache-Control": "no-store"}});
}

function valid(data) {
  return data?.schema === 1 && Object.keys(data).length === 6 &&
    typeof data.app_version === "string" && /^\d{1,5}\.\d{1,5}\.\d{1,5}$/.test(data.app_version) &&
    categories.has(data.category) && typeof data.description === "string" &&
    data.description.trim().length >= 5 && data.description.length <= 4000 &&
    typeof data.contact === "string" && data.contact.length <= 200 && !/[\r\n]/.test(data.contact) &&
    typeof data.report === "string" && data.report.startsWith("Kitshot report, ") &&
    !/[\x00-\x08\x0b\x0c\x0e-\x1f]/.test(data.description + data.contact + data.report);
}

// Indented code keeps untrusted Markdown, mentions and HTML inert, including closing fences.
function literal(value) {
  return value.replace(/\r\n?/g, "\n").split("\n").map(line => "    " + line).join("\n");
}

function issue(data) {
  const summary = Array.from(data.description.trim().split(/[\r\n]/)[0]).slice(0, 90)
    .join("").replace(/[@#]/g, " ").trim();
  return {
    title: "[v" + data.app_version + "][" + data.category + "] " + summary,
    labels: ["user-report", data.category],
    body: ["### Description", literal(data.description),
      ...(data.contact ? ["### Contact", literal(data.contact)] : []),
      "<details><summary>Kitshot report</summary>", literal(data.report), "</details>"].join("\n\n")
  };
}

async function handle(request, env) {
  if (new URL(request.url).pathname !== "/reports") return reply(404);
  if (request.method !== "POST") return reply(405);
  if (env.ACCEPTING_REPORTS !== "true" || !env.GITHUB_TOKEN) return reply(503);
  if (request.headers.get("Content-Type")?.split(";")[0].trim().toLowerCase() !== "application/json")
    return reply(415);
  if (Number(request.headers.get("Content-Length")) > maxBytes) return reply(413);
  if (!request.body) return reply(400);
  const buffer = new Uint8Array(maxBytes);
  let length = 0;
  for await (const chunk of request.body) {
    if (length + chunk.length > maxBytes) return reply(413);
    buffer.set(chunk, length);
    length += chunk.length;
  }
  let data;
  try {
    data = JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(buffer.subarray(0, length)));
  } catch {
    return reply(400);
  }
  if (!valid(data)) return reply(400);
  const payload = issue(data);
  if (payload.body.length > 65535) return reply(413);

  const ip = request.headers.get("CF-Connecting-IP");
  if (!ip) return reply(403);
  const id = env.LIMITS.idFromName(ip);
  const allowed = await env.LIMITS.get(id).fetch("https://limit/check");
  if (!allowed.ok) return reply(allowed.status === 429 ? 429 : 503);

  const headers = {Authorization: "Bearer " + env.GITHUB_TOKEN, "User-Agent": "Kitshot-Reports",
    Accept: "application/vnd.github+json", "Content-Type": "application/json"};
  const options = {headers, redirect: "manual", signal: AbortSignal.timeout(10000)};
  const metadata = await fetch(api, options);
  if (!metadata.ok) return reply(502);
  const target = await metadata.json();
  if (target.private !== true || target.full_name !== repo || !target.has_issues) return reply(503);
  const result = await fetch(api + "/issues", {...options, method: "POST", body: JSON.stringify(payload)});
  if (result.status !== 201) return reply(502);
  const {number} = await result.json();
  return Number.isSafeInteger(number) && number > 0 ? reply(201, "R-" + number) : reply(502);
}

export default {
  async fetch(request, env) {
    try { return await handle(request, env); }
    catch { return reply(502); }
  }
};
