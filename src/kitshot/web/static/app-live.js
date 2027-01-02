// Kitshot live updates: SSE stream, section diffing, sidebar sync, and initial clock/time pass.
"use strict";

// WebView2 can report a visible document even after its native window hides. Wait for the
// host's loaded signal on each new document. A normal browser only needs its own lifecycle.
const kitshotView = (() => {
  let nativeVisible = window.kitshotNativeVisible ?? !window.chrome?.webview;
  let away = false;
  const visible = () => nativeVisible && !document.hidden && !away;
  let last = visible();
  const listeners = [];
  function changed() {
    if (last === visible()) return;
    last = visible();
    listeners.forEach((listen) => listen(last));
  }
  window.addEventListener("kitshot:native-visibility", (event) => {
    if (typeof event.detail !== "boolean") return;
    nativeVisible = event.detail;
    changed();
  });
  document.addEventListener("visibilitychange", changed);
  window.addEventListener("pagehide", () => { away = true; changed(); });
  window.addEventListener("pageshow", () => { away = false; changed(); });
  return { visible, observe(listen) { listeners.push(listen); listen(last); } };
})();

// Live pages (Phase 12d). The server says when a part of the page has changed (server-sent
// events from /events, one topic per part: "status" on the dashboard, "log" on the Log page);
// the page then fetches that part again. The sidebar's card, dots and review count follow on
// every page. When the career changes (the first sync, or a save of another career), the whole
// page is out of date: it reloads. Without EventSource the part is fetched every 3 s instead.
const kitshotLive = (() => {
  const box = document.querySelector("[data-refresh]");
  const topic = box ? box.dataset.topic : null;
  const career = () => {
    const mark = box && box.querySelector("[data-career]");
    return mark ? mark.dataset.career : null;
  };
  let session = null;
  let applied = box?.dataset.rev;
  let reloading = false;
  let gallerySelecting = false;
  let clubMerge;

  // A part comes back as sections with ids. A section the server sends as it did last time
  // keeps its elements, so no picture in it is drawn again; the latest pictures keep theirs
  // and only a new one is added. Image readiness belongs to each current portrait.
  const key = (el) => {
    const copy = el.cloneNode(true);  // the ticking clock and the done-at time are not a change
    copy.querySelectorAll("[data-elapsed], [data-done-in]").forEach((t) => { t.textContent = ""; });
    return copy.outerHTML;
  };
  const sent = new Map();
  function identifySetupNotice(parent) {
    const notice = Array.from(parent.children).find((el) => el.querySelector("#model-cache-_status-detail"));
    if (notice) notice.id = "setup-problem";
  }
  if (topic === "status") identifySetupNotice(box);
  if (box) Array.from(box.children).forEach((el) => { if (el.id) sent.set(el.id, key(el)); });

  function managerTarget() {
    const card = box?.querySelector("#manager-current");
    return card && { uid: card.dataset.managerUid, career: card.dataset.career };
  }
  function sameManager(a, b) {
    return a && b && a.uid === b.uid && a.career === b.career;
  }
  function managerParts(parts, target) {
    const [current, pictures] = parts.children;
    if (parts.children.length !== 2 || current?.id !== "manager-current" || pictures?.id !== "manager-pictures"
      || !sameManager(target, { uid: current.dataset.managerUid, career: current.dataset.career })) return false;
    // A truncated response can contain the two section tags but lack the Studio's inputs.
    const data = current.dataset;
    return current.querySelector(".manager-preview") && current.querySelector("[data-draw-state]")?.content
      && pictures.dataset.defaultTab && pictures.querySelector("nav")
      && Array.isArray(JSON.parse(data.previewContext))
      && JSON.parse(data.appearanceDefaults) && JSON.parse(data.presetPrompts);
  }

  function markApplied(revision) {
    applied = revision;
    if ((topic === "manager" || topic === "club") && revision) box.dataset.rev = revision;
  }

  // Parse Dashboard images inertly until we know which sections to keep.
  // Gallery already delays thumbnail URLs until viewport admission. Its normal
  // contextual parser keeps noscript fallback markup inert as text.
  function parseParts(html) {
    if (topic !== "status") return document.createRange().createContextualFragment(html);
    const template = document.createElement("template");
    template.innerHTML = html;
    identifySetupNotice(template.content);
    return template.content;
  }

  function merge(owner, parts, revision, current, force = false) {
    const before = career();
    const keys = new Map();
    const wanted = [];
    const fresh = [];
    const after = [];
    const inputsToKeep = [];
    const portraitsToKeep = [];
    let refocus = null;
    const focused = (topic === "status" || topic === "queue") && box.contains?.(document.activeElement)
      ? document.activeElement : null;
    const focusSection = focused?.closest?.("[data-refresh] > [id]");
    const focusKey = (node) => node.dataset?.liveFocus || JSON.stringify([
      node.tagName, node.id, node.getAttribute("name"), node.getAttribute("href"),
      node.getAttribute("formaction"), node.getAttribute("value"),
      node.closest("form")?.getAttribute("action"), node.closest("details[id]")?.id,
      node.closest("[data-queue-uid]")?.dataset.queueUid,
    ]);
    const focusedKey = focused && focusKey(focused);
    for (const el of Array.from(parts.children)) {
      const old = el.id ? box.querySelector(":scope > #" + CSS.escape(el.id)) : null;
      const html = el.id ? key(el) : null;
      if (old && sent.get(el.id) === html) { wanted.push(old); continue; }
      if (el.id) keys.set(el.id, html);
      if (old && old.hasAttribute("data-pictures")) {
        const merged = mergePictures(old, el);
        if (merged) { wanted.push(old); fresh.push(...merged.fresh); after.push(merged.done); continue; }
      }
      // Folded sections the user opened stay open.
      if (old) old.querySelectorAll("details[open][id]").forEach((d) => {
        const twin = el.querySelector("#" + CSS.escape(d.id));
        if (twin) twin.open = true;
      });
      // So does what the user is typing (the guide's folder box).
      if (old) old.querySelectorAll(topic === "queue" ? "input[name=q]" : "input[name]:not([type=hidden])").forEach((input) => {
        const twin = el.querySelector(`input[name="${CSS.escape(input.name)}"]`);
        if (!twin || twin.type !== input.type) return;
        inputsToKeep.push([input, twin]);
      });
      const prior = old?.querySelector("img[data-live-current]");
      const next = el.querySelector("img[data-live-current]");
      if (prior && next && prior.dataset.liveCurrent === next.dataset.liveCurrent
        && (prior.src === next.src || prior.getAttribute("src") === next.getAttribute("src"))
        && (topic === "status" || prior.alt === next.alt)) portraitsToKeep.push([prior, next, el]);
      wanted.push(el);
      fresh.push(...el.querySelectorAll("img[data-live-current]"));
    }
    if (!current()) return false;
    if (topic === "manager" && !force && !keys.size && wanted.length === box.children.length
      && wanted.every((el, index) => el === box.children[index])) {
      markApplied(revision);
      return true;
    }
    for (const [input, twin] of inputsToKeep) {
      if (input.value !== input.defaultValue) twin.value = input.value;
      if (document.activeElement === input) {
        refocus = [twin, input.selectionStart, input.selectionEnd];
      }
    }
    keys.forEach((html, id) => sent.set(id, html));
    // A page's own script keeps what the part's elements held (the Log's scroll, Phase 17i).
    document.dispatchEvent(new CustomEvent("live:before"));
    for (const [prior, next, section] of portraitsToKeep) {
      if (section.ownerDocument !== prior.ownerDocument) {
        // Adopt only after removing the redundant image, and keep the loaded
        // portrait out of the template's inert document throughout the move.
        const marker = section.ownerDocument.createComment("");
        next.replaceWith(marker);
        document.adoptNode(section);
        marker.replaceWith(prior);
      } else next.replaceWith(prior);
      if (prior.alt !== next.alt) prior.alt = next.alt;
    }
    place(box, wanted);
    after.forEach((done) => done());
    document.dispatchEvent(new CustomEvent("live:after"));
    // Tab visibility and the Studio preview are now in their final positions.
    for (const [image, finish] of owner.images) if (!image.isConnected) finish();
    fresh.forEach((image) => readyPortrait(owner, image));
    if (refocus) {
      const [input, start, end] = refocus;
      input.focus();
      try { input.setSelectionRange(start, end); } catch (e) { /* not a text box */ }
    }
    if (focused && document.activeElement !== focused && !refocus) {
      // A section can change while a keyboard user is on its disclosure or action.
      // Match the same control, or return focus to a nearby action if it disappeared.
      const section = focusSection && box.querySelector(":scope > #" + CSS.escape(focusSection.id));
      const matches = section && Array.from(section.querySelectorAll(
        "a[href], button, summary, input, select, textarea, [tabindex]"
      )).filter((node) => focusKey(node) === focusedKey);
      let target = focused.isConnected ? focused : matches?.length === 1 ? matches[0] : null;
      if (!target && focusSection?.id === "now") {
        target = section?.querySelector("[data-live-focus=worker-toggle]");
      }
      if (!target && focusSection?.id === "queue") {
        target = box.querySelector("#now [data-live-focus=worker-toggle]");
      }
      if (!target && focusSection?.id === "setup") {
        target = section?.querySelector("summary, .current button:not(:disabled)");
      }
      if (target && !target.disabled && target.getClientRects().length) {
        target.focus({ preventScroll: true });
      }
    }
    localTimes(box);
    clocks();
    markApplied(revision);
    if (before !== null && career() !== before) reload();
    return true;
  }

  const feedback = document.querySelector("[data-live-error]");
  const retryButton = feedback?.querySelector("button");
  const retryDelays = [1000, 2000, 4000];

  function showError(show) {
    if (feedback) feedback.hidden = !show;
    if (retryButton) retryButton.disabled = false;
  }

  function cancelRead(owner) {
    if (owner.retryTimer != null) clearTimeout(owner.retryTimer);
    owner.retryTimer = null;
    owner.pending = null;
    const request = owner.busy;
    owner.busy = null;
    request?.abort.abort();
    showError(false);
  }

  function refresh(owner, revision) {
    if (!box || session !== owner || reloading || gallerySelecting) return;
    if (owner.actions) {
      if (revision === undefined) owner.actions.refresh = true;
      else owner.actions.observed = revision;
      return;
    }
    // Polling and reconnects can repeat the same equality token. Keep its
    // retry budget (including an exhausted budget) until a new read is needed.
    if (revision !== undefined && owner.pending?.revision === revision) return;
    if (owner.retryTimer != null) clearTimeout(owner.retryTimer);
    owner.retryTimer = null;
    owner.pending = {
      revision: revision ?? owner.pending?.revision ?? applied,
      force: revision === undefined || Boolean(owner.pending?.force),
      failures: 0,
      path: box.dataset.refresh,
      target: topic === "manager" ? managerTarget() : null,
    };
    showError(false);
    return read(owner);
  }

  async function read(owner) {
    const pending = owner.pending;
    if (!pending || owner.busy || session !== owner || reloading || gallerySelecting) return;
    const { path, target, revision, force } = pending;
    const mounted = () => session === owner && !reloading && !gallerySelecting
      && document.querySelector("[data-refresh]") === box && path === box.dataset.refresh
      && (!target || sameManager(target, managerTarget()));
    if (!mounted()) { cancelRead(owner); return; }
    if (topic === "manager" && !target) { reload(); return; }
    const request = { abort: new AbortController() };
    owner.busy = request;
    const reading = () => mounted() && owner.busy === request;
    let managerRevision;
    const current = () => reading() && (owner.pending === pending
      || (target && managerRevision && owner.pending && !owner.pending.force
        && owner.pending.revision === managerRevision));
    let transient = true;
    let failed = false;
    try {
      const res = await fetch(path, {
        headers: { "Accept": topic === "club" ? "application/json" : "text/html" },
        signal: request.abort.signal,
      });
      if (!res.ok) {
        transient = res.status === 408 || res.status === 429 || res.status >= 500;
        failed = true;
        return;
      }
      const html = await res.text();
      if (!reading()) return;
      transient = false;
      if (target) managerRevision = res.headers.get("X-Manager-Revision");
      if (!current()) return;
      const responseCareer = topic === "pictures" ? res.headers?.get("X-View-Career") : null;
      if (responseCareer != null && responseCareer !== document.body.dataset.viewCareer) {
        reload();
        return;
      }
      if (topic === "club") {
        const data = JSON.parse(html);
        if (String(data.career_id ?? "") !== document.body.dataset.viewCareer
          || data.portrait_instance !== box.dataset.portraitInstance) {
          reload();
          return;
        }
        if (typeof data.rev !== "string" || !Array.isArray(data.rows)) throw new Error("club fragment");
        if (!clubMerge) throw new Error("club view unavailable");
        if (clubMerge(data)) markApplied(data.rev);
        if (owner.pending === pending) owner.pending = null;
        showError(false);
        return;
      }
      const parts = parseParts(html);
      if (target && !managerParts(parts, target)) { reload(); return; }
      // Status and Log carry a career marker. Reject a switched career even
      // if its status event has not reached this view yet.
      const marker = Array.from(parts.children).find((el) => el.dataset?.career !== undefined);
      if (marker && marker.dataset.career !== document.body.dataset.viewCareer) {
        reload();
        return;
      }
      const rev = target ? managerRevision : revision;
      const merging = owner.pending;
      if (merge(owner, parts, rev, current, force)) {
        if (owner.pending === merging) owner.pending = null;
        showError(false);
      }
    } catch {
      failed = true;
    } finally {
      if (owner.busy === request) {
        owner.busy = null;
        if (!mounted()) cancelRead(owner);
        else if (owner.pending && owner.pending !== pending) read(owner);
        else if (failed && owner.pending === pending) {
          if (transient && pending.failures < retryDelays.length) {
            owner.retryTimer = setTimeout(() => {
              if (owner.pending !== pending || session !== owner) return;
              owner.retryTimer = null;
              read(owner);
            }, retryDelays[pending.failures++]);
          } else showError(true);
        }
      }
    }
  }

  retryButton?.addEventListener("click", () => {
    const owner = session;
    if (!owner?.pending || owner.busy || owner.retryTimer) return;
    owner.pending.failures = 0;
    retryButton.disabled = true;
    read(owner);
  });

  // Hold manager events while a POST can answer with its own committed card. Overlapping
  // mutations have no reliable commit order on the client: read once when they both finish.
  function managerAction() {
    const owner = session;
    const target = managerTarget();
    // A hidden page may keep its action feedback, but only its live session can replace cards.
    const mounted = () => target && !reloading && document.querySelector("[data-refresh]") === box
      && sameManager(target, managerTarget());
    const active = () => owner && session === owner && mounted();
    if (!active()) return { mounted, finish() {} };
    const batch = owner.actions ??= { pending: 0 };
    if (batch.pending++) batch.overlap = true;
    if (owner.pending?.force) batch.refresh = true;
    cancelRead(owner);
    async function finish(data) {
      const current = () => active() && !batch.overlap && !batch.refresh
        && (batch.observed === undefined || batch.observed === data?.manager_rev);
      let used = false;
      try {
        if (current() && typeof data?.manager_rev === "string" && data.manager_rev
          && typeof data.card_html === "string"
          && sameManager(target, { uid: String(data.manager_uid), career: String(data.career_id) })) {
          const parts = document.createRange().createContextualFragment(data.card_html);
          if (managerParts(parts, target)) used = merge(owner, parts, data.manager_rev, current);
        }
      } catch { /* A malformed action card can still be recovered from the read-only endpoint. */ }
      finally {
        if (--batch.pending === 0) {
          owner.actions = null;
          if (active() && (!used || !current())) refresh(owner, batch.refresh ? undefined : batch.observed);
        }
      }
    }
    return { mounted, finish };
  }

  // Children of `parent` in this order, moving or removing only what is out of place.
  function place(parent, wanted) {
    wanted.forEach((el, i) => {
      const at = parent.children[i];
      if (at !== el) parent.insertBefore(el, at || null);
    });
    Array.from(parent.children).slice(wanted.length).forEach((el) => el.remove());
  }

  // Reserve the current portrait's frame while the browser decodes that exact image.
  // A broken or slow file exposes its native fallback by the deadline. Other thumbnails
  // keep their normal browser loading policy, including laziness in unselected tabs.
  function readyPortrait(owner, image) {
    if (!image.isConnected || image.complete || !image.decode) return;
    image.style.opacity = "0";
    function finish() {
      if (owner.images.get(image) !== finish) return;
      owner.images.delete(image);
      clearTimeout(timer);
      image.style.opacity = "";
    }
    const timer = setTimeout(finish, 1500);
    owner.images.set(image, finish);
    image.decode().then(finish, finish);
  }

  // The key identifies the rendition, while the server can change its presentation
  // independently. Keep the picture's admission state, the quick form's in-flight
  // feedback and focused controls. Only reconcile server-owned fields.
  function patchCard(kept, incoming) {
    function attributes(selector, names) {
      const old = kept.querySelector(selector);
      const next = incoming.querySelector(selector);
      if (!old || !next) return;
      for (const name of names) {
        const value = next.getAttribute(name);
        if (old.getAttribute(name) === value) continue;
        if (value === null) old.removeAttribute(name);
        else old.setAttribute(name, value);
      }
    }
    attributes(".thumb-pic", ["href", "aria-label", "data-lightbox", "data-caption",
      "data-player", "data-made", "title"]);
    attributes(".thumb-pic img", ["alt"]);
    attributes(".gallery-tick", ["aria-label"]);
    attributes(".thumb-acts", ["aria-label", "action"]);
    attributes('.thumb-acts input[name="next"]', ["value"]);

    // An open lightbox can be showing this same picture during a sync. Its
    // caption's first child is the name, followed by the time and step count.
    // Keep the full image, zoom and navigation state while updating that name.
    const link = kept.querySelector(".thumb-pic");
    const lightbox = document.querySelector("#lightbox[open]");
    const large = lightbox?.querySelector(".lb-img");
    if (link && large && large.src === link.href) {
      const words = link.dataset.caption;
      const caption = lightbox.querySelector(".lb-caption");
      const name = caption.firstChild;
      const player = link.dataset.player;
      if (large.alt !== words) large.alt = words;
      if (player && name?.nodeName === "A") {
        if (name.getAttribute("href") !== player) name.href = player;
        if (name.textContent !== words) name.textContent = words;
      } else if (!player && name?.nodeType === 3) {
        if (name.textContent !== words) name.textContent = words;
      } else {
        const next = player ? document.createElement("a") : document.createTextNode(words);
        if (player) { next.href = player; next.textContent = words; }
        if (name) name.replaceWith(next);
        else caption.prepend(next);
      }
    }

    // Custom cards can gain or lose a club, or switch between a name link and
    // an ID when the person is absent from the save. Preserve existing links
    // when their content changes.
    let before = null;
    for (const selector of [".thumb-meta", ".thumb-club", ".thumb-name"]) {
      const old = kept.querySelector(selector);
      const next = incoming.querySelector(selector);
      if (!next) { old?.remove(); continue; }
      if (!old || old.tagName !== next.tagName) {
        if (old) old.replaceWith(next);
        else kept.insertBefore(next, before);
        before = next;
      } else {
        if (old.innerHTML !== next.innerHTML) old.innerHTML = next.innerHTML;
        if (old.tagName === "A" && old.getAttribute("href") !== next.getAttribute("href")) {
          old.setAttribute("href", next.getAttribute("href"));
        }
        before = old;
      }
    }
  }

  // The latest pictures: keep the cards shown, add a new one at the front, and let the others
  // glide to their new places.
  function mergePictures(oldSection, newSection) {
    const grid = oldSection.querySelector(".thumbs");
    const incoming = newSection.querySelector(".thumbs");
    if (!grid || !incoming) return null;
    const shown = new Map(Array.from(grid.children, (card) => [card.dataset.id, card]));
    const offset = (card) => {  // where a card sits within the grid, whatever moves above it
      const a = card.getBoundingClientRect();
      const g = grid.getBoundingClientRect();
      return { x: a.left - g.left, y: a.top - g.top };
    };
    const motion = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const was = motion ? new Map(Array.from(shown, ([id, card]) => [id, offset(card)])) : null;
    const fresh = [];
    const patches = [];
    const cards = Array.from(incoming.children, (card) => {
      const kept = shown.get(card.dataset.id);
      if (kept) { patches.push([kept, card]); return kept; }
      if (motion) {
        card.classList.add("fresh");
        card.addEventListener("animationend", function ended(e) {
          if (e.animationName !== "thumb-ring") return;
          card.classList.remove("fresh");
          card.removeEventListener("animationend", ended);
        });
      }
      fresh.push(...card.querySelectorAll("img[data-live-current]"));
      return card;
    });
    return {
      fresh,
      done() {
        // A card's buttons keep the keyboard's focus while the cards move (Phase 17f).
        const focused = grid.contains(document.activeElement) ? document.activeElement : null;
        patches.forEach(([kept, incoming]) => patchCard(kept, incoming));
        place(grid, cards);
        // A note under the cards (the Reload Skin hint, Phase 17i) is as the server sends it.
        oldSection.querySelectorAll(":scope > [data-note]").forEach((n) => n.remove());
        newSection.querySelectorAll(":scope > [data-note]").forEach((n) => oldSection.appendChild(n));
        if (focused && focused.isConnected && document.activeElement !== focused) {
          focused.focus({ preventScroll: true });
        }
        if (!motion) return;
        cards.forEach((card) => {
          const from = was.get(card.dataset.id);
          if (!from) return;
          const to = offset(card);
          const dx = from.x - to.x;
          const dy = from.y - to.y;
          if (!dx && !dy) return;
          card.animate(
            [{ transform: `translate(${dx}px, ${dy}px)` }, { transform: "none" }],
            { duration: 420, easing: "cubic-bezier(.2, .7, .2, 1)" },
          );
        });
      },
    };
  }

  // The sidebar on every page (Phase 17d): the state dots, the card's words and its Pause or
  // Resume, Review's count and Log's dot when the last sync went wrong.
  function sidebar(data) {
    const side = document.querySelector(".side");
    if (!side) return;
    if (data.state) {
      side.querySelectorAll(".dot-state").forEach((dot) => {
        dot.className = "dot-state state-" + data.state;
        if (data.label && dot.title) dot.title = data.label;
      });
      const words = side.querySelector("[data-side-text]");
      if (words && data.short) words.textContent = data.short;
      const pause = side.querySelector("[data-side-pause]");
      const resume = side.querySelector("[data-side-resume]");
      if (pause) pause.hidden = Boolean(data.paused || data.fault);
      if (resume) resume.hidden = !data.paused || Boolean(data.fault);
    }
    const warn = side.querySelector("[data-sync-warn]");
    if (warn) warn.hidden = !data.sync_warn;
    const link = side.querySelector('nav a[href="/review"]');
    if (!link) return;
    let count = link.querySelector(".count");
    if (data.review) {
      if (!count) {
        count = document.createElement("span");
        count.className = "count badge badge-count";
        link.appendChild(count);
      }
      count.textContent = Number(data.review).toLocaleString("en-US");
    } else if (count) {
      count.remove();
    }
  }

  function reload() {
    const report = document.querySelector("#bug-report[open]");
    if (!reloading) {
      reloading = true;
      if (session) cancelRead(session);
      session?.images.forEach((finish) => finish());
      if (report) report.setAttribute("data-reload", "");
      else location.reload();
    }
  }

  function receive(owner, name, data) {
    if (session !== owner || reloading) return;
    if (name === topic && data.portrait_instance && box.dataset.portraitInstance
      && data.portrait_instance !== box.dataset.portraitInstance) {
      // The whole page (including its form tokens) belongs to the previous application.
      reload();
      return;
    }
    if (name === "status") {
      if (String(data.career ?? "") !== document.body.dataset.viewCareer) {
        try { sessionStorage.removeItem("kitshot.gallery.picks"); } catch { /* Storage unavailable. */ }
        reload();
        return;
      }
      if (owner.statusRev !== data.rev) {
        owner.statusRev = data.rev;
        sidebar(data);
        if (data.selection_rev) {
          document.dispatchEvent(new CustomEvent("selection:revision", { detail: data.selection_rev }));
        }
      }
    }
    if (name === topic && (applied !== data.rev || owner.pending || owner.actions)) {
      refresh(owner, data.rev);
    }
  }

  const htmlTopics = ["status", "log", "pictures", "manager", "queue"];
  const mode = topic === "club" || htmlTopics.includes(topic) ? topic
    : document.querySelector("[data-save-status]") ? "settings" : "sidebar";
  const eventsURL = "/events?view=1&mode=" + mode;
  const topics = topic && mode === topic && topic !== "status" ? ["status", topic] : ["status"];
  async function poll(owner) {
    if (session !== owner || owner.polling || reloading) return;
    owner.polling = true;
    try {
      const res = await fetch(eventsURL + "&once=1", { signal: owner.abort.signal });
      if (res.ok) {
        const parts = await res.json();
        for (const name of topics) if (parts[name]) receive(owner, name, parts[name]);
      }
    } catch { /* The next poll retries. */ } finally {
      owner.polling = false;
    }
  }

  // A live section may survive a server restart or a file replacement while hidden.
  // Reconcile its keys once on return. An ordinary idle page only follows topic changes.
  const pictureView = topic === "pictures" || topic === "status";
  const hasPortraits = () => pictureView && box.querySelector("[data-pictures] [data-id], img[data-live-current]");
  const retried = new WeakSet();
  if (pictureView) box.addEventListener("error", async (event) => {
    const image = event.target;
    const src = image.getAttribute?.("src") || "";
    if (!session || !image.isConnected || image.tagName !== "IMG"
      || !/^\/pictures\/\d+\?size=\d+&v=[tu]1-/.test(src) || retried.has(image)) return;
    retried.add(image);
    const owner = session;
    await refresh(owner);
    // When the returned fragment kept the same element, retry its original source once.
    if (owner === session && image.isConnected && image.complete && !image.naturalWidth
      && image.getAttribute("src") === src) image.setAttribute("src", src);
  }, true);
  document.addEventListener("live:refresh", () => { if (session) refresh(session); });
  kitshotView.observe((visible) => {
    if (!visible) {
      if (session) {
        const old = session;
        session = null;
        if (old.pending || old.actions || hasPortraits()) applied = undefined;
        cancelRead(old);
        old.source?.close();
        old.abort.abort();
        old.images.forEach((finish) => finish());
        clearInterval(old.fallback);
        clearInterval(old.clock);
      }
      return;
    }
    const owner = { abort: new AbortController(), images: new Map() };
    session = owner;
    clocks();
    owner.clock = setInterval(() => { if (session === owner) clocks(); }, 1000);
    if (window.EventSource) {
      const source = new EventSource(eventsURL);
      owner.source = source;
      for (const name of topics) source.addEventListener(name, (event) => {
        if (session !== owner) return;
        let data;
        try { data = JSON.parse(event.data); } catch { return; }
        receive(owner, name, data);
      });
    } else {
      poll(owner);
      owner.fallback = setInterval(() => poll(owner), 3000);
    }
  });
  function gallerySelection(active) {
    if (gallerySelecting === active) return;
    gallerySelecting = active;
    applied = undefined;
    if (!session) return;
    if (active) {
      // Invalidate a GET that was already in flight before the first selection.
      cancelRead(session);
    } else {
      refresh(session);
    }
  }
  return { managerAction, gallerySelection, queueSelection: gallerySelection, clubView(merge) { clubMerge = merge; } };
})();

// Native lazy loading alone can fetch most of a 60-card wall. Keep URLs inert until
// their fixed-size links enter a one-row margin, including cards from a live update.
(function galleryViewport() {
  const wall = document.querySelector("[data-gallery-viewport]");
  if (!wall) return;
  let active = false;
  let observer;
  const waiting = new Map();
  function admit(frame, image) {
    if (observer) image.loading = "eager";
    if (image.dataset.gallerySrcset) image.srcset = image.dataset.gallerySrcset;
    image.src = image.dataset.gallerySrc;
    image.hidden = false;
    delete image.dataset.gallerySrc;
    delete image.dataset.gallerySrcset;
    observer?.unobserve(frame);
    waiting.delete(frame);
  }
  function reconcile() {
    if (!active) return;
    for (const frame of waiting.keys()) {
      if (!wall.contains(frame)) {
        observer.unobserve(frame);
        waiting.delete(frame);
      }
    }
    const visible = [];
    for (const image of wall.querySelectorAll("img[data-gallery-src]")) {
      const frame = image.parentElement;
      if (!observer) { admit(frame, image); continue; }
      if (waiting.has(frame)) continue;
      waiting.set(frame, image);
      observer.observe(frame);
      const rect = frame.getBoundingClientRect();
      if (rect.height && rect.bottom > 0 && rect.top < window.innerHeight
        && rect.right > 0 && rect.left < window.innerWidth) visible.push([frame, image]);
    }
    // Start the already visible rows now, without waiting another frame for the observer.
    for (const [frame, image] of visible) admit(frame, image);
  }
  document.addEventListener("live:after", reconcile);
  kitshotView.observe((visible) => {
    active = visible;
    if (!visible) {
      observer?.disconnect();
      observer = null;
      waiting.clear();
      return;
    }
    if (window.IntersectionObserver) {
      observer = new window.IntersectionObserver((entries, source) => {
        if (source !== observer || !active) return;
        for (const entry of entries) {
          const image = waiting.get(entry.target);
          if (entry.isIntersecting && image && wall.contains(entry.target)) admit(entry.target, image);
        }
      }, {rootMargin: "160px 0px"});
    }
    reconcile();
  });
})();

localTimes(document);
