// Kitshot live updates: SSE stream, section diffing, sidebar sync, and initial clock/time pass.
"use strict";

// Live pages (Phase 12d). The server says when a part of the page has changed (server-sent
// events from /events, one topic per part: "status" on the dashboard, "log" on the Log page);
// the page then fetches that part again. The sidebar's card, dots and review count follow on
// every page. When the career changes (the first sync, or a save of another career), the whole
// page is out of date: it reloads. Without EventSource the part is fetched every 3 s instead.
(function live() {
  const box = document.querySelector("[data-refresh]");
  const topic = box ? box.dataset.topic : null;
  const career = () => {
    const mark = box && box.querySelector("[data-career]");
    return mark ? mark.dataset.career : null;
  };
  let busy = false;
  let again = false;
  let stale = false;

  // A part comes back as sections with ids. A section the server sends as it did last time
  // keeps its elements, so no picture in it is drawn again; the latest pictures keep theirs
  // and only a new one is added. New pictures are decoded before they show.
  const key = (el) => {
    const copy = el.cloneNode(true);  // the ticking clock and the done-at time are not a change
    copy.querySelectorAll("[data-elapsed], [data-done-in]").forEach((t) => { t.textContent = ""; });
    return copy.outerHTML;
  };
  const sent = new Map();
  if (box) Array.from(box.children).forEach((el) => { if (el.id) sent.set(el.id, key(el)); });

  async function refresh() {
    if (!box) return;
    if (document.hidden) { stale = true; return; }
    if (busy) { again = true; return; }
    busy = true;
    try {
      const res = await fetch(box.dataset.refresh, { headers: { "Accept": "text/html" } });
      if (res.ok) {
        const before = career();
        const parts = document.createRange().createContextualFragment(await res.text());
        const wanted = [];
        const fresh = [];
        const after = [];
        let refocus = null;
        for (const el of Array.from(parts.children)) {
          const old = el.id ? box.querySelector(":scope > #" + CSS.escape(el.id)) : null;
          const html = el.id ? key(el) : null;
          if (old && sent.get(el.id) === html) { wanted.push(old); continue; }
          if (el.id) sent.set(el.id, html);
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
          if (old) old.querySelectorAll("input[name]:not([type=hidden])").forEach((input) => {
            const twin = el.querySelector(`input[name="${CSS.escape(input.name)}"]`);
            if (!twin || twin.type !== input.type) return;
            if (input.value !== input.defaultValue) twin.value = input.value;
            if (document.activeElement === input) {
              refocus = [twin, input.selectionStart, input.selectionEnd];
            }
          });
          wanted.push(el);
          fresh.push(...el.querySelectorAll("img"));
        }
        await decoded(fresh);
        // A page's own script keeps what the part's elements held (the Log's scroll, Phase 17i).
        document.dispatchEvent(new CustomEvent("live:before"));
        place(box, wanted);
        after.forEach((done) => done());
        document.dispatchEvent(new CustomEvent("live:after"));
        if (refocus) {
          const [input, start, end] = refocus;
          input.focus();
          try { input.setSelectionRange(start, end); } catch (e) { /* not a text box */ }
        }
        localTimes(box);
        clocks();
        if (before !== null && career() !== before) location.reload();
      }
    } catch (e) { /* the server may be restarting */ }
    finally {
      busy = false;
      if (again) { again = false; refresh(); }
    }
  }

  // Children of `parent` in this order, moving or removing only what is out of place.
  function place(parent, wanted) {
    wanted.forEach((el, i) => {
      const at = parent.children[i];
      if (at !== el) parent.insertBefore(el, at || null);
    });
    Array.from(parent.children).slice(wanted.length).forEach((el) => el.remove());
  }

  // Images loaded and decoded before they show, so none flashes in (at most 1.5 s).
  function decoded(images) {
    const all = images.map((img) => {
      img.loading = "eager";
      return img.decode().catch(() => {});
    });
    return Promise.race([Promise.all(all), new Promise((ok) => setTimeout(ok, 1500))]);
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
    const was = new Map(Array.from(shown, ([id, card]) => [id, offset(card)]));
    const fresh = [];
    const cards = Array.from(incoming.children, (card) => {
      const kept = shown.get(card.dataset.id);
      if (kept) return kept;
      card.classList.add("fresh");
      card.addEventListener("animationend", function ended(e) {
        if (e.animationName !== "thumb-ring") return;  // the last of its animations
        card.classList.remove("fresh");
        card.removeEventListener("animationend", ended);
      });
      fresh.push(...card.querySelectorAll("img"));
      return card;
    });
    return {
      fresh,
      done() {
        // A card's buttons keep the keyboard's focus while the cards move (Phase 17f).
        const focused = grid.contains(document.activeElement) ? document.activeElement : null;
        place(grid, cards);
        // A note under the cards (the Reload Skin hint, Phase 17i) is as the server sends it.
        oldSection.querySelectorAll(":scope > [data-note]").forEach((n) => n.remove());
        newSection.querySelectorAll(":scope > [data-note]").forEach((n) => oldSection.appendChild(n));
        if (focused && focused.isConnected && document.activeElement !== focused) {
          focused.focus({ preventScroll: true });
        }
        if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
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
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && stale) { stale = false; refresh(); }
  });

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

  // A button of the page's own (the worker's) changed something: fetch the part at once.
  document.addEventListener("live:refresh", () => refresh());

  if (!window.EventSource) {
    if (box) setInterval(refresh, 3000);
    return;
  }
  // The part as the page was drawn: its fingerprint, so the first event only fetches it again
  // if something changed between drawing the page and the stream opening.
  const seen = {};
  if (box && topic) seen[topic] = box.dataset.rev;
  const source = new EventSource("/events");
  ["status", "log", "pictures", "manager"].forEach((name) => {
    source.addEventListener(name, (e) => {
      let data;
      try { data = JSON.parse(e.data); } catch (err) { return; }
      if (name === "status") {
        sidebar(data);
        if (data.selection_rev) document.dispatchEvent(new CustomEvent("selection:revision", { detail: data.selection_rev }));
      }
      if (name === topic && seen[name] !== data.rev) refresh();
      seen[name] = data.rev;
    });
  });
})();

// Run initial clocks and local times after live() snapshots the server-rendered DOM.
setInterval(clocks, 1000);
clocks();

// Times on every page (the settings history, the dashboard's pictures) in this PC's local time.
localTimes(document);
