// Settings panel navigation and cutout status lifecycle.
"use strict";

// Model availability and the active career's queue can change while Settings is open.
let cutoutOwner;
const boundCutoutControls = new WeakSet();
function registerCutout() {
  const box = document.querySelector("[data-cutout-status]");
  if (cutoutOwner && cutoutOwner.box === box) { cutoutOwner.update(); return; }
  cutoutOwner?.stop();
  cutoutOwner = null;
  if (!box) return;
  const control = box.closest(".portrait-style");
  if (!control) throw new Error("Missing cutout controls");
  const selected = () => document.querySelector("[data-cutout-status]") === box && !box.closest("[data-tab-panel]")?.hidden && ["cutout", "gunzo"].includes(control.querySelector('[name="picture.background"]:checked')?.value);
  let timer;
  let request = null;
  let displayed = box.innerHTML.trim();
  function schedule(delay) {
    clearTimeout(timer);
    if (kitshotView.visible() && selected()) {
      timer = setTimeout(refresh, delay ?? (box.querySelector("[data-cutout-progress]") ? 3000 : 30000));
    }
  }
  async function refresh() {
    clearTimeout(timer);
    if (request || !kitshotView.visible() || !selected()) return;
    const current = new AbortController();
    request = current;
    try {
      const res = await fetch("/settings/cutout/status", { cache: "no-store", signal: current.signal });
      if (res.ok) {
        const html = await res.text();
        if (request === current && selected() && html.trim() !== displayed) {
          displayed = html.trim();
          box.innerHTML = html;
        }
      }
    } catch { /* Keep the last status if the app is restarting. */ } finally {
      if (request === current) {
        request = null;
        schedule();
      }
    }
  }
  const stop = () => {
    clearTimeout(timer);
    request?.abort();
    request = null;
  };
  let active = false;
  const update = (resume = false) => {
    const visible = kitshotView.visible() && selected();
    if (!visible) stop();
    else if (!active) {
      if (resume) refresh(); else schedule();
    }
    active = visible;
  };
  const backgroundChanged = () => {
    stop();
    active = false;
    update(true);
  };
  const resetBackground = () => {
    // The autosave form sets the default later in this click.
    stop();
    active = false;
    if (kitshotView.visible()) timer = setTimeout(() => update(true), 0);
  };
  cutoutOwner = { box, control, stop, update, backgroundChanged, resetBackground };
  if (!boundCutoutControls.has(control)) {
    boundCutoutControls.add(control);
    control.addEventListener("change", (e) => {
      if (e.target.name === "picture.background" && cutoutOwner?.control === control) {
        cutoutOwner.backgroundChanged();
      }
    });
    control.addEventListener("click", (e) => {
      const reset = e.target.closest("[data-use-default]");
      if (reset?.closest("[data-field]")?.querySelector('[name="picture.background"]') &&
          cutoutOwner?.control === control) {
        cutoutOwner.resetBackground();
      }
    });
  }
  update();
}
function mountCutout() {
  try { registerCutout(); }
  catch (error) {
    cutoutOwner?.stop();
    cutoutOwner = null;
    console.error("Cutout status", error);
  }
}
// Observe before the lazy tab owner so foregrounding performs an immediate
// read even if redisplaying the active panel would normally schedule a timer.
kitshotView.observe(() => cutoutOwner?.update(true));
mountCutout();
document.addEventListener("live:after", mountCutout);

(function settingsTabs() {
  const nav = document.querySelector("[data-tab-pills]");
  if (!nav) return;
  if (typeof autosave === "undefined" || settingsEdits === null) {
    const feedback = document.querySelector("[data-panel-feedback]");
    if (feedback) feedback.hidden = false;
    return;
  }
  const links = Array.from(nav.querySelectorAll("[data-tab]"));
  const names = links.map((link) => link.dataset.tab);
  const panels = new Map(Array.from(document.querySelectorAll("[data-tab-panel]"), (panel) => [panel.dataset.tabPanel, panel]));
  const endpoint = nav.dataset.panelUrl;
  const feedback = document.querySelector("[data-panel-feedback]");
  const stale = new Set();
  let revision = nav.dataset.selectionRev;
  let historyRevision = nav.dataset.historyRev;
  let deferredRead = false;
  let wanted = names[0];
  let scrollId = "";
  let request;
  let suspended = false;
  const anchors = JSON.parse(nav.dataset.anchors || "{}");
  document.documentElement.classList.add("tabs-on");

  function display(name) {
    panels.forEach((panel, tab) => { panel.hidden = tab !== name; });
    links.forEach((link) => {
      const on = link.dataset.tab === name;
      link.classList.toggle("on", on);
      if (on) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    mountCutout();
    try {
      if (typeof pluginStatusReader !== "undefined") {
        pluginStatusReader.mount(name === "system" ? panels.get(name)?.querySelector("[data-plugin-read]") : null);
      }
    } catch (error) { console.error("Plugin status", error); }
  }

  function cancel() {
    request?.abort();
    request = null;
    nav.removeAttribute("aria-busy");
  }

  function editing(panel) {
    if (!panel) return false;
    return settingsEdits.busy() || panel.contains(document.activeElement)
      || Array.from(panel.querySelectorAll('input[name="folder"], input[name="model_folder"], input[name="fm_install"]'))
        .some((input) => input.value !== input.defaultValue);
  }

  function scroll() {
    if (scrollId) document.getElementById(scrollId)?.scrollIntoView({ block: "start" });
  }

  async function activate() {
    const name = wanted;
    const old = panels.get(name);
    if (feedback) feedback.hidden = true;
    display(name);
    if (old && (!stale.has(name) || editing(old))) { scroll(); return; }
    if (!endpoint || suspended || request) return;
    const owner = new AbortController();
    request = owner;
    nav.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(endpoint + name, { cache: "no-store", signal: owner.signal });
      if (!response.ok) throw new Error();
      const html = await response.text();
      if (request !== owner) return;
      if (response.headers.get("X-Settings-Career") !== document.body.dataset.viewCareer) {
        suspended = true;
        location.reload();
        return;
      }
      // A different settings history may also change the language, validation rules
      // or controls of the visible page. Reload its shared bar and the bookmarked tab.
      if (response.headers.get("X-Settings-History") !== historyRevision) {
        if (settingsEdits.busy()) deferredRead = true;
        else { suspended = true; location.reload(); }
        return;
      }
      // A panel absent from an in-flight save's view hint needs a post-save read.
      if (settingsEdits.posting()) { deferredRead = true; return; }
      if (editing(old)) return;
      const fragment = document.createRange().createContextualFragment(html);
      const panel = fragment.firstElementChild;
      if (fragment.childElementCount !== 1 || panel?.dataset.tabPanel !== name) throw new Error();
      if (old) old.replaceWith(panel);
      else document.querySelector(".tab-panels").append(panel);
      panels.set(name, panel);
      stale.delete(name);
      const fresh = response.headers.get("X-Settings-Revision");
      if (fresh !== revision) {
        panels.forEach((_, other) => { if (other !== name) stale.add(other); });
        revision = fresh;
      }
      settingsEdits.register();
      settingsEdits.showLegend(response.headers.get("X-Settings-Changed") === "1");
      mountFolders(panel);
      panel.querySelectorAll("[data-hold-details]").forEach(loadHeldThumbnails);
      localTimes(panel);
      display(name);
      scroll();
    } catch {
      if (request === owner && feedback) feedback.hidden = false;
    } finally {
      if (request === owner) cancel();
    }
  }

  function apply() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { id = ""; }
    const legacy = id.startsWith("section-") ? id.slice(8).split("-")[0] : id;
    const tab = id.startsWith("tab-") ? id.slice(4) : "";
    const mounted = id ? document.getElementById(id)?.closest("[data-tab-panel]") : null;
    const name = names.includes(tab) ? tab : (anchors[tab] || mounted?.dataset.tabPanel || anchors[legacy]);
    scrollId = tab || !name ? "" : id;
    const next = names.includes(name) ? name : (id === "history" ? wanted : names[0]);
    if (next !== wanted) cancel();
    wanted = next;
    activate();
  }

  function navigate(link) {
    const hash = "#tab-" + link.dataset.tab;
    if (location.hash !== hash) history.pushState(null, "", hash);
    apply();
  }
  nav.addEventListener("click", (e) => {
    const link = e.target.closest("[data-tab]");
    if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    navigate(link);
  });
  nav.addEventListener("keydown", (e) => {
    const index = links.indexOf(e.target);
    if (index < 0) return;
    const keys = { ArrowLeft: (index + links.length - 1) % links.length,
      ArrowRight: (index + 1) % links.length, Home: 0, End: links.length - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    const link = links[keys[e.key]];
    link.focus();
    navigate(link);
  });
  function revealError(input) {
    const panel = input.closest("[data-tab-panel]");
    if (panel?.hidden) {
      navigate(links.find((link) => link.dataset.tab === panel.dataset.tabPanel));
      input.focus();
    }
  }
  const hooks = { revealError };
  window.addEventListener("hashchange", apply);
  if (endpoint) {
    feedback.querySelector("[data-panel-retry]").addEventListener("click", activate);
    hooks.settled = () => {
      if (deferredRead && !suspended) {
        deferredRead = false;
        cancel();
        activate();
      }
    };
    hooks.saved = (data) => {
      historyRevision = data.history_rev;
      nav.dataset.historyRev = historyRevision;
      // A save already reconciled every mounted form in place. A read started before
      // that save, however, must be issued again to avoid resurrecting earlier values.
      if (data.changed && request) {
        deferredRead = true;
        cancel();
      }
    };
    document.addEventListener("selection:revision", (e) => {
      if (revision === e.detail) return;
      revision = e.detail;
      // A local save updated the counts, fields and roles together in place.
      if (document.querySelector("[data-tier-numbers]")?.dataset.selectionRev === revision) return;
      panels.forEach((_, tab) => stale.add(tab));
      cancel();
      activate();
    });
    suspended = !kitshotView.visible();
    kitshotView.observe((visible) => {
      if (suspended === !visible) return;
      suspended = !visible;
      if (suspended) cancel(); else activate();
    });
  }
  settingsEdits?.setPanelHooks(hooks);
  apply();
})();
