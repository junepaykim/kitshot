// Advanced settings history drawer.
"use strict";

// Recent changes in a drawer at the right of the Advanced page (Phase 17j). History (N) in the bar
// opens and closes it; × and Esc close it. "Undo" on an entry works from inside it (the settings
// script above waits for a save on its way). It stays open after the page reloads, as after an
// Undo, while the window is open. Without the script it is at the bottom of the page and
// History (N) is a link to it.
(function historyDrawer() {
  const drawer = document.querySelector("[data-history-drawer]");
  const opener = document.querySelector("[data-history-open]");
  if (!drawer || !opener) return;
  const closer = drawer.querySelector("[data-history-close]");
  const KEY = "kitshot.history-open";
  let remembered = false;
  try { remembered = sessionStorage.getItem(KEY) === "1"; } catch (e) { /* no storage */ }
  document.documentElement.classList.add("drawer-on");
  closer.hidden = false;
  const set = (open, focus) => {
    drawer.hidden = !open;
    opener.setAttribute("aria-expanded", String(open));
    opener.classList.toggle("on", open);
    try { sessionStorage.setItem(KEY, open ? "1" : "0"); } catch (e) { /* no storage */ }
    if (focus) (open ? closer : opener).focus();
  };
  opener.addEventListener("click", (e) => {
    e.preventDefault();
    set(drawer.hidden, true);
  });
  closer.addEventListener("click", () => set(false, true));
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || drawer.hidden || document.querySelector("dialog[open]")) return;
    set(false, drawer.contains(document.activeElement));
  });
  window.addEventListener("hashchange", () => { if (location.hash === "#history") set(true, false); });
  set(remembered || location.hash === "#history", false);
})();
