// Each edit is scoped to the career that rendered the page.
"use strict";

(() => {
  const editor = document.getElementById("portrait-editor");
  if (!editor) return;
  const find = selector => editor.querySelector(selector);
  const messages = editor.dataset;
  const career = messages.careerId;
  const token = document.getElementById("csrf").value;
  const stage = find("[data-stage]");
  const preview = find("[data-preview]");
  const fileInput = find("[data-file]");
  const zoom = find("[data-zoom]");
  const background = find("[data-background]");
  const save = find("[data-save]");
  const unlock = find("[data-unlock]");
  const status = find("[data-editor-status]");
  const lookup = document.getElementById("portrait-lookup");
  let target;
  let source;
  let centerX, centerY, drag;
  let fileVersion = 0, cropVersion = 0;
  let maskTimer, masking = false, maskedBlob;
  let submitting = false;

  function setStatus(message = "", error = false) {
    status.textContent = message;
    status.classList.toggle("bad", error);
  }

  function setControls() {
    save.disabled = submitting || !source || (background.checked && !maskedBlob);
    for (const el of [unlock, zoom, background, find("[data-choose]"), find("[data-dismiss]")]) {
      el.disabled = submitting;
    }
  }

  function resetImage() {
    ++fileVersion;
    ++cropVersion;
    clearTimeout(maskTimer);
    source = null;
    maskedBlob = null;
    drag = null;
    fileInput.value = "";
    zoom.value = "1";
    background.checked = false;
    find("[data-crop]").hidden = true;
    find("[data-background-option]").hidden = true;
    find("[data-filename]").textContent = "";
    setStatus();
    setControls();
  }

  function openEditor(person, file, choose = true) {
    resetImage();
    target = person;
    find("[data-person]").textContent = person.name ? person.name + " · " + person.uid : person.uid;
    unlock.hidden = !person.custom_override;
    const current = find("[data-current]");
    current.hidden = !person.custom_override;
    if (person.custom_override) current.src = "/custom-portraits/" + person.uid + "/image?career_id=" + career;
    else current.removeAttribute("src");
    editor.showModal();
    if (file) loadImage(file);
    else if (choose) fileInput.click();
  }

  async function loadImage(file) {
    resetImage();
    const version = fileVersion;
    if (file.size > 16 * 1024 * 1024 || !(/\.(png|jpe?g|webp)$/i.test(file.name) ||
        ["image/png", "image/jpeg", "image/webp"].includes(file.type))) {
      setStatus(messages.fileError, true);
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      if (version !== fileVersion || !editor.open) return;
      if (image.naturalWidth * image.naturalHeight > 32000000) throw new Error();
      source = image;
      centerX = image.naturalWidth / 2;
      centerY = image.naturalHeight / 2;
      find("[data-filename]").textContent = file.name;
      find("[data-crop]").hidden = false;
      find("[data-background-option]").hidden = false;
      paintCrop();
      stage.focus();
    } catch {
      if (version === fileVersion) setStatus(messages.fileError, true);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
  const cropSize = () => Math.min(source.naturalWidth, source.naturalHeight) / Number(zoom.value);

  function renderPreview(image) {
    const ctx = preview.getContext("2d");
    ctx.clearRect(0, 0, preview.width, preview.height);
    ctx.drawImage(image, 0, 0, preview.width, preview.height);
  }

  function paintCrop() {
    if (!source || submitting) return;
    const size = cropSize();
    centerX = clamp(centerX, size / 2, source.naturalWidth - size / 2);
    centerY = clamp(centerY, size / 2, source.naturalHeight - size / 2);
    const ctx = stage.getContext("2d");
    ctx.clearRect(0, 0, stage.width, stage.height);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, centerX - size / 2, centerY - size / 2, size, size, 0, 0,
                  stage.width, stage.height);
    renderPreview(stage);
    ++cropVersion;
    maskedBlob = null;
    clearTimeout(maskTimer);
    setStatus(background.checked ? messages.preparing : "");
    setControls();
    if (background.checked && !drag) maskTimer = setTimeout(prepareMask, 350);
  }

  const png = () => new Promise((resolve, reject) => {
    stage.toBlob(blob => blob ? resolve(blob) : reject(new Error(messages.fileError)), "image/png");
  });

  async function post(path, body) {
    const reply = await fetch(path, {
      method: "POST", body,
      headers: { "X-CSRF-Token": token, ...(body ? { "Content-Type": "image/png" } : {}) }
    });
    if (!reply.ok) {
      const problem = await reply.json().catch(() => ({}));
      throw new Error(problem.error || messages.requestError);
    }
    return reply;
  }

  // Run at most one local matting job at a time. If the crop changes while it runs,
  // discard that result and prepare only the latest crop.
  async function prepareMask() {
    if (masking || !source || !background.checked || drag || submitting) return;
    masking = true;
    const version = cropVersion;
    try {
      const blob = await png();
      if (version !== cropVersion) return;
      const reply = await post("/custom-portraits/preview?career_id=" + career, blob);
      const matte = await reply.blob();
      if (version !== cropVersion) return;
      const bitmap = await createImageBitmap(matte);
      try {
        if (version !== cropVersion) return;
        renderPreview(bitmap);
        maskedBlob = matte;
        setStatus();
        setControls();
      } finally {
        bitmap.close();
      }
    } catch (err) {
      if (version === cropVersion) setStatus(err.message || messages.requestError, true);
    } finally {
      masking = false;
      if (version !== cropVersion && background.checked && !drag) {
        clearTimeout(maskTimer);
        maskTimer = setTimeout(prepareMask, 350);
      }
    }
  }

  async function submit(remove) {
    if (submitting || (!remove && save.disabled)) return;

    submitting = true;
    setControls();
    setStatus(messages.working);
    try {
      const root = "/custom-portraits/" + encodeURIComponent(target.uid);
      const path = remove ? root + "/remove?career_id=" + career :
        root + "?career_id=" + career + "&remove_background=false";
      const reply = await post(path, remove ? undefined : maskedBlob || await png());
      const result = await reply.json();
      if (!result.ok) throw new Error(result.error || messages.requestError);
      const page = new URL(location.href);
      page.searchParams.delete("err");
      page.searchParams.set("msg", result.message);
      location.replace(page.href);
    } catch (err) {
      setStatus(err.message || messages.requestError, true);
      submitting = false;
      setControls();
    }
  }

  stage.addEventListener("pointerdown", event => {
    if (!source || submitting || drag || event.button !== 0) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, centerX, centerY };
    stage.setPointerCapture(event.pointerId);
  });
  stage.addEventListener("pointermove", event => {
    if (!drag || drag.id !== event.pointerId) return;
    const scale = cropSize() / stage.getBoundingClientRect().width;
    centerX = drag.centerX - (event.clientX - drag.x) * scale;
    centerY = drag.centerY - (event.clientY - drag.y) * scale;
    paintCrop();
  });
  stage.addEventListener("lostpointercapture", () => {
    drag = null;
    if (background.checked && !maskedBlob) prepareMask();
  });
  stage.addEventListener("keydown", event => {
    if (!source || submitting) return;
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!move) return;
    event.preventDefault();
    const step = cropSize() / (event.shiftKey ? 8 : 64);
    centerX -= move[0] * step;
    centerY -= move[1] * step;
    paintCrop();
  });
  stage.addEventListener("wheel", event => {
    if (!source || submitting) return;
    event.preventDefault();
    zoom.value = String(clamp(Number(zoom.value) - Math.sign(event.deltaY) * 0.1, 1, 5));
    paintCrop();
  }, { passive: false });
  zoom.addEventListener("input", paintCrop);
  background.addEventListener("change", paintCrop);
  find("[data-choose]").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) loadImage(fileInput.files[0]);
  });
  save.addEventListener("click", () => submit(false));
  unlock.addEventListener("click", () => { if (window.confirm(messages.unlockConfirm)) submit(true); });
  editor.addEventListener("cancel", event => { if (submitting) event.preventDefault(); });
  editor.addEventListener("close", resetImage);
  for (const dialog of [editor, lookup].filter(Boolean)) {
    dialog.querySelector("[data-dismiss]").addEventListener("click", () => dialog.close());
  }

  const personFrom = element => ({
    uid: element.dataset.portraitTarget, name: element.dataset.name,
    custom_override: element.dataset.locked === "true"
  });
  // Dropping elsewhere in Chromium can navigate the entire desktop window to that file.
  for (const type of ["dragover", "drop"]) {
    document.addEventListener(type, event => {
      if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
    });
  }
  document.addEventListener("click", event => {
    const button = event.target.closest("[data-change-portrait], [data-remove-portrait]");
    if (!button) return;
    const person = personFrom(button.closest("[data-portrait-target]"));
    if (button.hasAttribute("data-remove-portrait")) {
      if (!window.confirm(messages.unlockConfirm)) return;
      openEditor(person, null, false);
      submit(true);
    } else {
      openEditor(person, null);
    }
  });
  for (const area of document.querySelectorAll(".portrait-target")) {
    area.addEventListener("dragover", event => {
      if (!event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
      area.classList.add("drop-ready");
    });
    area.addEventListener("dragleave", event => {
      if (!area.contains(event.relatedTarget)) area.classList.remove("drop-ready");
    });
    area.addEventListener("drop", event => {
      if (!event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      area.classList.remove("drop-ready");
      const file = event.dataTransfer.files[0];
      if (file) openEditor(personFrom(area), file);
    });
  }

  if (!lookup) return;
  const query = lookup.querySelector("input");
  const results = lookup.querySelector("[data-results]");
  const searchStatus = lookup.querySelector("[data-search-status]");
  let searchVersion = 0, searchTimer;
  function clearResults() {
    clearTimeout(searchTimer);
    ++searchVersion;
    results.replaceChildren();
    searchStatus.textContent = "";
  }
  async function search() {
    clearResults();
    const value = query.value.trim();
    if (!value) return;
    const version = searchVersion;
    searchStatus.textContent = messages.loading;
    try {
      const params = new URLSearchParams({ career_id: career, q: value });
      const reply = await fetch("/custom-portraits/search?" + params);
      const data = await reply.json();
      if (version !== searchVersion) return;
      if (!reply.ok) throw new Error(data.error || (typeof data.detail === "string" && data.detail) || messages.requestError);
      for (const person of data.players) {
        const row = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        const name = document.createElement("strong");
        name.textContent = person.name || String(person.uid);
        button.append(name);
        const info = document.createElement("span");
        info.textContent = [person.name && person.uid, person.club,
                            person.custom_override && messages.badge].filter(Boolean).join(" · ");
        button.append(info);
        button.addEventListener("click", () => {
          lookup.close();
          openEditor(person, null, !person.custom_override);
        });
        row.append(button);
        results.append(row);
      }
      searchStatus.textContent = data.players.length ? "" : messages.noResults;
    } catch (err) {
      if (version === searchVersion) searchStatus.textContent = err.message || messages.requestError;
    }
  }
  document.querySelector("[data-portrait-lookup]").addEventListener("click", () => {
    query.value = "";
    clearResults();
    lookup.showModal();
    query.focus();
  });
  lookup.addEventListener("close", clearResults);
  lookup.querySelector("form").addEventListener("submit", event => {
    event.preventDefault();
    search();
  });
  query.addEventListener("input", () => {
    clearResults();
    searchTimer = setTimeout(search, 220);
  });
})();
