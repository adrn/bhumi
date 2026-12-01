// Step through a user-supplied list of source_ids (landing, source and
// not-found pages). The list lives only in this browser (localStorage, one
// list per release); nothing is uploaded. Ids are kept as strings: Gaia
// source_ids exceed 2^53, beyond which JS numbers lose precision.
//
// Page globals (set by the templates): LIST_RELEASE, LIST_RELEASE_LABEL,
// LIST_URL_BASE, LIST_MAX_IDS, LIST_CURRENT_ID (null on the landing page).

const INT64_MAX = 9223372036854775807n;

function listStorageKey() {
  return `bhumi-source-list-${LIST_RELEASE}`;
}

/**
 * Parse pasted/uploaded text into source_id strings.
 * Accepts bare ids and "Gaia DRn <id>" designations (DRn must be this
 * release), separated by whitespace, commas, semicolons or newlines. Words
 * such as a CSV header ("source_id") are ignored silently.
 * Returns {ids, invalid, otherRelease, duplicates, total, truncated}.
 */
function parseSourceList(text, releaseLabel, maxIds) {
  const ownRelease = releaseLabel.split(" ").pop().toUpperCase(); // "DR4"
  // Join "Gaia DRn 123" into one token before splitting
  const normalized = text.replace(/gaia\s+(e?dr\d+)\s+(\d+)/gi, "Gaia_$1_$2");
  const tokens = normalized.split(/[\s,;]+/).filter(Boolean);
  const ids = [];
  const seen = new Set();
  let invalid = 0;
  let otherRelease = 0;
  let duplicates = 0;
  for (const token of tokens) {
    let digits = token;
    const m = token.match(/^Gaia_(e?dr\d+)_(\d+)$/i);
    if (m) {
      if (m[1].toUpperCase() !== ownRelease) {
        otherRelease += 1;
        continue;
      }
      digits = m[2];
    } else if (!/^\d+$/.test(token)) {
      // Header words / column names are not counted as errors
      if (!/^[A-Za-z_][\w.]*$/.test(token)) invalid += 1;
      continue;
    }
    const normalizedId = digits.replace(/^0+(?=\d)/, "");
    if (BigInt(normalizedId) > INT64_MAX) {
      invalid += 1;
      continue;
    }
    if (seen.has(normalizedId)) {
      duplicates += 1;
      continue;
    }
    seen.add(normalizedId);
    ids.push(normalizedId);
  }
  const total = ids.length;
  return {
    ids: ids.slice(0, maxIds),
    total,
    truncated: total > maxIds,
    invalid,
    otherRelease,
    duplicates,
  };
}

function loadSourceList() {
  try {
    const stored = JSON.parse(localStorage.getItem(listStorageKey()) || "null");
    if (stored && Array.isArray(stored.ids) && stored.ids.length) return stored;
  } catch (_) {}
  return null;
}

function saveSourceList(ids) {
  try {
    localStorage.setItem(listStorageKey(), JSON.stringify({ ids, created: Date.now() }));
    return true;
  } catch (_) {
    return false;
  }
}

function clearSourceList() {
  try {
    localStorage.removeItem(listStorageKey());
  } catch (_) {}
}

function sourceUrl(id) {
  return `${LIST_URL_BASE}/?source_id=${id}`;
}

// -- landing page form ------------------------------------------------------

function initSourceListForm() {
  const form = document.getElementById("source-list-form");
  if (!form) return;
  const textarea = form.querySelector("textarea");
  const fileInput = form.querySelector('input[type="file"]');
  const status = document.getElementById("source-list-status");

  const resume = document.getElementById("source-list-resume");
  const existing = loadSourceList();
  if (existing && resume) {
    resume.innerHTML = "";
    const link = document.createElement("a");
    const at = Math.max(0, existing.ids.indexOf(existing.current));
    link.href = sourceUrl(existing.ids[at]);
    link.textContent = `Resume your list (source ${at + 1} of ${existing.ids.length})`;
    resume.append(link, " · ");
    const clear = document.createElement("button");
    clear.type = "button";
    clear.className = "link-btn";
    clear.textContent = "Clear it";
    clear.addEventListener("click", () => {
      clearSourceList();
      resume.hidden = true;
    });
    resume.append(clear);
    resume.hidden = false;
  }

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file) return;
    if (file.size > 2_000_000) {
      status.textContent = "That file is too large (over 2 MB).";
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      textarea.value = reader.result;
      status.textContent = `Loaded ${file.name}.`;
    };
    reader.readAsText(file);
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const result = parseSourceList(textarea.value, LIST_RELEASE_LABEL, LIST_MAX_IDS);
    if (!result.ids.length) {
      status.textContent = `No ${LIST_RELEASE_LABEL} source IDs found.`;
      return;
    }
    const notes = [];
    if (result.truncated) {
      notes.push(`Using the first ${LIST_MAX_IDS} of ${result.total} IDs.`);
    }
    const count = (k, one, many) => `${k} ${k === 1 ? one : many}`;
    if (result.invalid) {
      notes.push(`Skipped ${count(result.invalid, "entry that is not a source ID", "entries that are not source IDs")}.`);
    }
    if (result.otherRelease) {
      notes.push(`Skipped ${count(result.otherRelease, "designation", "designations")} from another Gaia release.`);
    }
    if (result.duplicates) {
      notes.push(`Removed ${count(result.duplicates, "duplicate", "duplicates")}.`);
    }
    if (!saveSourceList(result.ids)) {
      status.textContent = "Your browser blocked local storage, so the list can't be kept.";
      return;
    }
    if (notes.length) {
      // Show what was dropped briefly, then go
      status.textContent = notes.join(" ") + " Opening the first source…";
      setTimeout(() => (window.location.href = sourceUrl(result.ids[0])), 1500);
    } else {
      window.location.href = sourceUrl(result.ids[0]);
    }
  });
}

// -- navigation bar (source and not-found pages) ------------------------------

function initSourceListBar() {
  const bar = document.getElementById("source-list-bar");
  if (!bar || LIST_CURRENT_ID === null) return;
  const list = loadSourceList();
  if (!list) return;
  const i = list.ids.indexOf(String(LIST_CURRENT_ID));
  if (i < 0) return;
  try {
    // Remember where the visitor is, for "Resume" on the landing page
    localStorage.setItem(listStorageKey(), JSON.stringify({ ...list, current: list.ids[i] }));
  } catch (_) {}
  const n = list.ids.length;
  const prev = i > 0 ? list.ids[i - 1] : null;
  const next = i < n - 1 ? list.ids[i + 1] : null;

  const link = (id, text, title) => {
    const el = document.createElement(id ? "a" : "span");
    el.className = "ext-link-btn" + (id ? "" : " disabled");
    el.textContent = text;
    if (id) {
      el.href = sourceUrl(id);
      el.title = title;
    }
    return el;
  };
  const position = document.createElement("span");
  position.className = "source-list-position";
  position.textContent = `Source ${i + 1} of ${n} in your list`;
  const exit = document.createElement("button");
  exit.type = "button";
  exit.className = "link-btn";
  exit.textContent = "Exit list";
  exit.addEventListener("click", () => {
    clearSourceList();
    bar.hidden = true;
  });
  bar.replaceChildren(
    link(prev, "◀ Previous", "Previous source (← key)"),
    position,
    link(next, "Next ▶", "Next source (→ key)"),
    exit,
  );
  bar.hidden = false;

  // Warm the server caches for the next page
  if (next) {
    const hint = document.createElement("link");
    hint.rel = "prefetch";
    hint.href = sourceUrl(next);
    document.head.append(hint);
  }

  document.addEventListener("keydown", (event) => {
    if (bar.hidden || event.altKey || event.ctrlKey || event.metaKey) return;
    const target = event.target;
    if (target.closest("input, textarea, select, [contenteditable]")) return;
    if (event.key === "ArrowLeft" && prev) window.location.href = sourceUrl(prev);
    if (event.key === "ArrowRight" && next) window.location.href = sourceUrl(next);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initSourceListForm();
  initSourceListBar();
});
