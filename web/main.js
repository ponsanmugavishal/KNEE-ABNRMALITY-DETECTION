"use strict";
const $ = (id) => document.getElementById(id);
const tasks = ["abnormal", "acl", "meniscus"],
  names = ["Abnormality", "ACL tear", "Meniscus tear"],
  planes = ["axial", "coronal", "sagittal"];
const statusNames = {
  ready: "Ready for analysis",
  processing: "Processing",
  review: "Awaiting review",
  completed: "Completed",
  failed: "Analysis failed",
};
let session = null,
  cases = [],
  activeCase = null,
  page = "worklist",
  activeTab = "images",
  pollTimer = null,
  toastTimer = null,
  caseEpoch = 0,
  loadingCase = false;
let sliceIndices = {},
  imageTimers = {},
  reviewDirty = false;
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const date = (value) =>
  new Date(value).toLocaleString(undefined, {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
const badge = (status) =>
  `<span class="badge ${esc(status)}">${esc(statusNames[status] || status)}</span>`;

function toast(message, error = false) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").classList.toggle("error", error);
  $("toast").hidden = false;
  toastTimer = setTimeout(() => ($("toast").hidden = true), 5000);
}
async function api(path, options = {}) {
  const headers = { ...options.headers };
  if (options.body && !(options.body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(options.body);
  }
  if (session?.csrf) headers["X-CSRF-Token"] = session.csrf;
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    let data;
    try {
      data = await response.json();
    } catch {
      data = { detail: "The application did not respond. Try again." };
    }
    if (response.status === 401 && path !== "/api/login") {
      clearTimeout(pollTimer);
      activeCase = null;
      session = null;
      showAuth(false);
    }
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Check the form fields and try again.",
    );
  }
  return response.json();
}
function showAuth(setup) {
  $("workspace").hidden = true;
  $("auth-screen").hidden = false;
  $("name-label").hidden = !setup;
  $("auth-name").required = setup;
  $("password-help").hidden = !setup;
  $("auth-password").minLength = setup ? 12 : 1;
  $("auth-password").autocomplete = setup ? "new-password" : "current-password";
  $("auth-title").textContent = setup
    ? "Your workspace starts here."
    : "Welcome back.";
  $("auth-description").textContent = setup
    ? "Create the first staff account on this laptop."
    : "Sign in to your local review workspace.";
  $("auth-submit").textContent = setup ? "Create local account →" : "Sign in →";
  $("auth-form").dataset.setup = String(setup);
}
async function boot() {
  try {
    session = await api("/api/session");
    if (!session.authenticated) {
      showAuth(session.needs_setup);
      return;
    }
    $("auth-screen").hidden = true;
    $("workspace").hidden = false;
    $("staff-name").textContent = session.name;
    $("staff-avatar").textContent = session.name
      .split(/\s+/)
      .map((x) => x[0])
      .slice(0, 2)
      .join("")
      .toUpperCase();
    await showPage("worklist");
  } catch (e) {
    showAuth(false);
    $("auth-error").textContent = e.message;
  }
}
$("auth-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const button = $("auth-submit"),
    setup = e.currentTarget.dataset.setup === "true";
  button.disabled = true;
  $("auth-error").textContent = "";
  try {
    const body = {
      username: $("auth-username").value,
      password: $("auth-password").value,
      name: $("auth-name").value,
    };
    if (setup) await api("/api/setup", { method: "POST", body });
    await api("/api/login", { method: "POST", body });
    $("auth-password").value = "";
    await boot();
  } catch (err) {
    $("auth-error").textContent = err.message;
  } finally {
    button.disabled = false;
  }
});
$("logout").addEventListener("click", async () => {
  if (!canLeave()) return;
  try {
    await api("/api/logout", { method: "POST" });
    clearTimeout(pollTimer);
    caseEpoch++;
    activeCase = null;
    reviewDirty = false;
    session = null;
    showAuth(false);
  } catch (e) {
    toast(e.message, true);
  }
});
function canLeave() {
  return (
    !reviewDirty ||
    window.confirm("You have unsaved review notes. Leave without saving them?")
  );
}
window.addEventListener("beforeunload", (e) => {
  if (reviewDirty) {
    e.preventDefault();
    e.returnValue = "";
  }
});
document.querySelectorAll("[data-page]").forEach((b) =>
  b.addEventListener("click", () => {
    if (canLeave())
      showPage(b.dataset.page).catch((e) => toast(e.message, true));
  }),
);
document.querySelector(".sidebar .brand").addEventListener("click", (e) => {
  e.preventDefault();
  if (canLeave()) showPage("worklist").catch((e) => toast(e.message, true));
});
async function showPage(next) {
  page = next;
  caseEpoch++;
  activeCase = null;
  reviewDirty = false;
  clearTimeout(pollTimer);
  $("case-page").hidden = true;
  $("list-page").hidden = next === "about";
  $("about-page").hidden = next !== "about";
  $("page-label").textContent =
    next === "about"
      ? "About the model"
      : next === "reports"
        ? "Completed reviews"
        : "Examinations";
  document
    .querySelectorAll("[data-page]")
    .forEach((b) => b.classList.toggle("active", b.dataset.page === next));
  if (next !== "about") {
    $("list-title").textContent =
      next === "reports" ? "Completed reviews" : "Examination worklist";
    $("list-description").textContent =
      next === "reports"
        ? "Revisit your reviewed examinations and export their reports."
        : "From the first view to the final review. Keep every examination in focus.";
    $("table-title").textContent =
      next === "reports" ? "Reviewed examinations" : "All examinations";
    $("status-filter").hidden = next === "reports";
    await refreshCases();
  }
}
async function refreshCases() {
  const rows = await api("/api/cases");
  cases = rows;
  renderList();
  clearTimeout(pollTimer);
  if (
    !activeCase &&
    page !== "about" &&
    cases.some((c) => c.status === "processing")
  )
    pollTimer = setTimeout(
      () => refreshCases().catch((e) => toast(e.message, true)),
      3000,
    );
}
function renderList() {
  const metrics = [
    ["Total examinations", cases.length, "All saved cases", "▦"],
    [
      "Ready / processing",
      cases.filter((c) => ["ready", "processing"].includes(c.status)).length,
      "Prepared for analysis",
      "◷",
    ],
    [
      "Awaiting review",
      cases.filter((c) => c.status === "review").length,
      "Ready for your interpretation",
      "▤",
    ],
    [
      "Completed reviews",
      cases.filter((c) => c.status === "completed").length,
      "Documented and saved",
      "✓",
    ],
  ];
  $("stats").innerHTML = metrics
    .map(
      ([label, n, note, icon]) =>
        `<div class="stat-card"><div class="stat-label">${label}</div><span class="stat-icon" aria-hidden="true">${icon}</span><div class="stat-value">${String(n).padStart(2, "0")}</div><div class="stat-note">${note}</div></div>`,
    )
    .join("");
  const query = $("search").value.toLowerCase(),
    status = $("status-filter").value;
  const filtered = cases.filter(
    (c) =>
      (page !== "reports" || c.status === "completed") &&
      (page === "reports" || status === "all" || c.status === status) &&
      `${c.patient_id} ${c.patient_name}`.toLowerCase().includes(query),
  );
  $("case-rows").innerHTML = filtered
    .map(
      (c) =>
        `<tr><td><div class="case-cell"><span class="case-glyph" aria-hidden="true">▧</span><div><b>${esc(c.patient_name)}</b><small>${esc(c.patient_id)}</small></div></div></td><td>${esc(c.source)}<span class="table-secondary">${esc(c.side)} knee</span></td><td>${esc(date(c.created))}</td><td>${badge(c.status)}</td><td><button class="open-case" data-id="${c.id}">Open →</button></td></tr>`,
    )
    .join("");
  $("empty-state").hidden = filtered.length > 0;
  $("empty-state").querySelector("h3").textContent = cases.length
    ? "No matching examinations"
    : "No examinations yet";
  $("empty-state").querySelector("p").textContent = cases.length
    ? "Try a different search or status filter."
    : "Start with a sample scan or import your three MRI views.";
  $("case-count").textContent =
    `${filtered.length} examination${filtered.length === 1 ? "" : "s"}`;
  document
    .querySelectorAll(".open-case")
    .forEach((b) =>
      b.addEventListener("click", () =>
        openCase(b.dataset.id).catch((e) => toast(e.message, true)),
      ),
    );
}
$("search").addEventListener("input", renderList);
$("status-filter").addEventListener("change", renderList);
$("refresh").addEventListener("click", () =>
  refreshCases().catch((e) => toast(e.message, true)),
);
function newCase() {
  if (!canLeave()) return;
  $("case-form").reset();
  $("case-form").elements.patient_id.value =
    `DEMO-${String(cases.length + 1).padStart(3, "0")}`;
  $("case-form-error").textContent = "";
  sourceChanged();
  $("new-dialog").showModal();
}
$("new-case").addEventListener("click", newCase);
$("empty-new").addEventListener("click", newCase);
$("close-dialog").addEventListener("click", () => $("new-dialog").close());
function sourceChanged() {
  const uploads = $("scan-source").value === "";
  $("upload-fields").hidden = !uploads;
  $("upload-fields")
    .querySelectorAll("input")
    .forEach((i) => {
      i.required = uploads;
      i.disabled = !uploads;
      if (!uploads) i.value = "";
    });
}
$("scan-source").addEventListener("change", sourceChanged);
$("case-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const b = $("create-submit");
  b.disabled = true;
  b.textContent = "Checking and saving views…";
  $("case-form-error").textContent = "";
  try {
    const data = new FormData(e.currentTarget);
    for (const p of planes) {
      const f = data.get(p);
      if (f?.size > 50 * 1024 * 1024)
        throw new Error(`${p}: file exceeds 50 MB.`);
    }
    const result = await api("/api/cases", { method: "POST", body: data });
    $("new-dialog").close();
    await openCase(result.id);
    toast("Examination created. You can explore the images or run analysis.");
  } catch (err) {
    $("case-form-error").textContent = err.message;
  } finally {
    b.disabled = false;
    b.textContent = "Create examination →";
  }
});
$("back").addEventListener("click", () => {
  if (canLeave()) showPage("worklist").catch((e) => toast(e.message, true));
});
async function openCase(id) {
  clearTimeout(pollTimer);
  const epoch = ++caseEpoch;
  loadingCase = true;
  try {
    const c = await api(`/api/cases/${id}`);
    if (epoch !== caseEpoch) return;
    activeCase = c;
    reviewDirty = false;
    activeTab = "images";
    $("list-page").hidden = true;
    $("about-page").hidden = true;
    $("case-page").hidden = false;
    $("page-label").textContent = "Examination / " + c.patient_id;
    $("highlight-task").value = "";
    $("brightness").value = 0;
    $("contrast").value = 1;
    $("opacity").value = 0.45;
    sliceIndices = Object.fromEntries(
      planes.map((p) => [p, Math.floor(c.volumes[p].count / 2)]),
    );
    renderCase(true);
    setTab("images");
    window.scrollTo({ top: 0, behavior: "instant" });
    schedulePoll();
  } finally {
    loadingCase = false;
  }
}
function renderCase(first = false) {
  const c = activeCase;
  if (!c) return;
  $("patient-banner").innerHTML =
    `<div><span class="eyebrow">EXAMINATION ${esc(c.patient_id)}</span><h1>${esc(c.patient_name)}</h1><p>${esc(c.side)} knee &nbsp; · &nbsp; ${esc(c.source)} &nbsp; · &nbsp; ${esc(date(c.created))}</p></div><div>${badge(c.status)}</div>`;
  const busy = c.status === "processing",
    failed = c.status === "failed";
  $("processing-banner").hidden = !busy && !failed;
  $("processing-banner").classList.toggle("error", failed);
  $("processing-banner").innerHTML = busy
    ? `<span class="spinner"></span>${esc(c.stage)}`
    : esc(c.error || "Analysis failed. You can retry.");
  $("analyze").hidden = !!c.result;
  $("analyze").disabled = busy;
  $("analyze").textContent = busy
    ? "Analysis in progress…"
    : failed
      ? "Retry analysis →"
      : "Run AI analysis →";
  $("highlight-task").disabled = !c.result;
  if (first) renderViewers();
  renderFindings();
  if (!reviewDirty) renderReview();
  renderActivity();
}
function schedulePoll() {
  clearTimeout(pollTimer);
  if (!activeCase || activeCase.status !== "processing") return;
  const id = activeCase.id,
    epoch = caseEpoch;
  pollTimer = setTimeout(async () => {
    try {
      const c = await api(`/api/cases/${id}`);
      if (epoch !== caseEpoch || activeCase?.id !== id) return;
      const finished = c.status !== "processing";
      activeCase = c;
      renderCase();
      if (finished) {
        planes.forEach(updateImage);
        toast(
          c.status === "failed"
            ? "Analysis failed. See the examination message."
            : "Analysis complete. Findings are ready for review.",
          c.status === "failed",
        );
      }
      schedulePoll();
    } catch (e) {
      if (epoch === caseEpoch) {
        toast(e.message, true);
        if (session?.authenticated) schedulePoll();
      }
    }
  }, 2000);
}
$("analyze").addEventListener("click", async () => {
  const id = activeCase?.id;
  if (!id) return;
  $("analyze").disabled = true;
  try {
    await api(`/api/cases/${id}/analyze`, { method: "POST" });
    const c = await api(`/api/cases/${id}`);
    if (activeCase?.id !== id) return;
    activeCase = c;
    renderCase();
    schedulePoll();
  } catch (e) {
    toast(e.message, true);
    if (activeCase?.id === id) $("analyze").disabled = false;
  }
});
function renderViewers() {
  $("viewers").innerHTML = planes
    .map(
      (p) =>
        `<article class="viewer-card"><div class="viewer-top"><b>${p}</b><button data-enlarge="${p}" aria-label="Enlarge ${p} image">⛶</button></div><div class="image-area" data-enlarge="${p}"><img id="image-${p}" alt="${p} MRI slice"><span id="image-label-${p}" class="image-slice-label"></span></div><div class="viewer-bottom"><div class="slice-control"><button data-step="-1" data-plane="${p}" aria-label="Previous ${p} slice">‹</button><input id="slice-${p}" aria-label="${p} slice" type="range" min="0" max="${activeCase.volumes[p].count - 1}" value="${sliceIndices[p]}"><button data-step="1" data-plane="${p}" aria-label="Next ${p} slice">›</button></div><div class="slice-counter"><span id="counter-${p}"></span><span>${activeCase.volumes[p].count} slices</span></div><div id="sampled-${p}" class="sampled-label"></div><button id="jump-${p}" class="highlight-jump" hidden>Show contribution slice →</button></div></article>`,
    )
    .join("");
  planes.forEach((p) => {
    $(`slice-${p}`).addEventListener("input", () => {
      sliceIndices[p] = Number($(`slice-${p}`).value);
      queueImage(p);
    });
    $(`jump-${p}`).addEventListener("click", () => {
      const task = $("highlight-task").value,
        spot = activeCase.result?.highlights[p][task];
      if (spot) {
        sliceIndices[p] = spot.slice;
        $(`slice-${p}`).value = spot.slice;
        updateImage(p);
      }
    });
    updateImage(p);
  });
  document.querySelectorAll("[data-step]").forEach((b) =>
    b.addEventListener("click", () => {
      const p = b.dataset.plane;
      sliceIndices[p] = Math.max(
        0,
        Math.min(
          activeCase.volumes[p].count - 1,
          sliceIndices[p] + Number(b.dataset.step),
        ),
      );
      $(`slice-${p}`).value = sliceIndices[p];
      updateImage(p);
    }),
  );
  document.querySelectorAll("[data-enlarge]").forEach((el) =>
    el.addEventListener("click", () => {
      const p = el.dataset.enlarge;
      $("large-image").src = $(`image-${p}`).src;
      $("large-caption").textContent =
        `${p.toUpperCase()} · Slice ${sliceIndices[p] + 1} of ${activeCase.volumes[p].count} · ${activeCase.patient_id}`;
      $("image-dialog").showModal();
    }),
  );
}
function queueImage(p) {
  clearTimeout(imageTimers[p]);
  imageTimers[p] = setTimeout(() => updateImage(p), 90);
}
function updateImage(p) {
  const c = activeCase;
  if (!c || !$(`image-${p}`)) return;
  const task = $("highlight-task").value,
    spot = c.result?.highlights[p][task];
  const q = new URLSearchParams({
    task,
    opacity: $("opacity").value,
    brightness: $("brightness").value,
    contrast: $("contrast").value,
  });
  $(`image-${p}`).src = `/api/cases/${c.id}/image/${p}/${sliceIndices[p]}?${q}`;
  $(`counter-${p}`).textContent = `Slice ${sliceIndices[p] + 1}`;
  $(`image-label-${p}`).textContent =
    spot?.available && spot.slice === sliceIndices[p]
      ? "CONTRIBUTION OVERLAY"
      : "ORIGINAL SERIES";
  $(`sampled-${p}`).textContent = c.volumes[p].sampled.includes(sliceIndices[p])
    ? "● Sampled by the model · centre 224 × 224 crop"
    : "○ Not among the model’s 16 sampled slices";
  $(`jump-${p}`).hidden = !task || !c.result;
  $(`jump-${p}`).disabled = !spot?.available;
  $(`jump-${p}`).textContent = spot?.available
    ? `Show contribution slice ${spot.slice + 1} →`
    : "No positive contribution map for this finding";
}
["opacity", "brightness", "contrast"].forEach((id) =>
  $(id).addEventListener("input", () => planes.forEach(queueImage)),
);
$("highlight-task").addEventListener("change", () =>
  planes.forEach(updateImage),
);
$("reset-view").addEventListener("click", () => {
  $("brightness").value = 0;
  $("contrast").value = 1;
  $("opacity").value = 0.45;
  $("highlight-task").value = "";
  planes.forEach((p) => {
    sliceIndices[p] = Math.floor(activeCase.volumes[p].count / 2);
    $(`slice-${p}`).value = sliceIndices[p];
    updateImage(p);
  });
});
$("close-image").addEventListener("click", () => $("image-dialog").close());
function renderFindings() {
  const r = activeCase.result;
  $("findings").innerHTML = tasks
    .map((t, i) => {
      if (!r)
        return `<article class="finding-card"><div class="finding-top"><h3>${names[i]}</h3><span class="finding-status">Not analyzed</span></div><div class="finding-score">—</div><p>Run analysis to see the model output.</p></article>`;
      const d = r.decisions[i],
        label =
          d === "found"
            ? "Above threshold"
            : d === "uncertain"
              ? "Near threshold"
              : "Not detected";
      return `<article class="finding-card"><div class="finding-top"><h3>${names[i]}</h3><span class="finding-status ${d}">${label}</span></div><div class="finding-score">${r.scores[i].toFixed(3)}<small>model score</small></div><div class="score-track"><span style="width:${r.scores[i] * 100}%"></span><i style="left:${r.thresholds[i] * 100}%" title="Decision threshold"></i></div><p>Decision threshold ${r.thresholds[i].toFixed(3)} · dark tick</p>${r.truth ? `<p class="truth">Dataset label: ${r.truth[t] ? "Present" : "Absent"}</p>` : ""}</article>`;
    })
    .join("");
  $("plane-comparison").hidden = !r;
  if (r) {
    let warnings = "";
    tasks.forEach((t, i) => {
      const scores = planes.map((p) => r.planes[p][i]);
      if (Math.max(...scores) - Math.min(...scores) >= 0.4)
        warnings += `<p class="disagreement">${names[i]}: the views differ by at least 0.40. Inspect the per-view results.</p>`;
    });
    $("plane-comparison").innerHTML =
      `<h3>How the views compare</h3><table class="comparison-table"><thead><tr><th>View</th>${names.map((n) => `<th>${n}</th>`).join("")}</tr></thead><tbody>${planes.map((p) => `<tr><td>${p[0].toUpperCase() + p.slice(1)}</td>${r.planes[p].map((s) => `<td><span class="mini-bar" style="width:${s * 70}px"></span>${s.toFixed(3)}</td>`).join("")}</tr>`).join("")}</tbody></table>${warnings}<p class="helper">Final scores use the plain average of the three views. The existing model and thresholds are unchanged.</p>`;
  }
}
document
  .querySelectorAll("[data-tab]")
  .forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
function setTab(tab) {
  activeTab = tab;
  ["images", "review", "activity"].forEach((t) => {
    $(`${t}-tab`).hidden = t !== tab;
    const b = document.querySelector(`[data-tab="${t}"]`);
    b.classList.toggle("selected", t === tab);
    b.setAttribute("aria-selected", String(t === tab));
  });
}
function renderReview() {
  const c = activeCase,
    r = c.result,
    locked = c.status === "completed";
  const options = [
    "Not reviewed",
    "Agree with model",
    "Disagree with model",
    "Needs further review",
  ];
  $("review-decisions").innerHTML = tasks
    .map(
      (t, i) =>
        `<div class="review-choice"><div><b>${names[i]}</b><small>${r ? `Model score ${r.scores[i].toFixed(3)} · ${r.decisions[i]}` : "Awaiting analysis"}</small></div><select id="decision-${t}" aria-label="Review ${names[i]}" ${!r || locked ? "disabled" : ""}>${options.map((o) => `<option ${c.decisions[t] === o ? "selected" : ""}>${o}</option>`).join("")}</select></div>`,
    )
    .join("");
  $("review-notes").value = c.notes;
  $("review-notes").disabled = !r || locked;
  ["save-draft", "complete-review"].forEach((id) => {
    $(id).disabled = !r || locked;
    $(id).hidden = locked;
  });
  $("reopen-review").hidden = !locked;
  $("review-status").textContent = locked
    ? `Reviewed for demonstration by ${c.reviewer} · ${date(c.reviewed_at)}`
    : !r
      ? "Run analysis before recording a review."
      : "Draft review · changes are saved only when you select Save draft or Complete demo review.";
  tasks.forEach((t) =>
    $(`decision-${t}`).addEventListener("change", () => (reviewDirty = true)),
  );
  ["review", "model"].forEach((kind) => {
    const a = $(`download-${kind}`);
    a.href = r ? `/api/cases/${c.id}/report?kind=${kind}` : "#";
    a.setAttribute("aria-disabled", String(!r));
    a.download = "";
  });
}
$("review-notes").addEventListener("input", () => (reviewDirty = true));
async function saveReview(complete) {
  if (!activeCase) return;
  const id = activeCase.id,
    body = {
      notes: $("review-notes").value,
      decisions: Object.fromEntries(
        tasks.map((t) => [t, $(`decision-${t}`).value]),
      ),
      complete,
    };
  const buttons = [$("save-draft"), $("complete-review")];
  buttons.forEach((b) => (b.disabled = true));
  try {
    await api(`/api/cases/${id}/review`, { method: "POST", body });
    const c = await api(`/api/cases/${id}`);
    if (activeCase?.id !== id) return;
    activeCase = c;
    reviewDirty = false;
    renderCase();
    toast(
      complete
        ? "Demonstration review completed. Report is ready."
        : "Draft saved locally.",
    );
  } catch (e) {
    toast(e.message, true);
  } finally {
    if (activeCase?.id === id && activeCase.status !== "completed")
      buttons.forEach((b) => (b.disabled = false));
  }
}
$("save-draft").addEventListener("click", () => saveReview(false));
$("complete-review").addEventListener("click", () => saveReview(true));
$("reopen-review").addEventListener("click", async () => {
  const id = activeCase?.id;
  try {
    await api(`/api/cases/${id}/reopen`, { method: "POST" });
    const c = await api(`/api/cases/${id}`);
    if (activeCase?.id !== id) return;
    activeCase = c;
    renderCase();
    toast("Review reopened. Previous notes remain in activity history.");
  } catch (e) {
    toast(e.message, true);
  }
});
function renderActivity() {
  $("activity-list").innerHTML = activeCase.audit
    .map((a) => {
      let detail = a.detail;
      try {
        const d = JSON.parse(detail);
        detail =
          tasks
            .map((t, i) => `${names[i]}: ${d.decisions?.[t] || "Not reviewed"}`)
            .join("\n") +
          "\n\nNotes: " +
          (d.notes || "None");
      } catch {}
      return `<article class="activity-item"><b>${esc(a.action)}</b><small>${esc(a.actor)} · ${esc(date(a.at))}</small>${detail ? `<details><summary>View saved details</summary><pre>${esc(detail)}</pre></details>` : ""}</article>`;
    })
    .join("");
}
boot();
