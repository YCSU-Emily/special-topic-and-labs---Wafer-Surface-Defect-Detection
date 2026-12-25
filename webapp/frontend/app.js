/* ============================================================
   WAFER AI — frontend application logic (vanilla SPA)
   All numbers shown come from real backend responses:
   real model inference + real P3 artifact metrics.
   ============================================================ */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

/* ---------------- API helpers ---------------- */
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    const body = await res.json();
    if (!res.ok) {
      const err = body?.detail?.error || body?.detail || body?.error
        || `HTTP ${res.status}`;
      throw new Error(typeof err === "string" ? err : JSON.stringify(err));
    }
    return body;
  }
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res;
}
const postForm = (path, fd) => api(path, { method: "POST", body: fd });

function toast(msg, kind = "info", ms = 4200) {
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  t.textContent = msg;
  $("#toastWrap").appendChild(t);
  setTimeout(() => t.remove(), ms);
}

const fmtBytes = (b) => b == null ? "N/A"
  : b >= 1048576 ? `${(b / 1048576).toFixed(2)} MB`
  : b >= 1024 ? `${(b / 1024).toFixed(1)} KB` : `${b} B`;
const fmtPct = (p) => p == null ? "N/A" : `${(p * 100).toFixed(2)}%`;
const fmtNum = (v, d = 4) => v == null ? "N/A" : Number(v).toFixed(d);

/* ---------------- Chart.js dark defaults ---------------- */
Chart.defaults.color = "#93a4bf";
Chart.defaults.borderColor = "rgba(96,165,250,0.12)";
Chart.defaults.font.family = "'Inter','Segoe UI',sans-serif";
const charts = {};
function makeChart(id, cfg) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($("#" + id), cfg);
  return charts[id];
}
const GRAD = (ctx) => {
  const g = ctx.chart.ctx.createLinearGradient(0, 0, ctx.chart.width || 400, 0);
  g.addColorStop(0, "#38bdf8"); g.addColorStop(1, "#a855f7");
  return g;
};

/* ---------------- global state ---------------- */
const STATE = {
  models: [],
  classes: [],
  uploads: {},          // page -> {file, url, img info}
  rotAngle: 0,
};

/* ---------------- router ---------------- */
const PAGES = {
  dashboard: "Dashboard",
  inspection: "Wafer Inspection",
  rotation: "Rotation Robustness Test",
  compare: "Model Comparison",
  history: "Inspection History",
  models: "Model Registry",
};
function route() {
  const page = (location.hash.replace("#/", "") || "dashboard").split("?")[0];
  const p = PAGES[page] ? page : "dashboard";
  $$(".page").forEach(el => el.classList.add("hidden"));
  $(`#page-${p}`).classList.remove("hidden");
  $$(".nav-item").forEach(el =>
    el.classList.toggle("active", el.dataset.page === p));
  $("#pageTitle").textContent = PAGES[p];
  $("#pageSub").textContent = p === "dashboard"
    ? "Intelligent Semiconductor Surface Defect Detection System"
    : "AI Wafer Surface Defect Detection · real model inference";
  if ($("#sidebar").classList.contains("open")) $("#sidebar").classList.remove("open");
  if (p === "dashboard") loadDashboard();
  if (p === "history") loadHistory();
  if (p === "models") loadModels();
  if (p === "compare") ensureCompareDatasetCharts();
}
window.addEventListener("hashchange", route);
$("#menuBtn").onclick = () => $("#sidebar").classList.toggle("open");

/* ---------------- health ---------------- */
async function pollHealth() {
  try {
    const h = await api("/api/health");
    $("#sysDot").className = "sys-dot online";
    $("#sysStatus").textContent = `backend online · torch ${h.torch_version}`;
    $("#chipDevice").textContent = h.cuda_available
      ? `GPU ${h.gpu_name}` : "CPU inference";
    $("#chipModels").textContent = `${h.models_registered} models registered`;
  } catch {
    $("#sysDot").className = "sys-dot offline";
    $("#sysStatus").textContent = "backend offline";
  }
}

/* ---------------- dashboard ---------------- */
async function loadDashboard() {
  try {
    const s = await api("/api/statistics");
    $("#stTotal").textContent = s.total_inspections;
    $("#stNormal").textContent = s.normal_wafers;
    $("#stDefect").textContent = s.defective_wafers;
    $("#stLast").textContent = s.last_inspection_time || "—";
    const tb = $("#recentTbl tbody");
    tb.innerHTML = s.recent_inspections.length ? "" :
      `<tr><td colspan="6" class="muted">No inspections yet — run your first one on the Inspection page.</td></tr>`;
    for (const r of s.recent_inspections) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${(r.timestamp || "").replace("T", " ").slice(0, 19)}</td>
        <td>${r.image_name || "—"}</td>
        <td class="mono">${r.model_id}</td>
        <td class="${r.predicted_class === "Normal" ? "pred-normal" : "pred-defect"}">${r.predicted_class}</td>
        <td class="mono">${fmtPct(r.confidence)}</td>
        <td class="mono">${r.rotation_angle ?? "—"}°</td>`;
      tb.appendChild(tr);
    }
  } catch (e) { toast("Dashboard: " + e.message, "err"); }

  try {
    const mi = await api("/api/model-info");
    $("#pmStatus").textContent = mi.model_status;
    $("#pmStatus").className = "badge " + (mi.model_status === "ready" ? "ok" : "bad");
    $("#pmInfo").innerHTML = [
      ["Model Name", mi.model_name],
      ["Classes", mi.num_classes],
      ["Input", mi.input_resolution],
      ["Checkpoint", `<code>${mi.checkpoint}</code>`],
      ["Size", fmtBytes(mi.checkpoint_size_bytes)],
      ["SHA-256", `<span style="font-size:0.66rem">${mi.checkpoint_sha256 || "N/A"}</span>`],
      ["Test Accuracy", fmtNum(mi.test_accuracy)],
      ["Test Macro F1", fmtNum(mi.test_macro_f1)],
      ["Registered models", mi.registry_size],
    ].map(([k, v]) => `<div class="kv-row"><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");
  } catch (e) { toast("Model info: " + e.message, "err"); }

  ensureDashboardAccChart();
}

async function ensureDashboardAccChart() {
  if (!STATE.models.length) {
    try { const m = await api("/api/models"); STATE.models = m.models; STATE.classes = m.classes; }
    catch { return; }
  }
  const ms = STATE.models;
  makeChart("dashAccChart", {
    type: "bar",
    data: {
      labels: ms.map(m => m.id),
      datasets: [
        { label: "Test Accuracy", data: ms.map(m => m.test_accuracy), backgroundColor: GRAD, borderRadius: 5 },
        { label: "Test Macro F1", data: ms.map(m => m.test_macro_f1), backgroundColor: "rgba(34,211,238,0.45)", borderRadius: 5 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: { y: { min: 0.97, max: 1.0, ticks: { stepSize: 0.01,
        callback: v => v.toFixed(2) } } },
      plugins: { legend: { position: "top" }, tooltip: { callbacks: {
        label: c => `${c.dataset.label}: ${c.parsed.y ?? "N/A"}` } } },
    },
  });
}

/* ---------------- upload handling (shared) ---------------- */
function wireDropzone(dzId, inputId, previewId, onPage) {
  const dz = $("#" + dzId), input = $("#" + inputId), prev = $("#" + previewId);
  dz.addEventListener("click", () => input.click());
  input.addEventListener("change", () => input.files[0] && handleFile(input.files[0]));
  ["dragover", "dragenter"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", e => {
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  });
  async function handleFile(file) {
    const okExt = /\.(png|jpe?g)$/i.test(file.name);
    if (!okExt) { toast("Unsupported file type. Allowed: PNG, JPG, JPEG.", "err"); return; }
    if (file.size > 25 * 1024 * 1024) { toast("File too large (>25 MB).", "err"); return; }
    const url = URL.createObjectURL(file);
    STATE.uploads[onPage] = { file, url };
    prev.src = url;
    prev.classList.remove("hidden");
    $(".dz-inner", dz).classList.add("hidden");
    if (onPage === "inspection") {
      $("#fileMeta").classList.remove("hidden");
      $("#fileBtns").classList.remove("hidden");
      const info = await imgInfo(url);
      $("#fileMeta").innerHTML = `
        <span class="k">File name</span><span>${file.name}</span>
        <span class="k">File size</span><span>${fmtBytes(file.size)}</span>
        <span class="k">Dimensions</span><span>${info.w} × ${info.h} px</span>
        <span class="k">Type</span><span>${file.type || "image"}</span>
        <span class="k">Preprocessing</span><span class="mono">Resize(224×224)+ToTensor · server-side</span>`;
      applyRotationPreview();
    }
  }
}
function imgInfo(url) {
  return new Promise(res => {
    const im = new Image();
    im.onload = () => res({ w: im.naturalWidth, h: im.naturalHeight });
    im.onerror = () => res({ w: 0, h: 0 });
    im.src = url;
  });
}

/* ---------------- rotation (inspection page) ---------------- */
function applyRotationPreview() {
  const up = STATE.uploads.inspection;
  const rp = $("#rotPreview"), pv = $("#previewImg");
  if (!up) { rp.classList.add("hidden"); return; }
  rp.src = up.url;
  rp.classList.remove("hidden");
  // CSS rotate() is clockwise-positive; PIL/server rotation is CCW-positive,
  // so the display preview uses -angle. The MODEL input is rotated
  // server-side from the original upload — this preview is display-only.
  rp.style.transform = `rotate(${-STATE.rotAngle}deg)`;
  $("#rotBadge").textContent = `${STATE.rotAngle}°`;
  $("#rotVal").textContent = `${STATE.rotAngle}°`;
  $("#rotSlider").value = STATE.rotAngle;
}
function setAngle(a) {
  STATE.rotAngle = ((Math.round(a) % 360) + 360) % 360;
  applyRotationPreview();
}
$$("[data-rot]").forEach(b => b.onclick = () => {
  const v = b.dataset.rot;
  if (v === "reset") setAngle(0);
  else setAngle(STATE.rotAngle + Number(v));
});
$("#rotSlider").oninput = e => setAngle(Number(e.target.value));

/* ---------------- inspection page ---------------- */
function wireInspection() {
  wireDropzone("dropzone", "fileInput", "previewImg", "inspection");
  $("#btnReplace").onclick = () => $("#fileInput").click();
  $("#btnClear").onclick = () => {
    delete STATE.uploads.inspection;
    STATE.rotAngle = 0;
    $("#previewImg").classList.add("hidden");
    $("#rotPreview").classList.add("hidden");
    $(".dz-inner", $("#dropzone")).classList.remove("hidden");
    ["#fileMeta", "#fileBtns", "#resultCard"].forEach(s => $(s).classList.add("hidden"));
    $("#fileInput").value = "";
  };
  $("#modelSelect").onchange = renderModelMiniInfo;
  $("#btnRun").onclick = runInspection;
}

async function fillModelSelect(sel, miniTarget) {
  if (!STATE.models.length) {
    const m = await api("/api/models");
    STATE.models = m.models; STATE.classes = m.classes;
  }
  sel.innerHTML = STATE.models.map(m =>
    `<option value="${m.id}">${m.name}${m.test_accuracy != null ? ` · acc ${fmtNum(m.test_accuracy)}` : ""}</option>`).join("");
  if (miniTarget) { sel.onchange = () => renderMiniInfo(sel.value, miniTarget); renderMiniInfo(sel.value, miniTarget); }
}
function renderModelMiniInfo() { renderMiniInfo($("#modelSelect").value, $("#modelMiniInfo")); }
function renderMiniInfo(id, target) {
  const m = STATE.models.find(x => x.id === id);
  if (!m || !target) return;
  target.innerHTML = `
    Architecture: ${m.architecture.split(",")[0]}…<br>
    Test acc <span class="mono">${fmtNum(m.test_accuracy)}</span> ·
    macro F1 <span class="mono">${fmtNum(m.test_macro_f1)}</span> ·
    device <span class="mono">${m.device_policy === "cpu" ? "CPU-only (quantized)" : "GPU/CPU auto"}</span><br>
    Input <span class="mono">${m.input.width}×${m.input.height}×3</span> ·
    size <span class="mono">${fmtBytes(m.model_size_bytes)}</span>`;
}

async function runInspection() {
  const up = STATE.uploads.inspection;
  if (!up) { toast("Please upload a wafer image first.", "err"); return; }
  const btn = $("#btnRun");
  btn.disabled = true;
  $("#runStatus").classList.remove("hidden");
  $("#runStatusText").textContent = "Running real model inference…";
  try {
    const fd = new FormData();
    fd.append("file", up.file, up.file.name);
    fd.append("model_id", $("#modelSelect").value);
    fd.append("rotation_angle", String(STATE.rotAngle));
    fd.append("save_image", $("#saveImageChk").checked ? "true" : "false");
    const r = await postForm("/api/predict", fd);
    renderResult(r);
    toast(`Inspection #${r.inspection_id} saved to history.`, "ok");
  } catch (e) {
    toast("Inspection failed: " + e.message, "err", 7000);
  } finally {
    btn.disabled = false;
    $("#runStatus").classList.add("hidden");
  }
}

function renderResult(r) {
  $("#resultCard").classList.remove("hidden");
  const normal = r.predicted_class === "Normal";
  $("#verdict").className = "verdict " + (normal ? "normal" : "defect");
  $("#verdict").textContent = normal
    ? "✓ NORMAL — no defect pattern detected by the model"
    : "✕ DEFECTIVE — defect pattern detected by the model";
  $("#resBadge").textContent = normal ? "NORMAL" : "DEFECTIVE";
  $("#resBadge").className = "badge " + (normal ? "ok" : "bad");
  $("#rClass").textContent = r.predicted_class;
  $("#rConf").textContent = fmtPct(r.confidence);
  $("#rTime").textContent = `${r.inference_time_ms} ms`;
  $("#rDev").textContent = `${r.device} · ${r.input_tensor_dtype}`;
  $("#rAngle").textContent = `${r.rotation_angle_deg}°`;
  $("#rInput").textContent = `${r.input_resolution} (from ${r.image_before_rotation.width}×${r.image_before_rotation.height} source)`;
  $("#rModel").textContent = r.model_name;
  $("#rId").textContent = `#${r.inspection_id}`;
  const up = STATE.uploads.inspection;
  if (up) {
    $("#resOriginal").src = up.url;
    $("#resRotated").src = up.url;
    $("#resRotated").style.transform = `rotate(${-r.rotation_angle_deg}deg)`;
  }
  const entries = Object.entries(r.probabilities)
    .sort((a, b) => b[1] - a[1]);
  const labels = entries.map(e => e[0]);
  const colors = entries.map(e => e[0] === r.predicted_class ? "#38bdf8" : "rgba(96,165,250,0.30)");
  makeChart("probChart", {
    type: "bar",
    data: { labels, datasets: [{ label: "Probability (softmax of real logits)", data: entries.map(e => e[1]), backgroundColor: colors, borderRadius: 4 }] },
    options: {
      indexAxis: "y", responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => fmtPct(c.parsed.x) } } },
      scales: { x: { min: 0, max: 1, ticks: { callback: v => (v * 100).toFixed(0) + "%" } } },
    },
  });
  $("#resultCard").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------------- rotation test page ---------------- */
function wireRotation() {
  wireDropzone("rotDropzone", "rotFileInput", "rotPreviewImg", "rotation");
  fillModelSelect($("#rotModelSelect")).then(() => { $("#btnRotRun").disabled = false; });
  $("#btnRotRun").onclick = async () => {
    const up = STATE.uploads.rotation;
    if (!up) { toast("Please upload a wafer image first.", "err"); return; }
    $("#btnRotRun").disabled = true;
    $("#rotRunStatus").classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", up.file, up.file.name);
      fd.append("model_id", $("#rotModelSelect").value);
      const r = await postForm("/api/rotation-test", fd);
      $("#rotResultCard").classList.remove("hidden");
      $("#rotConsistency").textContent = r.all_angles_same_prediction
        ? "same prediction at all angles (measured)" : "predictions DIFFER across angles (measured)";
      $("#rotConsistency").className = "badge " + (r.all_angles_same_prediction ? "ok" : "bad");
      const tb = $("#rotTbl tbody");
      tb.innerHTML = "";
      for (const x of r.results) {
        if (x.error) {
          tb.innerHTML += `<tr><td class="mono">${x.rotation_angle_deg}°</td><td colspan="4" style="color:var(--red)">${x.error}</td></tr>`;
          continue;
        }
        const ok = x.predicted_class === r.results[0]?.predicted_class;
        tb.innerHTML += `
          <tr><td class="mono">${x.rotation_angle_deg}°</td>
          <td class="${x.predicted_class === "Normal" ? "pred-normal" : "pred-defect"}">${x.predicted_class}</td>
          <td class="mono">${fmtPct(x.confidence)}</td>
          <td class="mono">${x.inference_time_ms}</td>
          <td>${ok ? '<span style="color:var(--green)">consistent</span>' : '<span style="color:var(--amber)">differs</span>'}</td></tr>`;
      }
      const good = r.results.filter(x => !x.error);
      makeChart("rotChart", {
        type: "bar",
        data: {
          labels: good.map(x => `${x.rotation_angle_deg}°`),
          datasets: [{ label: "Confidence (real inference)", data: good.map(x => x.confidence), backgroundColor: GRAD, borderRadius: 5 }],
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: { y: { min: 0, max: 1, ticks: { callback: v => (v * 100).toFixed(0) + "%" } } },
          plugins: { legend: { display: false } },
        },
      });
    } catch (e) { toast("Rotation test failed: " + e.message, "err"); }
    finally {
      $("#btnRotRun").disabled = false;
      $("#rotRunStatus").classList.add("hidden");
    }
  };
}

/* ---------------- compare page ---------------- */
function wireCompare() {
  wireDropzone("cmpDropzone", "cmpFileInput", "cmpPreviewImg", "compare");
  // cmpAngle is a STATIC select of angles (0/90/180/270) in the HTML —
  // do NOT populate it from the model list.
  // chips
  const chipsEl = $("#cmpModelChips");
  const render = () => {
    chipsEl.innerHTML = STATE.models.map(m =>
      `<span class="mchip ${m.id === "fp32_baseline" ? "on" : ""}" data-id="${m.id}">${m.id}</span>`).join("");
    $$(".mchip", chipsEl).forEach(c => c.onclick = () => c.classList.toggle("on"));
  };
  (async () => {
    if (!STATE.models.length) { const m = await api("/api/models"); STATE.models = m.models; }
    render();
  })();
  $("#btnCmpRun").onclick = async () => {
    const up = STATE.uploads.compare;
    if (!up) { toast("Please upload a wafer image first.", "err"); return; }
    const ids = $$(".mchip.on", chipsEl).map(c => c.dataset.id);
    if (!ids.length) { toast("Select at least one model.", "err"); return; }
    $("#btnCmpRun").disabled = true;
    $("#cmpRunStatus").classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", up.file, up.file.name);
      fd.append("model_ids", ids.join(","));
      fd.append("rotation_angle", $("#cmpAngle").value);
      const r = await postForm("/api/compare", fd);
      $("#cmpResultCard").classList.remove("hidden");
      const tb = $("#cmpTbl tbody");
      tb.innerHTML = "";
      const okRows = [];
      for (const x of r.results) {
        if (x.error) { tb.innerHTML += `<tr><td class="mono">${x.model_id}</td><td colspan="5" style="color:var(--red)">${x.error}</td></tr>`; continue; }
        okRows.push(x);
        const meta = STATE.models.find(m => m.id === x.model_id) || {};
        tb.innerHTML += `
          <tr><td class="mono">${x.model_id}</td>
          <td class="${x.predicted_class === "Normal" ? "pred-normal" : "pred-defect"}">${x.predicted_class}</td>
          <td class="mono">${fmtPct(x.confidence)}</td>
          <td class="mono">${x.inference_time_ms}</td>
          <td class="mono">${meta.parameters ?? "N/A"}</td>
          <td class="mono">${fmtBytes(meta.model_size_bytes)}</td></tr>`;
      }
      makeChart("cmpConfChart", {
        type: "bar",
        data: { labels: okRows.map(x => x.model_id), datasets: [{ label: "Single-image confidence", data: okRows.map(x => x.confidence), backgroundColor: GRAD, borderRadius: 5 }] },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1, ticks: { callback: v => (v * 100).toFixed(0) + "%" } } }, plugins: { legend: { display: false }, title: { display: true, text: "Confidence on THIS image (measured)" } } },
      });
      makeChart("cmpTimeChart", {
        type: "bar",
        data: { labels: okRows.map(x => x.model_id), datasets: [{ label: "Inference time (ms)", data: okRows.map(x => x.inference_time_ms), backgroundColor: "rgba(34,211,238,0.55)", borderRadius: 5 }] },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false }, title: { display: true, text: "Inference time on THIS request (warm model)" } } },
      });
      // parameters: fetch per-model detail (params known only after load)
      okRows.forEach(async x => {
        try {
          const d = await api(`/api/models/${x.model_id}`);
          const cell = [...$("#cmpTbl tbody").children]
            .find(tr => tr.children[0]?.textContent === x.model_id);
          if (cell && d.loaded_info) cell.children[4].textContent = d.loaded_info.parameters;
        } catch { /* leave N/A */ }
      });
    } catch (e) { toast("Comparison failed: " + e.message, "err"); }
    finally {
      $("#btnCmpRun").disabled = false;
      $("#cmpRunStatus").classList.add("hidden");
    }
  };
  ensureCompareDatasetCharts();
}

async function ensureCompareDatasetCharts() {
  if (!STATE.models.length) {
    try { const m = await api("/api/models"); STATE.models = m.models; } catch { return; }
  }
  const ms = STATE.models;
  makeChart("cmpAccChart", {
    type: "bar",
    data: {
      labels: ms.map(m => m.id),
      datasets: [
        { label: "Test Accuracy", data: ms.map(m => m.test_accuracy), backgroundColor: GRAD, borderRadius: 5 },
        { label: "Test Macro F1", data: ms.map(m => m.test_macro_f1), backgroundColor: "rgba(34,211,238,0.45)", borderRadius: 5 },
        { label: "Worst-class Recall", data: ms.map(m => m.test_worst_class_recall), backgroundColor: "rgba(167,139,250,0.45)", borderRadius: 5 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: { y: { min: 0.9, max: 1.0, ticks: { stepSize: 0.02 } } },
      plugins: { title: { display: true, text: "Dataset-level metrics (P3 TEST, n=702)" } },
    },
  });
  makeChart("cmpSizeChart", {
    type: "bar",
    data: {
      labels: ms.map(m => m.id),
      datasets: [{ label: "Checkpoint size (MB)", data: ms.map(m => m.model_size_bytes != null ? +(m.model_size_bytes / 1048576).toFixed(3) : null), backgroundColor: "rgba(56,189,248,0.55)", borderRadius: 5 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, indexAxis: "y",
      plugins: { title: { display: true, text: "Model size on disk (bytes measured)" }, legend: { display: false } },
    },
  });
}

/* ---------------- history page ---------------- */
async function loadHistory() {
  try {
    if (!STATE.classes.length) { const m = await api("/api/models"); STATE.classes = m.classes; }
    const sel = $("#histClassFilter");
    if (sel.options.length <= 1) {
      sel.innerHTML = '<option value="">All classes</option>' +
        STATE.classes.map(c => `<option>${c}</option>`).join("");
    }
    const params = new URLSearchParams();
    if (sel.value) params.set("class_filter", sel.value);
    params.set("sort", $("#histSort").value);
    const h = await api(`/api/history?${params}`);
    const tb = $("#histTbl tbody");
    tb.innerHTML = h.records.length ? "" :
      '<tr><td colspan="10" class="muted">No records yet.</td></tr>';
    for (const r of h.records) {
      const tr = document.createElement("tr");
      tr.className = "clickable";
      tr.onclick = () => showDetail(r.id);
      tr.innerHTML = `
        <td class="mono">#${r.id}</td>
        <td class="mono">${(r.timestamp || "").replace("T", " ").slice(0, 19)}</td>
        <td>${r.image_name || "—"}</td>
        <td class="mono">${r.model_id}</td>
        <td class="${r.predicted_class === "Normal" ? "pred-normal" : "pred-defect"}">${r.predicted_class}</td>
        <td class="mono">${fmtPct(r.confidence)}</td>
        <td class="mono">${r.inference_time_ms ?? "—"}</td>
        <td class="mono">${r.rotation_angle ?? "—"}°</td>
        <td>${r.image_saved ? "yes" : "no"}</td>
        <td><button class="btn btn-ghost danger" data-del="${r.id}">✕</button></td>`;
      tr.querySelector("[data-del]").onclick = async (ev) => {
        ev.stopPropagation();
        if (!confirm(`Delete inspection #${r.id}?`)) return;
        try { await api(`/api/history/${r.id}`, { method: "DELETE" }); toast(`Deleted #${r.id}`, "ok"); loadHistory(); }
        catch (e) { toast("Delete failed: " + e.message, "err"); }
      };
      tb.appendChild(tr);
    }
  } catch (e) { toast("History: " + e.message, "err"); }
}
$("#histClassFilter").onchange = loadHistory;
$("#histSort").onchange = loadHistory;
$("#btnCsv").onclick = () => { window.location = "/api/history/export.csv"; };
$("#btnClearAll").onclick = async () => {
  if (!confirm("Delete ALL inspection records? This cannot be undone.")) return;
  try { const r = await api("/api/history/all", { method: "DELETE" }); toast(`Deleted ${r.deleted} records.`, "ok"); loadHistory(); loadDashboard(); }
  catch (e) { toast("Clear failed: " + e.message, "err"); }
};

async function showDetail(id) {
  try {
    const r = await api(`/api/history/${id}`);
    $("#modalTitle").textContent = `Inspection #${r.id}`;
    const probs = Object.entries(r.probabilities || {}).sort((a, b) => b[1] - a[1]);
    let imgs = "";
    if (r.images && Object.keys(r.images).length) {
      imgs = '<div class="img-row" style="margin-top:12px">' + Object.entries(r.images).map(([k, v]) =>
        `<figure><figcaption>${k}</figcaption><img src="/${v}" style="width:100%;max-height:220px;object-fit:contain;border-radius:10px;border:1px solid var(--card-border);background:#000"></figure>`).join("") + "</div>";
    } else {
      imgs = '<p class="foot-note">Image files were not saved for this record (privacy default). Metadata only.</p>';
    }
    $("#modalBody").innerHTML = `
      <div class="res-grid" style="grid-template-columns:repeat(2,1fr)">
        <div class="res-cell"><span class="res-k">Timestamp</span><span class="res-v" style="font-size:0.8rem">${r.timestamp}</span></div>
        <div class="res-cell"><span class="res-k">Image</span><span class="res-v" style="font-size:0.8rem">${r.image_name || "—"}</span></div>
        <div class="res-cell"><span class="res-k">Model</span><span class="res-v" style="font-size:0.8rem">${r.model_id} (${r.model_name || ""})</span></div>
        <div class="res-cell"><span class="res-k">Prediction</span><span class="res-v ${r.predicted_class === "Normal" ? "pred-normal" : "pred-defect"}">${r.predicted_class} · ${fmtPct(r.confidence)}</span></div>
        <div class="res-cell"><span class="res-k">Inference</span><span class="res-v">${r.inference_time_ms} ms</span></div>
        <div class="res-cell"><span class="res-k">Rotation</span><span class="res-v">${r.rotation_angle}°</span></div>
        <div class="res-cell"><span class="res-k">Device / dtype</span><span class="res-v" style="font-size:0.78rem">${r.device} · ${r.input_tensor_dtype}</span></div>
        <div class="res-cell"><span class="res-k">Source image</span><span class="res-v">${r.image_width}×${r.image_height} → ${r.rotated_width}×${r.rotated_height} → 224×224</span></div>
      </div>
      <h3 style="margin:14px 0 8px;font-size:0.85rem">Class probabilities (softmax of real logits)</h3>
      <div class="table-wrap"><table class="tbl"><tbody>
        ${probs.map(([c, p]) => `<tr><td>${c}</td><td class="mono">${fmtPct(p)}</td></tr>`).join("")}
      </tbody></table></div>
      ${imgs}`;
    $("#modalBackdrop").classList.remove("hidden");
  } catch (e) { toast("Detail failed: " + e.message, "err"); }
}
$("#modalClose").onclick = () => $("#modalBackdrop").classList.add("hidden");
$("#modalBackdrop").onclick = e => { if (e.target.id === "modalBackdrop") $("#modalBackdrop").classList.add("hidden"); };

/* ---------------- models page ---------------- */
async function loadModels() {
  try {
    const m = await api("/api/models");
    STATE.models = m.models; STATE.classes = m.classes;
    const grid = $("#modelGrid");
    grid.innerHTML = "";
    for (const x of m.models) {
      const card = document.createElement("div");
      card.className = "card model-card";
      const pcR = x.test_per_class_recall
        ? Object.entries(x.test_per_class_recall).map(([c, v]) => `${c} ${fmtNum(v, 3)}`).join(" · ")
        : "N/A";
      card.innerHTML = `
        <div class="m-head">
          <div><div class="m-name">${x.name}</div><div class="m-family">${x.family}</div></div>
          <span class="badge ${x.checkpoint_exists ? "ok" : "bad"}">${x.checkpoint_exists ? "checkpoint OK" : "MISSING"}</span>
        </div>
        <div class="m-metrics">
          <div class="m-metric"><span class="k">Test Acc</span><span class="v">${fmtNum(x.test_accuracy)}</span></div>
          <div class="m-metric"><span class="k">Macro F1</span><span class="v">${fmtNum(x.test_macro_f1)}</span></div>
          <div class="m-metric"><span class="k">Worst Recall</span><span class="v">${fmtNum(x.test_worst_class_recall)}</span></div>
        </div>
        <div class="m-kv">
          <span class="k">Architecture:</span> ${x.architecture}<br>
          <span class="k">Checkpoint:</span> <code>${x.checkpoint}</code><br>
          <span class="k">Size:</span> ${fmtBytes(x.model_size_bytes)} ·
          <span class="k">Params:</span> ${x.loaded ? "loaded" : "N/A (lazy)"} ·
          <span class="k">Device:</span> ${x.device_policy === "cpu" ? "CPU-only" : "GPU/CPU auto"} ·
          <span class="k">Dtype:</span> ${x.dtype}<br>
          <span class="k">Recipe:</span> ${x.recipe}<br>
          <span class="k">Metrics source:</span> ${x.metrics_source}<br>
          <span class="k">Per-class recall:</span> ${pcR}
        </div>`;
      grid.appendChild(card);
    }
  } catch (e) { toast("Models: " + e.message, "err"); }
}

/* ---------------- boot ---------------- */
(async function boot() {
  route();
  wireInspection();
  wireRotation();
  wireCompare();
  await pollHealth();
  setInterval(pollHealth, 30000);
  try {
    const m = await api("/api/models");
    STATE.models = m.models; STATE.classes = m.classes;
    await fillModelSelect($("#modelSelect"), $("#modelMiniInfo"));
    await fillModelSelect($("#rotModelSelect"));
  } catch (e) { toast("Backend unreachable: " + e.message, "err", 8000); }
})();
