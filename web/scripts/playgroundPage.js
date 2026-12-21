import { LiveBackendClient, getDefaultApiBase } from "./liveClient.js";
import { animateNumber, initShell, showToast, swapContent } from "./shell.js";

initShell();

const live = new LiveBackendClient(getDefaultApiBase());
let isLive = false;
let filesQueue = [];
let previewUrls = [];

const urlInput = document.getElementById("server-url");
const statusDot = document.getElementById("conn-dot");
const statusText = document.getElementById("conn-text");
const transportBadge = document.getElementById("conn-transport");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const thumbStrip = document.getElementById("thumb-strip");
const resultHost = document.getElementById("result-host");
const deadlineSlider = document.getElementById("deadline-slider");
const deadlineVal = document.getElementById("deadline-val");
const liveHistHost = document.getElementById("live-histogram");
const telemetrySection = document.getElementById("live-telemetry-section");
const runBtn = document.getElementById("btn-run");
const burstBtn = document.getElementById("btn-live-burst");
const specPreview = document.getElementById("request-spec-preview");

function buildCurlCommand() {
  const base = (live.baseUrl || getDefaultApiBase()).replace(/\/+$/, "");
  const deadlineMs = Number(deadlineSlider?.value ?? 80);
  if (filesQueue.length > 1) {
    const filesArgs = filesQueue.map((f) => `-F "files=@${f.name}"`).join(" \\\n  ");
    return `curl -X POST ${base}/predict/batch \\\n  ${filesArgs}`;
  }
  const fname = filesQueue[0]?.name ?? "synthetic.jpg";
  return `curl -X POST ${base}/predict \\\n  -H "X-Deadline-Ms: ${deadlineMs}" \\\n  -F "file=@${fname}"`;
}

function updateRequestSpec() {
  const target = document.getElementById("request-spec-preview") || specPreview;
  if (!target) return;
  target.textContent = buildCurlCommand();
}

updateRequestSpec();

if (urlInput) urlInput.value = live.baseUrl;

function renderLiveHistogram(hist) {
  if (!liveHistHost) return;
  const entries = Object.entries(hist || {})
    .map(([k, v]) => [Number(k), Number(v)])
    .sort((a, b) => a[0] - b[0]);
  if (!entries.length) {
    liveHistHost.innerHTML = `<span class="caption mono">Waiting for live backend batches…</span>`;
    return;
  }
  const maxVal = Math.max(...entries.map(([, v]) => v));
  liveHistHost.innerHTML = entries
    .map(([bs, count]) => {
      const h = Math.max(6, Math.round((count / maxVal) * 54));
      return `<div class="hist-bar" title="Batch ${bs}: ${count} batches">
        <div class="hist-bar__fill" style="height:${h}px;background:var(--accent-sage);"></div>
        <span class="hist-bar__label">${bs}</span>
      </div>`;
    })
    .join("");
}

live.subscribe(({ connected, transport, data }) => {
  isLive = connected;
  statusDot?.classList.toggle("is-live", connected);
  if (transportBadge) {
    transportBadge.classList.toggle("is-connected", connected);
    const label = connected ? (transport === "sse" ? "SSE · real-time" : "Poll · fallback") : "Offline";
    transportBadge.innerHTML = `<span class="live-badge__dot" aria-hidden="true"></span><span>${label}</span>`;
  }
  if (runBtn) runBtn.disabled = !connected;
  if (burstBtn) burstBtn.disabled = !connected;
  if (telemetrySection) telemetrySection.hidden = !connected;

  if (connected && data) {
    if (statusText) {
      statusText.textContent = `Live · ${data.model_name} (${data.precision ?? "fp32"}) · mode=${data.mode} · ${data.device ?? "cuda"}`;
    }
    animateNumber(document.getElementById("rt-processed"), data.processed ?? 0, { decimals: 0 });
    animateNumber(document.getElementById("rt-batches"), data.batches ?? 0, { decimals: 0 });
    const qEl = document.getElementById("rt-queued");
    if (qEl) qEl.textContent = `${data.inflight ?? 0} / ${data.queued ?? 0}`;
    animateNumber(document.getElementById("rt-arrival"), data.ewma_arrival_rps ?? 0, { decimals: 1, suffix: " rps" });
    animateNumber(document.getElementById("rt-gpu"), data.ewma_gpu_ms ?? 0, { decimals: 2, suffix: " ms" });
    animateNumber(
      document.getElementById("rt-shed"),
      (data.shed_total ?? 0) + (data.timeout_total ?? 0) + (data.rejected_total ?? 0),
      { decimals: 0 }
    );
    renderLiveHistogram(data.batch_histogram);
  } else if (statusText) {
    statusText.textContent = "Server offline — start dbserve-server to enable live inference";
  }
});

function renderThumbs() {
  previewUrls.forEach((u) => URL.revokeObjectURL(u));
  previewUrls = [];
  if (!thumbStrip) return;
  thumbStrip.innerHTML = "";
  filesQueue.forEach((file) => {
    const url = URL.createObjectURL(file);
    previewUrls.push(url);
    const wrap = document.createElement("div");
    wrap.className = "thumb-item";
    const img = document.createElement("img");
    img.src = url;
    img.alt = file.name;
    wrap.appendChild(img);
    thumbStrip.appendChild(wrap);
  });
}

function addFiles(list) {
  const imgs = Array.from(list).filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp)$/i.test(f.name));
  if (!imgs.length) return;
  filesQueue = imgs.slice(0, 16);
  renderThumbs();
  updateRequestSpec();
  showToast(`Queued ${filesQueue.length} image${filesQueue.length > 1 ? "s" : ""}`);
}

function renderResultPanel({ modeLabel, reqId, batchSize, timings, topK }) {
  const total = Math.max(0.1, timings.preprocess_ms + timings.queue_ms + timings.h2d_ms + timings.gpu_batch_ms + timings.postprocess_ms);
  const pct = (v) => `${Math.max(1.5, (v / total) * 100).toFixed(1)}%`;

  const topKHtml = `<div class="prob-list" style="margin-top:1.25rem;">
    ${topK
      .map(
        (item) => `<div>
          <div class="prob-row__head">
            <span>${item.label} <span class="mono muted" style="font-size:0.74rem;">#${item.class_id}</span></span>
            <span class="mono">${item.probability !== null && item.probability !== undefined ? (item.probability * 100).toFixed(1) + "%" : "—"}</span>
          </div>
          <div class="prob-bar"><div class="prob-bar__fill" style="width:${Math.max(3, (item.probability ?? 0) * 100)}%;"></div></div>
        </div>`
      )
      .join("")}
  </div>`;

  swapContent(resultHost, () => {
    resultHost.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap;padding-bottom:0.85rem;border-bottom:1px solid var(--border-subtle);">
        <span class="eyebrow">${modeLabel}</span>
        <span class="mono caption">req_id=${reqId} · batch_size=${batchSize}</span>
      </div>

      ${topKHtml}

      <div style="margin-top:1.75rem;">
        <div style="display:flex;justify-content:space-between;align-items:baseline;">
          <span class="mono caption">STAGE LATENCY RIBBON</span>
          <span class="mono" style="font-size:1.15rem;color:var(--ink-primary);">${timings.server_total_ms.toFixed(2)} ms total</span>
        </div>
        <div class="timing-ribbon" aria-label="Latency stage breakdown">
          <div class="timing-seg" style="width:${pct(timings.preprocess_ms)};background:#8B9B91;" title="preprocess ${timings.preprocess_ms} ms"></div>
          <div class="timing-seg" style="width:${pct(timings.queue_ms)};background:#D4B16A;" title="queue ${timings.queue_ms} ms"></div>
          <div class="timing-seg" style="width:${pct(timings.h2d_ms)};background:#E07A5F;" title="h2d ${timings.h2d_ms} ms"></div>
          <div class="timing-seg" style="width:${pct(timings.gpu_batch_ms)};background:#4ADE80;" title="gpu ${timings.gpu_batch_ms} ms"></div>
          <div class="timing-seg" style="width:${pct(timings.postprocess_ms)};background:#C5DDD0;" title="post ${timings.postprocess_ms} ms"></div>
        </div>
        <div class="kv-list">
          <div class="kv-row"><span>preprocess_ms (off-loop uint8)</span><span>${timings.preprocess_ms.toFixed(2)} ms</span></div>
          <div class="kv-row"><span>queue_ms (scheduler wait)</span><span>${timings.queue_ms.toFixed(2)} ms</span></div>
          <div class="kv-row"><span>h2d_ms (pinned non_blocking)</span><span>${timings.h2d_ms.toFixed(2)} ms</span></div>
          <div class="kv-row"><span>gpu_batch_ms (CUDA Event)</span><span>${timings.gpu_batch_ms.toFixed(2)} ms</span></div>
          <div class="kv-row"><span>postprocess_ms</span><span>${timings.postprocess_ms.toFixed(2)} ms</span></div>
        </div>
      </div>
    `;
  });
}

async function runInference() {
  if (!isLive) {
    showToast("Connect to a live dbserve server first");
    return;
  }
  if (!filesQueue.length) {
    showToast("Load synthetic.jpg or drop an image first");
    return;
  }
  const reqId = `ui-${Math.random().toString(16).slice(2, 10)}`;
  const deadlineMs = Number(deadlineSlider?.value ?? 80);

  try {
    const form = new FormData();
    const headers = { "X-Request-ID": reqId };
    let endpoint = "/predict";
    if (filesQueue.length > 1) {
      endpoint = "/predict/batch";
      filesQueue.forEach((f) => form.append("files", f));
    } else {
      form.append("file", filesQueue[0]);
      headers["X-Deadline-Ms"] = String(deadlineMs);
    }
    const res = await fetch(`${live.baseUrl}${endpoint}`, { method: "POST", headers, body: form });
    const data = await res.json();
    if (!res.ok) {
      swapContent(resultHost, () => {
        resultHost.innerHTML = `<span class="eyebrow" style="color:var(--accent-rust);">HTTP ${res.status}</span>
          <p class="prose" style="margin-top:0.75rem;">${data.detail ?? "Request rejected by scheduler."}</p>`;
      });
      return;
    }
    const item = endpoint === "/predict/batch" ? data.results[0] : data;
    renderResultPanel({
      modeLabel: `Live ${endpoint} · HTTP 200`,
      reqId: item.request_id ?? reqId,
      batchSize: item.batch_size,
      timings: item,
      topK: item.top_k?.length ? item.top_k : [{ class_id: item.class_id, label: item.label, probability: null }],
    });
  } catch {
    showToast("Live request failed — check server status");
  }
}

// Wire events
document.getElementById("btn-connect")?.addEventListener("click", () => {
  live.setBaseUrl(urlInput?.value || getDefaultApiBase());
  updateRequestSpec();
  showToast("Probing /health & opening SSE /events…");
});

document.getElementById("btn-copy-curl")?.addEventListener("click", async () => {
  const cmd = buildCurlCommand();
  try {
    await navigator.clipboard.writeText(cmd);
    showToast("Copied curl command");
  } catch {
    showToast("Select and copy manually");
  }
});

runBtn?.addEventListener("click", runInference);

burstBtn?.addEventListener("click", async () => {
  if (!isLive) {
    showToast("Connect to a live dbserve server first");
    return;
  }
  burstBtn.disabled = true;
  burstBtn.textContent = "Sending ×8…";
  const deadlineMs = Number(deadlineSlider?.value ?? 80);
  try {
    const results = await live.sendLiveBurst({
      count: 8,
      deadlineMs,
      file: filesQueue[0] ?? null,
    });
    const ok = results.filter((r) => r.ok);
    const shed = results.filter((r) => r.status === 503).length;
    const timeout = results.filter((r) => r.status === 504).length;
    const batches = [...new Set(ok.map((r) => r.body.batch_size))];
    const avgMs = ok.length ? ok.reduce((s, r) => s + r.clientMs, 0) / ok.length : 0;

    swapContent(resultHost, () => {
      resultHost.innerHTML = `
        <span class="eyebrow">Live Concurrent Burst (×8) Complete</span>
        <div class="kv-list" style="margin-top:1rem;">
          <div class="kv-row"><span>HTTP 200 succeeded</span><span>${ok.length} / 8</span></div>
          <div class="kv-row"><span>Observed server batch_size</span><span>${batches.length ? batches.join(", ") : "—"}</span></div>
          <div class="kv-row"><span>HTTP 503 shed / 504 timeout</span><span>${shed} / ${timeout}</span></div>
          <div class="kv-row"><span>Mean client RTT</span><span>${avgMs.toFixed(1)} ms</span></div>
        </div>
        <p class="caption mono" style="margin-top:0.85rem;">Watch the live SSE ledger and batch histogram below update immediately from <code>GET /events</code>.</p>
      `;
    });
    showToast(`Burst done: ${ok.length} ok · batch ${batches.join(",") || "—"}`);
  } finally {
    burstBtn.disabled = !isLive;
    burstBtn.textContent = "Live Burst (×8)";
  }
});

document.getElementById("btn-load-synthetic")?.addEventListener("click", async () => {
  try {
    const res = await fetch("assets/synthetic.jpg");
    const blob = await res.blob();
    const file = new File([blob], "synthetic.jpg", { type: "image/jpeg" });
    addFiles([file]);
  } catch {
    showToast("Could not load assets/synthetic.jpg");
  }
});

deadlineSlider?.addEventListener("input", () => {
  deadlineVal.textContent = `${deadlineSlider.value} ms`;
  updateRequestSpec();
});

fileInput?.addEventListener("change", (e) => addFiles(e.target.files));

dropzone?.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("is-dragover");
});
dropzone?.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
dropzone?.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("is-dragover");
  addFiles(e.dataTransfer.files);
});

window.addEventListener("beforeunload", () => live.disconnect());
live.connect();
