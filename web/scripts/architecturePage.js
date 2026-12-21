import { PIPELINE_STAGES } from "../data/projectData.js";
import { createPipelineScene3D } from "./pipelineScene3d.js";
import { initShell, showToast } from "./shell.js";

initShell();

const MOTION_URL = "https://cdn.jsdelivr.net/npm/motion@11.15.0/+esm";
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let motionApi = null;
const motionPromise = reducedMotion
  ? Promise.resolve(null)
  : import(MOTION_URL).catch(() => null);

// 1. DOM refs
const nodes = Array.from(document.querySelectorAll("[data-stage]"));
const detailHost = document.getElementById("stage-detail");
const stageHud = document.getElementById("stage-3d-status");
const sceneHost = document.getElementById("pipeline-3d-stage");
const btnOverview = document.getElementById("btn-3d-overview");
const btnOrbit = document.getElementById("btn-3d-orbit");
const btnBurst = document.getElementById("btn-3d-burst");
const ipcSection = document.getElementById("ipc-section");

let sceneCtrl = null;
let currentStageId = "ingest";

function setHudStatus(text, isError = false) {
  if (!stageHud) return;
  stageHud.textContent = text;
  stageHud.classList.toggle("is-error", isError);
}

function animateDetailIn() {
  if (!detailHost || reducedMotion) return;
  if (motionApi?.animate) {
    const eyebrow = detailHost.querySelector(".eyebrow");
    const heading = detailHost.querySelector("h2");
    const prose = detailHost.querySelector(".prose");
    const rows = detailHost.querySelectorAll(".kv-row");

    motionApi.animate(
      detailHost,
      { opacity: [0.35, 1], y: [10, 0] },
      { duration: 0.36, easing: [0.22, 1, 0.36, 1] }
    );
    if (eyebrow) {
      motionApi.animate(eyebrow, { opacity: [0, 1], x: [-6, 0] }, { duration: 0.28 });
    }
    if (heading) {
      motionApi.animate(heading, { opacity: [0, 1], y: [8, 0] }, { duration: 0.34, delay: 0.04 });
    }
    if (prose) {
      motionApi.animate(prose, { opacity: [0, 1], y: [8, 0] }, { duration: 0.36, delay: 0.08 });
    }
    if (rows.length && motionApi.stagger) {
      motionApi.animate(
        rows,
        { opacity: [0, 1], x: [12, 0] },
        { duration: 0.32, delay: motionApi.stagger(0.055, { start: 0.06 }) }
      );
    }
  }
}

function renderStageDetail(stage, shouldAnimate) {
  if (!detailHost) return;
  detailHost.innerHTML = `
    <div>
      <span class="eyebrow">Stage ${stage.index} · ${stage.key}</span>
      <h2 class="serif" style="font-size:var(--text-xl);margin:0.65rem 0 0.85rem;">${stage.title}</h2>
      <p class="prose">${stage.summary}</p>
    </div>
    <div class="kv-list">
      <div class="kv-row"><span>Source module</span><span>${stage.source}</span></div>
      <div class="kv-row"><span>Timing budget</span><span>${stage.budget}</span></div>
      <div class="kv-row"><span>Error semantics</span><span>${stage.errors}</span></div>
      <div class="kv-row"><span>Output payload</span><span>${stage.outputs}</span></div>
    </div>
  `;
  if (shouldAnimate) animateDetailIn();
}

function selectStage(stageId, { animate = true, syncCamera = true } = {}) {
  const stage = PIPELINE_STAGES.find((s) => s.id === stageId) ?? PIPELINE_STAGES[0];
  currentStageId = stage.id;

  nodes.forEach((n) => {
    const active = n.dataset.stage === stage.id;
    n.setAttribute("aria-selected", String(active));
    if (active && animate && motionApi?.animate && !reducedMotion) {
      motionApi.animate(n, { scale: [0.98, 1] }, { duration: 0.24, easing: [0.22, 1, 0.36, 1] });
    }
  });

  if (btnOverview) {
    btnOverview.classList.remove("is-active");
  }

  renderStageDetail(stage, animate);

  if (syncCamera && sceneCtrl) {
    sceneCtrl.focusStage(stage.id);
    setHudStatus(`Stage ${stage.index} · ${stage.title} · Drag to orbit`);
  }
}

// Wire tab buttons
nodes.forEach((btn) => {
  btn.addEventListener("click", () => selectStage(btn.dataset.stage, { animate: true, syncCamera: true }));
});

// Wire 3D HUD controls
btnOrbit?.addEventListener("click", () => {
  if (!sceneCtrl) return;
  const next = !sceneCtrl.getAutoOrbit();
  sceneCtrl.setAutoOrbit(next);
  btnOrbit.classList.toggle("is-active", next);
  btnOrbit.setAttribute("aria-pressed", String(next));
  setHudStatus(next ? "360° auto-orbit active · Drag anytime to steer" : "Drag to rotate 360° · Scroll to zoom · Click any stage");
});

btnOverview?.addEventListener("click", () => {
  if (!sceneCtrl) return;
  sceneCtrl.resetView();
  btnOverview.classList.add("is-active");
  setHudStatus("Full pipeline view · Drag to rotate 360° · Scroll to zoom");
});

btnBurst?.addEventListener("click", () => {
  if (!sceneCtrl) {
    showToast("3D pipeline scene is not ready yet");
    return;
  }
  sceneCtrl.injectBurst(6);
  showToast("Dispatched 6 concurrent image requests through the pipeline");
  if (motionApi?.animate && btnBurst && !reducedMotion) {
    motionApi.animate(btnBurst, { scale: [0.94, 1.03, 1] }, { duration: 0.3 });
  }
});

// Render Stage 01 immediately (zero blank frame)
selectStage("ingest", { animate: false, syncCamera: false });

// Load Motion (Framer Motion's vanilla JS engine) & choreography
motionPromise.then((mod) => {
  if (!mod) return;
  motionApi = mod;

  // Staggered entrance on the 5 pipeline stage tabs
  if (nodes.length && motionApi.stagger) {
    motionApi.animate(
      nodes,
      { opacity: [0, 1], y: [10, 0] },
      { duration: 0.42, delay: motionApi.stagger(0.055) }
    );
  }

  // Smooth spring fill for IPC 4x comparison bars when scrolled into view
  if (ipcSection && motionApi.inView) {
    motionApi.inView(ipcSection, () => {
      const fills = ipcSection.querySelectorAll(".ipc-fill");
      fills.forEach((bar, i) => {
        const targetW = bar.dataset.targetWidth || bar.style.width || "100%";
        motionApi.animate(
          bar,
          { width: ["0%", targetW] },
          { duration: 0.72, delay: i * 0.12, easing: [0.22, 1, 0.36, 1] }
        );
      });
    }, { amount: 0.25 });
  }

  // Soft entrance on the current detail panel
  animateDetailIn();
});

// Boot Three.js 3D pipeline scene
if (sceneHost) {
  createPipelineScene3D(sceneHost, {
    onSelectStage: (stageId) => selectStage(stageId, { animate: true, syncCamera: false }),
    onStatus: (state, msg) => {
      if (state === "error") {
        setHudStatus(msg, true);
        const fallback = document.createElement("div");
        fallback.className = "pipeline-3d-fallback";
        fallback.textContent = msg;
        sceneHost.appendChild(fallback);
      } else {
        setHudStatus(msg, false);
      }
    },
  }).then((ctrl) => {
    sceneCtrl = ctrl;
  });
}

window.addEventListener("beforeunload", () => {
  sceneCtrl?.dispose();
});
