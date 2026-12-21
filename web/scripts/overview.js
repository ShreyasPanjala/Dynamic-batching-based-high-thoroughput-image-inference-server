import { MODEL_PROFILES } from "../data/projectData.js";
import { createHeroField3D } from "./heroField3d.js";
import { LiveBackendClient, fetchBackendProfiles, getDefaultApiBase } from "./liveClient.js";
import { initShell } from "./shell.js";

initShell();

const aperture = document.getElementById("hero-aperture");
const readout = document.getElementById("hero-live-readout");
const proofSource = document.getElementById("proof-source");
const ms1El = document.getElementById("proof-ms-1");
const sps1El = document.getElementById("proof-sps-1");
const ms16El = document.getElementById("proof-ms-16");
const sps16El = document.getElementById("proof-sps-16");
const bar1El = document.getElementById("proof-bar-1");
const bar16El = document.getElementById("proof-bar-16");
const thesisEl = document.getElementById("proof-thesis");

let activeProfile = MODEL_PROFILES.resnet50;
let liveConnected = false;
let heroCtrl = null;

function applyProofProfile(profile, sourceLabel) {
  const m1 = profile?.measurements?.find((m) => m.batch_size === 1);
  const m16 = profile?.measurements?.find((m) => m.batch_size === 16);
  if (!m1 || !m16) return;

  const maxMs = Math.max(m1.mean_gpu_ms, m16.mean_gpu_ms, 0.1);
  const gain = m16.gpu_throughput_sps / Math.max(0.1, m1.gpu_throughput_sps);

  if (proofSource) {
    proofSource.textContent = `${profile.model_name.toUpperCase()} ${(profile.precision ?? "fp16").toUpperCase()} · ${sourceLabel}`;
  }
  if (ms1El) ms1El.textContent = `${m1.mean_gpu_ms.toFixed(2)} ms`;
  if (sps1El) sps1El.textContent = `${m1.gpu_throughput_sps.toFixed(1)} img/s`;
  if (ms16El) ms16El.textContent = `${m16.mean_gpu_ms.toFixed(2)} ms`;
  if (sps16El) sps16El.textContent = `${m16.gpu_throughput_sps.toFixed(1)} img/s`;
  if (bar1El) bar1El.style.width = `${(m1.mean_gpu_ms / maxMs) * 100}%`;
  if (bar16El) bar16El.style.width = `${(m16.mean_gpu_ms / maxMs) * 100}%`;
  if (thesisEl) thesisEl.innerHTML = `<span>${gain.toFixed(1)}×</span> more images per forward pass.`;
}

function estimateMs(b) {
  const exact = activeProfile?.measurements?.find((m) => m.batch_size === b);
  if (exact) return exact.mean_gpu_ms;
  const fit = activeProfile?.linear_fit;
  if (!fit) return 0;
  return Math.max(0.1, fit.intercept_ms + fit.slope_ms * b);
}

applyProofProfile(activeProfile, "PROFILE SNAPSHOT");

// Sync real profiles straight from GET /api/profiles when backend is running
fetchBackendProfiles(getDefaultApiBase()).then((profiles) => {
  if (!profiles) return;
  const chosen = profiles.resnet50 || Object.values(profiles)[0];
  if (chosen) {
    activeProfile = chosen;
    applyProofProfile(chosen, "LIVE /api/profiles");
  }
});

// Sync real live scheduler numbers from GET /events when backend is running
const live = new LiveBackendClient(getDefaultApiBase());
live.subscribe(({ connected, data }) => {
  liveConnected = connected;
  if (connected && data && readout) {
    const rps = Number(data.ewma_arrival_rps ?? 0).toFixed(1);
    const gpuMs = Number(data.ewma_gpu_ms ?? 0).toFixed(1);
    readout.textContent = `LIVE · ${data.mode} · ${rps} rps · ${gpuMs} ms`;
  }
});
live.connect();

if (aperture) {
  createHeroField3D(aperture, {
    onClusterChange: (b) => {
      if (!readout || liveConnected) return;
      const padded = String(b).padStart(2, "0");
      readout.textContent = `PROFILE · B=${padded} · ${estimateMs(b).toFixed(1)} ms`;
    },
  }).then((ctrl) => {
    heroCtrl = ctrl;
  });
}

window.addEventListener("beforeunload", () => {
  live.disconnect();
  heroCtrl?.dispose();
});
