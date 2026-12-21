import { BENCHMARK_WORKLOADS, FIGURE_PLATES, MODEL_PROFILES, POLICY_META } from "../data/projectData.js";
import { renderKernelProfileChart, renderThroughputScatter } from "./charts.js";
import { initShell, swapContent } from "./shell.js";

initShell();

let activeWorkload = "poisson_140";
let activeModel = "resnet50";

function renderWorkload(animate = false) {
  const wl = BENCHMARK_WORKLOADS[activeWorkload];
  const noteEl = document.getElementById("workload-note");
  const chartHost = document.getElementById("scatter-chart");
  const tbody = document.getElementById("workload-tbody");
  if (!wl) return;

  const paint = () => {
    if (noteEl) noteEl.textContent = wl.note;
    if (chartHost) renderThroughputScatter(chartHost, wl, POLICY_META);

    if (tbody) {
      const bestRps = Math.max(...wl.rows.map((r) => r.rps));
      const bestP95 = Math.min(...wl.rows.map((r) => r.p95_ms));
      tbody.innerHTML = wl.rows
        .map((r) => {
          const meta = POLICY_META[r.policy];
          return `<tr>
            <td class="strong">
              <span style="display:inline-flex;align-items:center;gap:0.5rem;">
                <span class="swatch" style="background:${meta.color};"></span>
                <span class="mono">${meta.label}</span>
                <span class="muted" style="font-size:0.75rem;">${r.configNote}</span>
              </span>
            </td>
            <td class="num ${r.rps === bestRps ? "strong" : ""}">${r.rps.toFixed(2)}</td>
            <td class="num">${r.shed_pct.toFixed(1)}%</td>
            <td class="num">${r.p50_ms.toFixed(1)}</td>
            <td class="num ${r.p95_ms === bestP95 ? "strong" : ""}">${r.p95_ms.toFixed(1)}</td>
            <td class="num">${r.avg_batch.toFixed(2)}</td>
          </tr>`;
        })
        .join("");
    }
  };

  if (animate && chartHost) {
    swapContent(chartHost, paint);
  } else {
    paint();
  }
}

function renderProfile(animate = false) {
  const prof = MODEL_PROFILES[activeModel];
  const chartHost = document.getElementById("profile-chart");
  const metaEl = document.getElementById("profile-meta");
  if (!prof) return;
  const paint = () => {
    if (chartHost) renderKernelProfileChart(chartHost, prof);
    if (metaEl) {
      const b1 = prof.measurements[0];
      const b16 = prof.measurements.find((m) => m.batch_size === 16);
      metaEl.textContent = `${prof.name} (${prof.precision}) · Peak VRAM @ bs=32: ${prof.peak_vram_mib} MiB · bs=1 (${b1.gpu_throughput_sps} img/s) → bs=16 (${b16.gpu_throughput_sps} img/s)`;
    }
  };
  if (animate && chartHost) {
    swapContent(chartHost, paint);
  } else {
    paint();
  }
}

document.getElementById("workload-seg")?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-workload]");
  if (!btn) return;
  activeWorkload = btn.dataset.workload;
  renderWorkload(true);
});

document.getElementById("profile-seg")?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-model]");
  if (!btn) return;
  activeModel = btn.dataset.model;
  renderProfile(true);
});

// Figure Plates + Lightbox
const figGrid = document.getElementById("figure-grid");
const lightbox = document.getElementById("lightbox");
const lbImg = document.getElementById("lightbox-img");
const lbTitle = document.getElementById("lightbox-title");
const lbCaption = document.getElementById("lightbox-caption");

function openLightbox(plate) {
  if (!lightbox) return;
  lbImg.src = plate.src;
  lbImg.alt = plate.title;
  lbTitle.textContent = `${plate.tag} — ${plate.title}`;
  lbCaption.textContent = plate.caption;
  lightbox.classList.add("is-open");
  lightbox.setAttribute("aria-hidden", "false");
  document.body.style.overflow = "hidden";
}

function closeLightbox() {
  if (!lightbox) return;
  lightbox.classList.remove("is-open");
  lightbox.setAttribute("aria-hidden", "true");
  document.body.style.overflow = "";
}

if (figGrid) {
  figGrid.innerHTML = FIGURE_PLATES.map(
    (p, idx) => `
    <button type="button" class="figure-card" data-plate="${idx}" aria-label="Inspect ${p.title}">
      <div class="figure-card__frame">
        <img src="${p.src}" alt="${p.title}" loading="lazy" />
      </div>
      <span class="caption mono">${p.tag}</span>
      <span class="figure-card__title">${p.title}</span>
    </button>
  `
  ).join("");

  figGrid.addEventListener("click", (e) => {
    const card = e.target.closest("[data-plate]");
    if (!card) return;
    openLightbox(FIGURE_PLATES[Number(card.dataset.plate)]);
  });
}

document.getElementById("lightbox-close")?.addEventListener("click", closeLightbox);
lightbox?.addEventListener("click", (e) => {
  if (e.target === lightbox) closeLightbox();
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && lightbox?.classList.contains("is-open")) closeLightbox();
});

document.getElementById("plate-mode-seg")?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-plate-mode]");
  if (!btn) return;
  const dark = btn.dataset.plateMode === "dark";
  figGrid?.classList.toggle("is-dark-lab", dark);
  document.getElementById("lightbox-wrap")?.classList.toggle("is-dark-lab", dark);
});

renderWorkload();
renderProfile();
