# Antigravity Handoff Context — `dbserve` Interactive Website

**Location:** `c:\Users\Sujit Vakkalanka\Documents\New folder\DLAC-Project-\ANTIGRAVITY_CONTEXT.md`  
**Workspace:** `c:\Users\Sujit Vakkalanka\Documents\New folder\DLAC-Project-`  
**Remote:** `https://github.com/SujitVakkalanka1/DLAC-Project-.git` (`main`, synced with `7470b6d`; local integration changes ready to commit)  
**Project:** `dbserve` — Dynamic Batching-Based High-Throughput Image Inference Server (FastAPI + PyTorch 2.11 + CUDA 12.8; DLAC 25CS3112E, Team 5).

---

## 1. Current Design & Identity

- **Optical dark-lab aesthetic** built around what `dbserve` physically does (*turning chaotic concurrent image arrivals into tightly packed GPU batches*). No generic SaaS cards, no academic monograph serifs, no dusty PDF feel.
- **Tight 4-page structure:** `Overview`, `Architecture`, `Benchmarks`, `Studio` (`Scheduling Lab` and `Notes` pages were removed).
- **Green-black palette — ZERO blue, violet, indigo, or purple:**
  - Canvas: `#060907` (deep obsidian-forest)
  - Surface: `#0C120E` (elevated band)
  - Surface hover: `#131D17`
  - Paper: `#0F1712` (plates, controls, code specs)
  - Hairlines: `#1A261F` (subtle), `#2B3F33` (strong), `#EDF5F0` (ink rule)
  - Ink: `#EDF5F0` (primary), `#A6BCAE` (secondary), `#70887A` (muted), `#465A4E` (faint)
  - Accents: Emerald `#4ADE80` (`adaptive` / primary accent), Deep Emerald `#22C55E` (primary buttons), Terracotta `#E07A5F` (`fixed` / HTTP `503` shed / `fp32`), Brass `#D4B16A` (`slo_aware` / linear fit / queue highlight), Stone `#8B9B91` (`none`), Mint `#C5DDD0` (`ort_fixed` / Top-K out)
- **Typography:** `Space Grotesk` (display headings), `Instrument Sans` (body), `JetBrains Mono` (coordinates, metrics, code). Subtle `+` viewfinder corner crosshairs on WebGL viewports.
- **3D & Motion:** Uses **`three@0.170.0`** and **`motion@11.15.0/+esm`** (Framer Motion's official vanilla JS module — chosen because this site is zero-build HTML/ES modules with no Node/React installed) loaded via jsDelivr CDN, with graceful fallback messaging if WebGL or CDN is unavailable.
- **No dead/hijacked transitions:** `@view-transition` and `pageSettle` opacity animation on `main` were removed (zero `AbortError: Transition was skipped` console errors, zero blank frames on load).

---

## 2. Files Structure & Changes

### Backend (`src/dbserve/`)
- **`src/dbserve/config.py`** *(modified)* — Added `cors_origins: list[str]` (defaults to `127.0.0.1`/`localhost` on ports `5500`, `8000`, `3000`) and registered `"cors_origins"` in `_flatten_yaml_config`.
- **`src/dbserve/app.py`** *(modified)*:
  - Added `CORSMiddleware` exposing `X-Request-ID` and `Retry-After`.
  - Added **`GET /events`** (Server-Sent Events) pushing live scheduler telemetry JSON every `500 ms` (`mode`, `model_name`, `device`, `precision`, `processed`, `batches`, `batch_histogram`, `queued`, `shed_total`, `rejected_total`, `timeout_total`, `cancelled_total`, `deadline_met_total`, `deadline_missed_total`, `inflight`, `ewma_arrival_rps`, `ewma_gpu_ms`, `ts_ms`) — now 1:1 with `GET /stats`.
  - Mounted `web/` at **`/ui/`** (with explicit `GET /ui` -> `/ui/` redirect registered before `mount`).
  - Original endpoints (`/health`, `/config`, `/stats`, `/metrics`, `/predict`, `/predict/batch`) remain unchanged.

### Frontend (`web/` — Zero-Build HTML5 + CSS3 + ES Modules)
- **Styles (`web/styles/`):**
  - `tokens.css` — Deep obsidian-emerald `#060907` tokens, `Space Grotesk` / `Instrument Sans` / `JetBrains Mono`, spacing, motion tokens.
  - `base.css` — Reset, `.route-progress`, `.swap-surface`, subtle live pulse dot, progressively enhanced `html.has-js [data-reveal]`, `prefers-reduced-motion`.
  - `layout.css` — Sticky dark translucent navbar, mobile drawer, section rhythm, sliding segmented control, hairline range slider, flat typographic ledger, `.btn:disabled`, dark toast, lightbox, footer.
  - `pages.css` — `.hero-aperture`, `.hero-reticle`, `.crosshair`, `.proof-band`, `.curl-strip`, `.route-grid`, full-bleed `.pipeline-3d-bleed`, `.figure-grid.is-dark-lab` optical filter, `.spec-code`, and `.ledger--six` (`3×2` responsive Studio grid).
- **Data & Core Scripts (`web/data/`, `web/scripts/`):**
  - `web/data/projectData.js` — Verified repo data (`MODEL_PROFILES`, `BENCHMARK_WORKLOADS`, `PIPELINE_STAGES`, 5 non-duplicate `FIGURE_PLATES`, dark green-black `POLICY_META` colors).
  - `web/scripts/heroField3d.js` — Full-bleed **Three.js Magnetic Batching Aperture** hero field: 48 drifting tensor slabs pull magnetically into a glowing synchronized 4×4 emerald batch matrix inside the cursor aperture ring, with live batch-mesh connecting lines, parallax sway, and live `onClusterChange(b)` readout callback.
  - `web/scripts/pipelineScene3d.js` — Interactive **360° Three.js 3D image inference pipeline** (`01 HTTP INGEST` -> `02 UINT8 DECODE` -> `03 ASYNC QUEUE` -> `04 POLICY GATE` -> `05 CUDA GPU` + Top-K output bars):
    - Unrestricted **360° spherical orbit** (`theta`, clamped elevation `phi`, inertial damping, scroll-wheel zoom `7.2–34`, double-click reset, `360° Auto` toggle).
    - Click-to-select raycasting synced bi-directionally with the 5 stage tabs.
    - Kinetic animations: triple counter-rotating aperture rings, RGB channel decode scanner inside terracotta `fp32` wireframe cage, brass-lit FIFO queue rack slots, terracotta `503` shed arcs + shockwaves, crossing policy laser beams, streaming optical H2D rail pulses, 9-core SM ripple wave + vertical pillar animation, rising Top-K bars, outbound HTTP `200` orbs.
    - Crisp camera-facing sprite labels (`fog: false`, `depthWrite: false`, `LinearFilter`, `renderOrder: 20`).
  - `web/scripts/liveClient.js` — Shared `LiveBackendClient` connecting to `GET /events` via `EventSource` (with `/stats` polling fallback), same-origin detection under `/ui/`, `localStorage` URL persistence, and `sendLiveBurst()`.
  - `web/scripts/shell.js` — Mobile nav drawer, scroll reveals, sliding segmented thumbs, copy-to-clipboard toast, `swapContent()`, `animateNumber()`, and non-blocking native link navigation.
  - `web/scripts/charts.js` — Pure-SVG dark-themed editorial charts: Throughput vs. Pooled p95 scatter (with collision-avoidance label offsets for `poisson_140` and `closed_16`) and GPU kernel latency curves + linear fit (`a + c·b`).
- **Four Multi-Page Views + Page Scripts:**
  1. `web/index.html` + `web/scripts/overview.js` — Full-bleed **Magnetic Batching Aperture** hero (`"Sixteen images. One pass."`, live `BATCH .. · .. ms` reticle using `25.41 + 0.010·b`), real measured proof band (**`24.34 ms` / `41.1 img/s` vs `23.38 ms` / `684.3 img/s`** — *16.6× more images per forward pass*), wrapped copyable `curl` quickstart strip (zero horizontal scrollbar), and 3-column route tiles (`02`–`04`).
  2. `web/architecture.html` + `web/scripts/architecturePage.js` — Full-bleed **360° Three.js GPU pipeline** (`360° Auto`, `Full Pipeline`, `Send Image Burst (×6)`), **Motion** choreography, clickable 5-stage contract drawer (including `admission.py` and all 5 `BatchPolicy` modes incl. `goodput_aware`), and static `600 KB` vs `150 KB` (`4.0×`) `uint8` IPC comparison.
  3. `web/benchmarks.html` + `web/scripts/benchmarksPage.js` — Held-out 36-run COCO `val2017` comparison (`Poisson 30`, `Poisson 60` default, `Poisson 100`), Goodput ≤80 ms collision-free scatter plot, honest negative result callout for `goodput_aware`, Interleaved Paired Runtime Parity table (`2,640 MHz`, `top1_agreement = 1.0000`), Evaluation Datasets table, updated kernel regression curves, and **5 regenerated Dark Lab / Raw Print PNG plates** synced from `docs/assets/*.png`.
  4. `web/playground.html` + `web/scripts/playgroundPage.js` — Live-only FastAPI client (`/predict` & `/predict/batch`, `synthetic.jpg` loader, `X-Deadline-Ms`, auto-generated `X-Request-ID`, `Live Burst (×8)`). Offline state disables send/burst buttons, hides the empty SSE panel (`Shed + Timeout + Rej` included when connected), and renders the interactive **Live Request Spec** (`curl` builder + `Copy curl`).
- **Deleted Files:** `web/scheduler.html`, `web/scripts/schedulerPage.js`, `web/scripts/schedulerSim.js`.
- **Assets (`web/assets/`):** Copies of all 6 PNGs from `docs/assets/*.png` and `test_images/synthetic.jpg`. *(Note: `throughput_vs_p95.png` is still on disk in `web/assets/figures/` though omitted from `FIGURE_PLATES` as redundant with the interactive SVG.)*
- **Launcher:** `scripts/web.ps1` (built-in PowerShell `System.Net.HttpListener` fallback).

---

## 3. Dataset Inventory (Entire Repo)

- The entire repo (excluding `.git/`) is **~1.4 MB**. There is **no real image dataset** (no ImageNet/CIFAR/COCO images) and **no model weights** (`.pt`/`.pth`/`.onnx`).
- Only data/media files present:
  - `test_images/synthetic.jpg` (59 KB random 256×256 RGB JPEG, seed 42; generated by `benchmarks/make_test_image.py`, copied to `web/assets/synthetic.jpg`).
  - `src/dbserve/models/imagenet_classes.json` (1,000 ImageNet class labels for decoding predictions).
  - `configs/profiles/{resnet18,resnet50,vit_b_16}.json` (measured RTX 4060 GPU batch latency profiles).
  - `docs/assets/*.png` (6 Matplotlib figures, copied to `web/assets/figures/*.png`).
  - `results/` is currently empty (raw `.csv`/`.json`/`.png` sweep outputs are `.gitignore`d).

---

## 4. Environment, Git & Run Commands

- **Python / Node / `.venv`:** Not installed on this Windows host (only the Microsoft Store `WindowsApps\python.exe` stub exists).
- **Git:** Not on `PATH`, but installed via GitHub Desktop at:
  `C:\Users\Sujit Vakkalanka\AppData\Local\GitHubDesktop\app-4.0.1\resources\app\git\cmd\git.exe`
  *(Requires running outside the sandbox if executed via agent commands.)*
- **PowerShell execution policy:** Requires `-ExecutionPolicy Bypass`.

```powershell
# Serve web/ on :5500 right now (zero installs, built-in PowerShell HTTP server):
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web.ps1 -Port 5500
# Open: http://127.0.0.1:5500/index.html

# For the LIVE FastAPI + PyTorch GPU backend on :8000 (SSE /events + /predict + /ui/):
# 1. Install Python 3.11 (python.org or winget install Python.Python.3.11)
# 2. Run .\scripts\setup.ps1 (creates .venv and installs deps)
# 3. Run .\scripts\run.ps1 -ConfigPath configs/slo_aware.yaml
# 4. Open: http://127.0.0.1:8000/ui/
```

---

## 5. Verified vs. Pending Next Steps

### Verified (Browser + Static Checks)
- **0 console errors** across all 4 pages (`Overview`, `Architecture`, `Benchmarks`, `Studio`).
- **Overview (`index.html`):** Magnetic batching WebGL hero tracks cursor and updates `B=.. · EST .. ms` live; proof band (`15.28 ms` vs `14.62 ms`), curl strip, and 3 route tiles render cleanly.
- **Architecture (`architecture.html`):** Full-bleed edge-to-edge 360° 3D pipeline (`Three.js` + `Motion`), `360° Auto`, `Full Pipeline`, `Send Image Burst (×6)`, crisp stage labels from all angles, Stage 01 renders immediately on load.
- **Benchmarks (`benchmarks.html`):** Scatter plot labels at `Poisson 140 req/s` have zero overlap; 5 diagnostic plates blend seamlessly in **Dark Lab** mode and toggle cleanly to **Raw Print**.
- **Studio (`playground.html`):** Offline state disables `Send Request` / `Live Burst (×8)`, hides empty SSE panel, and dynamically updates the **Live Request Spec** `curl` preview when `X-Deadline-Ms` or queued images change.
- **GitHub:** Changes committed and pushed to `origin/main` (`4d4e521..acf6c79`).

### Pending Next Steps
1. Optional tiny polish: wrap the single-line `curl` strip on `index.html` so it doesn't show a horizontal scrollbar at ~`1016px` width.
2. Optional tiny polish: wait for `document.fonts.ready` before positioning `.segmented__thumb` so cold reloads never briefly align pre-font-load.
3. Once Python 3.11 + `.venv` are installed:
   - Run `ruff check src tests benchmarks`, `mypy --strict src/dbserve`, and `pytest`.
   - Start `.\scripts\run.ps1 -ConfigPath configs/slo_aware.yaml` and verify live SSE `/events`, `Live Burst (×8)`, and `/predict` on `http://127.0.0.1:8000/ui/playground.html`.
   - Optionally include `web/` in `Dockerfile` and add `GET /events` + CORS unit tests in `tests/test_api.py`.
