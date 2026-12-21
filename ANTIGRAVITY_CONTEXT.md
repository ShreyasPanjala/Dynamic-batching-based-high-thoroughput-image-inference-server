# Antigravity Handoff Context — `dbserve` Interactive Website

**Location:** `c:\Users\Sujit Vakkalanka\Documents\New folder\DLAC-Project-\ANTIGRAVITY_CONTEXT.md`  
**Workspace:** `c:\Users\Sujit Vakkalanka\Documents\New folder\DLAC-Project-`  
**Project:** `dbserve` — Dynamic Batching-Based High-Throughput Image Inference Server (FastAPI + PyTorch 2.11 + CUDA 12.8; DLAC 25CS3112E, Team 5).

---

## 1. Current Design & Architecture Decisions

- **Tight 4-page website** (`Overview`, `Architecture`, `Benchmarks`, `Studio`) — the client-side `Scheduling Lab` page (`scheduler.html`, `schedulerPage.js`, `schedulerSim.js`) and `Notes` page were removed to keep only real data, interactive 3D architecture, and live backend functionality.
- **Green-black dark editorial palette — ZERO blue, violet, indigo, or purple:**
  - Canvas: `#0A0D0B` (obsidian-forest)
  - Surface: `#111613` (elevated band)
  - Surface hover: `#18201B`
  - Paper: `#141B17` (plates, cards, controls)
  - Hairlines: `#202A24` (subtle), `#2F3F36` (strong), `#E6F0EA` (ink rule)
  - Ink: `#E6F0EA` (primary), `#A9BCB0` (secondary), `#7C9285` (muted), `#55685C` (faint)
  - Accents: Emerald `#4ADE80` (`adaptive` / primary accent), Deep Emerald `#22C55E` (primary buttons), Terracotta `#E07A5F` (`fixed` / HTTP `503` shed / `fp32`), Brass `#D4B16A` (`slo_aware` / linear fit / queue highlight), Stone `#8B9B91` (`none`), Mint `#C5DDD0` (`ort_fixed` / Top-K out)
  - Note: Original Matplotlib PNG plates in `benchmarks.html` stay framed on `#F3F6F4` so their internal plot colors stay accurate.
- **Real-time backend integration** with `dbserve` FastAPI server (`/health`, `/stats`, `/events` SSE, `/predict`, `/predict/batch`).
- **3D & Motion on Architecture:** Uses **`three@0.170.0`** and **`motion@11.15.0/+esm`** (Framer Motion's official vanilla JS module, chosen because this project is zero-build HTML/ES modules with no Node/React installed) loaded via jsDelivr CDN, with graceful fallback messaging if WebGL or CDN is unavailable.
- **No dead/hijacked transitions:** Native CSS `@view-transition` and `pageSettle` opacity animation on `main` were removed to eliminate `AbortError: Transition was skipped` console errors and initial blank frames on navigation.

---

## 2. Files Structure & Changes

### Backend (`src/dbserve/`)
- **`src/dbserve/config.py`** *(modified)* — Added `cors_origins: list[str]` (defaults to `127.0.0.1`/`localhost` on ports `5500`, `8000`, `3000`) and registered `"cors_origins"` in `_flatten_yaml_config`.
- **`src/dbserve/app.py`** *(modified)*:
  - Added `CORSMiddleware` exposing `X-Request-ID` and `Retry-After`.
  - Added **`GET /events`** (Server-Sent Events) pushing live scheduler telemetry JSON every `500 ms` (`mode`, `model_name`, `device`, `precision`, `processed`, `batches`, `batch_histogram`, `queued`, `shed_total`, `timeout_total`, `cancelled_total`, `ewma_arrival_rps`, `ewma_gpu_ms`, `ts_ms`).
  - Mounted `web/` at **`/ui/`** (with explicit `GET /ui` -> `/ui/` redirect registered before `mount`).
  - Original endpoints (`/health`, `/config`, `/stats`, `/metrics`, `/predict`, `/predict/batch`) remain unchanged.

### Frontend (`web/` — Zero-Dependency Local Build + CDN `three` & `motion` on Architecture)
- **Styles (`web/styles/`):**
  - `tokens.css` — Green-black dark theme tokens, typography (`Newsreader`, `Instrument Sans`, `JetBrains Mono` with system fallbacks), spacing, motion tokens.
  - `base.css` — Reset, `.route-progress`, `.swap-surface`, subtle live pulse dot, progressively enhanced `html.has-js [data-reveal]`, `prefers-reduced-motion` (`@view-transition` and `pageSettle` removed).
  - `layout.css` — Sticky dark translucent navbar, mobile drawer, section rhythm, sliding segmented control, hairline range slider, flat typographic ledger, disabled button styles (`.btn:disabled`), dark elevated toast, lightbox, footer.
  - `pages.css` — Page layouts including `.pipeline-3d-wrap` + HUD overlay styling and `.ledger--six` (`3×2` responsive grid on Studio).
- **Data & Core Scripts (`web/data/`, `web/scripts/`):**
  - `web/data/projectData.js` — Verified repo data (`MODEL_PROFILES`, `BENCHMARK_WORKLOADS`, `PIPELINE_STAGES`, 5 non-duplicate `FIGURE_PLATES`, green-black `POLICY_META` colors).
  - `web/scripts/liveClient.js` — Shared `LiveBackendClient` connecting to `GET /events` via `EventSource` (with `/stats` polling fallback), same-origin detection under `/ui/`, `localStorage` URL persistence, and `sendLiveBurst()`.
  - `web/scripts/shell.js` — Mobile nav drawer, scroll reveals, sliding segmented thumbs, copy-to-clipboard toast, `swapContent()`, `animateNumber()`, and non-blocking native link navigation.
  - `web/scripts/charts.js` — Pure-SVG dark-themed editorial charts: Throughput vs. Pooled p95 scatter (with collision-avoidance label offsets for `poisson_140` and `closed_16`) and GPU kernel latency curves + linear fit (`a + c·b`). (`renderThesisChart` removed.)
  - `web/scripts/pipelineScene3d.js` — Interactive **Three.js 3D image inference pipeline** (`01 HTTP INGEST` -> `02 UINT8 DECODE` -> `03 ASYNC QUEUE` -> `04 POLICY GATE` -> `05 CUDA GPU` + Top-K output bars):
    - Unrestricted **360° spherical orbit** (`theta`, clamped elevation `phi`, inertial damping, scroll-wheel zoom `7.2–34`, double-click reset, optional `360° Auto` turntable).
    - Click-to-select raycasting synced bi-directionally with the 5 stage tabs.
    - Kinetic animations: counter-rotating aperture rings, RGB channel decode scanner inside terracotta `fp32` wireframe cage, brass-lit FIFO queue rack slots, terracotta `503` shed arcs + shockwaves, crossing policy gate laser beams, streaming optical H2D rail pulses, 9-core SM ripple wave + vertical pillar animation, rising Top-K bars, outbound HTTP `200` orbs.
    - Crisp camera-facing sprite labels (`fog: false`, `depthWrite: false`, `LinearFilter`, `renderOrder: 20`).
- **Four Multi-Page Views + Page Scripts:**
  1. `web/index.html` + `web/scripts/overview.js` — Hero (`Explore Benchmarks` / `Inspect architecture →`), verified 4-column findings ledger (`4.36×`, `2.65×`, `65.6%`, `4.0×`), and Folio Index (`02`–`04`). *(Fake `λ = 10..140` scrubber removed.)*
  2. `web/architecture.html` + `web/scripts/architecturePage.js` — Interactive **360° Three.js 3D pipeline** (`360° Auto`, `Full Pipeline`, `Send Image Burst (×6)`), **Motion** choreography (staggered tab entrance, springy detail & key-value row transitions, scroll-triggered IPC bar fills), clickable 5-stage pipeline contract drawer, and static `600 KB` vs `150 KB` (`4.0×`) `uint8` IPC comparison. *(Batch slider and redundant slack inspector removed.)*
  3. `web/benchmarks.html` + `web/scripts/benchmarksPage.js` — Workload switcher (`Closed c=16`, `Poisson 60`, `Poisson 140`), collision-free scatter plot, comparison table, kernel regression curves, and **5 diagnostic PNG plates** lightbox (`throughput_vs_p95.png` removed as duplicate).
  4. `web/playground.html` + `web/scripts/playgroundPage.js` — Live-only FastAPI client (`/predict` & `/predict/batch`, `synthetic.jpg` loader, `X-Deadline-Ms`, auto-generated `X-Request-ID`, `Live Burst (×8)`). When offline, send/burst buttons are disabled and the empty SSE telemetry panel (`3×2` `.ledger--six`) stays hidden. *(Fake offline simulation math and manual `X-Request-ID` input removed.)*
- **Deleted Files:** `web/scheduler.html`, `web/scripts/schedulerPage.js`, `web/scripts/schedulerSim.js`.
- **Assets (`web/assets/`):** Figures from `docs/assets/*.png` and `test_images/synthetic.jpg`.
- **Launcher:** `scripts/web.ps1` (auto-falls back to zero-dependency PowerShell `System.Net.HttpListener`).

---

## 3. Environment Notes & How to Run

- Always serve `web/` over **HTTP** (not `file://`, which blocks ES modules and `fetch()`).
- **Host findings:** Python, `py`, `node`, and `.venv` are not installed on this machine (only the Microsoft Store `WindowsApps\python.exe` stub exists). PowerShell script execution policy requires `-ExecutionPolicy Bypass`.

```powershell
# Serves web/ on :5500 right now (zero installs, built-in PowerShell server):
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web.ps1 -Port 5500
# Open: http://127.0.0.1:5500/index.html

# For the LIVE FastAPI + PyTorch GPU backend on :8000 (SSE /events + /predict + /ui/):
# 1. Install Python 3.11 (python.org or winget install Python.Python.3.11)
# 2. Run .\scripts\setup.ps1 (creates .venv and installs deps)
# 3. Run .\scripts\run.ps1 -ConfigPath configs/slo_aware.yaml
# 4. Open: http://127.0.0.1:8000/ui/
```

---

## 4. Verified vs. Pending Next Steps

### Verified (Browser + Static Checks)
- **0 console errors** across all 4 pages (`Overview`, `Architecture`, `Benchmarks`, `Studio`).
- **Overview (`index.html`):** Hero, 4-column ledger, Folio Index (`02`–`04`), no Scheduler links.
- **Architecture (`architecture.html`):** Three.js + Motion ESM modules load cleanly from jsDelivr; full 360° drag rotation, zoom, `360° Auto`, `Send Image Burst (×6)`, all 5 crisp floating labels from both front and rear 3/4 angles, Stage 01 renders immediately on load, and clicking tabs syncs the 3D camera + Motion detail panel.
- **Benchmarks (`benchmarks.html`):** Scatter plot labels at `Poisson 140 req/s` have no overlap (`ort_fixed` positioned cleanly below-left of its dot); 5 non-duplicate PNG plates load cleanly.
- **Studio (`playground.html`):** Offline state disables `Send Request` / `Live Burst (×8)` and hides the empty SSE telemetry panel.
- Zero dangling references to `scheduler.html`, `schedulerPage.js`, or `schedulerSim.js`.

### Pending Verification (Once Python 3.11 + `.venv` Are Installed)
1. Run backend quality checks:
   ```powershell
   .\.venv\Scripts\ruff check src tests benchmarks
   .\.venv\Scripts\mypy --strict src/dbserve
   .\.venv\Scripts\pytest
   ```
2. Start `.\scripts\run.ps1 -ConfigPath configs/slo_aware.yaml`, open `http://127.0.0.1:8000/ui/playground.html`, and verify:
   - `GET /events` streams live telemetry (green `SSE · real-time` badge reveals the `3×2` ledger & live batch histogram).
   - **Live Burst (×8)** triggers concurrent `/predict` requests and updates the live batch histogram and counters.
3. Optional future polish:
   - Wait for `document.fonts.ready` before positioning `.segmented__thumb` so the pill never briefly aligns pre-font-load on cold reload.
   - Include `web/` in `Dockerfile` so Docker Compose serves `/ui/` out of the box.
   - Add a `pytest` unit test for `GET /events` and CORS headers in `tests/test_api.py`.
