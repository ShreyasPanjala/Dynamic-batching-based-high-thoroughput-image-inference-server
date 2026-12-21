// dbserve — Pure SVG Editorial Chart Renderers
// Flat hairline aesthetic, tabular monospace axes, zero blue/violet/purple.

const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function ensureTooltip(container) {
  let tip = container.querySelector(".chart-tooltip");
  if (!tip) {
    container.style.position = "relative";
    tip = document.createElement("div");
    tip.className = "chart-tooltip";
    container.appendChild(tip);
  }
  return tip;
}

function positionTooltip(container, tip, xPx, yPx, html) {
  tip.innerHTML = html;
  const cw = container.clientWidth || 600;
  const clampedX = Math.max(70, Math.min(cw - 70, xPx));
  tip.style.left = `${clampedX}px`;
  tip.style.top = `${Math.max(24, yPx)}px`;
  tip.classList.add("is-visible");
}

function buildSmoothPath(points) {
  if (points.length < 2) return "";
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i += 1) {
    const p0 = points[i === 0 ? i : i - 1];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[i + 2 < points.length ? i + 2 : i + 1];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  }
  return d;
}

/**
 * Benchmarks: Throughput (RPS) vs Pooled p95 Latency (ms) scatter plot
 */
export function renderThroughputScatter(container, workload, policyMeta) {
  const tip = ensureTooltip(container);
  const W = 860;
  const H = 360;
  const pad = { top: 28, right: 48, bottom: 48, left: 66 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const maxP95 = Math.max(...workload.rows.map((r) => r.p95_ms));
  const maxY = Math.max(...workload.rows.map((r) => r.goodput ?? r.rps));
  const xMax = Math.ceil((maxP95 * 1.16) / 50) * 50;
  const yMax = Math.ceil((maxY * 1.25) / 5) * 5;

  const xScale = (v) => pad.left + (v / xMax) * pw;
  const yScale = (v) => pad.top + ph - (v / yMax) * ph;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "svg-chart", role: "img", "aria-label": `${workload.label} goodput vs pooled p95 latency` });

  // Subtle preferred corner wash (high goodput, low latency)
  svg.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw * 0.34, height: ph * 0.38, fill: "rgba(74, 222, 128, 0.06)" }));
  svg.appendChild(el("text", { x: pad.left + 10, y: pad.top + 16, "font-size": 9.5, fill: "#4ADE80" }, "PREFERRED · HIGH GOODPUT, LOW p95"));

  // Gridlines
  const ySteps = 4;
  for (let i = 0; i <= ySteps; i += 1) {
    const val = (yMax / ySteps) * i;
    const y = yScale(val);
    svg.appendChild(el("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: i === 0 ? "#2F3F36" : "#202A24", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: pad.left - 10, y: y + 3.5, "font-size": 10.5, "text-anchor": "end" }, `${val.toFixed(0)}`));
  }

  const xSteps = 4;
  for (let i = 0; i <= xSteps; i += 1) {
    const val = (xMax / xSteps) * i;
    const x = xScale(val);
    svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + ph, stroke: i === 0 ? "#2F3F36" : "#1B241F", "stroke-width": 1 }));
    svg.appendChild(el("text", { x, y: pad.top + ph + 18, "font-size": 10.5, "text-anchor": "middle" }, `${val.toFixed(0)} ms`));
  }

  svg.appendChild(el("text", { x: W / 2, y: H - 6, "font-size": 10.5, "text-anchor": "middle" }, "Pooled p95 client latency (ms) — lower is better"));
  svg.appendChild(
    el("text", { x: 16, y: pad.top + ph / 2, "font-size": 10.5, "text-anchor": "middle", transform: `rotate(-90 16 ${pad.top + ph / 2})` }, "Goodput ≤80 ms (RPS) — higher is better")
  );

  // Per-point label placement overrides to avoid collisions
  const labelOffsets = {
    poisson_30: {
      fixed: { side: "right", dx: 0, dy: -16 },
      goodput_v1: { side: "right", dx: 0, dy: 28 },
      goodput_v2: { side: "right", dx: 0, dy: 0 },
      adaptive: { side: "left", dx: 0, dy: 0 },
    },
    poisson_60: {
      adaptive: { side: "left", dx: 0, dy: -16 },
      fixed: { side: "right", dx: 0, dy: 14 },
      goodput_v1: { side: "left", dx: 0, dy: 0 },
      goodput_v2: { side: "right", dx: 0, dy: 0 },
    },
    poisson_100: {
      adaptive: { side: "left", dx: 0, dy: -12 },
      fixed: { side: "left", dx: 0, dy: 14 },
      goodput_v1: { side: "right", dx: 0, dy: -10 },
      goodput_v2: { side: "left", dx: 0, dy: -6 },
    },
  };

  // Points
  workload.rows.forEach((row) => {
    const meta = policyMeta[row.policy];
    const yVal = row.goodput ?? row.rps;
    const cx = xScale(row.p95_ms);
    const cy = yScale(yVal);
    const r = Math.max(6.5, Math.min(14, 5 + Math.sqrt(row.avg_batch) * 2.1));

    const g = el("g", { style: "cursor: pointer;" });
    g.appendChild(el("circle", { cx, cy, r: r + 4, fill: meta.color, opacity: 0.14 }));
    g.appendChild(el("circle", { cx, cy, r, fill: meta.color, stroke: "#141B17", "stroke-width": 1.6 }));

    const ov = labelOffsets[workload.id]?.[row.policy];
    const anchorRight = ov ? ov.side === "left" : cx > W - pad.right - 135;
    const dx = ov?.dx ?? 0;
    const dy = ov?.dy ?? 0;
    const labelX = (anchorRight ? cx - r - 8 : cx + r + 8) + dx;
    const labelY = Math.max(pad.top + 14, Math.min(pad.top + ph - 16, cy + dy));
    const labelAnchor = anchorRight ? "end" : "start";

    if (Math.abs(dy) >= 14) {
      g.appendChild(
        el("line", {
          x1: cx,
          y1: cy + (dy < 0 ? -r : r),
          x2: labelX + (anchorRight ? 3 : -3),
          y2: labelY,
          stroke: "#2F3F36",
          "stroke-width": 1,
        })
      );
    }

    g.appendChild(el("text", { x: labelX, y: labelY - 2, "font-size": 11, fill: "#E6F0EA", "text-anchor": labelAnchor }, meta.label));
    g.appendChild(el("text", { x: labelX, y: labelY + 12, "font-size": 9.5, fill: "#7C9285", "text-anchor": labelAnchor }, `${yVal.toFixed(1)} gp · b=${row.avg_batch.toFixed(1)}`));

    g.addEventListener("mouseenter", () => {
      const rect = svg.getBoundingClientRect();
      const px = (cx / W) * rect.width;
      const py = (cy / H) * rect.height;
      positionTooltip(
        container,
        tip,
        px,
        py,
        `<strong>${meta.label}</strong> (${row.configNote})<br>Goodput ≤80ms: ${yVal.toFixed(2)} ± ${(row.goodput_ci ?? 0).toFixed(2)} RPS<br>Throughput: ${row.rps.toFixed(2)} RPS · DC: ${(row.dc ?? 0).toFixed(1)}%<br>Pooled p95: ${row.p95_ms.toFixed(1)} ms · SM: ${row.sm_mhz} MHz<br>Avg batch: ${row.avg_batch.toFixed(2)} · Shed: ${row.shed_pct.toFixed(1)}%`
      );
    });
    g.addEventListener("mouseleave", () => tip.classList.remove("is-visible"));

    svg.appendChild(g);
  });

  const old = container.querySelector("svg");
  if (old) old.remove();
  container.prepend(svg);
}

/**
 * Benchmarks: Isolated GPU Kernel Profile Curve (measured points + a + c*b fit)
 */
export function renderKernelProfileChart(container, profile) {
  const tip = ensureTooltip(container);
  const W = 860;
  const H = 310;
  const pad = { top: 26, right: 36, bottom: 44, left: 60 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const maxB = 32;
  const maxMs = Math.max(
    ...profile.measurements.map((m) => m.mean_gpu_ms + m.std_gpu_ms),
    profile.linear_fit.intercept_ms + profile.linear_fit.slope_ms * maxB
  );
  const yMax = Math.ceil((maxMs * 1.15) / 5) * 5;

  const xScale = (b) => pad.left + ((b - 1) / (maxB - 1)) * pw;
  const yScale = (ms) => pad.top + ph - (ms / yMax) * ph;

  const displayName = profile.name ?? profile.model_name ?? "model";
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "svg-chart", role: "img", "aria-label": `${displayName} GPU kernel latency profile` });

  // Horizontal hairlines
  const steps = 4;
  for (let i = 0; i <= steps; i += 1) {
    const val = (yMax / steps) * i;
    const y = yScale(val);
    svg.appendChild(el("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: i === 0 ? "#2F3F36" : "#202A24", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: pad.left - 10, y: y + 3.5, "font-size": 10.5, "text-anchor": "end" }, `${val.toFixed(0)} ms`));
  }

  // X ticks
  [1, 4, 8, 12, 16, 24, 32].forEach((b) => {
    const x = xScale(b);
    svg.appendChild(el("line", { x1: x, y1: pad.top + ph, x2: x, y2: pad.top + ph + 5, stroke: "#2F3F36", "stroke-width": 1 }));
    svg.appendChild(el("text", { x, y: pad.top + ph + 19, "font-size": 10.5, "text-anchor": "middle" }, `${b}`));
  });

  svg.appendChild(el("text", { x: W / 2, y: H - 5, "font-size": 10.5, "text-anchor": "middle" }, "Batch size (images per GPU forward pass)"));

  // Linear regression line: a + c * b
  const fitStartY = yScale(profile.linear_fit.intercept_ms + profile.linear_fit.slope_ms * 1);
  const fitEndY = yScale(profile.linear_fit.intercept_ms + profile.linear_fit.slope_ms * maxB);
  svg.appendChild(
    el("line", {
      x1: xScale(1),
      y1: fitStartY,
      x2: xScale(maxB),
      y2: fitEndY,
      stroke: "#D4B16A",
      "stroke-width": 1.6,
      "stroke-dasharray": "5 4",
    })
  );

  // Measured curve
  const pts = profile.measurements.map((m) => ({ x: xScale(m.batch_size), y: yScale(m.mean_gpu_ms) }));
  svg.appendChild(el("path", { d: buildSmoothPath(pts), fill: "none", stroke: "#4ADE80", "stroke-width": 2 }));

  // Std error whiskers & points
  profile.measurements.forEach((m) => {
    const cx = xScale(m.batch_size);
    const cy = yScale(m.mean_gpu_ms);
    const yHi = yScale(m.mean_gpu_ms + m.std_gpu_ms);
    const yLo = yScale(Math.max(0, m.mean_gpu_ms - m.std_gpu_ms));
    const pred = profile.linear_fit.intercept_ms + profile.linear_fit.slope_ms * m.batch_size;
    const residual = m.mean_gpu_ms - pred;

    const g = el("g", { style: "cursor: pointer;" });
    g.appendChild(el("line", { x1: cx, y1: yHi, x2: cx, y2: yLo, stroke: "#4ADE80", "stroke-width": 1.2, opacity: 0.45 }));
    g.appendChild(el("circle", { cx, cy, r: 4.5, fill: "#4ADE80", stroke: "#141B17", "stroke-width": 1.5 }));
    g.appendChild(el("circle", { cx, cy, r: 12, fill: "transparent" }));

    g.addEventListener("mouseenter", () => {
      const rect = svg.getBoundingClientRect();
      positionTooltip(
        container,
        tip,
        (cx / W) * rect.width,
        (cy / H) * rect.height,
        `<strong>${displayName} · bs=${m.batch_size}</strong><br>Measured: ${m.mean_gpu_ms.toFixed(2)} ± ${m.std_gpu_ms.toFixed(2)} ms<br>Linear fit: ${pred.toFixed(2)} ms (err ${residual >= 0 ? "+" : ""}${residual.toFixed(2)} ms)<br>Throughput: ${m.gpu_throughput_sps.toFixed(1)} img/s`
      );
    });
    g.addEventListener("mouseleave", () => tip.classList.remove("is-visible"));
    svg.appendChild(g);
  });

  // Inline legend
  svg.appendChild(el("text", { x: pad.left + 6, y: 15, "font-size": 10.5, fill: "#4ADE80" }, "— Measured CUDA Event ms"));
  svg.appendChild(
    el("text", { x: pad.left + 185, y: 15, "font-size": 10.5, fill: "#D4B16A" }, `-- Linear fit: ${profile.linear_fit.intercept_ms.toFixed(2)} + ${profile.linear_fit.slope_ms.toFixed(3)}·b`)
  );

  const old = container.querySelector("svg");
  if (old) old.remove();
  container.prepend(svg);
}
