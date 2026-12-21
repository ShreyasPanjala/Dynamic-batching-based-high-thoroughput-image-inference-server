// dbserve — Interactive Three.js 3D Image Inference Pipeline (Full 360° + Cinematic Motion)
// Stages: 01 HTTP Ingestion -> 02 uint8 Decode -> 03 Async Queue -> 04 Policy Engine -> 05 Pinned CUDA & Top-K

const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";

const STAGE_ORDER = ["ingest", "preprocess", "queue", "policy", "runner"];

const STAGE_POS = {
  ingest: -10.6,
  preprocess: -5.3,
  queue: 0.0,
  policy: 5.3,
  runner: 10.6,
};

// Spherical camera presets: theta (azimuth), phi (polar from +Y), radius, lookAt X
const CAMERA_PRESETS = {
  overview: { theta: 0.24, phi: 1.12, radius: 22.8, lookX: 0.0, lookY: 0.25 },
  ingest: { theta: 0.36, phi: 1.16, radius: 10.5, lookX: -10.6, lookY: 0.4 },
  preprocess: { theta: -0.28, phi: 1.14, radius: 10.0, lookX: -5.3, lookY: 0.4 },
  queue: { theta: 0.22, phi: 1.08, radius: 10.8, lookX: 0.0, lookY: 0.4 },
  policy: { theta: -0.34, phi: 1.14, radius: 10.2, lookX: 5.3, lookY: 0.4 },
  runner: { theta: 0.42, phi: 1.1, radius: 10.6, lookX: 10.9, lookY: 0.35 },
};

const PALETTE = {
  bg: 0x0a0d0b,
  gridLine: 0x16221b,
  gridAccent: 0x24372c,
  obsidian: 0x111814,
  border: 0x2f4639,
  emerald: 0x4ade80,
  emeraldDeep: 0x22c55e,
  emeraldDark: 0x0b2618,
  brass: 0xd4b16a,
  rust: 0xe07a5f,
  mint: 0xc5ddd0,
  stone: 0x6f8578,
};

function makeImageTexture(THREE, seed) {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#0e1511";
  ctx.fillRect(0, 0, 64, 64);

  const tints = ["#22c55e", "#4ade80", "#d4b16a", "#e07a5f", "#c5ddd0"];
  const accent = tints[seed % tints.length];
  ctx.fillStyle = accent;
  ctx.globalAlpha = 0.28;
  ctx.fillRect(6, 6, 52, 52);

  ctx.globalAlpha = 0.9;
  if (seed % 3 === 0) {
    ctx.beginPath();
    ctx.arc(24, 24, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#111613";
    ctx.beginPath();
    ctx.moveTo(6, 58);
    ctx.lineTo(28, 32);
    ctx.lineTo(44, 46);
    ctx.lineTo(58, 34);
    ctx.lineTo(58, 58);
    ctx.closePath();
    ctx.fill();
  } else if (seed % 3 === 1) {
    ctx.fillRect(14, 16, 36, 22);
    ctx.fillStyle = "#e6f0ea";
    ctx.fillRect(18, 20, 12, 6);
    ctx.fillStyle = "#202a24";
    ctx.fillRect(14, 42, 36, 8);
  } else {
    ctx.beginPath();
    ctx.arc(32, 30, 14, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#e6f0ea";
    ctx.lineWidth = 2;
    ctx.strokeRect(10, 10, 44, 44);
  }

  ctx.globalAlpha = 0.95;
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.5;
  ctx.strokeRect(1.5, 1.5, 61, 61);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeStageLabel(THREE, indexText, titleText, accent = "#4ADE80") {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 68;
  const ctx = c.getContext("2d");

  ctx.clearRect(0, 0, c.width, c.height);
  ctx.fillStyle = "rgba(10, 13, 11, 0.78)";
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.fillRect(6, 8, 244, 52);
  ctx.strokeRect(6, 8, 244, 52);

  ctx.fillStyle = accent;
  ctx.font = "600 18px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillText(indexText, 22, 40);

  ctx.fillStyle = "#E6F0EA";
  ctx.font = "500 20px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(titleText, 64, 40);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    fog: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.renderOrder = 20;
  sprite.scale.set(2.9, 0.77, 1);
  return sprite;
}

function makeFloorGrid(THREE) {
  const group = new THREE.Group();
  const plane = new THREE.Mesh(
    new THREE.CircleGeometry(30, 64),
    new THREE.MeshBasicMaterial({ color: 0x0b100d, transparent: true, opacity: 0.92 })
  );
  plane.rotation.x = -Math.PI / 2;
  plane.position.y = -1.62;
  group.add(plane);

  const grid = new THREE.GridHelper(48, 48, PALETTE.gridAccent, PALETTE.gridLine);
  grid.position.y = -1.6;
  group.add(grid);

  // Subtle concentric perimeter rings so 360 rotation reads clearly in 3D space
  [14.5, 19.5].forEach((r, idx) => {
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(r, r + 0.05, 96),
      new THREE.MeshBasicMaterial({ color: PALETTE.gridAccent, side: THREE.DoubleSide, transparent: true, opacity: idx === 0 ? 0.5 : 0.25 })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -1.59;
    group.add(ring);
  });

  // Twin copper-emerald pipeline bus rails
  [-0.58, 0.58].forEach((z) => {
    const rail = new THREE.Mesh(
      new THREE.BoxGeometry(28.4, 0.05, 0.06),
      new THREE.MeshStandardMaterial({ color: PALETTE.border, metalness: 0.7, roughness: 0.35 })
    );
    rail.position.set(0.2, -0.82, z);
    group.add(rail);
  });

  const centerTrace = new THREE.Mesh(
    new THREE.BoxGeometry(28.4, 0.028, 0.045),
    new THREE.MeshBasicMaterial({ color: PALETTE.emerald, transparent: true, opacity: 0.45 })
  );
  centerTrace.position.set(0.2, -0.81, 0);
  group.add(centerTrace);

  return group;
}

export async function createPipelineScene3D(container, { onSelectStage, onStatus } = {}) {
  if (!container) return null;

  let THREE;
  try {
    THREE = await import(THREE_URL);
  } catch {
    onStatus?.("error", "3D renderer unavailable (CDN blocked or offline).");
    return null;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
  } catch {
    onStatus?.("error", "WebGL is disabled or unavailable in this browser.");
    return null;
  }

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const width = container.clientWidth || 960;
  const height = container.clientHeight || 460;

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.setClearColor(PALETTE.bg, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;

  const canvas = renderer.domElement;
  canvas.id = "pipeline-3d-canvas";
  canvas.style.touchAction = "none";
  canvas.setAttribute("aria-label", "Interactive 360-degree 3D visualization of the dbserve image inference pipeline");
  container.prepend(canvas);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(PALETTE.bg, 0.015);

  const camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 140);

  // Studio lighting for crisp metallic & emissive reflections from all 360° angles
  scene.add(new THREE.HemisphereLight(0xd9f9e5, 0x090d0b, 0.85));

  const keyLight = new THREE.DirectionalLight(0xe6f0ea, 1.35);
  keyLight.position.set(-10, 16, 12);
  scene.add(keyLight);

  const backLight = new THREE.DirectionalLight(0x4ade80, 0.75);
  backLight.position.set(12, 8, -14);
  scene.add(backLight);

  const gpuLight = new THREE.PointLight(PALETTE.emerald, 14, 30, 1.6);
  gpuLight.position.set(10.6, 2.8, 3.2);
  scene.add(gpuLight);

  const policyLight = new THREE.PointLight(PALETTE.emeraldDeep, 7, 16, 1.7);
  policyLight.position.set(5.3, 2.2, 2.4);
  scene.add(policyLight);

  scene.add(makeFloorGrid(THREE));

  // Shockwaves pool (expanding floor rings on GPU execution, policy batching, and 503 shedding)
  const shockwaves = [];
  function spawnShockwave(x, y, z, colorHex = PALETTE.emerald, maxRadius = 2.6, duration = 0.75) {
    const mesh = new THREE.Mesh(
      new THREE.RingGeometry(0.32, 0.42, 48),
      new THREE.MeshBasicMaterial({ color: colorHex, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, y, z);
    scene.add(mesh);
    shockwaves.push({ mesh, life: 0, duration, maxRadius });
  }

  // Build 5 clickable 3D stage modules
  const stageGroups = {};
  const pickTargets = [];

  function addStagePedestal(stageId, indexStr, titleStr, x, w = 2.9, d = 2.4, accentHex = PALETTE.emerald, accentCss = "#4ADE80") {
    const g = new THREE.Group();
    g.position.set(x, 0, 0);
    g.userData.stageId = stageId;

    const base = new THREE.Mesh(
      new THREE.BoxGeometry(w, 0.24, d),
      new THREE.MeshStandardMaterial({ color: PALETTE.obsidian, metalness: 0.55, roughness: 0.42 })
    );
    base.position.y = -1.1;
    base.userData.stageId = stageId;
    g.add(base);
    pickTargets.push(base);

    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(w, 0.24, d)),
      new THREE.LineBasicMaterial({ color: PALETTE.border })
    );
    edges.position.y = -1.1;
    g.add(edges);

    // Front + Back glow strips so both sides of 360° orbit look sharp
    const glowStrips = [];
    [d / 2 - 0.02, -d / 2 + 0.02].forEach((zPos) => {
      const strip = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.92, 0.045, 0.05),
        new THREE.MeshBasicMaterial({ color: accentHex, transparent: true, opacity: 0.35 })
      );
      strip.position.set(0, -0.96, zPos);
      g.add(strip);
      glowStrips.push(strip);
    });

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(Math.max(w, d) * 0.55, Math.max(w, d) * 0.6, 56),
      new THREE.MeshBasicMaterial({ color: accentHex, side: THREE.DoubleSide, transparent: true, opacity: 0.0 })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -1.56;
    g.add(ring);

    const label = makeStageLabel(THREE, indexStr, titleStr, accentCss);
    label.position.set(0, 2.55, 0);
    g.add(label);

    stageGroups[stageId] = { group: g, glowStrips, ring, edges, accentHex, label };
    scene.add(g);
    return g;
  }

  // Stage 01: HTTP Ingestion — twin counter-rotating aperture rings
  const ingestG = addStagePedestal("ingest", "01", "HTTP INGEST", STAGE_POS.ingest, 2.6, 2.2, PALETTE.emerald, "#4ADE80");
  const gateRingInner = new THREE.Mesh(
    new THREE.TorusGeometry(1.12, 0.055, 16, 48),
    new THREE.MeshStandardMaterial({
      color: PALETTE.emerald,
      emissive: PALETTE.emeraldDeep,
      emissiveIntensity: 0.65,
      metalness: 0.35,
      roughness: 0.25,
    })
  );
  gateRingInner.rotation.y = Math.PI / 2;
  gateRingInner.position.y = 0.45;
  gateRingInner.userData.stageId = "ingest";
  ingestG.add(gateRingInner);
  pickTargets.push(gateRingInner);

  const gateRingOuter = new THREE.Mesh(
    new THREE.TorusGeometry(1.42, 0.025, 12, 6, Math.PI * 1.65),
    new THREE.MeshBasicMaterial({ color: PALETTE.mint, transparent: true, opacity: 0.72 })
  );
  gateRingOuter.rotation.y = Math.PI / 2;
  gateRingOuter.position.y = 0.45;
  ingestG.add(gateRingOuter);

  const gateArc2 = new THREE.Mesh(
    new THREE.TorusGeometry(1.56, 0.018, 8, 48, Math.PI * 0.75),
    new THREE.MeshBasicMaterial({ color: PALETTE.emerald, transparent: true, opacity: 0.55 })
  );
  gateArc2.rotation.y = Math.PI / 2;
  gateArc2.position.y = 0.45;
  ingestG.add(gateArc2);

  // Stage 02: Off-Loop uint8 Decode — bulky fp32 ghost cage + animated RGB planes
  const preG = addStagePedestal("preprocess", "02", "UINT8 DECODE", STAGE_POS.preprocess, 2.8, 2.4, PALETTE.mint, "#C5DDD0");
  const fp32Ghost = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(2.05, 1.65, 1.65)),
    new THREE.LineBasicMaterial({ color: PALETTE.rust, transparent: true, opacity: 0.5 })
  );
  fp32Ghost.position.y = 0.45;
  preG.add(fp32Ghost);

  const chamberHit = new THREE.Mesh(
    new THREE.BoxGeometry(2.05, 1.65, 1.65),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  chamberHit.position.y = 0.45;
  chamberHit.userData.stageId = "preprocess";
  preG.add(chamberHit);
  pickTargets.push(chamberHit);

  const decodeScanner = new THREE.Mesh(
    new THREE.BoxGeometry(0.04, 1.55, 1.55),
    new THREE.MeshBasicMaterial({ color: PALETTE.emerald, transparent: true, opacity: 0.25 })
  );
  decodeScanner.position.y = 0.45;
  preG.add(decodeScanner);

  const rgbPlanes = [];
  [PALETTE.rust, PALETTE.emerald, PALETTE.mint].forEach((col, i) => {
    const plane = new THREE.Mesh(
      new THREE.BoxGeometry(0.09, 1.02, 1.02),
      new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: 0.28,
        transparent: true,
        opacity: 0.68,
        roughness: 0.28,
      })
    );
    plane.position.set((i - 1) * 0.26, 0.45, 0);
    preG.add(plane);
    rgbPlanes.push(plane);
  });

  // Stage 03: Bounded Async Queue — 6 glowing FIFO rack slots
  const queueG = addStagePedestal("queue", "03", "ASYNC QUEUE", STAGE_POS.queue, 3.8, 2.35, PALETTE.brass, "#D4B16A");
  const queueSlots = [];
  for (let i = 0; i < 6; i += 1) {
    const slot = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.32, 1.18, 1.18)),
      new THREE.LineBasicMaterial({ color: PALETTE.border, transparent: true, opacity: 0.72 })
    );
    slot.position.set(-1.25 + i * 0.5, 0.42, 0);
    queueG.add(slot);
    queueSlots.push(slot);
  }
  const queueHit = new THREE.Mesh(
    new THREE.BoxGeometry(3.4, 1.5, 1.5),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  queueHit.position.y = 0.42;
  queueHit.userData.stageId = "queue";
  queueG.add(queueHit);
  pickTargets.push(queueHit);

  // Stage 04: Policy Engine — translucent laser lens + crossing scan beams
  const policyG = addStagePedestal("policy", "04", "POLICY GATE", STAGE_POS.policy, 2.6, 2.45, PALETTE.emerald, "#4ADE80");
  const policyFrame = new THREE.Mesh(
    new THREE.BoxGeometry(0.18, 2.25, 2.1),
    new THREE.MeshPhysicalMaterial({
      color: PALETTE.emerald,
      emissive: PALETTE.emeraldDeep,
      emissiveIntensity: 0.26,
      transparent: true,
      opacity: 0.22,
      roughness: 0.12,
      metalness: 0.15,
    })
  );
  policyFrame.position.y = 0.45;
  policyFrame.userData.stageId = "policy";
  policyG.add(policyFrame);
  pickTargets.push(policyFrame);

  const policyBorder = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(0.24, 2.3, 2.16)),
    new THREE.LineBasicMaterial({ color: PALETTE.emerald, transparent: true, opacity: 0.85 })
  );
  policyBorder.position.y = 0.45;
  policyG.add(policyBorder);

  const scanBeamH = new THREE.Mesh(
    new THREE.BoxGeometry(0.38, 0.055, 2.02),
    new THREE.MeshBasicMaterial({ color: PALETTE.emerald, transparent: true, opacity: 0.9 })
  );
  scanBeamH.position.y = 0.45;
  policyG.add(scanBeamH);

  const scanBeamV = new THREE.Mesh(
    new THREE.BoxGeometry(0.34, 2.1, 0.045),
    new THREE.MeshBasicMaterial({ color: PALETTE.mint, transparent: true, opacity: 0.55 })
  );
  scanBeamV.position.y = 0.45;
  policyG.add(scanBeamV);

  // Stage 05: Pinned H2D & CUDA GPU — multi-layer chip with 3x3 animated SM core pillars + Top-K bars
  const runnerG = addStagePedestal("runner", "05", "CUDA GPU", STAGE_POS.runner, 3.4, 2.9, PALETTE.emerald, "#4ADE80");
  const gpuBody = new THREE.Mesh(
    new THREE.BoxGeometry(2.45, 0.86, 2.2),
    new THREE.MeshStandardMaterial({ color: 0x15201a, metalness: 0.78, roughness: 0.25 })
  );
  gpuBody.position.y = 0.08;
  gpuBody.userData.stageId = "runner";
  runnerG.add(gpuBody);
  pickTargets.push(gpuBody);

  const gpuOutline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(2.48, 0.89, 2.23)),
    new THREE.LineBasicMaterial({ color: PALETTE.emerald, transparent: true, opacity: 0.72 })
  );
  gpuOutline.position.y = 0.08;
  runnerG.add(gpuOutline);

  const gpuCores = [];
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      const core = new THREE.Mesh(
        new THREE.BoxGeometry(0.46, 0.22, 0.46),
        new THREE.MeshStandardMaterial({
          color: PALETTE.emeraldDark,
          emissive: PALETTE.emerald,
          emissiveIntensity: 0.42,
          metalness: 0.45,
          roughness: 0.22,
        })
      );
      core.position.set((c - 1) * 0.62, 0.56, (r - 1) * 0.58);
      runnerG.add(core);
      gpuCores.push({ mesh: core, idx: r * 3 + c, r, c });
    }
  }

  // Output Top-K Probability Bars (rise smoothly on each GPU forward pass)
  const outputBars = [];
  const barHeights = [1.85, 1.15, 0.68, 0.42];
  barHeights.forEach((h, i) => {
    const bar = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, h, 0.24),
      new THREE.MeshStandardMaterial({
        color: i === 0 ? PALETTE.emerald : PALETTE.mint,
        emissive: i === 0 ? PALETTE.emeraldDeep : PALETTE.stone,
        emissiveIntensity: i === 0 ? 0.6 : 0.2,
        transparent: true,
        opacity: 0.9,
      })
    );
    bar.position.set(2.05 + i * 0.36, -0.82 + h / 2, 0);
    bar.scale.y = 0.14;
    runnerG.add(bar);
    outputBars.push({ mesh: bar, targetH: h, phase: i * 0.3 });
  });

  // High-speed optical pulses continuously streaming along the twin bus rails
  const railPulses = [];
  for (let i = 0; i < 8; i += 1) {
    const pulse = new THREE.Mesh(
      new THREE.BoxGeometry(0.75, 0.04, 0.07),
      new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? PALETTE.emerald : PALETTE.mint, transparent: true, opacity: 0.72 })
    );
    pulse.position.set(-14 + i * 3.6, -0.8, i % 2 === 0 ? 0.58 : -0.58);
    scene.add(pulse);
    railPulses.push({ mesh: pulse, speed: 6.5 + (i % 3) * 1.4 });
  }

  // Ambient floating dust particles
  const dustCount = 160;
  const dustPos = new Float32Array(dustCount * 3);
  for (let i = 0; i < dustCount; i += 1) {
    const r = 4 + Math.random() * 19;
    const a = Math.random() * Math.PI * 2;
    dustPos[i * 3] = Math.cos(a) * r;
    dustPos[i * 3 + 1] = Math.random() * 8.5 - 1.3;
    dustPos[i * 3 + 2] = Math.sin(a) * r;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(
    dustGeo,
    new THREE.PointsMaterial({ color: PALETTE.emerald, size: 0.06, transparent: true, opacity: 0.28 })
  );
  scene.add(dust);

  // Flowing Requests / Tensors / Coalesced Batches
  const textures = Array.from({ length: 6 }, (_, i) => makeImageTexture(THREE, i));
  const packets = [];
  const shedParticles = [];
  const responseOrbs = [];
  let seq = 0;
  let gpuWaveTime = -10;
  let barPulse = 0;
  let policyFlash = 0;

  function spawnPacket(zOffset = 0, isBurst = false) {
    const id = seq++;
    const tex = textures[id % textures.length];
    const group = new THREE.Group();

    const card = new THREE.Mesh(
      new THREE.PlaneGeometry(0.96, 0.96),
      new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, opacity: 0.96 })
    );
    group.add(card);

    const tensor = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, 0.88, 0.88),
      new THREE.MeshStandardMaterial({
        color: PALETTE.emerald,
        emissive: PALETTE.emeraldDeep,
        emissiveIntensity: isBurst ? 0.68 : 0.35,
        metalness: 0.28,
        roughness: 0.3,
        transparent: true,
        opacity: 0.0,
      })
    );
    group.add(tensor);

    const startX = -14.2 - Math.random() * 1.1;
    group.position.set(startX, 0.44 + (Math.random() - 0.5) * 0.14, zOffset);
    scene.add(group);

    packets.push({
      group,
      card,
      tensor,
      x: startX,
      baseY: group.position.y,
      z: zOffset,
      speed: isBurst ? 5.6 + Math.random() * 0.7 : 3.45 + Math.random() * 0.5,
      isShed: isBurst && Math.random() < 0.22,
      shedTriggered: false,
      decodedPulse: false,
      policyCrossed: false,
      gpuHit: false,
      seed: id,
    });
  }

  function spawnShedArc(x, y, z) {
    spawnShockwave(x, -1.52, z, PALETTE.rust, 2.0, 0.65);
    const dot = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.2, 0),
      new THREE.MeshStandardMaterial({
        color: PALETTE.rust,
        emissive: PALETTE.rust,
        emissiveIntensity: 0.85,
        roughness: 0.25,
      })
    );
    dot.position.set(x, y, z);
    scene.add(dot);
    shedParticles.push({
      mesh: dot,
      vx: -0.7 + (Math.random() - 0.5) * 1.2,
      vy: 2.2 + Math.random() * 1.0,
      vz: 2.4 + Math.random() * 1.1,
      life: 0,
    });
  }

  function spawnResponseOrb() {
    const orb = new THREE.Mesh(
      new THREE.SphereGeometry(0.11, 14, 14),
      new THREE.MeshBasicMaterial({ color: PALETTE.mint, transparent: true, opacity: 0.95 })
    );
    orb.position.set(STAGE_POS.runner + 1.5, 0.45 + (Math.random() - 0.5) * 0.35, (Math.random() - 0.5) * 0.5);
    scene.add(orb);
    responseOrbs.push({ mesh: orb, vx: 5.5 + Math.random() * 2.0, life: 0 });
  }

  // Seed packets immediately so frame 1 looks alive
  [-12.8, -8.2, -3.5, -1.0, 0.6, 3.6, 7.8].forEach((x, idx) => {
    spawnPacket((idx % 2 === 0 ? -1 : 1) * 0.08, false);
    const p = packets[packets.length - 1];
    p.x = x;
    p.group.position.x = x;
  });

  // Spherical 360° camera state (no azimuth clamp!)
  let theta = CAMERA_PRESETS.overview.theta;
  let phi = CAMERA_PRESETS.overview.phi;
  let radius = CAMERA_PRESETS.overview.radius;
  let lookX = CAMERA_PRESETS.overview.lookX;
  let lookY = CAMERA_PRESETS.overview.lookY;

  let targetTheta = theta;
  let targetPhi = phi;
  let targetRadius = radius;
  let targetLookX = lookX;
  let targetLookY = lookY;

  let autoOrbit = false;
  let activeStage = "overview";

  function applyCameraPreset(stageId) {
    activeStage = stageId && CAMERA_PRESETS[stageId] ? stageId : "overview";
    const preset = CAMERA_PRESETS[activeStage];
    // Preserve shortest angular spin direction around current theta
    const delta = Math.atan2(Math.sin(preset.theta - targetTheta), Math.cos(preset.theta - targetTheta));
    targetTheta += delta;
    targetPhi = preset.phi;
    targetRadius = preset.radius;
    targetLookX = preset.lookX;
    targetLookY = preset.lookY;

    STAGE_ORDER.forEach((id) => {
      const s = stageGroups[id];
      const isSelected = activeStage === id;
      const isOverview = activeStage === "overview";
      s.ring.material.opacity = isSelected ? 0.72 : isOverview ? 0.12 : 0.0;
      s.glowStrips.forEach((strip) => {
        strip.material.opacity = isSelected ? 0.95 : isOverview ? 0.35 : 0.14;
      });
      s.edges.material.color.setHex(isSelected ? s.accentHex : PALETTE.border);
    });
  }

  applyCameraPreset("overview");

  function injectBurst(count = 6) {
    spawnShockwave(STAGE_POS.ingest, -1.52, 0, PALETTE.emerald, 2.5, 0.7);
    for (let i = 0; i < count; i += 1) {
      setTimeout(() => {
        spawnPacket(((i % 3) - 1) * 0.2, true);
      }, i * 95);
    }
  }

  // True 360° pointer orbit + wheel zoom + click-to-select raycasting
  let dragging = false;
  let pointerMoved = false;
  let lastPtrX = 0;
  let lastPtrY = 0;
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();

  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    pointerMoved = false;
    lastPtrX = e.clientX;
    lastPtrY = e.clientY;
    canvas.style.cursor = "grabbing";
  });

  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastPtrX;
    const dy = e.clientY - lastPtrY;
    if (Math.abs(dx) + Math.abs(dy) > 3) pointerMoved = true;
    lastPtrX = e.clientX;
    lastPtrY = e.clientY;
    // Unrestricted 360° horizontal spin!
    targetTheta -= dx * 0.0085;
    targetPhi = Math.max(0.22, Math.min(1.48, targetPhi - dy * 0.0065));
  });

  window.addEventListener("pointerup", (e) => {
    if (dragging && !pointerMoved) {
      const rect = canvas.getBoundingClientRect();
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(pickTargets, false);
      if (hits.length > 0) {
        const sid = hits[0].object.userData.stageId;
        if (sid) {
          applyCameraPreset(sid);
          onSelectStage?.(sid);
        }
      }
    }
    dragging = false;
    canvas.style.cursor = "grab";
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      targetRadius = Math.max(7.2, Math.min(34, targetRadius + e.deltaY * 0.015));
    },
    { passive: false }
  );

  canvas.addEventListener("dblclick", () => {
    applyCameraPreset("overview");
  });

  canvas.addEventListener("pointermove", (e) => {
    if (dragging) return;
    const rect = canvas.getBoundingClientRect();
    pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    const hits = raycaster.intersectObjects(pickTargets, false);
    canvas.style.cursor = hits.length > 0 ? "pointer" : "grab";
  });

  const ro = new ResizeObserver(() => {
    const w = container.clientWidth || 960;
    const h = container.clientHeight || 460;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
  ro.observe(container);

  let spawnTimer = 0;
  let lastTs = performance.now();
  let elapsed = 0;
  let rafId = 0;
  let disposed = false;

  function renderFrame(now) {
    if (disposed) return;
    rafId = requestAnimationFrame(renderFrame);

    const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    elapsed += reducedMotion ? dt * 0.2 : dt;

    if (autoOrbit && !dragging && !reducedMotion) {
      targetTheta += dt * 0.34;
    }

    // Periodic incoming HTTP requests
    if (!reducedMotion) {
      spawnTimer += dt;
      if (spawnTimer > 1.15 && packets.length < 20) {
        spawnTimer = 0;
        spawnPacket((Math.random() - 0.5) * 0.16, false);
      }
    }

    // Smooth inertial spherical camera damping
    const damp = Math.min(1, dt * 6.5);
    theta += (targetTheta - theta) * damp;
    phi += (targetPhi - phi) * damp;
    radius += (targetRadius - radius) * damp;
    lookX += (targetLookX - lookX) * damp;
    lookY += (targetLookY - lookY) * damp;

    const sinPhi = Math.sin(phi);
    camera.position.set(
      lookX + radius * sinPhi * Math.sin(theta),
      lookY + radius * Math.cos(phi),
      radius * sinPhi * Math.cos(theta)
    );
    camera.lookAt(lookX, lookY, 0);

    // Stage kinetic animations
    gateRingInner.rotation.z = elapsed * 0.72;
    gateRingOuter.rotation.z = -elapsed * 0.45;
    gateArc2.rotation.z = elapsed * 1.1;

    fp32Ghost.rotation.y = Math.sin(elapsed * 0.6) * 0.1;
    decodeScanner.position.x = Math.sin(elapsed * 2.4) * 0.72;
    rgbPlanes.forEach((p, idx) => {
      const spread = 0.24 + Math.sin(elapsed * 2.1) * 0.08;
      p.position.x = (idx - 1) * spread;
      p.position.y = 0.45 + Math.sin(elapsed * 2.2 + idx * 1.1) * 0.06;
    });

    policyFlash = Math.max(0, policyFlash - dt * 2.4);
    scanBeamH.position.y = 0.45 + Math.sin(elapsed * 2.8) * 0.92;
    scanBeamV.position.z = Math.cos(elapsed * 2.2) * 0.84;
    policyFrame.material.emissiveIntensity = 0.24 + policyFlash * 1.15;

    // GPU core ripple matrix wave + vertical SM pillar breathing
    barPulse = Math.max(0, barPulse - dt * 1.1);
    const waveAge = elapsed - gpuWaveTime;
    gpuCores.forEach(({ mesh, r, c }) => {
      const dist = Math.hypot(r - 1, c - 1);
      const ripple = waveAge >= 0 && waveAge < 1.2 ? Math.max(0, 1 - Math.abs(waveAge * 2.8 - dist) * 1.1) : 0;
      const idle = 0.5 + 0.5 * Math.sin(elapsed * 3.2 + r * 0.8 + c * 0.9);
      mesh.material.emissiveIntensity = 0.26 + idle * 0.28 + ripple * 1.65;
      const scaleY = 0.72 + idle * 0.28 + ripple * 1.45;
      mesh.scale.y = scaleY;
      mesh.position.y = 0.51 + (0.22 * scaleY) / 2;
    });

    outputBars.forEach((b) => {
      const wave = 0.34 + 0.16 * Math.sin(elapsed * 2.5 + b.phase * 4.5);
      const targetScale = Math.min(1.18, wave + barPulse * 0.76);
      b.mesh.scale.y += (targetScale - b.mesh.scale.y) * Math.min(1, dt * 7);
      b.mesh.position.y = -0.82 + (b.targetH * b.mesh.scale.y) / 2;
    });

    // Twin optical rail pulses streaming H2D direction
    railPulses.forEach((rp) => {
      if (!reducedMotion) rp.mesh.position.x += rp.speed * dt;
      if (rp.mesh.position.x > 14.4) rp.mesh.position.x = -14.0;
    });

    dust.rotation.y = elapsed * 0.018;

    // Flowing packets with realistic stage interactions
    for (let i = packets.length - 1; i >= 0; i -= 1) {
      const p = packets[i];
      // Slight gentle pause/deceleration at Queue & Policy Engine to show batching rhythm
      const inQueue = p.x > STAGE_POS.queue - 1.6 && p.x < STAGE_POS.queue + 1.6;
      const speedMult = inQueue ? 0.68 : p.x > STAGE_POS.policy + 0.2 ? 1.38 : 1.0;
      if (!reducedMotion) p.x += p.speed * speedMult * dt;

      p.group.position.x = p.x;
      p.group.position.y = p.baseY + Math.sin(elapsed * 3.0 + p.seed) * 0.05;
      p.group.position.z = p.z * (p.x > STAGE_POS.policy - 0.5 ? 0.22 : 1.0);

      // Gentle 3D card tilt during HTTP ingest before flattening into tensor slab
      const decodeT = Math.max(0, Math.min(1, (p.x - (STAGE_POS.preprocess - 0.7)) / 1.45));
      p.card.material.opacity = 1 - decodeT;
      p.card.rotation.y = decodeT * 0.85;
      p.card.scale.setScalar(1 - decodeT * 0.3);
      p.tensor.material.opacity = decodeT * 0.94;
      p.tensor.scale.set(1, 0.78 + decodeT * 0.22, 0.78 + decodeT * 0.22);

      if (!p.decodedPulse && p.x >= STAGE_POS.preprocess) {
        p.decodedPulse = true;
        spawnShockwave(STAGE_POS.preprocess, -1.52, 0, PALETTE.mint, 1.9, 0.55);
      }

      if (p.isShed && !p.shedTriggered && p.x > STAGE_POS.queue - 0.2) {
        p.shedTriggered = true;
        spawnShedArc(p.x, p.group.position.y, p.group.position.z);
        scene.remove(p.group);
        p.card.material.dispose();
        p.tensor.material.dispose();
        packets.splice(i, 1);
        continue;
      }

      if (!p.policyCrossed && p.x >= STAGE_POS.policy) {
        p.policyCrossed = true;
        policyFlash = 1.0;
        spawnShockwave(STAGE_POS.policy, -1.52, 0, PALETTE.emerald, 2.2, 0.6);
      }

      if (!p.gpuHit && p.x >= STAGE_POS.runner - 0.45) {
        p.gpuHit = true;
        gpuWaveTime = elapsed;
        barPulse = 1.0;
        spawnShockwave(STAGE_POS.runner, -1.52, 0, PALETTE.emerald, 3.1, 0.85);
        spawnResponseOrb();
      }

      if (p.x > STAGE_POS.runner + 0.55) {
        p.tensor.material.opacity = Math.max(0, 0.94 - (p.x - (STAGE_POS.runner + 0.55)) * 0.48);
      }

      if (inQueue) {
        const slotIdx = Math.max(0, Math.min(queueSlots.length - 1, Math.floor((p.x + 1.55) / 0.52)));
        queueSlots[slotIdx].material.color.setHex(PALETTE.brass);
      }

      if (p.x > 13.8) {
        scene.remove(p.group);
        p.card.material.dispose();
        p.tensor.material.dispose();
        packets.splice(i, 1);
      }
    }

    queueSlots.forEach((slot) => slot.material.color.lerp(new THREE.Color(PALETTE.border), dt * 3.0));

    // Update expanding shockwave rings
    for (let i = shockwaves.length - 1; i >= 0; i -= 1) {
      const sw = shockwaves[i];
      sw.life += dt;
      const u = sw.life / sw.duration;
      const easeOut = 1 - Math.pow(1 - Math.min(1, u), 3);
      sw.mesh.scale.setScalar(1 + easeOut * sw.maxRadius * 2.1);
      sw.mesh.material.opacity = Math.max(0, (1 - u) * 0.78);
      if (u >= 1) {
        scene.remove(sw.mesh);
        sw.mesh.geometry.dispose();
        sw.mesh.material.dispose();
        shockwaves.splice(i, 1);
      }
    }

    // Update terracotta 503 shed shards
    for (let i = shedParticles.length - 1; i >= 0; i -= 1) {
      const s = shedParticles[i];
      s.life += dt;
      s.vy -= 6.2 * dt;
      s.mesh.position.x += s.vx * dt;
      s.mesh.position.y += s.vy * dt;
      s.mesh.position.z += s.vz * dt;
      s.mesh.rotation.x += dt * 4.5;
      s.mesh.rotation.y += dt * 3.2;
      const alpha = Math.max(0, 1 - s.life / 1.35);
      s.mesh.scale.setScalar(Math.max(0.01, alpha));
      if (s.life > 1.35) {
        scene.remove(s.mesh);
        s.mesh.geometry.dispose();
        s.mesh.material.dispose();
        shedParticles.splice(i, 1);
      }
    }

    // Update HTTP 200 output response orbs
    for (let i = responseOrbs.length - 1; i >= 0; i -= 1) {
      const orb = responseOrbs[i];
      orb.life += dt;
      orb.mesh.position.x += orb.vx * dt;
      orb.mesh.material.opacity = Math.max(0, 1 - orb.life / 1.1);
      if (orb.life > 1.1) {
        scene.remove(orb.mesh);
        orb.mesh.geometry.dispose();
        orb.mesh.material.dispose();
        responseOrbs.splice(i, 1);
      }
    }

    renderer.render(scene, camera);
  }

  onStatus?.("ready", "Drag to rotate 360° · Scroll to zoom · Click any stage");
  rafId = requestAnimationFrame(renderFrame);

  return {
    focusStage: (stageId) => applyCameraPreset(stageId),
    resetView: () => applyCameraPreset("overview"),
    setAutoOrbit: (on) => {
      autoOrbit = Boolean(on);
    },
    getAutoOrbit: () => autoOrbit,
    injectBurst,
    dispose: () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      textures.forEach((t) => t.dispose());
      renderer.dispose();
    },
  };
}
