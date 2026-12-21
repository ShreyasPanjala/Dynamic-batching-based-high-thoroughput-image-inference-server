// dbserve — Full-Bleed Three.js Magnetic Batching Hero Field
// Scattered raw image tiles drift in the obsidian void and magnetically coalesce
// into synchronized emerald batch matrices around the user's cursor (or idle focal point).

const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";

export async function createHeroField3D(container, { onClusterChange } = {}) {
  if (!container) return null;

  let THREE;
  try {
    THREE = await import(THREE_URL);
  } catch {
    return null;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  } catch {
    return null;
  }

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const width = container.clientWidth || window.innerWidth;
  const height = container.clientHeight || 680;

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.setClearColor(0x000000, 0);

  const canvas = renderer.domElement;
  canvas.className = "hero-webgl-canvas";
  canvas.setAttribute("aria-hidden", "true");
  container.prepend(canvas);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x060907, 0.032);

  const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 80);
  camera.position.set(0, 0.6, 15.5);

  // Subtle ambient + emerald key
  scene.add(new THREE.HemisphereLight(0xd2f8df, 0x060907, 0.85));
  const cursorLight = new THREE.PointLight(0x4ade80, 18, 18, 1.5);
  cursorLight.position.set(2.5, 0.8, 3.2);
  scene.add(cursorLight);

  // Magnetic Aperture Ring hovering at focal plane (follows cursor smoothly)
  const apertureGroup = new THREE.Group();
  const innerRing = new THREE.Mesh(
    new THREE.RingGeometry(2.35, 2.41, 72),
    new THREE.MeshBasicMaterial({ color: 0x4ade80, transparent: true, opacity: 0.42, side: THREE.DoubleSide })
  );
  const outerRing = new THREE.Mesh(
    new THREE.RingGeometry(2.85, 2.88, 72, 1, 0, Math.PI * 1.45),
    new THREE.MeshBasicMaterial({ color: 0xc5ddd0, transparent: true, opacity: 0.28, side: THREE.DoubleSide })
  );
  apertureGroup.add(innerRing, outerRing);
  apertureGroup.position.set(2.8, 0.2, 0.6);
  scene.add(apertureGroup);

  // Delicate architectural grid floor tilted in deep background
  const floorGrid = new THREE.GridHelper(52, 44, 0x22382b, 0x101913);
  floorGrid.rotation.x = Math.PI / 2;
  floorGrid.position.set(0, 0, -5.2);
  scene.add(floorGrid);

  // 48 floating image / tensor slabs representing concurrent HTTP arrivals
  const COUNT = 48;
  const tiles = [];
  const geoSlab = new THREE.BoxGeometry(0.72, 0.72, 0.08);
  const geoEdge = new THREE.EdgesGeometry(geoSlab);

  for (let i = 0; i < COUNT; i += 1) {
    const g = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({
      color: 0x0e1a13,
      emissive: 0x22c55e,
      emissiveIntensity: 0.14,
      metalness: 0.45,
      roughness: 0.35,
      transparent: true,
      opacity: 0.85,
    });
    const slab = new THREE.Mesh(geoSlab, mat);
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x2f4f3c, transparent: true, opacity: 0.78 });
    const edge = new THREE.LineSegments(geoEdge, edgeMat);
    g.add(slab, edge);

    // Scatter across full widescreen frame
    const bx = (Math.random() - 0.5) * 24;
    const by = (Math.random() - 0.5) * 11.5;
    const bz = (Math.random() - 0.5) * 5.2 - 0.8;

    g.position.set(bx, by, bz);
    g.rotation.set(Math.random() * 0.4, Math.random() * 0.6, Math.random() * 0.25);
    scene.add(g);

    // Precomputed packed 4x4 batch grid offset when captured inside the aperture lens
    const slot = i % 16;
    const col = slot % 4;
    const row = Math.floor(slot / 4);

    tiles.push({
      group: g,
      slab,
      edgeMat,
      homeX: bx,
      homeY: by,
      homeZ: bz,
      x: bx,
      y: by,
      z: bz,
      vx: (Math.random() - 0.5) * 0.65,
      vy: (Math.random() - 0.5) * 0.42,
      phase: Math.random() * Math.PI * 2,
      slotX: (col - 1.5) * 0.86,
      slotY: (1.5 - row) * 0.86,
      slotZ: Math.floor(i / 16) * 0.18,
      captured: 0,
    });
  }

  // Faint connecting lines between captured tiles inside the magnetic lens
  const lineMax = 48;
  const linePositions = new Float32Array(lineMax * 2 * 3);
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
  const linkLines = new THREE.LineSegments(
    lineGeo,
    new THREE.LineBasicMaterial({ color: 0x4ade80, transparent: true, opacity: 0.24 })
  );
  scene.add(linkLines);

  // Track pointer in world space (defaults to dramatic right-of-center focal lens)
  let targetX = 3.2;
  let targetY = 0.2;
  let lensX = targetX;
  let lensY = targetY;
  let lastReport = 0;

  function onPointerMove(e) {
    const rect = container.getBoundingClientRect();
    if (e.clientY > rect.bottom + 80) return;
    const nx = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ny = -((e.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
    targetX = nx * 9.5;
    targetY = ny * 4.4;
  }
  window.addEventListener("pointermove", onPointerMove, { passive: true });

  const ro = new ResizeObserver(() => {
    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || 680;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
  ro.observe(container);

  let rafId = 0;
  let disposed = false;
  let lastTs = performance.now();
  let elapsed = 0;

  function tick(now) {
    if (disposed) return;
    rafId = requestAnimationFrame(tick);

    const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    elapsed += reducedMotion ? dt * 0.25 : dt;

    // Gentle magnetic lens inertia
    lensX += (targetX - lensX) * Math.min(1, dt * 4.8);
    lensY += (targetY - lensY) * Math.min(1, dt * 4.8);

    apertureGroup.position.set(lensX, lensY, 0.85);
    innerRing.rotation.z = elapsed * 0.22;
    outerRing.rotation.z = -elapsed * 0.38;
    cursorLight.position.set(lensX, lensY, 3.8);

    // Subtle parallax camera sway
    camera.position.x += (lensX * 0.14 - camera.position.x) * Math.min(1, dt * 2.2);
    camera.position.y += (lensY * 0.12 + 0.5 - camera.position.y) * Math.min(1, dt * 2.2);
    camera.lookAt(0, 0, 0);

    let batchCount = 0;
    const capturedPositions = [];

    for (let i = 0; i < tiles.length; i += 1) {
      const t = tiles[i];
      if (!reducedMotion) {
        t.homeX += t.vx * dt;
        t.homeY += t.vy * dt;
        if (t.homeX > 12.5) t.homeX = -12.5;
        if (t.homeX < -12.5) t.homeX = 12.5;
        if (t.homeY > 6.2) t.homeY = -6.2;
        if (t.homeY < -6.2) t.homeY = 6.2;
      }

      const dist = Math.hypot(t.homeX - lensX, t.homeY - lensY);
      const inside = dist < 4.5 && batchCount < 16;
      const targetCap = inside ? 1 : 0;
      t.captured += (targetCap - t.captured) * Math.min(1, dt * 5.2);

      if (inside) {
        batchCount += 1;
        capturedPositions.push(t.group.position);
      }

      const gx = lensX + t.slotX;
      const gy = lensY + t.slotY;
      const gz = 0.65 + t.slotZ;

      const fx = t.homeX + (gx - t.homeX) * t.captured;
      const fy = t.homeY + Math.sin(elapsed * 1.4 + t.phase) * 0.18 * (1 - t.captured) + (gy - t.homeY) * t.captured;
      const fz = t.homeZ + (gz - t.homeZ) * t.captured;

      t.group.position.set(fx, fy, fz);
      const rotScale = 1 - t.captured * 0.96;
      t.group.rotation.x = Math.sin(elapsed * 0.7 + t.phase) * 0.35 * rotScale;
      t.group.rotation.y = Math.cos(elapsed * 0.6 + t.phase) * 0.45 * rotScale;
      t.group.rotation.z = Math.sin(elapsed * 0.4 + t.phase) * 0.15 * rotScale;

      t.slab.material.emissiveIntensity = 0.12 + t.captured * 0.58;
      t.edgeMat.color.setHex(t.captured > 0.45 ? 0x4ade80 : 0x284031);
      t.edgeMat.opacity = 0.55 + t.captured * 0.42;
    }

    // Connect captured tiles into a glowing batch mesh web
    let ptr = 0;
    for (let i = 0; i < capturedPositions.length && ptr < lineMax * 6 - 6; i += 1) {
      const a = capturedPositions[i];
      const b = capturedPositions[(i + 1) % capturedPositions.length];
      linePositions[ptr++] = a.x;
      linePositions[ptr++] = a.y;
      linePositions[ptr++] = a.z;
      linePositions[ptr++] = b.x;
      linePositions[ptr++] = b.y;
      linePositions[ptr++] = b.z;
    }
    lineGeo.setDrawRange(0, Math.floor(ptr / 3));
    lineGeo.attributes.position.needsUpdate = true;

    if (now - lastReport > 140) {
      lastReport = now;
      onClusterChange?.(Math.max(1, batchCount));
    }

    renderer.render(scene, camera);
  }

  rafId = requestAnimationFrame(tick);

  return {
    dispose: () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      window.removeEventListener("pointermove", onPointerMove);
      ro.disconnect();
      geoSlab.dispose();
      geoEdge.dispose();
      lineGeo.dispose();
      renderer.dispose();
    },
  };
}
