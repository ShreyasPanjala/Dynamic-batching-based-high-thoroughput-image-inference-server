// dbserve — Shared Shell Enhancements (Zero Dependencies)
// Cross-browser page transitions, hairline route progress bar, smooth content swaps,
// mobile nav drawer, scroll reveals, sliding segmented thumbs, and toast feedback.

export function initShell() {
  document.documentElement.classList.add("has-js");
  initRouteTransitions();
  initMobileNav();
  initReveals();
  initSegmentedControls();
  initCopyButtons();
}

function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function ensureProgressBar() {
  let bar = document.querySelector(".route-progress");
  if (!bar) {
    bar = document.createElement("div");
    bar.className = "route-progress";
    bar.setAttribute("aria-hidden", "true");
    document.body.prepend(bar);
  }
  return bar;
}

function initRouteTransitions() {
  const bar = ensureProgressBar();

  // Restore cleanly if navigating back via bfcache
  window.addEventListener("pageshow", () => {
    document.body.classList.remove("is-leaving");
    bar.classList.remove("is-active");
    bar.classList.add("is-done");
    setTimeout(() => bar.classList.remove("is-done"), 250);
  });

  // Never block or hijack native link navigation (ensures links always open in
  // every browser, preview pane, iframe, and local server). @keyframes pageSettle
  // handles subtle entry settling while the hairline progress bar gives click feedback.
  document.addEventListener("click", (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) {
      return;
    }
    const anchor = e.target.closest("a[href]");
    if (!anchor) return;
    if (anchor.target === "_blank" || anchor.hasAttribute("download")) return;

    const rawHref = anchor.getAttribute("href");
    if (!rawHref || rawHref.startsWith("#") || rawHref.startsWith("mailto:") || /^https?:\/\//i.test(rawHref)) {
      return;
    }

    // Close mobile nav drawer immediately without blocking navigation
    const drawer = document.querySelector("[data-mobile-nav]");
    if (drawer && drawer.classList.contains("is-open")) {
      drawer.classList.remove("is-open");
      drawer.setAttribute("aria-hidden", "true");
      document.body.style.overflow = "";
    }

    if (!prefersReducedMotion()) {
      bar.classList.remove("is-done");
      bar.classList.add("is-active");
    }
  });
}

/**
 * Smoothly cross-fade and settle any container when swapping dynamic content.
 */
export function swapContent(el, updateFn) {
  if (!el) {
    updateFn();
    return;
  }
  if (prefersReducedMotion()) {
    updateFn();
    return;
  }
  el.classList.add("swap-surface", "is-swapping");
  setTimeout(() => {
    updateFn();
    requestAnimationFrame(() => {
      el.classList.remove("is-swapping");
    });
  }, 145);
}

/**
 * Animate numeric text smoothly toward target value (tabular numerals stay rock-solid).
 */
export function animateNumber(el, target, { decimals = 1, suffix = "", duration = 360 } = {}) {
  if (!el) return;
  const parsed = Number(el.dataset.numVal ?? parseFloat(el.textContent));
  const start = Number.isFinite(parsed) ? parsed : target;
  el.dataset.numVal = String(target);

  if (prefersReducedMotion() || Math.abs(target - start) < 0.001) {
    el.textContent = `${target.toFixed(decimals)}${suffix}`;
    return;
  }

  const t0 = performance.now();
  const token = String(Math.random());
  el.dataset.animToken = token;

  function tick(now) {
    if (el.dataset.animToken !== token) return;
    const u = Math.min(1, (now - t0) / duration);
    const eased = 1 - Math.pow(1 - u, 3);
    const val = start + (target - start) * eased;
    el.textContent = `${val.toFixed(decimals)}${suffix}`;
    if (u < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

function initMobileNav() {
  const openBtn = document.querySelector("[data-nav-open]");
  const closeBtn = document.querySelector("[data-nav-close]");
  const drawer = document.querySelector("[data-mobile-nav]");
  if (!openBtn || !drawer) return;

  const close = () => {
    drawer.classList.remove("is-open");
    drawer.setAttribute("aria-hidden", "true");
    openBtn.setAttribute("aria-expanded", "false");
    document.body.style.overflow = "";
  };

  openBtn.addEventListener("click", () => {
    drawer.classList.add("is-open");
    drawer.setAttribute("aria-hidden", "false");
    openBtn.setAttribute("aria-expanded", "true");
    document.body.style.overflow = "hidden";
  });

  if (closeBtn) closeBtn.addEventListener("click", close);
  drawer.querySelectorAll("a").forEach((a) => a.addEventListener("click", close));
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && drawer.classList.contains("is-open")) close();
  });
}

function initReveals() {
  const els = Array.from(document.querySelectorAll("[data-reveal]"));
  if (!els.length) return;

  if (prefersReducedMotion() || !("IntersectionObserver" in window)) {
    els.forEach((el) => el.classList.add("is-visible"));
    return;
  }

  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const el = entry.target;
          const delay = Number(el.dataset.revealDelay ?? 0);
          if (delay > 0) {
            setTimeout(() => el.classList.add("is-visible"), delay);
          } else {
            el.classList.add("is-visible");
          }
          io.unobserve(el);
        }
      });
    },
    { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
  );

  els.forEach((el) => io.observe(el));
}

export function positionSegmentedThumb(group) {
  const thumb = group.querySelector(".segmented__thumb");
  const active = group.querySelector(".segmented__btn[aria-pressed='true'], .segmented__btn.is-active");
  if (!thumb || !active) return;
  thumb.style.width = `${active.offsetWidth}px`;
  thumb.style.transform = `translateX(${active.offsetLeft - 3}px)`;
}

function initSegmentedControls() {
  const groups = Array.from(document.querySelectorAll(".segmented"));
  groups.forEach((group) => {
    if (!group.querySelector(".segmented__thumb")) {
      const thumb = document.createElement("span");
      thumb.className = "segmented__thumb";
      thumb.setAttribute("aria-hidden", "true");
      group.prepend(thumb);
    }
    requestAnimationFrame(() => positionSegmentedThumb(group));
    group.addEventListener("click", (e) => {
      const btn = e.target.closest(".segmented__btn");
      if (!btn || !group.contains(btn)) return;
      group.querySelectorAll(".segmented__btn").forEach((b) => {
        const isCurrent = b === btn;
        b.setAttribute("aria-pressed", String(isCurrent));
        b.classList.toggle("is-active", isCurrent);
      });
      positionSegmentedThumb(group);
    });
  });

  window.addEventListener("resize", () => {
    groups.forEach((g) => positionSegmentedThumb(g));
  });
}

let toastTimer = null;
export function showToast(message) {
  let toast = document.querySelector(".toast");
  if (!toast) {
    toast = document.createElement("div");
    toast.className = "toast";
    toast.setAttribute("role", "status");
    toast.setAttribute("aria-live", "polite");
    document.body.appendChild(toast);
  }
  toast.textContent = message;
  toast.classList.add("is-visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("is-visible"), 2200);
}

function initCopyButtons() {
  document.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-copy-target]");
    if (!btn) return;
    const target = document.getElementById(btn.dataset.copyTarget);
    if (!target) return;
    const text = target.innerText.trim();
    try {
      await navigator.clipboard.writeText(text);
      showToast("Copied to clipboard");
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        showToast("Copied to clipboard");
      } catch {
        showToast("Select and copy manually");
      }
      ta.remove();
    }
  });
}

export function formatNumber(val, decimals = 1) {
  return Number(val).toFixed(decimals);
}
