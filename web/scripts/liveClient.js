// dbserve — Real-Time Backend Client (SSE /events + graceful /stats fallback)

const STORAGE_KEY = "dbserve_api_base";

export function getDefaultApiBase() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) return saved.replace(/\/+$/, "");
  } catch {
    // Ignore storage errors
  }
  // Same-origin when served directly from FastAPI /ui/
  if (window.location.pathname.startsWith("/ui") && /^https?:/.test(window.location.origin)) {
    return window.location.origin;
  }
  return "http://127.0.0.1:8000";
}

export function setApiBase(url) {
  const clean = (url || getDefaultApiBase()).trim().replace(/\/+$/, "");
  try {
    localStorage.setItem(STORAGE_KEY, clean);
  } catch {
    // Ignore storage errors
  }
  return clean;
}

/**
 * Fetch real measured GPU profiles directly from GET /api/profiles when backend is running.
 * Returns null gracefully if the backend is offline or unreachable.
 */
export async function fetchBackendProfiles(baseUrl = getDefaultApiBase(), timeoutMs = 1200) {
  const clean = baseUrl.replace(/\/+$/, "");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${clean}/api/profiles`, { signal: ctrl.signal });
    clearTimeout(timer);
    if (!res.ok) return null;
    const data = await res.json();
    return data && typeof data === "object" && Object.keys(data).length > 0 ? data : null;
  } catch {
    clearTimeout(timer);
    return null;
  }
}

export class LiveBackendClient {
  constructor(initialBase = getDefaultApiBase()) {
    this.baseUrl = initialBase.replace(/\/+$/, "");
    this.connected = false;
    this.transport = "offline"; // "sse" | "poll" | "offline"
    this.latest = null;
    this.lastError = null;
    this.listeners = new Set();
    this.es = null;
    this.pollTimer = null;
    this.retryTimer = null;
    this.stopped = false;
  }

  subscribe(fn) {
    this.listeners.add(fn);
    fn({
      connected: this.connected,
      transport: this.transport,
      data: this.latest,
      error: this.lastError,
      baseUrl: this.baseUrl,
    });
    return () => this.listeners.delete(fn);
  }

  _emit() {
    const snapshot = {
      connected: this.connected,
      transport: this.transport,
      data: this.latest,
      error: this.lastError,
      baseUrl: this.baseUrl,
    };
    this.listeners.forEach((fn) => fn(snapshot));
  }

  setBaseUrl(url) {
    this.baseUrl = setApiBase(url);
    this.disconnect();
    this.stopped = false;
    this.connect();
  }

  async probeHealth(timeoutMs = 1500) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const res = await fetch(`${this.baseUrl}/health`, { signal: ctrl.signal });
      clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      clearTimeout(timer);
      throw err;
    }
  }

  async connect() {
    this.disconnect();
    this.stopped = false;
    try {
      const health = await this.probeHealth();
      this.latest = {
        mode: health.mode,
        model_name: health.model_name,
        device: health.device,
        precision: health.precision,
        processed: this.latest?.processed ?? 0,
        batches: this.latest?.batches ?? 0,
        batch_histogram: this.latest?.batch_histogram ?? {},
        queued: 0,
        shed_total: 0,
        timeout_total: 0,
        cancelled_total: 0,
        ewma_arrival_rps: 0,
        ewma_gpu_ms: 0,
      };
      this.connected = true;
      this.lastError = null;
      this._openSSE();
    } catch (err) {
      this.connected = false;
      this.transport = "offline";
      this.lastError = err?.message ?? "Server unreachable";
      this._emit();
    }
  }

  _openSSE() {
    if (this.stopped) return;
    if (typeof EventSource === "undefined") {
      this._startPolling();
      return;
    }
    try {
      this.es = new EventSource(`${this.baseUrl}/events`);
      this.es.onopen = () => {
        this.connected = true;
        this.transport = "sse";
        this.lastError = null;
        this._emit();
      };
      this.es.onmessage = (evt) => {
        try {
          const data = JSON.parse(evt.data);
          this.latest = data;
          this.connected = true;
          this.transport = "sse";
          this.lastError = null;
          this._emit();
        } catch {
          // Ignore malformed event chunk
        }
      };
      this.es.onerror = () => {
        if (this.es) {
          this.es.close();
          this.es = null;
        }
        if (this.stopped) return;
        // Fallback smoothly to /stats polling if SSE endpoint isn't available
        this._startPolling();
      };
    } catch {
      this._startPolling();
    }
  }

  _startPolling() {
    if (this.pollTimer || this.stopped) return;
    const poll = async () => {
      if (this.stopped) return;
      try {
        const res = await fetch(`${this.baseUrl}/stats`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        this.latest = { ...this.latest, ...data };
        this.connected = true;
        this.transport = "poll";
        this.lastError = null;
        this._emit();
      } catch (err) {
        this.connected = false;
        this.transport = "offline";
        this.lastError = err?.message ?? "Disconnected";
        this._emit();
        clearInterval(this.pollTimer);
        this.pollTimer = null;
        this.retryTimer = setTimeout(() => {
          if (!this.stopped) this.connect();
        }, 4000);
      }
    };
    poll();
    this.pollTimer = setInterval(poll, 750);
  }

  disconnect() {
    this.stopped = true;
    if (this.es) {
      this.es.close();
      this.es = null;
    }
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
    if (this.retryTimer) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
  }

  /**
   * Dispatch `count` concurrent POST /predict calls with synthetic.jpg to observe
   * real server-side dynamic batching live over SSE.
   */
  async sendLiveBurst({ count = 8, deadlineMs = null, file = null } = {}) {
    let imgFile = file;
    if (!imgFile) {
      const res = await fetch("assets/synthetic.jpg");
      const blob = await res.blob();
      imgFile = new File([blob], "synthetic.jpg", { type: "image/jpeg" });
    }
    const burstId = Math.random().toString(16).slice(2, 6);
    const promises = Array.from({ length: count }, (_, idx) => {
      const form = new FormData();
      form.append("file", imgFile);
      const headers = { "X-Request-ID": `burst-${burstId}-${idx + 1}` };
      if (deadlineMs !== null && deadlineMs > 0) {
        headers["X-Deadline-Ms"] = String(deadlineMs);
      }
      const t0 = performance.now();
      return fetch(`${this.baseUrl}/predict`, { method: "POST", headers, body: form })
        .then(async (r) => {
          const body = await r.json().catch(() => ({}));
          return { ok: r.ok, status: r.status, body, clientMs: performance.now() - t0 };
        })
        .catch((err) => ({ ok: false, status: 0, body: { detail: err?.message }, clientMs: performance.now() - t0 }));
    });
    return Promise.all(promises);
  }
}
