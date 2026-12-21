import { createHeroField3D } from "./heroField3d.js";
import { initShell } from "./shell.js";

initShell();

const aperture = document.getElementById("hero-aperture");
const readout = document.getElementById("hero-live-readout");

let heroCtrl = null;

if (aperture) {
  createHeroField3D(aperture, {
    onClusterChange: (b) => {
      if (!readout) return;
      const padded = String(b).padStart(2, "0");
      const estMs = (25.4096 + 0.01 * b).toFixed(1);
      readout.textContent = `BATCH ${padded} · ${estMs} ms`;
    },
  }).then((ctrl) => {
    heroCtrl = ctrl;
  });
}

window.addEventListener("beforeunload", () => heroCtrl?.dispose());
