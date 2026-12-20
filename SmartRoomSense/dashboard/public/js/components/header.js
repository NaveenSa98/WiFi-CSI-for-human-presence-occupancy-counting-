// Header: brand, Live / Calibrate tabs, where the models run (board / PC), model-in-use tag and the connection pill.
import { STATUS, streamStatus } from "../status.js";

/** Mode tag: icon and text per live mode (no tag without a mode). */
const MODES = {
  board: { icon: "ph-circuitry", text: "On ESP32-S3 · MQTT" },
  pc: { icon: "ph-desktop", text: "On this PC" },
};

const TEMPLATE = `
  <div class="flex flex-wrap items-center gap-6">
    <div class="flex items-center gap-3">
      <i class="ph ph-wifi-high text-[22px] text-accent"></i>
      <span class="text-base font-medium">CSI Presence</span>
    </div>
    <nav class="ml-4 flex items-center gap-2">
      <button class="btn" data-view="live"><i class="ph ph-pulse"></i> Live</button>
      <button class="btn" data-view="cal"><i class="ph ph-sliders-horizontal"></i> Calibrate</button>
    </nav>
    <div class="grow"></div>
    <div class="flex items-center gap-3">
      <span class="tag tag-neutral" data-ref="modeTag" hidden><i data-ref="modeIcon" class="ph"></i><span data-ref="mode"></span></span>
      <span class="tag tag-neutral"><i class="ph ph-cpu"></i><span data-ref="model">–</span></span>
      <span class="flex items-center gap-2 text-xs" data-ref="pill">
        <span class="size-[8px] rounded-full" data-ref="dot"></span><span data-ref="word"></span>
      </span>
    </div>
  </div>`;

/**
 * Render the header into `root` and keep it in sync with the store.
 * Reads state.view, state.model and the stream status; writes state.view when a tab is clicked.
 */
export function mountHeader(root, store) {
  root.innerHTML = TEMPLATE;
  const ref = (name) => root.querySelector(`[data-ref="${name}"]`);
  const tabs = [...root.querySelectorAll("[data-view]")];

  tabs.forEach((tab) => tab.addEventListener("click", () => store.set({ view: tab.dataset.view })));

  store.subscribe((state) => {
    const { view, model } = state;
    tabs.forEach((tab) => {
      const active = tab.dataset.view === view;
      tab.classList.toggle("btn-primary", active);
      tab.classList.toggle("btn-ghost", !active);
      tab.setAttribute("aria-current", active ? "page" : "false");
    });
    ref("model").textContent = model ? model.label : "–";
    const mode = MODES[state.mode];
    ref("modeTag").hidden = !mode;
    if (mode) {
      ref("modeIcon").className = `ph ${mode.icon}`;
      ref("mode").textContent = mode.text;
    }
    const look = STATUS[streamStatus(state)] ?? STATUS.connecting;
    ref("pill").style.color = look.color;
    ref("dot").style.background = look.color;
    ref("dot").classList.toggle("animate-pulse-dot", look.pulse);
    ref("word").textContent = look.text;
  });
}
