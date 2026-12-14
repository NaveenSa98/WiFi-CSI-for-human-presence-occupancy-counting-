// Header: brand, Live / Calibrate tabs, model-in-use tag and the connection pill.

/** Connection pill per link state: text and colour (stream-loss detection is added with the stream-health feature). */
const LINK = {
  connecting: { text: "Connecting…", color: "var(--color-neutral-500)", pulse: false },
  offline: { text: "Server offline", color: "var(--color-warn)", pulse: false },
  nosource: { text: "No source", color: "var(--color-neutral-400)", pulse: false },
  waiting: { text: "Waiting for stream", color: "var(--color-neutral-400)", pulse: false },
  connected: { text: "Connected", color: "var(--color-ok)", pulse: true },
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
      <span class="tag tag-neutral"><i class="ph ph-cpu"></i><span data-ref="model">–</span></span>
      <span class="flex items-center gap-2 text-xs" data-ref="pill">
        <span class="size-[8px] rounded-full" data-ref="dot"></span><span data-ref="word"></span>
      </span>
    </div>
  </div>`;

/**
 * Render the header into `root` and keep it in sync with the store.
 * Reads state.view, state.model, state.link; writes state.view when a tab is clicked.
 */
export function mountHeader(root, store) {
  root.innerHTML = TEMPLATE;
  const ref = (name) => root.querySelector(`[data-ref="${name}"]`);
  const tabs = [...root.querySelectorAll("[data-view]")];

  tabs.forEach((tab) => tab.addEventListener("click", () => store.set({ view: tab.dataset.view })));

  store.subscribe(({ view, model, link }) => {
    tabs.forEach((tab) => {
      const active = tab.dataset.view === view;
      tab.classList.toggle("btn-primary", active);
      tab.classList.toggle("btn-ghost", !active);
      tab.setAttribute("aria-current", active ? "page" : "false");
    });
    ref("model").textContent = model ? model.label : "–";
    const look = LINK[link] ?? LINK.connecting;
    ref("pill").style.color = look.color;
    ref("dot").style.background = look.color;
    ref("dot").classList.toggle("animate-pulse-dot", look.pulse);
    ref("word").textContent = look.text;
  });
}
