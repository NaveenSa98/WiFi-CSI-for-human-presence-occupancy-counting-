// Timeline card: the last 10 minutes of P(occupied) (line + area, dashed presence threshold) and the
// people count as a colour strip. Hover shows the window under the pointer. The time axis moves with
// the clock, so after a stream loss the line visibly stops instead of looking current.

export const TIMELINE_S = 600;               // as the server's history (history.HISTORY_S)
const SPAN_MS = TIMELINE_S * 1000;
const HOP_S = 2.5;                           // one window every 2.5 s
const GAP_MS = 3 * HOP_S * 1000;             // 3 missed windows: break the line (as history.RUN_BREAK_S)
const VB_W = 720;
const VB_H = 140;
const BIN_S = 5;                             // count strip: one bar per 5 s (the highest count in it)
const N_BINS = TIMELINE_S / BIN_S;
const FILLS = ["var(--color-neutral-800)", "var(--color-accent-600)", "var(--color-accent-300)"];
const COUNT_TEXT = ["0 people", "1 person", "2 people"];

const TEMPLATE = `
  <section class="card col-span-full flex min-w-0 flex-col gap-4 p-6">
    <div class="flex flex-wrap items-center gap-6">
      <span class="kicker">LAST 10 MINUTES</span>
      <div class="grow"></div>
      <span data-ref="occ" class="text-xs text-neutral-400">No data yet</span>
      <span class="flex items-center gap-3 text-[11px] text-neutral-400">
        ${FILLS.map((fill, i) => `<span class="flex items-center gap-1.5">
          <i class="inline-block size-[10px] rounded-[2px]" style="background:${fill}"></i>${i}${i === 2 ? " people" : ""}</span>`).join("")}
      </span>
    </div>
    <div class="flex items-start">
      <div class="flex h-[140px] w-[28px] flex-col justify-between pr-1.5 text-right text-[10px] text-neutral-600">
        <span>1.0</span><span>0.5</span><span>0.0</span>
      </div>
      <div data-ref="plot" class="relative min-w-0 flex-1 cursor-crosshair">
        <svg viewBox="0 0 ${VB_W} ${VB_H}" preserveAspectRatio="none" class="block h-[140px] w-full overflow-hidden"
             aria-label="P(occupied) over the last 10 minutes">
          <defs>
            <linearGradient id="tl-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stop-color="#9184d9" stop-opacity=".38"></stop>
              <stop offset="1" stop-color="#9184d9" stop-opacity="0"></stop>
            </linearGradient>
          </defs>
          <line data-ref="thr" x1="0" x2="${VB_W}" stroke="#595d6c" stroke-dasharray="3 5" vector-effect="non-scaling-stroke"></line>
          <path data-ref="area" fill="url(#tl-fill)"></path>
          <path data-ref="line" fill="none" stroke="#b5abfc" stroke-width="1.6" vector-effect="non-scaling-stroke"></path>
        </svg>
        <div data-ref="cursor" class="pointer-events-none absolute top-0 h-[140px] w-px bg-neutral-500" hidden></div>
        <div data-ref="tip" class="pointer-events-none absolute top-1 z-10 rounded-md bg-neutral-900 px-2.5 py-1.5 text-[11px] whitespace-nowrap text-neutral-200 shadow-[0_0_0_1px_#3f424d]" hidden></div>
      </div>
    </div>
    <div class="flex items-start">
      <div class="w-[28px] pr-1.5 text-right text-[10px] leading-[28px] text-neutral-600">count</div>
      <div class="min-w-0 flex-1">
        <svg data-ref="strip" viewBox="0 0 ${VB_W} 28" preserveAspectRatio="none" class="block h-[28px] w-full rounded-sm"
             aria-label="People count over the last 10 minutes"></svg>
        <div class="mt-1.5 flex justify-between text-[10px] text-neutral-600">
          <span>−10 min</span><span>−7.5</span><span>−5</span><span>−2.5</span><span>now</span>
        </div>
      </div>
    </div>
  </section>`;

/** "HH:MM:SS" (00-23 h) of an epoch-ms time stamp. */
function clockTime(ms) {
  const t = new Date(ms);
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(t.getHours())}:${pad(t.getMinutes())}:${pad(t.getSeconds())}`;
}

/** "45 s" / "6 min" of data. */
function amountText(seconds) {
  return seconds < 60 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;
}

/** Split entries (oldest first) where consecutive windows are more than GAP_MS apart. */
function segments(entries) {
  const out = [];
  let current = [];
  for (const e of entries) {
    if (current.length && e.ts - current[current.length - 1].ts > GAP_MS) {
      out.push(current);
      current = [];
    }
    current.push(e);
  }
  if (current.length) out.push(current);
  return out;
}

/** Render the timeline card into `root` (appended); keep it in sync with state.history and the clock. */
export function mountTimeline(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);
  const plot = ref("plot");
  let visible = [];                          // entries inside the current 10 minutes (for hover)
  let now = Date.now();

  const x = (ts) => ((ts - (now - SPAN_MS)) / SPAN_MS) * VB_W;
  const y = (p) => VB_H - 5 - p * (VB_H - 10);

  function render() {
    const { history, threshold } = store.get();
    now = Date.now();
    visible = history.filter((e) => e.ts >= now - SPAN_MS && e.ts <= now + 1000);

    ref("thr").setAttribute("y1", y(threshold ?? 0.5).toFixed(1));
    ref("thr").setAttribute("y2", y(threshold ?? 0.5).toFixed(1));
    ref("thr").style.visibility = threshold === null ? "hidden" : "visible";

    let line = "";
    let area = "";
    for (const seg of segments(visible)) {
      const pts = seg.map((e) => `${x(e.ts).toFixed(1)},${y(e.p_occupied).toFixed(1)}`);
      line += `M${pts.join(" L")} `;
      area += `M${x(seg[0].ts).toFixed(1)},${VB_H} L${pts.join(" L")} L${x(seg[seg.length - 1].ts).toFixed(1)},${VB_H} Z `;
    }
    ref("line").setAttribute("d", line);
    ref("area").setAttribute("d", area);

    const bins = new Array(N_BINS).fill(null);
    for (const e of visible) {
      const b = Math.min(N_BINS - 1, Math.max(0, Math.floor(x(e.ts) / (VB_W / N_BINS))));
      bins[b] = Math.max(bins[b] ?? 0, e.count);
    }
    const w = VB_W / N_BINS;
    ref("strip").innerHTML = bins
      .map((v, i) => (v === null ? "" : `<rect x="${(i * w).toFixed(2)}" y="0" width="${(w + 0.3).toFixed(2)}" height="28" fill="${FILLS[v]}"></rect>`))
      .join("");

    ref("occ").textContent = visible.length
      ? `Occupied ${Math.round((100 * visible.filter((e) => e.count > 0).length) / visible.length)}% of ` +
        `${amountText(visible.length * HOP_S)} of data`
      : "No data yet";
  }

  /** Hover: show the window nearest to the pointer (within one hop). */
  function showAt(clientX) {
    const box = plot.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
    const ts = now - SPAN_MS + frac * SPAN_MS;
    let best = null;
    for (const e of visible) if (!best || Math.abs(e.ts - ts) < Math.abs(best.ts - ts)) best = e;
    if (!best || Math.abs(best.ts - ts) > HOP_S * 1000) {
      hideTip();
      return;
    }
    const px = (x(best.ts) / VB_W) * box.width;
    const cursor = ref("cursor");
    const tip = ref("tip");
    cursor.hidden = false;
    cursor.style.left = `${px}px`;
    tip.textContent = `${clockTime(best.ts)} · P ${best.p_occupied.toFixed(2)} · ${COUNT_TEXT[best.count]}`;
    tip.hidden = false;
    const flip = px > box.width - tip.offsetWidth - 12;          // keep the tip inside the card
    tip.style.left = flip ? `${px - tip.offsetWidth - 8}px` : `${px + 8}px`;
  }

  function hideTip() {
    ref("cursor").hidden = true;
    ref("tip").hidden = true;
  }

  plot.addEventListener("pointermove", (event) => showAt(event.clientX));
  plot.addEventListener("pointerleave", hideTip);

  let shown = null;
  store.subscribe(({ history, threshold }) => {
    if (shown && shown.history === history && shown.threshold === threshold) return;
    shown = { history, threshold };
    render();
  });
  setInterval(render, 1000);                 // the axis follows the clock even when nothing arrives
}
