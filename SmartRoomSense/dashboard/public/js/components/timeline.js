// Timeline card: the last 10 minutes of P(occupied) (line + area, dashed presence threshold), the
// people count as a colour strip and, in board mode, the board's device (LED) state as a second strip.
// Hover shows the window under the pointer. The time axis moves with the clock, so after a stream loss
// the line visibly stops instead of looking current.

export const TIMELINE_S = 600;               // as the server's history (history.HISTORY_S)
const SPAN_MS = TIMELINE_S * 1000;
const HOP_S = 2.5;                           // one window every 2.5 s
const HOP_MS = HOP_S * 1000;
const GAP_MS = 3 * HOP_MS;                   // 3 missed windows: break the line (as history.RUN_BREAK_S)
const VB_W = 720;
const VB_H = 140;
const BIN_S = 5;                             // count strip: one bar per 5 s (the highest count in it)
const N_BINS = TIMELINE_S / BIN_S;
const FILLS = ["var(--color-neutral-800)", "var(--color-accent-600)", "var(--color-accent-300)"];
const COUNT_TEXT = ["0 people", "1 person", "2 people"];
const DEVICE_FILLS = { OFF: "var(--color-neutral-800)", ON: "var(--color-ok)", FAULT: "var(--color-warn)" };
const DEVICE_TEXT = { OFF: "device OFF", ON: "device ON", FAULT: "FAULT · device ON" };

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
      </div>
    </div>
    <div data-ref="deviceRow" class="-mt-2 flex items-start" hidden>
      <div class="w-[28px] pr-1.5 text-right text-[10px] leading-[16px] text-neutral-600">LED</div>
      <div class="min-w-0 flex-1">
        <svg data-ref="deviceStrip" viewBox="0 0 ${VB_W} 16" preserveAspectRatio="none" class="block h-[16px] w-full rounded-sm"
             aria-label="Device (LED) state over the last 10 minutes"></svg>
      </div>
    </div>
    <div class="-mt-2.5 flex items-start">
      <div class="w-[28px]"></div>
      <div class="min-w-0 flex-1">
        <div class="flex justify-between text-[10px] text-neutral-600">
          <span>−10 min</span><span>−7.5</span><span>−5</span><span>−2.5</span><span>now</span>
        </div>
      </div>
    </div>
    <div data-ref="deviceLegend" class="-mt-2 flex flex-wrap justify-end gap-3 text-[11px] text-neutral-400" hidden>
      ${Object.entries(DEVICE_FILLS).map(([name, fill]) => `<span class="flex items-center gap-1.5">
        <i class="inline-block size-[10px] rounded-[2px]" style="background:${fill}"></i>device (LED) ${name === "FAULT" ? "ON (FAULT)" : name}</span>`).join("")}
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

/**
 * Board mode: device entries (oldest first) -> time spans [{start, end, state}]. A state holds until the
 * next entry. ON / OFF come with every window, so after a gap of more than GAP_MS (board silent) a span
 * stops one hop after its message. FAULT is sent once and holds until the next message, or until `now`
 * if the board is still in FAULT (`faultNow`).
 */
export function deviceSpans(entries, now, faultNow) {
  return entries.map((e, i) => {
    const next = entries[i + 1];
    let end;
    if (e.state === "FAULT") end = next ? next.ts : (faultNow ? now : Math.min(now, e.ts + HOP_MS));
    else end = next && next.ts - e.ts <= GAP_MS ? next.ts : Math.min(now, e.ts + HOP_MS);
    return { start: e.ts, end: Math.max(end, e.ts), state: e.state };
  });
}

/** Render the timeline card into `root` (appended); keep it in sync with state.history and the clock. */
export function mountTimeline(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);
  const plot = ref("plot");
  let visible = [];                          // entries inside the current 10 minutes (for hover)
  let spans = [];                            // board mode: device spans overlapping the 10 minutes (for hover)
  let now = Date.now();

  const x = (ts) => ((ts - (now - SPAN_MS)) / SPAN_MS) * VB_W;
  const y = (p) => VB_H - 5 - p * (VB_H - 10);

  function render() {
    const { history, threshold, mode, device, deviceHistory } = store.get();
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

    let occ = visible.length
      ? `Occupied ${Math.round((100 * visible.filter((e) => e.count > 0).length) / visible.length)}% of ` +
        `${amountText(visible.length * HOP_S)} of data`
      : "No data yet";

    // Board mode: device (LED) strip from the device spans, clipped to the 10 minutes shown.
    const board = mode === "board";
    ref("deviceRow").hidden = !board;
    ref("deviceLegend").hidden = !board;
    spans = [];
    if (board) {
      const faultNow = Boolean(device && device.state === "FAULT" && device.online !== false);
      const from = now - SPAN_MS;
      spans = deviceSpans(deviceHistory, now, faultNow)
        .map((s) => ({ ...s, start: Math.max(s.start, from), end: Math.min(s.end, now) }))
        .filter((s) => s.end > s.start);
      ref("deviceStrip").innerHTML = spans
        .map((s) => `<rect x="${x(s.start).toFixed(2)}" y="0" width="${(x(s.end) - x(s.start) + 0.3).toFixed(2)}" ` +
                    `height="16" fill="${DEVICE_FILLS[s.state] ?? DEVICE_FILLS.FAULT}"></rect>`)
        .join("");
      const total = spans.reduce((sum, s) => sum + (s.end - s.start), 0);
      const on = spans.filter((s) => s.state !== "OFF").reduce((sum, s) => sum + (s.end - s.start), 0);
      if (total > 0) occ += ` · device (LED) ON ${Math.round((100 * on) / total)}% of ${amountText(total / 1000)}`;
    }
    ref("occ").textContent = occ;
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
    const span = spans.find((s) => s.start <= best.ts && best.ts < s.end);
    tip.textContent = `${clockTime(best.ts)} · P ${best.p_occupied.toFixed(2)} · ${COUNT_TEXT[best.count]}` +
                      (span ? ` · ${DEVICE_TEXT[span.state] ?? span.state}` : "");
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
  store.subscribe(({ history, threshold, mode, deviceHistory }) => {
    if (shown && shown.history === history && shown.threshold === threshold && shown.mode === mode &&
        shown.deviceHistory === deviceHistory) return;
    shown = { history, threshold, mode, deviceHistory };
    render();
  });
  setInterval(render, 1000);                 // the axis follows the clock even when nothing arrives
}
