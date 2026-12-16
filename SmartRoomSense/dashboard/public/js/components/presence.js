// Presence card: dial with P(occupied), pulsing rings when occupied, EMPTY / OCCUPIED, time of the last window.
// When the result is stale (stream not ok, or no window for STALE_WINDOW_S) the rings stop and the time turns amber.
import { isStale } from "../status.js";

const STALE_WINDOW_S = 6;                     // windows come every 2.5 s: two missed in a row = stale
const RADIUS = 52;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;   // full arc length of the dial (viewBox units)

const TEMPLATE = `
  <section class="card relative col-span-full flex flex-wrap items-center gap-8 overflow-hidden p-8 md:col-span-2"
           data-state="waiting">
    <div class="presence-glow pointer-events-none absolute inset-0"></div>
    <div class="relative m-[20px] size-[176px] flex-none">
      <div class="presence-ring absolute inset-0"></div>
      <div class="presence-ring presence-ring-b absolute inset-0"></div>
      <svg viewBox="0 0 120 120" class="size-[176px] -rotate-90" aria-hidden="true">
        <circle cx="60" cy="60" r="${RADIUS}" fill="none" stroke="var(--color-neutral-800)" stroke-width="6"></circle>
        <circle data-ref="arc" class="presence-arc" cx="60" cy="60" r="${RADIUS}" fill="none"
                stroke-width="6" stroke-linecap="round" style="stroke-dasharray: 0 ${CIRCUMFERENCE.toFixed(1)}"></circle>
      </svg>
      <div class="absolute inset-0 flex flex-col items-center justify-center">
        <span data-ref="p" class="text-[44px] leading-none font-medium tabular-nums">–</span>
        <span class="kicker mt-[6px] tracking-[0.12em]">P OCCUPIED</span>
      </div>
    </div>
    <div class="relative flex min-w-[240px] grow flex-col gap-4">
      <span class="kicker">PRESENCE</span>
      <span data-ref="word" class="presence-word" aria-live="polite">WAITING</span>
      <div class="flex flex-wrap gap-6 text-xs text-neutral-400">
        <span><i class="ph ph-clock"></i> Last window <span data-ref="time" class="tabular-nums">–</span></span>
        <span><i class="ph ph-timer"></i> 5 s window · 2.5 s hop</span>
      </div>
    </div>
  </section>`;

/** Local wall-clock time "HH:MM:SS" (00-23 h) of an epoch-milliseconds time stamp. */
function clockTime(ms) {
  const t = new Date(ms);
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(t.getHours())}:${pad(t.getMinutes())}:${pad(t.getSeconds())}`;
}

/** Set text only when it differs, so the live region speaks on real changes only. */
function setText(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

/**
 * Render the presence card into `root` (appended) and keep it in sync with state.last,
 * the latest window message {ts, p_occupied, occupied, ...} or null before the first window.
 */
export function mountPresence(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);
  let shown = null;                                    // message currently drawn (skip redundant redraws)

  store.subscribe((state) => {
    const { last } = state;
    const stale = last !== null && isStale(state, STALE_WINDOW_S);
    card.toggleAttribute("data-stale", stale);
    ref("time").classList.toggle("text-warn", stale);
    if (last === shown) return;
    shown = last;
    if (!last) {
      card.dataset.state = "waiting";
      ref("arc").style.strokeDasharray = `0 ${CIRCUMFERENCE.toFixed(1)}`;
      ref("p").textContent = "–";
      setText(ref("word"), "WAITING");
      ref("time").textContent = "–";
      return;
    }
    const p = Math.min(1, Math.max(0, last.p_occupied));
    card.dataset.state = last.occupied ? "occupied" : "empty";
    ref("arc").style.strokeDasharray = `${(p * CIRCUMFERENCE).toFixed(1)} ${CIRCUMFERENCE.toFixed(1)}`;
    ref("p").textContent = p.toFixed(2);
    setText(ref("word"), last.occupied ? "OCCUPIED" : "EMPTY");
    ref("time").textContent = clockTime(last.ts);
  });
}
