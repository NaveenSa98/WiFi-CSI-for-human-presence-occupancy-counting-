// Stream health card: packets per second with a sparkline, time since the last packet,
// and a warning when the stream is lost, ended, failed or slow.
import { STATUS, streamStatus } from "../status.js";

export const HISTORY_LEN = 40;           // sparkline points (one per second), as the server's history
const SPARK_W = 200;
const SPARK_H = 36;

const TEMPLATE = `
  <section class="card flex flex-col gap-4 p-6">
    <div class="flex items-center justify-between">
      <span class="kicker">STREAM HEALTH</span><span class="tag" data-ref="tag"></span>
    </div>
    <div class="flex items-baseline gap-3">
      <span data-ref="pps" class="text-[32px] font-medium tabular-nums">–</span>
      <span data-ref="normal" class="text-xs text-neutral-500">packets / s</span>
    </div>
    <svg viewBox="0 0 ${SPARK_W} ${SPARK_H}" preserveAspectRatio="none" class="block h-[36px] w-full" aria-hidden="true">
      <path data-ref="spark" fill="none" stroke-width="1.5" vector-effect="non-scaling-stroke"></path>
    </svg>
    <div class="text-xs text-neutral-400"><span data-ref="ageLabel">Last packet</span> <span data-ref="age" class="tabular-nums">–</span></div>
    <div data-ref="warn" class="flex gap-3 rounded-md bg-warn-bg px-4 py-3 text-xs leading-[1.45] text-warn" role="status" hidden>
      <i class="ph ph-warning mt-px text-base"></i><span data-ref="warnText"></span>
    </div>
  </section>`;

/** "under 1 s ago", "12 s ago", or "–" before the first packet. */
function ageText(seconds) {
  if (seconds === null || seconds === undefined) return "–";
  return seconds < 1 ? "under 1 s ago" : `${Math.round(seconds)} s ago`;
}

/** Warning text for the current status, or "" when there is nothing to warn about. */
function warningText(status, health) {
  const board = Boolean(health && health.source === "board");
  switch (status) {
    case "lost":
      if (board) return `${health.detail ?? "The board is not reporting"}. The last result is held and may be stale.`;
      return "No packets arriving — check the USB cable, the COM port and that the ESP32 is powered. " +
             "The last result is held and may be stale.";
    case "failed":
      return `The ${board ? "board bridge" : "engine"} stopped (${health.error}). See the server terminal, ` +
             "then restart the dashboard.";
    case "ended":
      return "The replay has finished. Start it with --loop to keep it running.";
    case "offline":
      return "The dashboard server is not reachable. The last result is held and may be stale.";
    case "ok":
      return health.low_rate
        ? "Packet rate is below 80 % of normal (the minimum used when recording the training data)."
        : "";
    default:
      return "";
  }
}

/** SVG path for the rate history, scaled so the expected rate sits near the top. */
function sparkPath(history, expected) {
  if (history.length === 0) return "";
  const top = expected ? expected * 1.1 : Math.max(1, ...history);
  return history
    .map((v, i) => {
      const x = (i * SPARK_W) / (HISTORY_LEN - 1);
      const y = SPARK_H - 2 - (Math.min(v, top) / top) * (SPARK_H - 4);
      return `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

/**
 * Render the stream health card into `root` (appended) and keep it in sync with
 * state.health (latest health message), state.ppsHistory and the stream status.
 */
export function mountHealth(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);

  store.subscribe((state) => {
    const { health, ppsHistory } = state;
    const status = streamStatus(state);
    const look = STATUS[status];
    const slow = status === "ok" && Boolean(health && health.low_rate);
    const color = slow ? "var(--color-warn)" : look.color;
    const known = health && status !== "offline";         // server values are frozen while it is offline
    // Board mode: the rate is the board's own CSI rate from its 30 s counters (unknown at first).
    const board = Boolean(health && health.source === "board");
    const rateKnown = known && (!board || health.pps_known);

    ref("tag").className = `tag ${slow ? "tag-outline" : look.tag}`;
    ref("tag").textContent = slow ? "Low rate" : look.text;
    ref("pps").textContent = rateKnown ? Math.round(health.pps) : "–";
    const unit = board ? "CSI packets / s on the board" : "packets / s";
    ref("normal").textContent = health && health.expected_pps
      ? `${unit} · normal ≈ ${Math.round(health.expected_pps)}` : unit;
    ref("spark").setAttribute("d", sparkPath(ppsHistory, health ? health.expected_pps : null));
    ref("spark").style.stroke = color;
    ref("ageLabel").textContent = board ? "Last board message" : "Last packet";
    ref("age").textContent = known ? ageText(health.packet_age_s) : "–";

    const text = warningText(status, health);
    if (ref("warnText").textContent !== text) ref("warnText").textContent = text;
    ref("warn").hidden = text === "";
  });
}
