// Presence card: the room as the WiFi sensor sees it, EMPTY / OCCUPIED, time of the latest result.
// Empty: calm grey WiFi waves cross an empty room from the router to the ESP32, whose LED blinks green
// as each one arrives. Occupied: a person walks in the room, the waves turn purple and quicker, an echo
// ring leaves the person each time a wave reaches them, and the ESP32's LED blinks purple. A change of
// state is the one big moment: the word re-enters, and a detection sends one burst out of the person.
// Waiting (no data yet): a dim, still room. NO DATA (board FAULT): no waves, an amber broken link.
// P(occupied) is not shown here on purpose (it moves every window and distracts during inspection;
// the timeline card still plots it).
//
// What the card follows:
//   board mode  the board's device decision (state ON / OFF / FAULT), so presence and the device card
//               always agree: ON = OCCUPIED (also while the Auto-OFF timer holds it ON), OFF = EMPTY.
//               FAULT keeps the device ON only as a fail-safe; the room is unknown, so NO DATA.
//   pc mode     the per-window result (last.occupied); PC mode has no decision layer and no device.
// When the result is stale the animation freezes and the time turns amber. All animation is CSS
// (see src/input.css, "presence card").
import { isStale } from "../status.js";

const STALE_WINDOW_S = 6;                     // pc mode: windows come every 2.5 s, two missed = stale
const BOARD_STALE_S = 7.5;                    // board mode: the device card's rule (board.LOST_AFTER_S)
const BURST_MS = 1400;                        // length of the detection burst (CSS pscene-burst, 1.2 s)

// Walking figure, side view, facing right (viewBox 0 0 64 96). Joints: shoulder (32,27), elbow (32,40),
// hip (32,52), knee (32,70). Each limb part is a <g> that CSS rotates about its joint; a shin or forearm
// is nested in its thigh or upper arm, so it follows the parent and bends on top of it.
// The far arm and leg are drawn first and dimmer, for depth.
const LEG = (side) => `
  <g class="walk-thigh walk-${side}">
    <line x1="32" y1="52" x2="32" y2="70"></line>
    <g class="walk-shin walk-${side}">
      <line x1="32" y1="70" x2="32" y2="87"></line>
      <line x1="32" y1="87" x2="37" y2="87"></line>
    </g>
  </g>`;
const ARM = (side) => `
  <g class="walk-arm walk-${side}">
    <line x1="32" y1="27" x2="32" y2="40"></line>
    <line x1="32" y1="40" x2="32" y2="51" transform="rotate(-30 32 40)"></line>
  </g>`;

const WALKER = `
  <svg viewBox="0 0 64 96" class="walker" aria-hidden="true">
    <line class="walk-ground" x1="6" y1="90" x2="58" y2="90"></line>
    <g class="walk-body">
      <g class="walk-far">${ARM("b")}${LEG("b")}</g>
      <line x1="32" y1="23" x2="32" y2="52"></line>
      <circle class="walk-head" cx="33" cy="14" r="7"></circle>
      ${LEG("a")}${ARM("a")}
    </g>
  </svg>`;

// The room as the sensor sees it, side view (viewBox 0 0 320 200; CSS in src/input.css uses these
// numbers): router on the left wall at (30, 92), ESP32 on the right wall at (290, 92), floor at y = 176,
// the person's chest at (160, 124). Each wave is an arc of radius 260 around the router: CSS grows it
// from the router until it reaches the ESP32. Occupied: an echo ring leaves the person each time a wave
// reaches them (the person disturbs the signal, what CSI measures). The router / ESP32 marks are HTML
// icons placed over the same points, as in the count card's scene.
const WAVE = `<path class="pscene-wave" d="M250.5 -45.8 A260 260 0 0 1 250.5 229.8"></path>`;
const SCENE = `
  <svg viewBox="0 0 320 200" class="absolute inset-0 size-full" aria-hidden="true">
    <defs>
      <clipPath id="pscene-room"><rect x="2" y="2" width="316" height="196" rx="12"></rect></clipPath>
      <pattern id="pscene-dots" width="14" height="14" patternUnits="userSpaceOnUse">
        <circle cx="7" cy="7" r="0.9" class="pscene-dot"></circle>
      </pattern>
      <radialGradient id="pscene-pool">
        <stop offset="0" stop-color="#9184d9" stop-opacity="0.75"></stop>
        <stop offset="1" stop-color="#9184d9" stop-opacity="0"></stop>
      </radialGradient>
    </defs>
    <g clip-path="url(#pscene-room)">
      <rect x="2" y="2" width="316" height="174" fill="url(#pscene-dots)"></rect>
      <ellipse class="pscene-pool" cx="160" cy="176" rx="62" ry="10" fill="url(#pscene-pool)"></ellipse>
      <line class="pscene-link" x1="52" y1="92" x2="268" y2="92"></line>
      ${WAVE}${WAVE.replace("pscene-wave", "pscene-wave pscene-wave-2")}${WAVE.replace("pscene-wave", "pscene-wave pscene-wave-3")}
      <circle class="pscene-echo" cx="160" cy="124" r="44"></circle>
      <circle class="pscene-burst" cx="160" cy="124" r="60"></circle>
      <line class="pscene-floor" x1="2" y1="176" x2="318" y2="176"></line>
    </g>
    <circle class="pscene-led" cx="290" cy="76" r="2.6"></circle>
    <rect class="pscene-frame" x="2" y="2" width="316" height="196" rx="12"></rect>
  </svg>`;

const TEMPLATE = `
  <section class="card relative col-span-full flex flex-wrap items-center gap-8 overflow-hidden p-8 md:col-span-2"
           data-state="waiting">
    <div class="presence-glow pointer-events-none absolute inset-0"></div>
    <div class="pscene relative aspect-[320/200] w-[360px] max-w-full flex-none" aria-hidden="true">
      ${SCENE}
      <div class="pscene-mark left-[9.4%]"><i class="ph ph-wifi-high"></i><span>router</span></div>
      <div class="pscene-mark pscene-esp left-[90.6%]"><i class="ph ph-cpu"></i><span>ESP32</span></div>
      ${WALKER}
    </div>
    <div class="relative flex min-w-[240px] grow flex-col gap-4">
      <span class="kicker">PRESENCE</span>
      <span data-ref="word" class="presence-word" aria-live="polite">WAITING</span>
      <span data-ref="why" class="-mt-2 text-sm text-neutral-400" hidden></span>
      <div class="flex flex-wrap gap-6 text-xs text-neutral-400">
        <span><i class="ph ph-clock"></i> Last update <span data-ref="time" class="tabular-nums">–</span></span>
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
 * Board mode view, from state.device (the latest device message, see src/dashboard/board.py):
 * {state: "waiting"|"empty"|"occupied"|"fault", word, why, ts (epoch ms or null), stale}.
 * Stale uses the device card's rule: server offline, board offline (last will) or no state message
 * for BOARD_STALE_S.
 */
export function boardView(state) {
  const device = state.device;
  if (!device || device.state === null) {
    return { state: "waiting", word: "WAITING", why: "Waiting for the board", ts: null, stale: false };
  }
  const ts = device.state_ts ?? null;
  const age = ts === null ? null : (Date.now() - ts) / 1000;
  const stale = state.link !== "online" || device.online === false || age === null || age > BOARD_STALE_S;
  let view;
  if (device.state === "ON") {
    const holding = typeof device.off_in_s === "number";          // empty timer running (newer firmware)
    view = { state: "occupied", word: "OCCUPIED",
             why: holding ? "Device ON · no motion seen, held ON by the Auto-OFF timer" : "Device ON · room occupied" };
  } else if (device.state === "OFF") {
    view = { state: "empty", word: "EMPTY", why: "Device OFF · room empty" };
  } else {                                                          // FAULT (or anything unexpected)
    view = { state: "fault", word: "NO DATA",
             why: device.sensor === "model_failed"
               ? "Board model self-test failed · device kept ON (fail-safe)"
               : "Board gets no sensor data · device kept ON (fail-safe)" };
  }
  return { ...view, why: stale ? `${view.why} · last known` : view.why, ts, stale };
}

/** PC mode view, from state.last (the latest window message or null); same shape as boardView. */
export function pcView(state) {
  const { last } = state;
  if (!last) return { state: "waiting", word: "WAITING", why: "", ts: null, stale: false };
  return { state: last.occupied ? "occupied" : "empty", word: last.occupied ? "OCCUPIED" : "EMPTY",
           why: "", ts: last.ts, stale: isStale(state, STALE_WINDOW_S) };
}

/**
 * Render the presence card into `root` (appended) and keep it in sync with the store: the board's
 * device decision in board mode, the per-window result otherwise (see the header comment).
 * The card's data-state ("waiting" | "empty" | "occupied" | "fault") and data-stale drive the CSS.
 */
export function mountPresence(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);

  const word = ref("word");
  let burstTimer = null;

  /** The one animated moment of a state change: the word re-enters; becoming occupied adds a burst. */
  function announce(newState) {
    word.classList.remove("word-in");
    void word.offsetWidth;                      // restart the CSS animation
    word.classList.add("word-in");
    if (newState !== "occupied") return;
    card.removeAttribute("data-burst");
    void card.offsetWidth;
    card.setAttribute("data-burst", "");
    clearTimeout(burstTimer);
    burstTimer = setTimeout(() => card.removeAttribute("data-burst"), BURST_MS);
  }

  /** Draw the current view; DOM writes are skipped when nothing changed. */
  function render() {
    const state = store.get();
    const view = state.mode === "board" ? boardView(state) : pcView(state);
    if (card.dataset.state !== view.state) {
      card.dataset.state = view.state;
      announce(view.state);
    }
    card.toggleAttribute("data-stale", view.stale);
    ref("time").classList.toggle("text-warn", view.stale);
    setText(ref("word"), view.word);
    setText(ref("why"), view.why);
    ref("why").hidden = view.why === "";
    setText(ref("time"), view.ts === null ? "–" : clockTime(view.ts));
  }

  store.subscribe(render);
  setInterval(render, 1000);                  // board mode: staleness follows the clock between messages
}
