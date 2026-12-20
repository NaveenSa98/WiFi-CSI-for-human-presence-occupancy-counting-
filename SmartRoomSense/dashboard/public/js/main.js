// Dashboard entry point: create the shared store, mount the components, then connect to the server.
import { getCalibration, getHistory, getState, openLive } from "./api.js";
import { mountCalibrate } from "./components/calibrate.js";
import { mountCount } from "./components/count.js";
import { mountDevice } from "./components/device.js";
import { HISTORY_LEN, mountHealth } from "./components/health.js";
import { mountHeader } from "./components/header.js";
import { mountModel } from "./components/model.js";
import { mountPresence } from "./components/presence.js";
import { TIMELINE_S, mountTimeline } from "./components/timeline.js";
import { createStore } from "./store.js";

const RETRY_MS = 3000;

const store = createStore({
  view: "live",          // "live" | "cal"
  link: "connecting",    // server connection: "connecting" | "online" | "offline"
  model: null,           // {label, sub, path, details: [[name, value], ...]} of the model in use
  mode: null,            // "pc" (this PC runs the models) | "board" (the ESP32-S3 does, over MQTT) | null
  source: null,          // packet source text from the server, e.g. "serial COM4" (null = none)
  device: null,          // board mode: latest device message (src/dashboard/board.py), else null
  deviceHistory: [],     // board mode: [{ts, state, device_on}] of the last TIMELINE_S seconds, oldest first
  last: null,            // latest window message {ts, p_occupied, occupied, count, count_probs, stats, ...}
  health: null,          // latest health message {state, pps, expected_pps, low_rate, packet_age_s, ...}
  ppsHistory: [],        // packets/s of the last HISTORY_LEN health ticks (sparkline)
  history: [],           // window results of the last TIMELINE_S seconds [{ts, count, p_occupied}], oldest first
  threshold: null,       // presence threshold of the model in use
  calibration: null,     // {recipe: {error, steps, record_s}, session: {place, overwrite, started_at} | null}
});

mountHeader(document.getElementById("header"), store);

// Live view: presence card (two columns wide) + a side column with the board's device (board mode only),
// stream health and the model in use, then the people count and the timeline at full width.
const liveView = document.getElementById("view-live");
mountPresence(liveView, store);
const side = document.createElement("div");
side.className = "flex min-w-0 flex-col gap-6";
liveView.append(side);
mountDevice(side, store);
mountHealth(side, store);
mountModel(side, store);
mountCount(liveView, store);
mountTimeline(liveView, store);

// Calibrate view: recipe + setup form (later: guided steps and training).
const calView = document.getElementById("view-cal");
mountCalibrate(calView, store);

// Show the selected view only.
const views = { live: liveView, cal: calView };
store.subscribe(({ view }) => Object.entries(views).forEach(([name, el]) => { el.hidden = name !== view; }));

/** Add a window to the timeline history (skipped if already there) and drop entries older than TIMELINE_S. */
function appendHistory(message) {
  const { history } = store.get();
  if (history.length && message.ts <= history[history.length - 1].ts) return history;
  const cutoff = Date.now() - TIMELINE_S * 1000;
  return [...history.filter((e) => e.ts >= cutoff),
          { ts: message.ts, count: message.count, p_occupied: message.p_occupied }];
}

/**
 * Board mode: add the device state of a new board state message to the ON strip. A device message also
 * comes after health / status messages and reconnects; state_ts only changes with a new state message.
 */
function appendDeviceHistory(device) {
  const { deviceHistory } = store.get();
  const ts = device.state_ts;
  if (ts === null || device.state === null) return deviceHistory;
  if (deviceHistory.length && ts <= deviceHistory[deviceHistory.length - 1].ts) return deviceHistory;
  const cutoff = Date.now() - TIMELINE_S * 1000;
  return [...deviceHistory.filter((e) => e.ts >= cutoff), { ts, state: device.state, device_on: device.device_on }];
}

/** A message from /ws: update the store. */
function onLiveMessage(message) {
  if (message.type === "window") {
    store.set({ last: message, history: appendHistory(message) });
  } else if (message.type === "device") {
    store.set({ device: message, deviceHistory: appendDeviceHistory(message) });
  } else if (message.type === "health") {
    store.set({ health: message, ppsHistory: [...store.get().ppsHistory, message.pps].slice(-HISTORY_LEN) });
  } else if (message.type === "model") {                 // a calibrated model was put in use
    store.set({ model: message.model, threshold: message.threshold });
  } else if (message.type === "calibration" && store.get().calibration) {
    store.set({ calibration: { ...store.get().calibration, session: message.session } });
  }
}

/** Server gone (or not reachable yet): say so and start again after RETRY_MS. */
function onServerLost() {
  store.set({ link: "offline" });
  setTimeout(connect, RETRY_MS);
}

/** Load the server state, history and calibration, then follow the live stream; on any failure, retry. */
async function connect() {
  let state;
  let past;
  let calibration;
  try {
    [state, past, calibration] = await Promise.all([getState(), getHistory(TIMELINE_S), getCalibration()]);
  } catch (error) {
    console.warn("dashboard: server not reachable", error);
    onServerLost();
    return;
  }
  const health = state.health;
  store.set({
    link: "online", model: state.model, mode: state.mode ?? null, source: state.source, last: state.last,
    health, device: state.device ?? null,
    ppsHistory: health ? health.pps_history.slice(-HISTORY_LEN) : [],
    history: past.entries, deviceHistory: past.device ?? [], threshold: past.threshold, calibration,
  });
  openLive(onLiveMessage, onServerLost);   // opened even without a source, so a server stop is noticed
}

connect();
