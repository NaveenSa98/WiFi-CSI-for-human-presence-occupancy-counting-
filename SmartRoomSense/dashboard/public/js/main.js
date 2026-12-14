// Dashboard entry point: create the shared store, mount the components, then connect to the server.
import { getState, openLive } from "./api.js";
import { mountHeader } from "./components/header.js";
import { mountPresence } from "./components/presence.js";
import { createStore } from "./store.js";

const RETRY_MS = 3000;

const store = createStore({
  view: "live",          // "live" | "cal"
  model: null,           // {label, sub, path} of the model in use
  source: null,          // packet source text from the server, e.g. "serial COM4" (null = none)
  last: null,            // latest window message {ts, p_occupied, occupied, count, count_proba}
  link: "connecting",    // "connecting" | "offline" | "nosource" | "waiting" | "connected"
});

mountHeader(document.getElementById("header"), store);
const liveView = document.getElementById("view-live");
mountPresence(liveView, store);

// Show the selected view only.
const views = { live: liveView, cal: document.getElementById("view-cal") };
store.subscribe(({ view }) => Object.entries(views).forEach(([name, el]) => { el.hidden = name !== view; }));

/** A message from /ws: update the store. */
function onLiveMessage(message) {
  if (message.type === "window") store.set({ last: message, link: "connected" });
}

/** Server gone (or not reachable yet): say so and start again after RETRY_MS. */
function onServerLost() {
  store.set({ link: "offline" });
  setTimeout(connect, RETRY_MS);
}

/** Load the server state, then follow the live stream; on any failure, retry. */
async function connect() {
  let state;
  try {
    state = await getState();
  } catch (error) {
    console.warn("dashboard: server not reachable", error);
    onServerLost();
    return;
  }
  store.set({ model: state.model, source: state.source, last: state.last,
              link: state.source ? "waiting" : "nosource" });
  openLive(onLiveMessage, onServerLost);   // opened even without a source, so a server stop is noticed
}

connect();
