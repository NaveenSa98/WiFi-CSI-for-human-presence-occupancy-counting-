// Calls to the dashboard server (src/dashboard/app.py). HTTP calls throw on a network error or a non-2xx reply.

/** A non-2xx reply. `code` and `message` come from the server's {"detail": {code, message}} when it sends one. */
export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

/** Throw an ApiError for a non-2xx reply, else return its JSON body. */
async function readReply(url, reply) {
  if (reply.ok) return reply.json();
  let detail = null;
  try {
    detail = (await reply.json()).detail;
  } catch {
    // body is not JSON: keep the HTTP status only
  }
  if (detail && typeof detail === "object" && typeof detail.message === "string") {
    throw new ApiError(reply.status, detail.code ?? null, detail.message);
  }
  throw new ApiError(reply.status, null, `${url}: HTTP ${reply.status}`);
}

async function getJson(url) {
  return readReply(url, await fetch(url, { headers: { Accept: "application/json" } }));
}

async function postJson(url, body = {}) {
  const reply = await fetch(url, {
    method: "POST",
    headers: { Accept: "application/json", "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return readReply(url, reply);
}

/** Server state: {model: {label, sub, path}, source: string | null, last: window message | null}. */
export const getState = () => getJson("/api/state");

/** Recent window results: {threshold, entries: [{ts, count, p_occupied}, ...]} (oldest first). */
export const getHistory = (seconds) => getJson(`/api/history?seconds=${seconds}`);

/** Calibration recipe and session: {recipe: {error, steps: [{name, count, seconds, baseline}], record_s},
 *  session: {place, stage, steps, test, tests, finish, decide, candidate, outcome, result, ...} | null}. */
export const getCalibration = () => getJson("/api/calibration");

/** Open a calibration session -> {session}. Refusals throw ApiError with code
 *  "name" | "empty" | "exists" | "active" | "recipe" | "source". */
export const startCalibration = (place, roomEmpty, overwrite = false) =>
  postJson("/api/calibration/start", { place, room_empty: roomEmpty, overwrite });

/** Discard the session in progress (and a trained model not yet used) -> {session: null, cancelled}. */
export const cancelCalibration = () => postJson("/api/calibration/cancel");

/** Start (or redo) a training step now -> {session}.
 *  Refusals: "session" | "step" | "busy" | "stream" | "training". */
export const startStep = (name) => postJson("/api/calibration/step/start", { name });

/** Stop the step being recorded and discard it -> {session}. Refusals: "session" | "idle". */
export const stopStep = () => postJson("/api/calibration/step/stop");

/** Skip a step -> {session}. Refusals: "session" | "step" | "busy" | "baseline" | "training". */
export const skipStep = (name) => postJson("/api/calibration/step/skip", { name });

/** Train and save the adapted model, not yet in use -> {session} (stage "training"; "trained" comes on /ws).
 *  Refusals: "session" | "finish" (session.finish.problem says why) | "exists". */
export const finishCalibration = () => postJson("/api/calibration/finish");

/** Run (or rerun) the scripted held-out test from now -> {session} (session.test.status "running").
 *  Refusals: "session" | "stage" | "busy" | "stream". */
export const startTest = () => postJson("/api/calibration/test/start");

/** Stop the running test; parts already done are kept -> {session}. Refusals: "session" | "idle". */
export const stopTest = () => postJson("/api/calibration/test/stop");

/** Model in use vs trained model on the test parts done so far -> {comparison: {windows, skipped, counts_tested,
 *  steps: [{name, count, windows, results: [{presence_ok, count_ok}]}], models: [{role, label,
 *  presence: {balanced_accuracy, missed: {n, of}, false_occupied: {n, of}} | null,
 *  count: {macro_f1, confusion} | null}]}}. Refusals: "session" | "stage". */
export const getComparison = () => getJson("/api/calibration/comparison");

/** Put the trained model in use -> {session} (stage "done", outcome "used").
 *  Refusals: "session" | "stage" | "busy" | "exists" | "use". */
export const useTrainedModel = () => postJson("/api/calibration/use");

/** Keep the current model and delete the trained one -> {session} (stage "done", outcome "kept").
 *  Refusals: "session" | "stage" | "busy". */
export const keepCurrentModel = () => postJson("/api/calibration/keep");

/**
 * Open the live WebSocket (/ws). Calls onMessage(message) for every JSON message and
 * onClose() once when the connection ends or cannot be opened. Returns the socket.
 */
export function openLive(onMessage, onClose) {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}/ws`);
  socket.addEventListener("message", (event) => {
    try {
      onMessage(JSON.parse(event.data));
    } catch (error) {
      console.error("dashboard: bad live message", error);
    }
  });
  socket.addEventListener("close", () => onClose());   // also fires after a failed connect
  return socket;
}
