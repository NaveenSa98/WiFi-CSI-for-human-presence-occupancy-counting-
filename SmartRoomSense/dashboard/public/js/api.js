// Calls to the dashboard server (src/dashboard/app.py). HTTP calls throw on a network error or a non-2xx reply.

async function getJson(url) {
  const reply = await fetch(url, { headers: { Accept: "application/json" } });
  if (!reply.ok) throw new Error(`${url}: HTTP ${reply.status}`);
  return reply.json();
}

/** Server state: {model: {label, sub, path}, source: string | null, last: window message | null}. */
export const getState = () => getJson("/api/state");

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
