// One place that turns server link + stream health into a status, so the header pill,
// the health card and the presence card always agree.

/** Status key from the store: server link first, then the source, then the health state. */
export function streamStatus({ link, source, health }) {
  if (link === "connecting") return "connecting";
  if (link === "offline") return "offline";
  if (!source) return "nosource";
  return health ? health.state : "waiting";   // waiting | ok | lost | ended | failed
}

/** Text, colour, pulse (header pill) and tag style (health card) per status. */
export const STATUS = {
  connecting: { text: "Connecting…", color: "var(--color-neutral-500)", pulse: false, tag: "tag-neutral" },
  offline: { text: "Server offline", color: "var(--color-warn)", pulse: false, tag: "tag-outline" },
  nosource: { text: "No source", color: "var(--color-neutral-400)", pulse: false, tag: "tag-neutral" },
  waiting: { text: "Waiting for stream", color: "var(--color-neutral-400)", pulse: false, tag: "tag-neutral" },
  ok: { text: "Connected", color: "var(--color-ok)", pulse: true, tag: "tag-accent" },
  lost: { text: "Stream lost", color: "var(--color-warn)", pulse: false, tag: "tag-outline" },
  ended: { text: "Replay ended", color: "var(--color-neutral-400)", pulse: false, tag: "tag-neutral" },
  failed: { text: "Engine stopped", color: "var(--color-warn)", pulse: false, tag: "tag-outline" },
};

/** True when the latest presence result should not be shown as live. */
export function isStale(state, staleAfterS) {
  const status = streamStatus(state);
  if (status !== "ok") return true;
  const age = state.health ? state.health.window_age_s : null;
  return age !== null && age > staleAfterS;
}
