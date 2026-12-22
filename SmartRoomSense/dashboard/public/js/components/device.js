// Device card (board mode only): what the ESP32-S3 decided and showed on its device output (the
// on-board status LED, standing in for the light), whether the board is online, and facts about it.
// While the device is ON, the Auto-OFF panel shows the board's empty-timer countdown (off_in_s).
// The output is switched by the board alone; this card only shows it.
// Text from the board is always set with textContent (it comes over the network).

const STALE_S = 7.5;                          // 3 missed windows (board.LOST_AFTER_S)

const TEMPLATE = `
  <section class="card flex flex-col gap-4 p-6" hidden>
    <div class="flex items-center justify-between">
      <span class="kicker">DEVICE (LED)</span><span class="tag" data-ref="link"></span>
    </div>
    <div class="flex flex-wrap items-baseline gap-3">
      <span data-ref="word" class="text-[32px] leading-none font-medium transition-opacity">–</span>
      <span data-ref="why" class="text-xs text-neutral-400"></span>
    </div>
    <div data-ref="decided" class="text-xs text-neutral-400"></div>
    <div data-ref="timer" class="off-timer" hidden>
      <div class="flex items-center justify-between gap-4">
        <span class="flex items-center gap-2 text-xs text-neutral-400">
          <i class="ph ph-hourglass-medium text-base"></i>Auto-OFF
        </span>
        <span data-ref="timerValue" class="off-timer-value tabular-nums">–</span>
      </div>
      <div class="off-timer-bar"><div data-ref="timerBar"></div></div>
      <div data-ref="timerNote" class="text-[11px] text-neutral-500"></div>
    </div>
    <dl data-ref="facts" class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-xs"></dl>
    <div data-ref="warn" class="flex gap-3 rounded-md bg-warn-bg px-4 py-3 text-xs leading-[1.45] text-warn" role="status" hidden>
      <i class="ph ph-warning mt-px text-base"></i><span data-ref="warnText"></span>
    </div>
  </section>`;

/** Look of each decision state: colour of the big word and the short reason next to it. */
const LOOK = {
  ON: { color: "var(--color-accent-400)", why: "room occupied" },
  OFF: { color: "var(--color-neutral-400)", why: "room empty" },
  FAULT: { color: "var(--color-warn)", why: "no sensor data · kept ON (fail-safe)" },
};

/** Seconds since an epoch-ms time stamp, or null. */
function ageS(ms) {
  return ms === null || ms === undefined ? null : Math.max(0, (Date.now() - ms) / 1000);
}

/** "under 1 s ago" / "12 s ago" / "4 min ago" / "–". */
function agoText(seconds) {
  if (seconds === null) return "–";
  if (seconds < 1) return "under 1 s ago";
  return seconds < 120 ? `${Math.round(seconds)} s ago` : `${Math.round(seconds / 60)} min ago`;
}

/** "1 h 05 min" / "3 min 12 s" / "40 s". */
function uptimeText(seconds) {
  const s = Math.floor(seconds);
  const pad = (n) => String(n).padStart(2, "0");
  if (s >= 3600) return `${Math.floor(s / 3600)} h ${pad(Math.floor((s % 3600) / 60))} min`;
  if (s >= 60) return `${Math.floor(s / 60)} min ${pad(s % 60)} s`;
  return `${s} s`;
}

/** "1:05" (minutes:seconds) of a whole number of seconds >= 0. */
function clockText(seconds) {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

/**
 * Draw the Auto-OFF panel from the board's empty-timer fields (firmware with the countdown only).
 * Shown while the device is ON: the countdown runs on from the board's off_in_s by the time since
 * that message (age, seconds), so it ticks between the 2.5 s messages. Hidden when OFF, in FAULT,
 * or when the firmware sends no off_hold_s.
 */
function renderTimer(el, device, age, stale) {
  const hold = device.off_hold_s;
  const show = typeof hold === "number" && hold > 0 && device.state === "ON";
  el.panel.hidden = !show;
  if (!show) return;
  const running = typeof device.off_in_s === "number";
  const left = running ? Math.max(0, device.off_in_s - (age ?? 0)) : hold;   // stale: keeps counting, dimmed
  const shown = Math.ceil(left);
  el.panel.toggleAttribute("data-running", running);
  el.panel.toggleAttribute("data-soon", running && left <= 15);
  el.panel.style.opacity = stale ? "0.5" : "1";
  setText(el.value, clockText(shown));
  el.bar.style.width = `${((left / hold) * 100).toFixed(1)}%`;
  let note;
  if (!running) note = `Room occupied · the ${Math.round(hold)} s timer starts when the room reads empty`;
  else if (shown === 0) note = "Switching OFF at the next window";
  else note = "No motion seen · device switches OFF unless motion returns";
  setText(el.note, stale ? `${note} · last known` : note);
}

/** Header tag: broker / board connection. */
function linkLook(state, device) {
  if (state.link !== "online") return { text: "Server offline", tag: "tag-outline" };
  if (!device || !device.broker_connected) return { text: "No broker", tag: "tag-outline" };
  if (device.online === false) return { text: "Board offline", tag: "tag-outline" };
  if (device.online === true) return { text: "Board online", tag: "tag-accent" };
  return { text: "Board unknown", tag: "tag-neutral" };
}

/** [name, value] rows about the board. */
function facts(device, age) {
  const rows = [["Updated", agoText(age)]];
  if (device.model_id) {
    const mark = device.model_match === true ? " · same as this PC" : device.model_match === false ? " · differs" : "";
    rows.push(["Board model", device.model_id + mark]);
  }
  if (device.uptime_s !== null) rows.push(["Uptime", uptimeText(device.uptime_s)]);
  const health = device.health;
  if (health && typeof health.rssi === "number") rows.push(["Wi-Fi signal", `${health.rssi} dBm`]);
  if (health && typeof health.heap_free === "number") rows.push(["Free memory", `${Math.round(health.heap_free / 1024)} KB`]);
  let messages = `${device.lost_messages} lost · ${device.reboots} restarts`;
  if (device.bad_messages) messages += ` · ${device.bad_messages} rejected`;
  rows.push(["Messages", messages]);
  return rows;
}

/** Warning text for the current device state, or "". */
function warning(device) {
  const parts = [];
  if (device.online === false) {
    parts.push("Board offline (last will): no power or no Wi-Fi. The device (LED)'s real state is unknown.");
  } else if (device.state === "FAULT") {
    parts.push(device.sensor === "model_failed"
      ? "The board's model self-test failed: it keeps the device ON (fail-safe)."
      : "The board gets no CSI windows (router or Wi-Fi problem): it keeps the device ON (fail-safe) until they return.");
  }
  if (device.model_match === false) {
    parts.push(`The board runs ${device.model_id}, but this dashboard expects ${device.expected_model_id}. ` +
               "Flash the matching firmware or start the dashboard with the matching --model.");
  }
  return parts.join(" ");
}

/** Replace the <dl> rows (textContent only). */
function renderFacts(dl, rows) {
  dl.replaceChildren(...rows.flatMap(([name, value]) => {
    const dt = document.createElement("dt");
    dt.className = "text-neutral-500";
    dt.textContent = name;
    const dd = document.createElement("dd");
    dd.className = "text-neutral-300 tabular-nums";
    dd.textContent = value;
    return [dt, dd];
  }));
}

/** Set text only when it differs. */
function setText(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

/**
 * Render the device card into `root` (appended). Shown only when state.mode is "board"; kept in sync
 * with state.device (latest device message) and the clock (the "Updated" age).
 */
export function mountDevice(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);
  const timer = { panel: ref("timer"), value: ref("timerValue"), bar: ref("timerBar"), note: ref("timerNote") };

  function render() {
    const state = store.get();
    card.hidden = state.mode !== "board";
    if (card.hidden) return;
    const device = state.device;

    const link = linkLook(state, device);
    ref("link").className = `tag ${link.tag}`;
    setText(ref("link"), link.text);

    if (!device || device.state === null) {
      setText(ref("word"), "–");
      ref("word").style.color = "var(--color-neutral-500)";
      setText(ref("why"), "waiting for the board");
      setText(ref("decided"), "");
      timer.panel.hidden = true;
      renderFacts(ref("facts"), []);
      ref("warn").hidden = true;
      return;
    }

    const age = ageS(device.state_ts);
    const stale = state.link !== "online" || device.online === false || age === null || age > STALE_S;
    const look = LOOK[device.state] ?? LOOK.FAULT;
    setText(ref("word"), device.state);
    ref("word").style.color = look.color;
    ref("word").style.opacity = stale ? "0.45" : "1";
    setText(ref("why"), stale ? `${look.why} · last known` : look.why);
    setText(ref("decided"), device.p_smooth === null ? "Device (LED) " + (device.device_on ? "ON" : "OFF")
      : `Device (LED) ${device.device_on ? "ON" : "OFF"} · smoothed P ${device.p_smooth.toFixed(2)} · ` +
        `count ${device.count} (vote of recent windows)`);
    renderTimer(timer, device, age, stale);
    renderFacts(ref("facts"), facts(device, age));

    const text = warning(device);
    setText(ref("warnText"), text);
    ref("warn").hidden = text === "";
  }

  let shown = null;
  store.subscribe(({ mode, device, link }) => {
    if (shown && shown.mode === mode && shown.device === device && shown.link === link) return;
    shown = { mode, device, link };
    render();
  });
  setInterval(render, 1000);                  // the age and staleness follow the clock
}
