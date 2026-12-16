// Calibrate view.
//   Setup (7a): the recipe steps, the place name, the empty-room confirmation and the overwrite safeguard.
//   Steps (7b): record each step after a countdown; the server keeps the windows that fall fully inside
//   the step and reports progress over /ws.
//   Training (7c): Finish & train once every step is done or skipped (the empty room and at least one step with
//   people); the server trains in the background and keeps the new model aside; the current model stays in use.
//   Choice (8a): use the new model (saved to models/places/<place>/) or keep the current one (the new one is deleted).
//   Test (8c): optionally one scripted held-out recording of the situations recorded for training (never used for
//   training): a countdown, then 1 min per situation back to back; the page says what to do, beeps at every
//   change, and the server leaves the first seconds after a change unscored.
//   Comparison (8b): both models are scored on the test parts done so far (GET /api/calibration/comparison),
//   refreshed whenever a part finishes.
// Place names are user input: they are only ever set with textContent / value, never as HTML.
import {
  ApiError, cancelCalibration, finishCalibration, getCalibration, getComparison, keepCurrentModel, skipStep,
  startCalibration, startStep, startTest, stopStep, stopTest, useTrainedModel,
} from "../api.js";
import { streamStatus } from "../status.js";

// Same rule as src/dashboard/calibration.py (the server checks again; this is for instant feedback).
const PLACE_NAME = /^[a-z0-9][a-z0-9_-]{0,39}$/;
const PLACE_NAME_RULE = "Use 1-40 lowercase letters, digits, _ or -, starting with a letter or digit.";
const COUNTDOWN_S = 10;          // time to get into position
const LEAVE_COUNTDOWN_S = 10;    // empty-room step: the person who pressed Start must also leave the room
const TEST_TICK_MS = 250;        // test clock refresh between server updates (one per window, every 2.5 s)
const TEST_CLOCK_AHEAD_S = 3;    // the test clock runs at most this far past the last server update
const CHANGE_SOON_S = 10;        // the "Next" line is highlighted this long before a change
const PEOPLE = { 0: "an empty room", 1: "1 person", 2: "2 people" };

/** Countdown before a step starts recording. */
const countdownFor = (step) => (step.count === 0 ? LEAVE_COUNTDOWN_S : COUNTDOWN_S);

const TEMPLATE = `
  <div class="grid items-start gap-6 grid-cols-1 min-[820px]:grid-cols-[minmax(260px,330px)_minmax(0,1fr)]">
    <section class="card flex flex-col gap-4 p-6">
      <span class="kicker" data-ref="recipe-kicker">RECIPE</span>
      <ol data-ref="steps" class="flex flex-col gap-1"></ol>
      <span data-ref="total" class="text-xs text-neutral-500"></span>
      <div data-ref="cancel-box" class="flex flex-col gap-4" hidden>
        <div class="h-px bg-divider"></div>
        <button class="btn btn-primary" data-ref="finish"><i class="ph ph-check"></i> Finish &amp; train</button>
        <p data-ref="finish-note" class="text-xs leading-normal text-neutral-500"></p>
        <p data-ref="train-error" class="text-xs leading-normal text-warn" role="alert" hidden></p>
        <button class="btn btn-ghost" data-ref="cancel"><i class="ph ph-x"></i> Cancel &amp; discard</button>
      </div>
      <div data-ref="choice-box" class="flex flex-col gap-4" hidden>
        <div class="h-px bg-divider"></div>
        <button class="btn btn-primary" data-ref="use"><i class="ph ph-check"></i> Use the new model</button>
        <button class="btn btn-ghost" data-ref="keep"><i class="ph ph-arrow-counter-clockwise"></i> Keep the current model</button>
        <p data-ref="decide-note" class="text-xs leading-normal text-neutral-500"></p>
        <p data-ref="decide-error" class="text-xs leading-normal text-warn" role="alert" hidden></p>
      </div>
    </section>

    <section class="card flex min-h-[420px] min-w-0 flex-col gap-6 p-8">
      <p data-ref="loading" class="text-sm text-neutral-400">Loading the calibration recipe…</p>

      <div data-ref="setup" class="flex max-w-[520px] flex-col gap-6" hidden>
        <div>
          <span class="kicker">NEW CALIBRATION</span>
          <h2 class="mt-2 text-2xl font-normal">Adapt the model to a new room</h2>
          <p data-ref="intro" class="mt-3 text-[13px] leading-relaxed text-neutral-400"></p>
        </div>

        <div>
          <label for="cal-place" class="field-label">Place name</label>
          <input id="cal-place" data-ref="place" class="input" placeholder="e.g. living_room" maxlength="40"
                 autocomplete="off" autocapitalize="off" spellcheck="false" aria-describedby="cal-place-hint">
          <p id="cal-place-hint" data-ref="hint" class="mt-2 text-xs text-neutral-500"></p>
        </div>

        <label class="flex cursor-pointer items-start gap-3 text-[13px] leading-normal">
          <input type="checkbox" data-ref="empty" class="mt-1 accent-accent">
          <span>Everyone can leave the room for the first step (the empty-room recording), and nobody will enter until it ends.</span>
        </label>

        <div data-ref="exists" class="warn-box flex-col gap-3" hidden>
          <span><i class="ph ph-warning"></i> <span data-ref="exists-text"></span></span>
          <div class="flex flex-wrap gap-3">
            <button class="btn btn-secondary" data-ref="overwrite">Overwrite</button>
            <button class="btn btn-ghost" data-ref="rename">Choose another name</button>
          </div>
        </div>

        <p data-ref="error" class="text-xs leading-normal text-warn" role="alert" hidden></p>

        <div class="flex flex-wrap items-center gap-4">
          <button class="btn btn-primary" data-ref="begin" disabled>Begin <i class="ph ph-arrow-right"></i></button>
          <span data-ref="blocked" class="text-xs text-neutral-500"></span>
        </div>
      </div>

      <div data-ref="session" class="flex min-w-0 flex-col gap-6" hidden>
        <div data-ref="test-intro" class="rounded-lg border border-divider p-4 text-[13px] leading-relaxed text-neutral-400" hidden>
          <span class="flex items-center gap-2 text-neutral-200">
            <i class="ph ph-check-circle text-accent"></i> <span data-ref="test-intro-title"></span>
          </span>
          <p class="mt-2">
            Optional: run the test below to see how both models do on a recording neither of them was trained
            on. Or choose in the left panel right away.
          </p>
        </div>

        <div data-ref="test-ui" class="flex min-w-0 flex-col gap-6" hidden>
          <div class="flex flex-wrap items-baseline justify-between gap-3">
            <span class="kicker" data-ref="test-kicker"></span>
            <span class="tag tag-neutral" data-ref="test-tag" aria-live="polite"></span>
          </div>
          <div>
            <h2 data-ref="test-title" class="text-2xl font-normal"></h2>
            <p data-ref="test-instr" class="mt-2 max-w-[560px] text-[13px] leading-relaxed text-neutral-400"></p>
          </div>
          <div class="cal-stage">
            <div class="flex w-full max-w-[440px] flex-col items-center gap-3 text-center">
              <i data-ref="test-icon" class="ph text-[56px] text-accent"></i>
              <span data-ref="test-clock" class="tabular-nums text-[48px] font-medium leading-none text-accent-400"></span>
              <span data-ref="test-next" class="text-[13px] leading-normal text-neutral-400" aria-live="polite"></span>
              <div data-ref="test-progress" class="flex w-full flex-col gap-2">
                <div class="prob-bar h-[6px]" data-top><div data-ref="test-bar" style="width:0%"></div></div>
                <span data-ref="test-overall" class="text-xs text-neutral-500"></span>
              </div>
            </div>
          </div>
          <p data-ref="test-error" class="text-xs leading-normal text-warn" role="alert" hidden></p>
          <div class="flex flex-wrap items-center gap-3">
            <button class="btn btn-primary" data-ref="test-start"><i class="ph ph-play"></i> <span data-ref="test-start-label">Run test</span></button>
            <button class="btn btn-secondary" data-ref="test-stop"><i class="ph ph-stop"></i> Stop test</button>
            <span data-ref="test-blocked" class="text-xs text-neutral-500"></span>
          </div>
        </div>

        <div data-ref="step-ui" class="flex min-w-0 flex-col gap-6">
        <div class="flex flex-wrap items-baseline justify-between gap-3">
          <span class="kicker" data-ref="step-kicker"></span>
          <span class="tag tag-neutral" data-ref="phase-tag" aria-live="polite"></span>
        </div>
        <div>
          <h2 data-ref="step-title" class="text-2xl font-normal"></h2>
          <p data-ref="step-instr" class="mt-2 max-w-[560px] text-[13px] leading-relaxed text-neutral-400"></p>
        </div>

        <div class="cal-stage" data-ref="stage">
          <div data-phase="ready" class="flex flex-col items-center gap-3 text-center">
            <i data-ref="ready-icon" class="ph text-[56px] text-accent"></i>
            <span data-ref="ready-text" class="text-sm text-neutral-400"></span>
          </div>
          <div data-phase="countdown" class="flex flex-col items-center gap-2">
            <span data-ref="countdown" class="cal-tick text-[96px] font-medium leading-none text-accent-400"></span>
            <span class="text-[13px] text-neutral-400">Get into position…</span>
          </div>
          <div data-phase="recording" class="flex w-full max-w-[440px] flex-col gap-3">
            <div class="flex items-center justify-between text-[13px]">
              <span class="flex items-center gap-2 text-accent-300">
                <span class="size-[8px] rounded-full bg-accent animate-pulse-dot"></span> Recording
              </span>
              <span data-ref="rec-time" class="tabular-nums text-neutral-400"></span>
            </div>
            <div class="prob-bar h-[6px]" data-top><div data-ref="rec-bar" style="width:0%"></div></div>
            <span data-ref="rec-windows" class="text-xs text-neutral-500"></span>
          </div>
          <div data-phase="done" class="flex flex-col items-center gap-3 text-center">
            <i class="ph ph-check-circle text-[56px] text-accent"></i>
            <span data-ref="done-text" class="text-sm"></span>
          </div>
          <div data-phase="failed" class="flex max-w-[440px] flex-col items-center gap-3 text-center">
            <i class="ph ph-warning text-[56px] text-warn"></i>
            <span data-ref="failed-text" class="text-sm text-warn"></span>
          </div>
          <div data-phase="skipped" class="flex flex-col items-center gap-3 text-center">
            <i class="ph ph-skip-forward text-[56px] text-neutral-500"></i>
            <span class="text-sm text-neutral-400">Skipped. Start it to record it after all.</span>
          </div>
        </div>

        <p data-ref="step-error" class="text-xs leading-normal text-warn" role="alert" hidden></p>

        <div class="flex flex-wrap items-center gap-3">
          <button class="btn btn-primary" data-ref="start-step"><i class="ph ph-play"></i> <span data-ref="start-label">Start step</span></button>
          <button class="btn btn-secondary" data-ref="stop-step"><i class="ph ph-stop"></i> Stop</button>
          <button class="btn btn-primary" data-ref="next-step">Next step <i class="ph ph-arrow-right"></i></button>
          <button class="btn btn-ghost" data-ref="skip-step"><i class="ph ph-skip-forward"></i> Skip</button>
          <span data-ref="step-blocked" class="text-xs text-neutral-500"></span>
        </div>
        <span data-ref="summary" class="text-xs text-neutral-500"></span>
        </div>

        <div data-ref="compare" class="flex min-w-0 flex-col gap-4" hidden>
          <div class="h-px bg-divider"></div>
          <div class="flex flex-wrap items-baseline justify-between gap-3">
            <span class="kicker">COMPARISON ON THE TEST WINDOWS</span>
            <span data-ref="compare-size" class="text-xs text-neutral-500" aria-live="polite"></span>
          </div>
          <p data-ref="compare-empty" class="text-[13px] leading-relaxed text-neutral-400"></p>
          <div data-ref="compare-body" class="flex min-w-0 flex-col gap-6 overflow-x-auto"></div>
          <p data-ref="compare-note" class="text-xs leading-normal text-neutral-500"></p>
        </div>
      </div>

      <div data-ref="training" class="my-auto flex max-w-[520px] flex-col gap-6" hidden>
        <span class="kicker">TRAINING IN BACKGROUND</span>
        <h2 data-ref="training-title" class="text-2xl font-normal"></h2>
        <div class="cal-busy-bar" role="progressbar" aria-label="Training"><div></div></div>
        <p data-ref="training-note" class="text-[13px] leading-relaxed text-neutral-400"></p>
      </div>

      <div data-ref="done" class="my-auto flex max-w-[560px] flex-col gap-6" hidden>
        <i data-ref="done-icon" class="ph ph-check-circle text-[56px] text-accent"></i>
        <div>
          <h2 data-ref="done-title" class="text-2xl font-normal"></h2>
          <div data-ref="done-used">
            <p class="mt-2 text-[13px] leading-relaxed text-neutral-400">
              Saved to <span data-ref="done-path" class="font-mono text-neutral-300"></span> and now in use on the Live page.
            </p>
            <p class="mt-2 text-[13px] leading-relaxed text-neutral-400">
              The training clips cannot tell how accurate it is (the model has seen them). Watch the Live
              page with the room empty, with 1 person and with 2 people to check it.
            </p>
            <p class="mt-2 text-[13px] leading-relaxed text-neutral-400">
              After a server restart the dashboard loads its <span class="font-mono">--model</span> folder again;
              start it with <span data-ref="done-cmd" class="font-mono text-neutral-300"></span> to keep using this model.
            </p>
          </div>
          <p data-ref="done-kept" class="mt-2 text-[13px] leading-relaxed text-neutral-400"></p>
        </div>
        <div><button class="btn btn-primary" data-ref="to-live">Back to Live <i class="ph ph-arrow-right"></i></button></div>
      </div>
    </section>
  </div>`;

/** Phosphor icon for a recipe step, from its people count and whether people walk. */
function stepIcon(step) {
  if (step.count === 0) return "ph-door";
  const walking = step.name.includes("walk");
  if (step.count === 1) return walking ? "ph-person-simple-walk" : "ph-armchair";
  return walking ? "ph-users-three" : "ph-users";
}

/** What the people in the room do during a step (shown while it is selected). */
function stepInstruction(step) {
  if (step.count === 0) {
    return `Press Start, then everyone leaves the room within the ${LEAVE_COUNTDOWN_S} s countdown. Close the door `
      + "if you can and stay out until the step ends; the page records on its own.";
  }
  const walking = step.name.includes("walk");
  if (step.count === 1) {
    return walking ? "One person walks slowly around the room at a normal pace, crossing the middle often."
                   : "One person sits still on a chair near the middle of the room. Breathe normally; avoid fidgeting.";
  }
  return walking ? "Two people walk around the room at the same time, in different directions."
                 : "Two people sit apart from each other and stay still.";
}

/** "2 min" for whole minutes, else "75 s". */
function duration(seconds) {
  return seconds % 60 === 0 ? `${seconds / 60} min` : `${seconds} s`;
}

/** m:ss of a number of seconds. */
function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** Step name with a capital first letter. */
const title = (name) => name.charAt(0).toUpperCase() + name.slice(1);

/** One recipe row (a button, so a step can be selected during a session). */
function stepRow(step) {
  const li = document.createElement("li");
  const row = document.createElement("button");
  row.type = "button";
  row.className = "cal-step w-full text-left";
  row.dataset.step = step.name;
  const dot = document.createElement("span");
  dot.className = "cal-step-dot";
  const icon = document.createElement("i");
  icon.className = `ph ${stepIcon(step)}`;
  dot.append(icon);
  const text = document.createElement("span");
  text.className = "flex flex-col";
  const name = document.createElement("span");
  name.className = "text-[13px]";
  name.textContent = title(step.name);
  const sub = document.createElement("span");
  sub.className = "text-[11px] text-neutral-500";
  sub.dataset.sub = "";
  text.append(name, sub);
  row.append(dot, text);
  li.append(row);
  return li;
}

/** Sub line and icon of a row for a training step state or a test part (null = no session yet). Seconds and
 *  the baseline flag come from the state when there is one: test parts are shorter and never a baseline. */
function rowLook(step, state, isTest = false) {
  const info = state ?? step;
  const plain = info.baseline ? `${duration(info.seconds)} · also the empty-room baseline` : duration(info.seconds);
  if (!state) return { sub: plain, icon: stepIcon(step) };
  switch (state.status) {
    case "recording": return { sub: `Recording… ${state.windows} windows`, icon: stepIcon(step) };
    case "done": return { sub: `${state.windows} windows`, icon: "ph-check" };
    case "failed": return { sub: isTest ? "Not scored" : "Redo needed", icon: "ph-warning" };
    case "skipped": return { sub: "Skipped", icon: "ph-skip-forward" };
    default: return { sub: plain, icon: stepIcon(step) };
  }
}

/** What the people do during a test part (they follow the page, so no Start button is mentioned). */
function testInstruction(part) {
  if (part.count === 0) return "Everyone stays out of the room until the next beep. Close the door if you can.";
  return stepInstruction(part);
}

/** What changes in the room when the test moves from part `prev` (null = the countdown) to part `next`. */
function changeHint(prev, next) {
  if (next.count === 0) return "everyone leaves the room";
  const walk = next.name.includes("walk");
  const before = prev === null ? 0 : prev.count;
  if (next.count === 1) {
    if (before === 0) return walk ? "1 person comes in and walks around" : "1 person comes in and sits still";
    if (before === 2) return walk ? "one person leaves; the other walks around" : "one person leaves; the other sits still";
    return walk ? "the person now walks around" : "the person now sits still";
  }
  if (before === 0) return walk ? "2 people come in and walk around" : "2 people come in and sit apart, still";
  if (before === 1) return walk ? "a second person comes in; both walk around" : "a second person comes in; both sit still";
  return walk ? "both now walk around" : "both now sit still";
}

/** Where the test script is at `t` seconds after Run test: index -1 = the countdown, parts.length = past the end.
 *  `left` is the time to the next change; `settling` is true while the part's first seconds are not scored. */
function testPhase(session, t) {
  const parts = session.tests;
  if (t < session.test.lead_in_s) return { index: -1, left: session.test.lead_in_s - t, settling: false };
  const index = parts.findIndex((p) => t < p.at_s + p.seconds);
  if (index === -1) return { index: parts.length, left: 0, settling: false };
  const part = parts[index];
  return { index, left: part.at_s + part.seconds - t, settling: t < part.scored_from_s };
}

/** Why Begin cannot be used right now regardless of the form, or "" if it can. */
function blockedReason(state) {
  if (state.link !== "online") return "Server offline.";
  if (state.calibration?.recipe.error) return `Recipe unavailable: ${state.calibration.recipe.error}`;
  if (!state.source) return "No packet source: start the dashboard with --serial or --replay.";
  return "";
}

// ---- comparison (8b): built with textContent only, since model labels contain the place name ----

/** Element with a class name and text. */
function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

/** 0.784 -> "0.78"; null (not measurable) -> "–". */
const score = (value) => (value === null ? "–" : value.toFixed(2));

/** An error count {n, of} as "5 / 44" ("–" when nothing could go wrong that way), and as a rate. */
const share = ({ n, of }) => (of === 0 ? "–" : `${n} / ${of}`);
const rate = ({ n, of }) => (of === 0 ? null : n / of);

/** Index (0 or 1) of the better of two values, or -1 for a tie or a missing value. */
function better(values, higherIsBetter) {
  if (values.some((v) => v === null) || values[0] === values[1]) return -1;
  return (higherIsBetter ? values[0] > values[1] : values[0] < values[1]) ? 0 : 1;
}

/** Table cell with a main text and an optional grey sub line. */
function cell(tag, text, sub = "") {
  const node = el(tag, "", text);
  if (sub) node.append(el("span", "cmp-sub", sub));
  return node;
}

/** Header row: an empty corner (or a title) and one column per model. */
function headerRow(models, first = "") {
  const tr = el("tr");
  tr.append(cell("th", first), ...models.map((m) => cell("th", m.label, m.role === "current" ? "in use now" : "new")));
  return tr;
}

/** The headline metrics of both models; the better value of each row is highlighted. */
function metricsTable(models) {
  const table = el("table", "cmp-table");
  const head = el("thead");
  head.append(headerRow(models));
  const body = el("tbody");
  const rows = [
    ["Presence · balanced accuracy", "1.00 = always right, 0.50 = guessing",
      (m) => m.presence.balanced_accuracy, score, true],
    ["Missed people", "said empty while someone was there",
      (m) => m.presence.missed, share, false, rate],
    ["False occupied", "said occupied while the room was empty",
      (m) => m.presence.false_occupied, share, false, rate],
    ["Count · macro F1", "0, 1 and 2 people weighted equally; 1.00 = always right",
      (m) => m.count.macro_f1, score, true],
  ];
  for (const [name, sub, pick, format, higherIsBetter, toValue = (v) => v] of rows) {
    const values = models.map((m) => toValue(pick(m)));
    const best = better(values, higherIsBetter);
    const tr = el("tr");
    tr.append(cell("td", name, sub));
    models.forEach((m, i) => {
      const td = cell("td", format(pick(m)));
      if (i === best) td.className = "cmp-better";
      tr.append(td);
    });
    body.append(tr);
  }
  table.append(head, body);
  return table;
}

/** Windows each model got right in each test step (count right implies presence right). */
function stepsTable(comparison) {
  const table = el("table", "cmp-table");
  const head = el("thead");
  head.append(headerRow(comparison.models, "Test part · right presence / right count"));
  const body = el("tbody");
  for (const step of comparison.steps) {
    const tr = el("tr");
    tr.append(cell("td", title(step.name), `${step.windows} windows`));
    const best = better(step.results.map((r) => r.count_ok), true);
    step.results.forEach((r, i) => {
      const td = cell("td", `${r.presence_ok} / ${step.windows} · ${r.count_ok} / ${step.windows}`);
      if (i === best) td.className = "cmp-better";
      tr.append(td);
    });
    body.append(tr);
  }
  table.append(head, body);
  return table;
}

/** One model's 3x3 count table: rows the true number of people, columns the predicted one. */
function confusionGrid(model) {
  const box = el("div", "flex flex-col gap-2");
  box.append(el("span", "text-xs text-neutral-400", model.label));
  const table = el("table", "cmp-confusion");
  const head = el("tr");
  head.append(el("th", "", "true \\ said"), ...[0, 1, 2].map((c) => el("th", "", String(c))));
  table.append(head);
  model.count.confusion.forEach((row, t) => {
    const tr = el("tr");
    tr.append(el("th", "", ["0 people", "1 person", "2 people"][t]));
    row.forEach((n, p) => tr.append(el("td", t === p ? "cmp-diag" : "", String(n))));
    table.append(tr);
  });
  box.append(table);
  return box;
}

/** Caveats under the comparison: what was tested, what is missing, and how much to trust it. */
function comparisonNote(comparison) {
  const parts = [`${comparison.windows} test windows from ${comparison.steps.length} test part`
    + `${comparison.steps.length === 1 ? "" : "s"}, recorded in this session (expect somewhat lower `
    + "accuracy on other days)."];
  const missing = [0, 1, 2].filter((c) => !comparison.counts_tested.includes(c));
  if (missing.length) {
    parts.push(`No test with ${missing.map((c) => PEOPLE[c]).join(" or ")}, so the scores do not cover it.`);
  }
  if (comparison.models[0].presence.balanced_accuracy === null) {
    parts.push("Presence accuracy needs both an empty-room test and a test with people.");
  }
  if (comparison.models[0].count.macro_f1 === null) parts.push("Count F1 needs tests with at least two different counts.");
  if (comparison.skipped) parts.push(`${comparison.skipped} windows could not be scored and were left out.`);
  parts.push("Neighbouring windows overlap by half, so a difference of a few windows is noise.");
  return parts.join(" ");
}

/** Text for a failed request. */
const errorText = (error) => (error instanceof ApiError ? error.message : "Server not reachable; try again.");

/**
 * Render the Calibrate view into `root` and keep it in sync with the store.
 * Reads state.calibration ({recipe, session}), state.link, state.source, state.health and state.model;
 * writes state.calibration and state.view.
 */
export function mountCalibrate(root, store) {
  root.innerHTML = TEMPLATE;
  const ref = (name) => root.querySelector(`[data-ref="${name}"]`);
  const placeInput = ref("place");
  const emptyBox = ref("empty");
  let busy = false;              // a request is on its way
  let askedFor = null;           // place name the overwrite question is about, or null
  let shownRecipe;               // recipe object currently drawn
  let viewed = null;             // name of the step shown in the main panel
  let sessionKey = null;         // started_at + step set ("clips" | "tests") the panel was set up for
  let countdown = null;          // {name, left, timer} while counting down
  let previousModel = null;      // label of the model in use when training started (shown while training)
  let compareKey = null;         // what the shown comparison was asked for (session, model in use, done tests)
  let compareSeq = 0;            // number of the latest comparison request (older replies are ignored)
  let testClock = null;          // {elapsed, status, at}: the last test time from the server and when it came
  let testTimer = null;          // interval that redraws the test clock while the test runs
  let testStage = null;          // test phase index drawn last ("-1" = countdown), to beep when it changes
  let audio = null;              // AudioContext for the beeps, made when Run test is pressed (a user gesture)

  /** Store a new session (or null) next to the unchanged recipe. */
  const setSession = (session) => store.set({ calibration: { ...store.get().calibration, session } });

  /** Show an error in a [role=alert] line ("" hides it). */
  const showError = (refName, text) => {
    ref(refName).textContent = text;
    ref(refName).hidden = !text;
  };

  // ---- setup form ----

  /** Enable Begin and update the name hint from the form and the server state. */
  function updateForm() {
    const state = store.get();
    const name = placeInput.value;
    const nameOk = PLACE_NAME.test(name);
    const nameBad = name !== "" && !nameOk;             // an empty field is not an error yet
    const hint = ref("hint");
    hint.textContent = nameOk ? `Saved to models/places/${name}/` : PLACE_NAME_RULE;
    hint.classList.toggle("text-warn", nameBad);
    hint.classList.toggle("text-neutral-500", !nameBad);
    placeInput.setAttribute("aria-invalid", String(nameBad));
    const blocked = blockedReason(state);
    ref("blocked").textContent = blocked;
    ref("exists").hidden = askedFor === null;
    ref("begin").disabled = busy || Boolean(blocked) || !nameOk || !emptyBox.checked || askedFor !== null;
    ref("overwrite").disabled = busy || Boolean(blocked);
  }

  /** Ask the server to open a session; an existing place turns into the overwrite question. */
  async function begin(overwrite) {
    const place = placeInput.value;
    busy = true;
    showError("error", "");
    updateForm();
    try {
      const { session } = await startCalibration(place, emptyBox.checked, overwrite);
      askedFor = null;
      setSession(session);
    } catch (error) {
      if (error instanceof ApiError && error.code === "exists") {
        askedFor = place;
        ref("exists-text").textContent =
          `A model for “${place}” is already saved. Overwriting replaces it only when the new model finishes training.`;
      } else if (error instanceof ApiError && error.code === "active") {
        showError("error", error.message);
        store.set({ calibration: await getCalibration().catch(() => store.get().calibration) });
      } else {
        showError("error", errorText(error));
      }
    } finally {
      busy = false;
      updateForm();
    }
  }

  // ---- steps ----

  /** Run a session request; the reply's session goes to the store, an error into `errorRef`. */
  async function stepRequest(call, errorRef = "step-error") {
    busy = true;
    showError(errorRef, "");
    render(store.get());
    try {
      const { session } = await call();
      setSession(session);
    } catch (error) {
      showError(errorRef, errorText(error));
    } finally {
      busy = false;
      render(store.get());
    }
  }

  /** Stop a running countdown (no request: the step had not started). */
  function endCountdown() {
    if (countdown) clearInterval(countdown.timer);
    countdown = null;
  }

  /** Count down (countdownFor the step), then start the step; a stream problem cancels the countdown. */
  function beginCountdown(name) {
    endCountdown();
    showError("step-error", "");
    const step = store.get().calibration.session.steps.find((s) => s.name === name);
    countdown = { name, left: countdownFor(step), timer: null };
    countdown.timer = setInterval(() => {
      countdown.left -= 1;
      if (countdown.left > 0) {
        render(store.get());
        return;
      }
      endCountdown();
      stepRequest(() => startStep(name));
    }, 1000);
    render(store.get());
  }

  /** First training step that still needs recording (else the last one). */
  function firstOpenStep(session) {
    const steps = session.steps;
    const open = steps.find((s) => s.status === "recording")
      ?? steps.find((s) => s.status !== "done" && s.status !== "skipped");
    return (open ?? steps[steps.length - 1]).name;
  }

  /** Draw the selected training step: title, instruction, phase box and the buttons that apply. */
  function renderStep(state, session) {
    const steps = session.steps;
    const index = steps.findIndex((s) => s.name === viewed);
    const step = steps[index];
    const recording = steps.find((s) => s.status === "recording") ?? null;
    const counting = countdown !== null && countdown.name === step.name;
    const phase = counting ? "countdown" : step.status === "pending" ? "ready" : step.status;

    ref("step-kicker").textContent = `STEP ${index + 1} OF ${steps.length} · ${session.place}`;
    ref("phase-tag").textContent = { ready: "Ready", countdown: "Countdown", recording: "Recording",
                                     done: "Complete", failed: "Stopped", skipped: "Skipped" }[phase];
    ref("step-title").textContent = title(step.name);
    ref("step-instr").textContent = stepInstruction(step);
    ref("stage").querySelectorAll("[data-phase]").forEach((el) => { el.hidden = el.dataset.phase !== phase; });
    ref("ready-icon").className = `ph ${stepIcon(step)} text-[56px] text-accent`;
    ref("ready-text").textContent = step.count === 0
      ? `A ${LEAVE_COUNTDOWN_S} s countdown gives everyone time to leave the room.`
      : `A ${COUNTDOWN_S} s countdown gives everyone time to get in position.`;

    if (counting) {
      const tick = ref("countdown");
      if (tick.textContent !== String(countdown.left)) {
        tick.textContent = String(countdown.left);
        tick.classList.remove("pop");
        void tick.offsetWidth;                           // restart the pop animation
        tick.classList.add("pop");
      }
    }
    ref("rec-time").textContent = `${clock(step.elapsed_s)} / ${clock(step.seconds)}`;
    ref("rec-bar").style.width = `${Math.min(100, (100 * step.elapsed_s) / step.seconds).toFixed(1)}%`;
    ref("rec-windows").textContent = `${step.windows} windows · about ${step.expected} expected`;
    ref("done-text").textContent = `${step.windows} windows recorded`;
    ref("failed-text").textContent = step.error ?? "";

    // Buttons: start needs a running stream and nothing else recording or counting down.
    const streamOk = streamStatus(state) === "ok";
    const otherBusy = (recording !== null && recording.name !== step.name)
      || (countdown !== null && !counting);
    const active = counting || phase === "recording";
    ref("start-step").hidden = active;
    ref("start-label").textContent = phase === "done" || phase === "failed" ? "Redo step" : "Start step";
    ref("start-step").disabled = busy || !streamOk || otherBusy;
    ref("stop-step").hidden = !active;
    ref("stop-step").disabled = busy;
    const last = index === steps.length - 1;
    ref("next-step").hidden = active || last || !(phase === "done" || phase === "skipped");
    ref("skip-step").hidden = active || step.baseline || phase === "skipped";
    ref("skip-step").disabled = busy;
    ref("step-blocked").textContent = active || streamOk ? ""
      : "The stream is not connected; steps can start once it is.";
    if (otherBusy && !active) {
      ref("step-blocked").textContent = `Wait for “${title((recording ?? countdown).name)}” to finish.`;
    }

    const done = steps.filter((s) => s.status === "done").length;
    const skipped = steps.filter((s) => s.status === "skipped").length;
    let next = "";
    if (session.finish.ok) next = " · ready: use Finish & train in the recipe panel.";
    ref("summary").textContent = `${done} of ${steps.length} steps recorded`
      + (skipped ? `, ${skipped} skipped` : "") + next;
  }

  /** Update the recipe rows: the training steps while recording (selectable), the test parts once trained (the
   *  part being recorded is marked; a situation not recorded for training is not in the test). */
  function renderRows(state, session) {
    const recipeSteps = state.calibration.recipe.steps;
    const inTest = session?.stage === "trained";
    const steps = !session ? null : inTest ? session.tests : session.steps;
    const current = inTest ? session.tests.find((p) => p.status === "recording")?.name ?? null : viewed;
    const locked = countdown !== null || Boolean(steps?.some((s) => s.status === "recording"));
    ref("steps").querySelectorAll("[data-step]").forEach((row) => {
      const step = recipeSteps.find((s) => s.name === row.dataset.step);
      const stepState = steps ? steps.find((s) => s.name === step.name) ?? null : null;
      const look = inTest && !stepState ? { sub: "Not recorded, so not tested", icon: "ph-minus" }
        : rowLook(step, stepState, inTest);
      row.querySelector("[data-sub]").textContent = look.sub;
      row.querySelector("i").className = `ph ${look.icon}`;
      row.dataset.status = stepState ? stepState.status : inTest ? "skipped" : "pending";
      row.toggleAttribute("data-selected", Boolean(session) && step.name === current);
      row.disabled = !session || locked || session.stage !== "recording";
      if (session && step.name === current) row.setAttribute("aria-current", "step");
      else row.removeAttribute("aria-current");
    });
  }

  /** Finish button, what still blocks it, the last training error, and the training / done panels. */
  function renderFinish(state, session) {
    const { ok, problem } = session.finish;
    const blocked = countdown !== null;
    ref("finish").disabled = busy || !ok || blocked;
    const recorded = new Set(session.steps.filter((s) => s.status === "done").map((s) => s.count));
    const untrained = [1, 2].filter((c) => !recorded.has(c)).map((c) => PEOPLE[c]);
    ref("finish-note").textContent = !ok ? problem
      : "Trains new presence and count models on the Room A windows plus these clips."
        + (untrained.length ? ` No clips with ${untrained.join(" or ")}: the new model knows ${untrained.join(" and ")} `
          + `only from the Room A data, so expect it to be less accurate with ${untrained.join(" or ")} in this room.`
          : "");
    showError("train-error", session.train_error ? `Training failed: ${session.train_error}` : "");

    ref("training-title").textContent = `Training “${session.place}”…`;
    // Remember the model in use when training starts, so the note keeps naming it even if the store changes.
    if (session.stage === "training" && previousModel === null) previousModel = state.model ? state.model.label : "–";
    if (session.stage !== "training") previousModel = null;
    ref("training-note").textContent = `The current model (${previousModel ?? "–"}) keeps running on the Live `
      + "page. The new model is not put in use until you choose. Training usually takes a few seconds.";
  }

  /** Test intro, the use / keep buttons, and the done panel (used or kept). */
  function renderChoice(state, session) {
    const current = state.model ? state.model.label : "the current model";
    ref("test-intro-title").textContent = `Model for “${session.place}” trained — not in use yet.`;
    const { ok, problem } = session.decide;
    ref("use").disabled = busy || !ok || countdown !== null;
    ref("keep").disabled = busy || !ok || countdown !== null;
    ref("decide-note").textContent = ok
      ? `Use: the Live page switches to the new model (saved to models/places/${session.place}/). `
        + `Keep: ${current} stays in use and the new model is deleted.`
      : problem;

    const used = session.outcome === "used";
    ref("done-icon").className = `ph ${used ? "ph-check-circle text-accent" : "ph-arrow-counter-clockwise "
      + "text-neutral-400"} text-[56px]`;
    ref("done-used").hidden = !used;
    ref("done-kept").hidden = used;
    if (used) {
      const path = session.result ? session.result.path : `models/places/${session.place}`;
      ref("done-title").textContent = `Model “${session.place}” is live`;
      ref("done-path").textContent = `${path}/`;
      ref("done-cmd").textContent = `--model ${path}`;
    } else {
      ref("done-title").textContent = "Kept the current model";
      ref("done-kept").textContent = `The model trained for “${session.place}” was deleted. `
        + `The Live page still uses ${current}.`;
    }
  }

  // ---- scripted test ----

  /** Seconds since Run test: the server's time (one update per window) moved on with the local clock,
   *  at most TEST_CLOCK_AHEAD_S past the last update (so a stalled stream stops the clock). */
  function testElapsed(test) {
    if (!testClock || testClock.elapsed !== test.elapsed_s || testClock.status !== test.status) {
      testClock = { elapsed: test.elapsed_s, status: test.status, at: performance.now() };
    }
    if (test.status !== "running") return test.elapsed_s;
    const ahead = Math.min(TEST_CLOCK_AHEAD_S, (performance.now() - testClock.at) / 1000);
    return Math.min(test.total_s, test.elapsed_s + ahead);
  }

  /** Short beep (the people may be outside the room or away from the screen); silent if audio is unavailable. */
  function beep() {
    if (!audio) return;
    try {
      const osc = audio.createOscillator();
      const gain = audio.createGain();
      osc.frequency.value = 880;
      gain.gain.setValueAtTime(0.25, audio.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.5);
      osc.connect(gain).connect(audio.destination);
      osc.start();
      osc.stop(audio.currentTime + 0.5);
    } catch (error) {
      console.warn("dashboard: beep failed", error);
    }
  }

  /** Start or stop the clock redraw so it runs exactly while the test runs. */
  function syncTestTimer(running) {
    if (running && testTimer === null) {
      testTimer = setInterval(() => {
        const session = store.get().calibration?.session;
        if (session?.stage === "trained") renderTest(store.get(), session);
      }, TEST_TICK_MS);
    } else if (!running && testTimer !== null) {
      clearInterval(testTimer);
      testTimer = null;
    }
  }

  /** Draw the test panel: what to do now, the time to the next change, what comes next, and the buttons. */
  function renderTest(state, session) {
    const test = session.test;
    const parts = session.tests;
    const running = test.status === "running";
    const t = testElapsed(test);
    const phase = running ? testPhase(session, t) : null;
    const show = (name, on) => { ref(name).hidden = !on; };

    // Beep when a part begins (not when the page first draws a run that is already going: testStage is null then).
    const phaseIndex = phase ? phase.index : null;
    if (phaseIndex !== null && testStage !== null && phaseIndex !== testStage && phaseIndex >= 0) beep();
    testStage = phaseIndex;

    ref("test-kicker").textContent = `HELD-OUT TEST · ${session.place}`;
    show("test-clock", running);
    show("test-progress", test.status !== "idle");
    ref("test-next").classList.remove("text-accent-300");
    ref("test-next").classList.add("text-neutral-400");

    const scored = parts.filter((p) => p.status === "done");
    const windows = parts.reduce((n, p) => n + (p.status === "failed" ? 0 : p.windows), 0);
    ref("test-bar").style.width = `${Math.min(100, (100 * t) / test.total_s).toFixed(1)}%`;
    ref("test-overall").textContent = `${clock(t)} / ${clock(test.total_s)} · ${windows} windows recorded`;

    if (!running) {
      const order = parts.map((p) => title(p.name)).join(" → ");
      const tag = { idle: "Optional", finished: "Finished", stopped: "Stopped" }[test.status];
      ref("test-tag").textContent = tag;
      ref("test-icon").className = `ph ${test.status === "stopped" ? "ph-warning text-warn"
        : test.status === "finished" ? "ph-check-circle text-accent" : "ph-play-circle text-accent"} text-[56px]`;
      if (test.status === "idle") {
        ref("test-title").textContent = "Test both models in one run";
        ref("test-instr").textContent = `One recording of the ${parts.length} situation`
          + `${parts.length === 1 ? "" : "s"} you recorded: a ${test.lead_in_s} s countdown to leave the room, `
          + `then 1 min each, back to back (${clock(test.total_s)} in total). Keep this page open: it shows `
          + `what to do and beeps at every change. The first ${test.settle_s} s after a change are not scored. `
          + "Neither model has seen this recording.";
        ref("test-next").textContent = `Order: ${order}`;
      } else {
        ref("test-title").textContent = test.status === "finished" ? "Test finished" : "Test stopped";
        const failed = parts.filter((p) => p.status === "failed").map((p) => title(p.name));
        ref("test-instr").textContent = (test.status === "stopped" ? `${test.error} ` : "")
          + `Scored: ${scored.length} of ${parts.length} parts; the comparison below uses them.`
          + (failed.length ? ` Not scored: ${failed.join(", ")} (see the left panel).` : "")
          + " Running the test again replaces this recording.";
        ref("test-next").textContent = "";
      }
    } else if (phase.index === -1) {
      const first = parts[0];
      ref("test-tag").textContent = "Countdown";
      ref("test-icon").className = "ph ph-timer text-[56px] text-accent";
      ref("test-title").textContent = "Get ready";
      ref("test-instr").textContent = first.count === 0
        ? "Everyone leaves the room now and stays out until the beep. Close the door if you can."
        : `Get into position: ${changeHint(null, first)}.`;
      ref("test-clock").textContent = clock(Math.ceil(phase.left));
      ref("test-next").textContent = `First: ${title(first.name)}`;
    } else if (phase.index >= parts.length) {
      ref("test-tag").textContent = "Finishing";
      ref("test-icon").className = "ph ph-hourglass text-[56px] text-accent";
      ref("test-title").textContent = "Finishing…";
      ref("test-instr").textContent = "The last part has ended; waiting for its final windows.";
      ref("test-clock").textContent = clock(0);
      ref("test-next").textContent = "";
    } else {
      const part = parts[phase.index];
      const next = parts[phase.index + 1] ?? null;
      ref("test-tag").textContent = phase.settling ? "Changing · not scored yet" : "Recording";
      ref("test-icon").className = `ph ${stepIcon(part)} text-[56px] text-accent`;
      ref("test-title").textContent = `${phase.index + 1}/${parts.length} · ${title(part.name)}`;
      ref("test-instr").textContent = testInstruction(part);
      ref("test-clock").textContent = clock(Math.ceil(phase.left));
      ref("test-next").textContent = next
        ? `Next in ${clock(Math.ceil(phase.left))}: ${title(next.name)}: ${changeHint(part, next)}.`
        : `Last part: the test ends in ${clock(Math.ceil(phase.left))}.`;
      if (next && phase.left <= CHANGE_SOON_S) {
        ref("test-next").classList.add("text-accent-300");
        ref("test-next").classList.remove("text-neutral-400");
      }
    }

    // Buttons: Run needs a running stream; Stop while it runs.
    const streamOk = streamStatus(state) === "ok";
    show("test-start", !running);
    show("test-stop", running);
    ref("test-start-label").textContent = test.status === "idle" ? "Run test" : "Run test again";
    ref("test-start").disabled = busy || !streamOk;
    ref("test-stop").disabled = busy;
    ref("test-blocked").textContent = running || streamOk ? ""
      : "The stream is not connected; the test can start once it is.";
  }

  /** Run (or rerun) the test; the AudioContext is made here because browsers only allow audio after a click. */
  function runTest() {
    if (!audio && typeof AudioContext !== "undefined") {
      try {
        audio = new AudioContext();
      } catch (error) {
        console.warn("dashboard: no audio for the test beeps", error);
      }
    }
    audio?.resume?.().catch(() => {});
    testStage = null;
    stepRequest(startTest, "test-error");
  }

  // ---- comparison ----

  /** Draw a comparison reply (or the error of its request) into the comparison panel. */
  function drawComparison(comparison, error) {
    const body = ref("compare-body");
    if (error) {
      ref("compare-size").textContent = "";
      ref("compare-empty").textContent = `Could not compare the models: ${error}`;
      body.replaceChildren();
      ref("compare-note").textContent = "";
      return;
    }
    ref("compare-size").textContent = `${comparison.windows} test windows`;
    if (comparison.windows === 0) {
      const running = store.get().calibration?.session?.test?.status === "running";
      ref("compare-empty").textContent = running ? "The scores appear here as each test part finishes."
        : "Run the test above to compare the two models on a recording neither of them was trained on.";
      body.replaceChildren();
      ref("compare-note").textContent = "";
      return;
    }
    ref("compare-empty").textContent = "";
    const grids = el("div", "flex flex-wrap gap-6");
    grids.append(...comparison.models.map(confusionGrid));
    const gridBox = el("div", "flex flex-col gap-3");
    gridBox.append(el("span", "text-xs text-neutral-500", "Count mistakes: how often each true number of people "
      + "was called 0, 1 or 2 (the diagonal is right)."), grids);
    body.replaceChildren(metricsTable(comparison.models), stepsTable(comparison), gridBox);
    ref("compare-note").textContent = comparisonNote(comparison);
  }

  /** Ask for a new comparison when the done test parts or the model in use change ("trained" stage only). */
  function updateComparison(state, session) {
    if (session?.stage !== "trained") {
      compareKey = null;
      return;
    }
    const done = session.tests.filter((s) => s.status === "done").map((s) => `${s.name}:${s.windows}`);
    const key = [session.started_at, state.model ? state.model.label : "", session.test?.status ?? "", ...done].join("|");
    if (key === compareKey) return;
    compareKey = key;
    const seq = ++compareSeq;
    ref("compare-size").textContent = "Scoring…";
    getComparison()
      .then(({ comparison }) => { if (seq === compareSeq) drawComparison(comparison, ""); })
      .catch((error) => { if (seq === compareSeq) drawComparison(null, errorText(error)); });
  }

  /** Draw everything from the store. */
  function render(state) {
    const cal = state.calibration;
    const session = cal?.session ?? null;
    const stage = session?.stage ?? null;          // "recording" | "training" | "trained" | "done" | null
    ref("loading").hidden = cal !== null;
    ref("setup").hidden = cal === null || session !== null;
    ref("session").hidden = stage !== "recording" && stage !== "trained";
    ref("step-ui").hidden = stage !== "recording";
    ref("test-ui").hidden = stage !== "trained";
    ref("test-intro").hidden = stage !== "trained";
    ref("compare").hidden = stage !== "trained";
    ref("training").hidden = stage !== "training";
    ref("done").hidden = stage !== "done";
    ref("cancel-box").hidden = stage !== "recording";
    ref("choice-box").hidden = stage !== "trained";
    ref("cancel").disabled = busy;
    if (cal && cal.recipe !== shownRecipe) {
      shownRecipe = cal.recipe;
      const steps = cal.recipe.steps;
      ref("steps").replaceChildren(...steps.map(stepRow));
      ref("intro").textContent = `${steps.length} short recordings teach the model this room. `
        + "The current model keeps running until you choose to use the new one.";
    }
    if (cal) {
      const steps = cal.recipe.steps;
      ref("recipe-kicker").textContent = stage === "trained" ? "TEST · OPTIONAL" : "RECIPE";
      ref("total").textContent = !steps.length ? ""
        : stage === "trained" && session.test ? `${clock(session.test.total_s)} of test recording in total`
          : `${duration(cal.recipe.record_s)} of recording in total`;
    }
    if (session === null) {
      sessionKey = null;
      viewed = null;
      endCountdown();
    } else {
      const key = `${session.started_at}:${stage === "trained" ? "tests" : "clips"}`;
      if (key !== sessionKey) {                          // a new (or reloaded) session, or the test begins
        sessionKey = key;
        viewed = firstOpenStep(session);
        endCountdown();
        testStage = null;
        showError("step-error", "");
        showError("test-error", "");
        showError("decide-error", "");
      }
      const recording = session.steps.find((s) => s.status === "recording");
      if (recording) viewed = recording.name;            // e.g. started from another tab
      if (countdown && streamStatus(state) !== "ok") {
        endCountdown();
        showError("step-error", "The stream was lost during the countdown. Start the step again.");
      }
      if (stage === "recording") renderStep(state, session);
      if (stage === "trained" && session.test) renderTest(state, session);
      renderFinish(state, session);
      renderChoice(state, session);
    }
    syncTestTimer(stage === "trained" && session.test?.status === "running");
    updateComparison(state, session);
    if (cal) renderRows(state, session);
    updateForm();
  }

  // ---- events ----

  placeInput.addEventListener("input", () => {
    askedFor = null;                    // a new name needs a new existence check
    showError("error", "");
    updateForm();
  });
  emptyBox.addEventListener("change", updateForm);
  ref("begin").addEventListener("click", () => begin(false));
  ref("overwrite").addEventListener("click", () => begin(true));
  ref("rename").addEventListener("click", () => {
    askedFor = null;
    placeInput.value = "";
    updateForm();
    placeInput.focus();
  });
  ref("cancel").addEventListener("click", async () => {
    endCountdown();
    busy = true;
    render(store.get());
    try {
      await cancelCalibration();
      setSession(null);
      showError("error", "");
    } catch (error) {
      showError("step-error", errorText(error));
    } finally {
      busy = false;
      render(store.get());
    }
  });

  ref("finish").addEventListener("click", () => stepRequest(finishCalibration));
  ref("use").addEventListener("click", () => stepRequest(useTrainedModel, "decide-error"));
  ref("keep").addEventListener("click", () => stepRequest(keepCurrentModel, "decide-error"));
  ref("to-live").addEventListener("click", async () => {
    try {
      await cancelCalibration();                          // closes the finished session
      setSession(null);
    } catch (error) {
      console.warn("dashboard: could not close the calibration", error);
    }
    store.set({ view: "live" });
  });

  ref("steps").addEventListener("click", (event) => {
    const row = event.target.closest("[data-step]");
    if (!row || row.disabled) return;
    viewed = row.dataset.step;
    showError("step-error", "");
    render(store.get());
  });
  ref("start-step").addEventListener("click", () => beginCountdown(viewed));
  ref("stop-step").addEventListener("click", () => {
    if (countdown) {                                     // not started on the server yet
      endCountdown();
      render(store.get());
    } else {
      stepRequest(stopStep);
    }
  });
  ref("skip-step").addEventListener("click", () => stepRequest(() => skipStep(viewed)));
  ref("test-start").addEventListener("click", runTest);
  ref("test-stop").addEventListener("click", () => stepRequest(stopTest, "test-error"));
  ref("next-step").addEventListener("click", () => {
    const steps = store.get().calibration.session.steps;
    const index = steps.findIndex((s) => s.name === viewed);
    viewed = steps[Math.min(index + 1, steps.length - 1)].name;
    showError("step-error", "");
    render(store.get());
  });

  store.subscribe(render);
}
