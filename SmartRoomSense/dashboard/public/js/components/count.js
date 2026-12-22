// People count card: the count (pops when it changes), a live room scene, probability bars and stats.
//
// Room scene: the router (left) and the ESP32 (right) with the WiFi link between them. Detected
// people appear as badges on the link, and the link ripples: the wave grows with the count and with
// P(occupied), the way people disturb the channel the ESP32 measures. A dot travels along the link
// while packets are arriving. A stale result freezes the scene.
//
// Which count: in board mode the number, the scene and the stats show the board's majority-vote count
// (window message "count_vote" / "vote_stats", the same count as the device card), so the card does
// not flicker with single windows. The probability bars and the confidence always describe the latest
// window (their dot marks that window's count). PC mode has no vote: everything is per window.
import { isStale } from "../status.js";

const STALE_WINDOW_S = 6;                        // as the presence card
const LABELS = ["0 people", "1 person", "2 people"];

// Scene geometry (SVG units = CSS px; the scene is 260 x 120).
const W = 260;
const LINK_Y = 60;
const LINK_X0 = 44;
const LINK_X1 = 216;
const WAVE_CYCLES = 3;
const WAVE_SPEED = 3.2;                          // rad / s
const EASE_PER_S = 3;                            // how fast the wave height follows its target
const DOT_PERIOD_S = 1.4;                        // one "packet" crossing the link
const SPOTS = {                                  // badge centres (% of the scene) per count
  1: [[50, 50]],
  2: [[36, 40], [64, 60]],
};

const TEMPLATE = `
  <section class="card col-span-full flex flex-wrap items-center gap-8 p-6">
    <div class="flex flex-col gap-2">
      <div class="flex items-center gap-2">
        <span class="kicker">PEOPLE COUNT</span>
        <span data-ref="stale" class="tag tag-outline" hidden>Stale</span>
      </div>
      <span data-ref="basis" class="text-[11px] text-neutral-500" hidden>Vote of recent windows (as the device)</span>
      <div class="flex flex-wrap items-center gap-6">
        <div class="flex h-[64px] min-w-[56px] items-center">
          <span data-ref="num" class="count-num tabular-nums">–</span>
        </div>
        <div data-ref="scene" class="relative h-[120px] w-[260px] flex-none"
             title="WiFi link from the router to the ESP32: it ripples when people disturb the signal">
          <svg viewBox="0 0 ${W} 120" class="absolute inset-0 size-full" aria-hidden="true">
            <rect x="2" y="2" width="${W - 4}" height="116" rx="12" fill="none" stroke="var(--color-neutral-800)"></rect>
            <path data-ref="wave" fill="none" stroke-width="2" stroke-linecap="round"></path>
            <circle data-ref="dot" r="2.6" fill="var(--color-accent-300)" opacity="0"></circle>
          </svg>
          <div class="absolute top-1/2 left-[8%] flex -translate-1/2 flex-col items-center text-neutral-500">
            <i class="ph ph-wifi-high text-[20px]"></i><span class="text-[9px] leading-none">router</span>
          </div>
          <div class="absolute top-1/2 left-[92%] flex -translate-1/2 flex-col items-center text-neutral-500">
            <i class="ph ph-cpu text-[20px]"></i><span class="text-[9px] leading-none">ESP32</span>
          </div>
          <div class="scene-person" data-ref="p0"><i class="ph-fill ph-person"></i></div>
          <div class="scene-person" data-ref="p1"><i class="ph-fill ph-person"></i></div>
        </div>
      </div>
    </div>
    <div class="flex min-w-[260px] grow flex-col gap-3">
      <span data-ref="barsTitle" class="kicker">COUNT PROBABILITY</span>
      <div data-ref="bars" class="flex flex-col gap-3"
           title="The filled bar is the highest probability; the dot marks the model's decision. Near the presence threshold these can differ.">
        ${LABELS.map((label, i) => `
          <div class="group flex items-center gap-4 text-xs" data-bar="${i}">
            <span class="flex w-[64px] items-center gap-1.5 text-neutral-400 group-data-[top]:text-text">
              <span class="size-[5px] flex-none rounded-full bg-accent opacity-0 group-data-[decision]:opacity-100" aria-hidden="true"></span>
              ${label}
            </span>
            <div class="prob-bar grow"><div style="width: 0%"></div></div>
            <span data-ref="v" class="w-[44px] text-right tabular-nums text-neutral-400 group-data-[top]:text-text">–</span>
          </div>`).join("")}
      </div>
    </div>
    <dl class="grid grid-cols-[repeat(2,minmax(110px,1fr))] gap-x-8 gap-y-4">
      ${["confidence", "same", "changes", "peak"].map((key) => `
        <div class="flex flex-col-reverse">
          <dt data-stat-label="${key}" class="text-[11px] text-neutral-500"></dt>
          <dd data-stat="${key}" class="text-xl font-medium tabular-nums">–</dd>
        </div>`).join("")}
    </dl>
  </section>`;

/** "45 s", "3 min 05 s" */
function duration(seconds) {
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}

/** Span label for changes / peak: "last 45 s" until 10 minutes are covered, then "last 10 min". */
function spanText(spanS) {
  return spanS < 60 ? `last ${Math.round(spanS)} s` : `last ${Math.round(spanS / 60)} min`;
}

/** The animated link + person badges. Draws with requestAnimationFrame while something moves. */
class RoomScene {
  constructor(ref) {
    this.wave = ref("wave");
    this.dot = ref("dot");
    this.people = [ref("p0"), ref("p1")];
    this.reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.height = 0;           // current wave height (px)
    this.target = 0;           // wave height to ease to
    this.phase = 0;
    this.frozen = true;        // stale or waiting: no motion
    this.occupied = false;
    this.frame = null;
    this.lastT = null;
    this.draw(0);
  }

  /** New result: count 0..2, p_occupied, and whether it is stale (or null = waiting for data). */
  update(count, pOccupied, stale) {
    this.frozen = stale;
    this.occupied = count > 0;
    this.target = count === 0 ? 0 : (count === 1 ? 6 : 11) + 4 * pOccupied;
    const spots = SPOTS[count] ?? [];
    this.people.forEach((el, i) => {
      el.toggleAttribute("data-on", i < spots.length);
      el.toggleAttribute("data-frozen", stale);
      if (i < spots.length) {
        el.style.left = `${spots[i][0]}%`;
        el.style.top = `${spots[i][1]}%`;
      }
    });
    this.wave.style.stroke = this.occupied ? "var(--color-accent)" : "var(--color-neutral-600)";
    this.wave.style.opacity = stale ? "0.45" : "1";
    if (this.reduced) {                          // no animation: jump to the final shape
      this.height = this.target;
      this.draw(0);
    } else if (this.frame === null) {
      this.lastT = null;
      this.frame = requestAnimationFrame((t) => this.step(t));
    }
  }

  step(t) {
    const dt = this.lastT === null ? 0 : Math.min(0.1, (t - this.lastT) / 1000);
    this.lastT = t;
    this.height += (this.target - this.height) * Math.min(1, dt * EASE_PER_S);
    if (!this.frozen) this.phase += dt * WAVE_SPEED;
    this.draw(t / 1000);
    const settled = Math.abs(this.target - this.height) < 0.05;
    this.frame = this.frozen && settled ? null : requestAnimationFrame((next) => this.step(next));
  }

  /** Wave y at fraction u (0..1) along the link: zero at both ends (the antennas). */
  y(u) {
    return LINK_Y + this.height * Math.sin(Math.PI * u) * Math.sin(2 * Math.PI * WAVE_CYCLES * u - this.phase);
  }

  draw(seconds) {
    const n = 48;
    let d = "";
    for (let i = 0; i <= n; i++) {
      const u = i / n;
      d += `${i ? "L" : "M"}${(LINK_X0 + u * (LINK_X1 - LINK_X0)).toFixed(1)},${this.y(u).toFixed(1)} `;
    }
    this.wave.setAttribute("d", d);
    if (this.frozen || this.reduced) {
      this.dot.setAttribute("opacity", "0");
      return;
    }
    const u = (seconds / DOT_PERIOD_S) % 1;
    this.dot.setAttribute("cx", (LINK_X0 + u * (LINK_X1 - LINK_X0)).toFixed(1));
    this.dot.setAttribute("cy", this.y(u).toFixed(1));
    this.dot.setAttribute("opacity", Math.sin(Math.PI * u).toFixed(2));    // fades in and out at the ends
  }
}

/**
 * The count the card shows for a window message, with its statistics: the board's vote
 * (count_vote + vote_stats, board mode) when the message has it, else the window's own count + stats.
 * Returns {count, stats, voted}.
 */
export function displayedCount(last) {
  if (typeof last.count_vote === "number" && last.vote_stats) {
    return { count: last.count_vote, stats: last.vote_stats, voted: true };
  }
  return { count: last.count, stats: last.stats, voted: false };
}

/** Render the people count card into `root` (appended) and keep it in sync with state.last. */
export function mountCount(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);
  const scene = new RoomScene(ref);
  const num = ref("num");
  const bars = [...card.querySelectorAll("[data-bar]")];
  const stat = (key) => card.querySelector(`[data-stat="${key}"]`);
  const statLabel = (key) => card.querySelector(`[data-stat-label="${key}"]`);
  let shownCount = null;
  let shownKey = "";

  statLabel("confidence").textContent = "Confidence";
  statLabel("same").textContent = "Same count for";

  store.subscribe((state) => {
    const { last } = state;
    const stale = last === null || isStale(state, STALE_WINDOW_S);
    card.toggleAttribute("data-stale", stale);
    ref("stale").hidden = !stale;
    const key = `${last ? last.ts : "none"}|${stale}`;
    if (key === shownKey) return;                // nothing new for this card
    shownKey = key;

    if (!last) {
      num.textContent = "–";
      num.removeAttribute("data-occupied");
      bars.forEach((bar) => {
        bar.removeAttribute("data-top");
        bar.removeAttribute("data-decision");
        bar.querySelector(".prob-bar > div").style.width = "0%";
        bar.querySelector("[data-ref=v]").textContent = "–";
      });
      ["confidence", "same", "changes", "peak"].forEach((k) => { stat(k).textContent = "–"; });
      statLabel("changes").textContent = "Changes";
      statLabel("peak").textContent = "Peak";
      scene.update(0, 0, true);
      shownCount = null;
      return;
    }

    const { count_probs: probs } = last;
    const windowCount = last.count;              // this window's count: the bars' dot and the confidence
    const { count, stats, voted } = displayedCount(last);
    ref("basis").hidden = !voted;
    ref("barsTitle").textContent = voted ? "COUNT PROBABILITY · LATEST WINDOW" : "COUNT PROBABILITY";
    statLabel("confidence").textContent = voted ? "Window confidence" : "Confidence";
    if (count !== shownCount) {                  // pop the number on a change
      num.textContent = String(count);
      num.classList.remove("pop");
      void num.offsetWidth;                      // restart the CSS animation
      num.classList.add("pop");
      shownCount = count;
    }
    num.toggleAttribute("data-occupied", count > 0);
    // The filled/highlighted bar is the largest probability, which is usually but not always the
    // model's decision for this window (`windowCount`): near the presence threshold the two can differ
    // (see history.count_probabilities). The dot marks the decision regardless of which bar is tallest.
    const topIdx = probs.indexOf(Math.max(...probs));
    bars.forEach((bar, i) => {
      bar.toggleAttribute("data-top", i === topIdx);
      bar.toggleAttribute("data-decision", i === windowCount);
      bar.querySelector(".prob-bar > div").style.width = `${(probs[i] * 100).toFixed(0)}%`;
      bar.querySelector("[data-ref=v]").textContent = `${(probs[i] * 100).toFixed(1)}%`;
    });
    stat("confidence").textContent = `${Math.round(probs[windowCount] * 100)}%`;
    stat("same").textContent = duration(stats.same_count_s);
    stat("changes").textContent = String(stats.changes);
    stat("peak").textContent = String(stats.peak);
    statLabel("changes").textContent = `Changes · ${spanText(stats.span_s)}`;
    statLabel("peak").textContent = `Peak · ${spanText(stats.span_s)}`;
    scene.update(count, last.p_occupied, stale);
  });
}
