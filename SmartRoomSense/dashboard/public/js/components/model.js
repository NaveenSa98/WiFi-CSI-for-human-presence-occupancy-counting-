// Model card: which model folder is in use, when it was made, and facts from its config.
// Text is always set with textContent: place names come from user input (calibration).

const TEMPLATE = `
  <section class="card flex flex-col gap-3 p-6">
    <span class="kicker">MODEL IN USE</span>
    <span data-ref="label" class="text-base">–</span>
    <span data-ref="sub" class="text-xs text-neutral-400"></span>
    <dl data-ref="details" class="mt-1 grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-xs"></dl>
  </section>`;

/** Replace the <dl> rows with the [name, value] pairs. */
function renderDetails(dl, details) {
  const rows = details.flatMap(([name, value]) => {
    const dt = document.createElement("dt");
    dt.className = "text-neutral-500";
    dt.textContent = name;
    const dd = document.createElement("dd");
    dd.className = "text-neutral-300";
    dd.textContent = value;
    return [dt, dd];
  });
  dl.replaceChildren(...rows);
}

/** Where the models run, per live mode (no row without a mode). */
const RUNS_ON = { board: "ESP32-S3 board", pc: "This PC" };

/** Render the model card into `root` (appended) and keep it in sync with state.model and state.mode. */
export function mountModel(root, store) {
  root.insertAdjacentHTML("beforeend", TEMPLATE);
  const card = root.lastElementChild;
  const ref = (name) => card.querySelector(`[data-ref="${name}"]`);
  let shown = null;                                    // {model, mode} currently drawn

  store.subscribe(({ model, mode }) => {
    if (shown && shown.model === model && shown.mode === mode) return;
    shown = { model, mode };
    ref("label").textContent = model ? model.label : "–";
    ref("sub").textContent = model ? model.sub : "";
    const details = model ? [...model.details] : [];
    if (model && RUNS_ON[mode]) details.push(["Runs on", RUNS_ON[mode]]);
    renderDetails(ref("details"), details);
  });
}
