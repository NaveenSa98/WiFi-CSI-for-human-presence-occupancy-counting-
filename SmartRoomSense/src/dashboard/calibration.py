"""Calibration session of the dashboard: the recipe, the place name and the one session in progress.

Setup (7a): the page shows the recipe steps, the user names the place and confirms the room can be
kept empty, and ``start`` opens a session with a fresh ``ClipRecorder``.

Recording (7b): the user records the steps one at a time. ``start_step`` begins a step at the
current stream time; the engine hands every window to ``on_window`` and the recorder keeps those
that lie fully inside the step. A step ends as:
    done     a window reached the end of the step and enough windows were kept
    failed   too few windows (stream gaps), the stream restarted, or it was lost (``check_stream``);
             what the step recorded is discarded, the user redoes or skips it
    skipped  the user skipped it (not allowed for the empty-room step: it is also the baseline)
Stopping a step while it records discards it and makes it pending again. Every change is
published as {"type": "calibration", "session": ...} so all open pages follow it.

Training (7c, 8a): when every step is done or skipped and at least one done step has people,
``finish`` trains the adapted models in a background thread (Room A windows + the clips, see
src/realtime/calibration.py) and saves them in the staging folder ``places_dir/.<place>.new``.
Skipped counts (e.g. no 2 people) still come from the Room A windows, only not adapted to this place.
The new model is loaded there but NOT put in use: the live engine keeps the current model.

Test (8c): after training the user may run the held-out test once: one scripted recording of the
situations recorded for training (HELD_OUT_STEP_S each, back to back, after a LEAD_IN_S countdown).
The page tells the user when to change; the first SETTLE_S of each part are not scored. A part ends
"done" (enough windows) or "failed" (stream gaps); a stopped run (by the user, a stream restart or loss)
keeps its done parts. The raw windows go to a separate ``HeldOutRecorder`` and are never used for
training or the baseline (8b: ``test_material`` hands them to src/dashboard/compare.py).

Choice (8a): then the user chooses:
    use   the staging folder becomes ``places_dir/<place>`` (an old model of the place is replaced
          only now, and only by a complete one) and the new model is put in use
    keep  the staging folder is deleted; nothing changes
Session stages: "recording" -> "training" -> "trained" -> "done" (a training error goes back to
"recording"; ``outcome`` says "used" or "kept").

Place names become folder names under ``models/places``, so they are restricted to lowercase
letters, digits, ``_`` and ``-`` (lowercase only: Windows folder names ignore case, so "Kitchen"
and "kitchen" would be the same folder).
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.realtime.calibration import (MIN_BASELINE_WINDOWS, MIN_STEP_WINDOWS, MODEL_CONFIG_FILE,
                                      CalibrationClips, CalibrationError, ClipRecorder, ClipStep,
                                      HeldOutRecorder, Recipe, load_recipe, save_adapted_model)
from src.realtime.stream import FS_OUT, STEP_SAMPLES, WINDOW_SAMPLES, Window

log = logging.getLogger(__name__)

PLACE_NAME_MAX = 40
PLACE_NAME_RE = re.compile(rf"[a-z0-9][a-z0-9_-]{{0,{PLACE_NAME_MAX - 1}}}")
PLACE_NAME_RULE = (f"Use 1-{PLACE_NAME_MAX} lowercase letters, digits, '_' or '-', "
                   "starting with a letter or digit.")

WINDOW_SPAN_S = (WINDOW_SAMPLES - 1) / FS_OUT     # first to last sample of a window: 4.95 s
HOP_S = STEP_SAMPLES / FS_OUT                     # a new window every 2.5 s
HELD_OUT_STEP_S = 60.0                            # a test part lasts at most 1 min
LEAD_IN_S = 10.0                                  # test countdown: everyone leaves the room for the first part
SETTLE_S = 10.0                                   # start of each test part that is not scored (people moving)

Message = dict[str, Any]

# load_candidate(staging folder, final folder) -> (loaded model, how the page names it at the final folder)
CandidateLoader = Callable[[Path, Path], tuple[Any, dict[str, Any]]]
# put_in_use(loaded model, final folder) -> how the page names the model now in use
ModelSwitch = Callable[[Any, Path], dict[str, Any]]


class Refused(Exception):
    """A calibration request cannot be done. ``code`` tells the page why:

    "name"     the place name breaks PLACE_NAME_RULE
    "empty"    the user did not confirm the room can be kept empty
    "exists"   a model for this place is already saved and overwrite was not asked for
    "active"   another session is already in progress
    "recipe"   the calibration recipe could not be loaded
    "source"   the dashboard has no packet source to record from (raised by app.py)
    "session"  no session is in progress
    "step"     no such step
    "busy"     a step or the test is recording (stop it first)
    "idle"     no step / no test is recording
    "stream"   the stream is not running, so a step or the test cannot start
    "baseline" the empty-room step cannot be skipped
    "finish"   the clips are not ready for training (the message says what is missing)
    "training" no step can change now (training is running, the model is trained, or the session is done)
    "stage"    the test, use and keep are only possible once the model is trained and not yet chosen
    "use"      the trained model could not be moved into place or put in use (a server-side failure)
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def place_name_error(name: str) -> str | None:
    """Why ``name`` cannot be a place name, or None if it can."""
    if PLACE_NAME_RE.fullmatch(name) is None:
        return PLACE_NAME_RULE
    return None


def expected_windows(seconds: float) -> int:
    """Windows that usually fit fully inside a span of ``seconds`` (22 for 60 s, 46 for 120 s).

    Starts lie on a 2.5 s grid and must be in [start, start + seconds - 4.95), so the true number
    is this or one more, depending on where the grid falls; stream gaps make it fewer.
    """
    return max(0, round((seconds - WINDOW_SPAN_S) / HOP_S))


def min_windows(step: ClipStep) -> int:
    """Fewest kept windows for a usable step: the baseline step must also build the baseline."""
    return max(MIN_STEP_WINDOWS, MIN_BASELINE_WINDOWS) if step.also_baseline else MIN_STEP_WINDOWS


def held_out_steps(steps: tuple[ClipStep, ...]) -> tuple[ClipStep, ...]:
    """Test parts: the given situations, at most HELD_OUT_STEP_S each, none of them a baseline."""
    return tuple(ClipStep(name=s.name, count=s.count, seconds=min(s.seconds, HELD_OUT_STEP_S))
                 for s in steps)


@dataclass
class StepState:
    """Where one training step or test part stands.

    status:     "pending" | "recording" | "done" | "failed" | "skipped" (training steps only)
    windows:    windows kept (0 once discarded).
    elapsed_s:  stream seconds of the step covered so far (0 .. step seconds).
    error:      why the step failed, else None.
    generation: stream generation the recording started in (training steps; window times belong to it).
    start_s:    stream time the recording started at (training steps).
    """

    status: str = "pending"
    windows: int = 0
    elapsed_s: float = 0.0
    error: str | None = None
    generation: int = -1
    start_s: float = 0.0


@dataclass
class TestRun:
    """The scripted held-out test.

    status:     "idle" (never run) | "running" | "finished" (the script ended) | "stopped" (see error).
    generation: stream generation the run started in.
    pressed_s:  stream time the run was started (the LEAD_IN_S countdown begins here).
    elapsed_s:  stream seconds since then, countdown included (0 .. LEAD_IN_S + script length).
    error:      why the run stopped early, else None.
    """

    status: str = "idle"
    generation: int = -1
    pressed_s: float = 0.0
    elapsed_s: float = 0.0
    error: str | None = None


@dataclass
class Session:
    """One calibration in progress.

    place:      folder name under the places directory.
    overwrite:  the user agreed to replace a saved model of this place (done only on "use").
    started_at: wall-clock start, ms since the epoch.
    recorder:   collects the training clip windows of the recipe steps.
    steps:      state of each recipe step, in recipe order.
    tester:     the held-out test script, made when training succeeds (the situations recorded for
                training); its windows are never used for training or the baseline.
    tests:      state of each test part, in script order.
    test_run:   the scripted test run.
    stage:      "recording" (clip steps can change) | "training" | "trained" (the test can run, the user
                chooses) | "done".
    train_error: why the last training failed, else None.
    candidate:  the trained model as the page names it at its final folder, once trained.
    candidate_dir: folder holding the trained model (staging; the final folder once moved there).
    candidate_model: the trained model, loaded (dropped when the session is done).
    outcome:    "used" | "kept" once done, else None.
    result:     the model in use as the page shows it (app.ModelInfo as a dict) after "use".
    """

    place: str
    overwrite: bool
    started_at: int
    recorder: ClipRecorder
    steps: dict[str, StepState] = field(default_factory=dict)
    tester: HeldOutRecorder | None = None
    tests: dict[str, StepState] = field(default_factory=dict)
    test_run: TestRun = field(default_factory=TestRun)
    stage: str = "recording"
    train_error: str | None = None
    candidate: dict[str, Any] | None = None
    candidate_dir: Path | None = None
    candidate_model: Any = None
    outcome: str | None = None
    result: dict[str, Any] | None = None

    def recording(self) -> str | None:
        """Name of the training step being recorded, or None."""
        if self.stage != "recording":
            return None
        return next((name for name, s in self.steps.items() if s.status == "recording"), None)

    def testing(self) -> bool:
        """True while the scripted test runs."""
        return self.stage == "trained" and self.test_run.status == "running"

    def finish_problem(self) -> str | None:
        """Why the clips cannot be trained now, or None if they can (no side effects)."""
        if self.stage == "training":
            return "Training is running."
        if self.stage == "trained":
            return "The model is trained; test it or choose whether to use it."
        if self.stage == "done":
            return "This calibration is finished."
        busy = self.recording()
        if busy is not None:
            return f"Wait for '{busy}' to finish."
        open_steps = [name for name, s in self.steps.items() if s.status not in ("done", "skipped")]
        if open_steps:
            return "Record or skip: " + ", ".join(open_steps) + "."
        if not any(s.status == "done" and self.recorder.steps[name].count > 0 for name, s in self.steps.items()):
            return "Record at least one step with people."
        return None

    def decide_problem(self) -> str | None:
        """Why the user cannot choose to use or keep a model now, or None if they can."""
        if self.stage != "trained":
            return "There is no trained model waiting for a choice."
        if self.testing():
            return "The test is running; wait for it to end or stop it."
        return None

    def to_json(self) -> dict[str, Any]:
        """What the page needs to show the session."""
        problem = self.finish_problem()
        decide = self.decide_problem()
        return {"place": self.place, "overwrite": self.overwrite, "started_at": self.started_at,
                "steps": self._steps_json(), "test": self._test_json(), "tests": self._tests_json(),
                "stage": self.stage, "finish": {"ok": problem is None, "problem": problem},
                "decide": {"ok": decide is None, "problem": decide}, "train_error": self.train_error,
                "candidate": self.candidate, "outcome": self.outcome, "result": self.result}

    def _steps_json(self) -> list[dict[str, Any]]:
        """Training steps as the page shows them."""
        steps = []
        for name, state in self.steps.items():
            step = self.recorder.steps[name]
            steps.append({"name": name, "count": step.count, "baseline": step.also_baseline,
                          "status": state.status, "windows": state.windows,
                          "expected": expected_windows(step.seconds), "min_windows": min_windows(step),
                          "elapsed_s": round(state.elapsed_s, 2), "seconds": step.seconds, "error": state.error})
        return steps

    def _tests_json(self) -> list[dict[str, Any]]:
        """Test parts as the page shows them; ``at_s`` / ``scored_from_s`` count from pressing Run test."""
        if self.tester is None:
            return []
        parts = []
        for part in self.tester.parts:
            state, step = self.tests[part.step.name], part.step
            parts.append({"name": step.name, "count": step.count, "status": state.status,
                          "windows": state.windows, "expected": expected_windows(step.seconds - self.tester.settle_s),
                          "min_windows": MIN_STEP_WINDOWS, "elapsed_s": round(state.elapsed_s, 2),
                          "seconds": step.seconds, "at_s": LEAD_IN_S + part.start_s,
                          "scored_from_s": LEAD_IN_S + part.scored_from_s, "error": state.error})
        return parts

    def _test_json(self) -> dict[str, Any] | None:
        """The test run as the page shows it (None until the model is trained)."""
        if self.tester is None:
            return None
        run = self.test_run
        return {"status": run.status, "elapsed_s": round(run.elapsed_s, 2), "total_s": LEAD_IN_S + self.tester.total_s,
                "lead_in_s": LEAD_IN_S, "settle_s": self.tester.settle_s, "error": run.error}


class CalibrationManager:
    """Holds the recipe and at most one calibration session. Safe to call from several threads
    (the engine thread calls ``on_window``, the server calls the rest).

    The recipe is loaded once; if it is broken, the live dashboard still works and every start is
    refused with the loading error. ``publish`` gets a calibration message after every change.
    """

    def __init__(self, recipe_dir: Path, places_dir: Path,
                 clock: Callable[[], float] = time.time,
                 publish: Callable[[Message], None] | None = None) -> None:
        self.places_dir = Path(places_dir)
        self._clock = clock
        self._publish = publish
        self._lock = threading.Lock()
        self._session: Session | None = None
        self._trainer: threading.Thread | None = None
        self.recipe: Recipe | None = None
        self.recipe_error: str | None = None
        try:
            self.recipe = load_recipe(recipe_dir)
        except CalibrationError as exc:
            self.recipe_error = str(exc)

    # ---- recipe and places ----

    def recipe_json(self) -> dict[str, Any]:
        """Recipe steps for the page: name, people count, seconds, and whether it is the baseline."""
        if self.recipe is None:
            return {"error": self.recipe_error, "steps": [], "record_s": 0.0}
        steps = [{"name": s.name, "count": s.count, "seconds": s.seconds, "baseline": s.also_baseline}
                 for s in self.recipe.steps]
        return {"error": None, "steps": steps, "record_s": sum(s.seconds for s in self.recipe.steps)}

    def place_dir(self, place: str) -> Path:
        """Folder of a place's adapted model (``place`` must already be a valid name)."""
        return self.places_dir / place

    def staging_dir(self, place: str) -> Path:
        """Folder a trained model waits in until the user chooses (a leading "." is never a place name)."""
        return self.places_dir / f".{place}.new"

    def place_exists(self, place: str) -> bool:
        """True if a model is saved for this place (the same check save_adapted_model makes)."""
        return (self.place_dir(place) / MODEL_CONFIG_FILE).is_file()

    # ---- session ----

    @property
    def session(self) -> Session | None:
        """The session in progress, or None."""
        with self._lock:
            return self._session

    def session_json(self) -> dict[str, Any] | None:
        """The session in progress for the page (a consistent snapshot), or None."""
        with self._lock:
            return self._session.to_json() if self._session is not None else None

    def start(self, place: str, room_empty: bool, overwrite: bool = False) -> dict[str, Any]:
        """Open a session for ``place`` and return it as JSON; raises Refused if it cannot start."""
        if self.recipe is None:
            raise Refused("recipe", f"Calibration recipe unavailable: {self.recipe_error}")
        error = place_name_error(place)
        if error is not None:
            raise Refused("name", error)
        if not room_empty:
            raise Refused("empty", "Confirm the room can be kept empty: the first step records the empty room.")
        with self._lock:
            if self._session is not None:
                raise Refused("active", f"A calibration for '{self._session.place}' is already "
                                        "in progress. Cancel it first.")
            if self.place_exists(place) and not overwrite:
                raise Refused("exists", f"A model for '{place}' is already saved. "
                                        "Overwrite it, or choose another name.")
            self._session = Session(place=place, overwrite=overwrite,
                                    started_at=int(self._clock() * 1000),
                                    recorder=ClipRecorder(self.recipe.steps),
                                    steps={s.name: StepState() for s in self.recipe.steps})
            snapshot = self._session.to_json()
            self._send(snapshot)
        return snapshot

    def cancel(self) -> bool:
        """Drop the session: nothing is saved, and a trained model waiting for a choice is deleted
        (after "done" it only closes the finished session).

        Returns False if there was none; refused while training runs (it cannot be interrupted).
        """
        with self._lock:
            session = self._session
            if session is not None and session.stage == "training":
                raise Refused("training", "Training is running; wait until it ends.")
            if session is not None and session.stage == "trained":
                self._discard_candidate(session)
            self._session = None
            if session is not None:
                self._send(None)
        return session is not None

    # ---- training steps (stage "recording") ----

    def start_step(self, name: str, position: tuple[int, float] | None, stream_ok: bool) -> dict[str, Any]:
        """Start (or redo) step ``name`` at the stream ``position`` (generation, stream time).

        Refused unless the session records clips now, no step is recording, and the stream is running.
        """
        with self._lock:
            session = self._need_clips()
            state = self._need_step(session, name)
            busy = session.recording()
            if busy is not None:
                raise Refused("busy", f"'{busy}' is recording; stop it first.")
            if not stream_ok or position is None:
                raise Refused("stream", "The stream is not running; wait until it is connected.")
            generation, start_s = position
            session.recorder.start_step(name, start_s)             # a redo drops the earlier windows
            state.status, state.windows, state.elapsed_s, state.error = "recording", 0, 0.0, None
            state.generation, state.start_s = generation, start_s
            snapshot = session.to_json()
            self._send(snapshot)
        return snapshot

    def stop_step(self) -> dict[str, Any]:
        """Stop the step being recorded; what it recorded is discarded and it is pending again."""
        with self._lock:
            session = self._need_clips()
            name = session.recording()
            if name is None:
                raise Refused("idle", "No step is recording.")
            session.recorder.discard_step(name)
            session.steps[name] = StepState()
            snapshot = session.to_json()
            self._send(snapshot)
        return snapshot

    def skip_step(self, name: str) -> dict[str, Any]:
        """Skip step ``name`` (discarding anything it recorded); the empty-room clip cannot be skipped."""
        with self._lock:
            session = self._need_clips()
            state = self._need_step(session, name)
            if session.recorder.steps[name].also_baseline:
                raise Refused("baseline", "The empty-room step is also the baseline; it cannot be skipped.")
            if state.status == "recording":
                raise Refused("busy", f"'{name}' is recording; stop it first.")
            session.recorder.discard_step(name)
            session.steps[name] = StepState(status="skipped")
            snapshot = session.to_json()
            self._send(snapshot)
        return snapshot

    # ---- the scripted held-out test (stage "trained") ----

    def start_test(self, position: tuple[int, float] | None, stream_ok: bool) -> dict[str, Any]:
        """Run (or rerun) the test script from the stream ``position``: LEAD_IN_S of countdown, then the parts.

        A rerun drops every test window recorded before. Refused unless the model is trained and not yet
        chosen, the test is not already running, and the stream is running.
        """
        with self._lock:
            session = self._need_session()
            if session.stage != "trained" or session.tester is None:
                raise Refused("stage", "The test runs once the model is trained, before you choose.")
            if session.testing():
                raise Refused("busy", "The test is already running.")
            if not stream_ok or position is None:
                raise Refused("stream", "The stream is not running; wait until it is connected.")
            generation, pressed_s = position
            session.tester.start(pressed_s + LEAD_IN_S)
            session.tests = {name: StepState() for name in session.tests}
            session.test_run = TestRun(status="running", generation=generation, pressed_s=pressed_s)
            snapshot = session.to_json()
            self._send(snapshot)
        return snapshot

    def stop_test(self) -> dict[str, Any]:
        """Stop the running test; the parts already done are kept, the part in progress is dropped."""
        with self._lock:
            session = self._need_session()
            if not session.testing():
                raise Refused("idle", "The test is not running.")
            self._end_test(session, "You stopped the test.")
            snapshot = session.to_json()
            self._send(snapshot)
        return snapshot

    # ---- windows and stream health (engine and health threads) ----

    def on_window(self, window: Window, generation: int) -> None:
        """Engine thread: hand a window to the training step or the test being recorded."""
        with self._lock:
            session = self._session
            if session is None:
                return
            if session.recording() is not None:
                self._clip_window(session, window, generation)
            elif session.testing():
                self._test_window(session, window, generation)
            else:
                return
            self._send(session.to_json())

    def check_stream(self, stream_ok: bool) -> None:
        """Fail the step or stop the test being recorded if the stream stopped (called with every health tick)."""
        if stream_ok:
            return
        with self._lock:
            session = self._session
            if session is None:
                return
            name = session.recording()
            if name is not None:
                self._fail(session, name, "The stream was lost during this step. Redo it.")
            elif session.testing():
                self._end_test(session, "The stream was lost during the test.")
            else:
                return
            self._send(session.to_json())

    def _clip_window(self, session: Session, window: Window, generation: int) -> None:
        """Offer a window to the training step being recorded and finish the step at its end."""
        name = session.recording()
        state = session.steps[name]
        step = session.recorder.steps[name]
        if generation != state.generation:
            self._fail(session, name, "The stream restarted during this step "
                                      "(ESP32 reset, outage, or a new replay file). Redo it.")
            return
        try:
            session.recorder.add(window)
        except ValueError as exc:                            # e.g. a NaN window: skip it, keep recording
            log.warning("calibration window skipped: %s", exc)
        state.windows = session.recorder.windows_recorded().get(name, 0)
        state.elapsed_s = min(step.seconds, max(0.0, window.end_s - state.start_s))
        if session.recorder.step_complete:
            self._complete(session, name)

    def _test_window(self, session: Session, window: Window, generation: int) -> None:
        """Offer a window to the test script and move the parts along with the stream time."""
        run, tester = session.test_run, session.tester
        if generation != run.generation:
            self._end_test(session, "The stream restarted during the test (ESP32 reset, outage, or a new "
                                    "replay file).")
            return
        try:
            tester.add(window)
        except ValueError as exc:
            log.warning("test window skipped: %s", exc)
        run.elapsed_s = min(LEAD_IN_S + tester.total_s, max(0.0, window.end_s - run.pressed_s))
        self._update_parts(session, window.end_s)
        if tester.complete:
            run.status = "finished"

    def _update_parts(self, session: Session, now_s: float) -> None:
        """Bring each test part up to stream time ``now_s``: it records once begun and ends at its end.

        A window ending at or after a part's end arrives after all the part's windows (windows come in time
        order), so the part is final then: done with enough windows, else failed and its windows dropped.
        """
        tester = session.tester
        counts = tester.windows_recorded()
        for part in tester.parts:
            name = part.step.name
            state = session.tests[name]
            if state.status not in ("pending", "recording"):
                continue
            begin_s, end_s = tester.start_s + part.start_s, tester.start_s + part.end_s
            state.windows = counts[name]
            state.elapsed_s = min(part.step.seconds, max(0.0, now_s - begin_s))
            if now_s >= end_s:
                if state.windows >= MIN_STEP_WINDOWS:
                    state.status = "done"
                else:
                    self._fail_part(session, name, f"Only {state.windows} windows were recorded (need "
                                                   f"{MIN_STEP_WINDOWS}): the stream had gaps.")
            elif now_s >= begin_s:
                state.status = "recording"

    def _end_test(self, session: Session, reason: str) -> None:
        """Stop the test early: done parts stay, the part in progress is dropped, later parts stay pending."""
        session.tester.stop()
        for name, state in session.tests.items():
            if state.status == "recording":
                self._fail_part(session, name, f"Not finished: {reason}")
        session.test_run.status, session.test_run.error = "stopped", reason

    @staticmethod
    def _fail_part(session: Session, name: str, reason: str) -> None:
        """Mark a test part failed and drop its windows (it is not scored)."""
        session.tester.discard_part(name)
        session.tests[name] = StepState(status="failed", error=reason)

    # ---- training ----

    def finish(self, load_candidate: CandidateLoader) -> dict[str, Any]:
        """Train and save the adapted model in a background thread; returns the session (stage "training").

        The model is saved in the staging folder and loaded there with ``load_candidate(staging, final)``,
        which also checks it can run in the engine; it is not put in use. Refused ("finish") until
        ``Session.finish_problem`` is None.
        """
        with self._lock:
            session = self._need_session()
            problem = session.finish_problem()
            if problem is not None:
                raise Refused("finish", problem)
            self._check_place_free(session)
            session.stage, session.train_error = "training", None
            snapshot = session.to_json()
            self._send(snapshot)
            self._trainer = threading.Thread(target=self._train, args=(session, load_candidate),
                                             name="calibration-training", daemon=True)
            self._trainer.start()
        return snapshot

    def wait_for_training(self, timeout: float | None = None) -> None:
        """Block until the background training (if any) has ended (for tests and shutdown)."""
        trainer = self._trainer
        if trainer is not None:
            trainer.join(timeout)

    def _train(self, session: Session, load_candidate: CandidateLoader) -> None:
        """Training thread: clips -> adapted models -> staging folder -> loaded; reports the outcome."""
        staging = self.staging_dir(session.place)
        try:
            clips = session.recorder.finish()          # safe unlocked: steps cannot change while training
            self._save_candidate(clips, session.place, staging)
            model, info = load_candidate(staging, self.place_dir(session.place))
        except Exception as exc:                       # report any failure on the page; keep the clips
            log.exception("calibration training failed")
            shutil.rmtree(staging, ignore_errors=True)
            message = str(exc) if isinstance(exc, CalibrationError) else f"{type(exc).__name__}: {exc}"
            with self._lock:
                session.stage, session.train_error = "recording", message
                if self._session is session:
                    self._send(session.to_json())
            return
        with self._lock:
            # The test covers the situations recorded for training (a skipped one cannot be acted out either).
            recorded = [session.recorder.steps[name] for name, s in session.steps.items() if s.status == "done"]
            session.tester = HeldOutRecorder(held_out_steps(tuple(recorded)), settle_s=SETTLE_S)
            session.tests = {part.step.name: StepState() for part in session.tester.parts}
            session.test_run = TestRun()
            session.stage = "trained"
            session.candidate, session.candidate_dir, session.candidate_model = info, staging, model
            if self._session is session:
                self._send(session.to_json())

    def _save_candidate(self, clips: CalibrationClips, place: str, staging: Path) -> None:
        """Train and write the adapted model to the (emptied) staging folder."""
        if self.recipe is None:                        # a session cannot exist without a recipe
            raise CalibrationError("calibration recipe unavailable")
        if staging.exists():                           # left by an earlier failed or interrupted run
            shutil.rmtree(staging)
        save_adapted_model(self.recipe, clips, staging, place=place)

    # ---- the choice: use the trained model or keep the current one ----

    def use_candidate(self, put_in_use: ModelSwitch) -> dict[str, Any]:
        """Move the trained model to ``places_dir/<place>`` and put it in use with ``put_in_use``.

        Refused ("stage", "busy", "exists") when the choice cannot be made now, and ("use") if moving
        or switching fails; the session then stays "trained", so the user can try again or keep.
        """
        with self._lock:
            session = self._need_choice()
            self._check_place_free(session)
            final = self.place_dir(session.place)
            try:
                self._promote(session)
            except (OSError, CalibrationError) as exc:
                log.exception("could not move the trained model into place")
                raise Refused("use", f"Could not move the trained model to {final}: {exc}") from exc
            try:
                result = put_in_use(session.candidate_model, final)
            except Exception as exc:
                log.exception("could not put the trained model in use")
                raise Refused("use", f"The model was saved to {final} but could not be put in use: "
                                     f"{type(exc).__name__}: {exc}") from exc
            session.stage, session.outcome, session.result = "done", "used", result
            session.candidate_model = None
            snapshot = session.to_json()
            self._send(snapshot)
        return snapshot

    def test_material(self) -> tuple[Any, dict[str, Any], list[tuple[ClipStep, list[Window]]]]:
        """What a comparison needs, as one consistent snapshot: the trained model, how the page names it,
        and the test parts done so far with their windows. Refused ("stage") unless the session is
        "trained"; a part still recording is left out (its windows are not final)."""
        with self._lock:
            session = self._need_session()
            if session.stage != "trained" or session.tester is None:
                raise Refused("stage", "There is no trained model to compare.")
            done = {name for name, s in session.tests.items() if s.status == "done"}
            recorded = [(step, windows) for step, windows in session.tester.recorded() if step.name in done]
            return session.candidate_model, dict(session.candidate or {}), recorded

    def keep_current(self) -> dict[str, Any]:
        """Keep the model in use and delete the trained one (refused like ``use_candidate``)."""
        with self._lock:
            session = self._need_choice()
            self._discard_candidate(session)
            session.stage, session.outcome = "done", "kept"
            snapshot = session.to_json()
            self._send(snapshot)
        return snapshot

    def _promote(self, session: Session) -> None:
        """Move the staging folder to the place folder, replacing an old model only by this complete one.

        A no-op if an earlier attempt already moved it (then only putting it in use had failed).
        """
        final = self.place_dir(session.place)
        staging = session.candidate_dir
        if staging == final:
            return
        backup = self.places_dir / f".{session.place}.old"
        if backup.exists():                            # left by an interrupted replace
            if final.exists():
                shutil.rmtree(backup)
            else:
                backup.rename(final)                   # it is the only copy of the previous model
        if final.exists() and not self.place_exists(session.place):
            if any(final.iterdir()):
                raise CalibrationError(f"{final} exists but holds no saved model; move it away and retry")
            final.rmdir()
        if final.exists():                             # an old model; _check_place_free allowed replacing it
            final.rename(backup)
            try:
                staging.rename(final)
            except OSError:
                backup.rename(final)                   # put the previous model back
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            staging.rename(final)
        session.candidate_dir = final
        session.overwrite = True                       # the place folder now holds this session's model

    def _discard_candidate(self, session: Session) -> None:
        """Delete the trained model if it is still in the staging folder, and forget it."""
        if session.candidate_dir is not None and session.candidate_dir == self.staging_dir(session.place):
            shutil.rmtree(session.candidate_dir, ignore_errors=True)
        session.candidate_model = None

    # ---- helpers (called with the lock held) ----

    def _need_session(self) -> Session:
        """The session in progress; refused if there is none."""
        if self._session is None:
            raise Refused("session", "No calibration is in progress.")
        return self._session

    def _need_clips(self) -> Session:
        """The session, if its training steps can change now (stage "recording")."""
        session = self._need_session()
        if session.stage != "recording":
            reason = {"training": "training is running.",
                      "trained": "the model is already trained."}.get(session.stage, "this calibration is finished.")
            raise Refused("training", f"The steps cannot change: {reason}")
        return session

    def _need_choice(self) -> Session:
        """The session, if the user can choose to use or keep its trained model now."""
        session = self._need_session()
        problem = session.decide_problem()
        if problem is not None:
            raise Refused("busy" if session.stage == "trained" else "stage", problem)
        return session

    def _check_place_free(self, session: Session) -> None:
        """Refuse if a model of the place appeared after the session started without overwrite."""
        if not session.overwrite and self.place_exists(session.place):
            raise Refused("exists", f"A model for '{session.place}' appeared in "
                                    f"{self.place_dir(session.place)} after this calibration started. "
                                    "Move that folder away and try again (the recordings are kept).")

    @staticmethod
    def _need_step(session: Session, name: str) -> StepState:
        """State of training step ``name``; refused if there is no such step."""
        if name not in session.steps:
            raise Refused("step", f"Unknown step '{name}'.")
        return session.steps[name]

    @staticmethod
    def _complete(session: Session, name: str) -> None:
        """The training step reached its end: done if it kept enough windows, else failed."""
        session.recorder.stop_step()
        state = session.steps[name]
        needed = min_windows(session.recorder.steps[name])
        if state.windows < needed:
            CalibrationManager._fail(session, name, f"Only {state.windows} windows were recorded "
                                                    f"(need {needed}): the stream had gaps. Redo it.")
        else:
            state.status = "done"

    @staticmethod
    def _fail(session: Session, name: str, reason: str) -> None:
        """Mark the training step failed and discard what it recorded."""
        session.recorder.discard_step(name)
        session.steps[name] = StepState(status="failed", error=reason)

    def _send(self, session_json: dict[str, Any] | None) -> None:
        """Publish the session. Called with the lock held, so messages leave in the order of the
        changes; the broadcaster only queues them (no blocking)."""
        if self._publish is not None:
            self._publish({"type": "calibration", "session": session_json})
