"""Prepare the firmware for one model folder: export it, regenerate the self-test, check it on the PC.

    python -m src.deploy.deploy_place models/places/roomC      # a model calibrated for a place
    python -m src.deploy.deploy_place models/roomA             # back to the base Room A models
    python -m src.deploy.deploy_place models/places/roomC --files roomA_d2_s1/roomA_d2_s1_S1.csv

Steps, stopping at the first failure:
  1. export_model    - flat trees verified against the original models, written to
                       firmware/components/smartroom_model (with the baseline for a place model)
  2. export_selftest - the board's start-up self-test for that model, written to firmware/smartroom_node/main
  3. self-test on PC - node_selftest.c with the new data, built with gcc and run here
  4. parity          - the C pipeline against Python on recordings (default: every Room A and Room B file)
Nothing is built for the board or flashed here; the commands for that are printed at the end.

If a step after 1 fails, the firmware folders hold a model that did not pass: do not flash it, and go
back with `python -m src.deploy.deploy_place models/roomA`.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from src.deploy import export_model, export_selftest, parity


class DeployError(RuntimeError):
    """A step failed; the message says which and why."""


def run_pc_selftest(gcc: str, work: Path) -> str:
    """The board's self-test with the firmware's data and model, built and run on the PC.

    Returns the result line; DeployError if it does not build or does not pass.
    """
    try:
        result = export_selftest.run_on_pc(gcc, work)
    except export_selftest.SelftestError as exc:
        raise DeployError(str(exc)) from exc
    line = result.stdout.strip() or result.stderr.strip()
    if result.returncode != 0:
        raise DeployError(f"self-test failed on the PC: {line}")
    return line


def deploy(model_dir: Path, files: Sequence[str] | None) -> str:
    """Run the four steps for model_dir; returns the model id. DeployError on the first failure."""
    if not (model_dir / "model_config.json").is_file():
        raise DeployError(f"{model_dir} is not a model folder (no model_config.json)")
    gcc = parity.find_gcc()
    if gcc is None:
        raise DeployError("gcc not found (install MSYS2 gcc or put gcc on PATH): the checks need it")

    print(f"\n[1/4] export {model_dir}")
    if export_model.main(["--model-dir", str(model_dir)]) != 0:
        raise DeployError("export failed; the firmware files were not changed")
    model_id = export_model.exported_model_id()

    print("\n[2/4] self-test data")
    if export_selftest.main(["--model-dir", str(model_dir)]) != 0:
        raise DeployError("self-test data could not be made")

    print("\n[3/4] self-test on the PC")
    with tempfile.TemporaryDirectory(prefix="sr_deploy_") as tmp:
        print("  " + run_pc_selftest(gcc, Path(tmp)))

    print("\n[4/4] parity C vs Python" + (f" on {len(files)} file(s)" if files else " on every recording"))
    start = time.monotonic()
    try:
        _, summary, passed = parity.run(files, out=None, progress=False, model_dir=model_dir)
    except parity.ParityError as exc:
        raise DeployError(f"parity check could not run: {exc}") from exc
    for key in ("recordings", "windows", "feature_median_rel_diff", "presence_agreement",
                "count_agreement", "state_agreement"):
        value = summary[key]
        print(f"  {key:<28} {value:.6g}" if isinstance(value, float) else f"  {key:<28} {value}")
    print(f"  ({time.monotonic() - start:.0f} s)")
    if not passed:
        raise DeployError(f"parity targets not met: {summary}")
    return model_id


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; exit code 0 = every step passed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", type=Path, help="model folder, e.g. models/places/roomC or models/roomA")
    parser.add_argument("--files", nargs="+", help="parity on these recordings only (relative to data/raw)")
    args = parser.parse_args(argv)
    try:
        model_id = deploy(args.model_dir, args.files)
    except DeployError as exc:
        print(f"\nDEPLOY FAILED: {exc}", file=sys.stderr)
        print("Do not flash. To go back to the Room A models: python -m src.deploy.deploy_place models/roomA",
              file=sys.stderr)
        return 1
    print(f"\nREADY: the firmware now holds {model_id}. Next, in the ESP-IDF PowerShell:\n"
          f"  cd firmware\\smartroom_node\n"
          f"  idf.py build flash monitor -p COM10\n"
          f"The board should log the self-test as PASS and report model {model_id}.\n"
          f"Dashboard (from SmartRoomSense, broker running):\n"
          f"  python -m src.dashboard --mqtt 192.168.1.8 --model {args.model_dir.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
