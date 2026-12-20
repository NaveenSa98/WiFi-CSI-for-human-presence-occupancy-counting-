"""Tests for the board's start-up self-test (src/deploy/export_selftest.py + node_selftest.c).

The C self-test is built with gcc and run on the PC: it must pass on the generated data and must
catch every kind of wrong expectation. Skipped when gcc or the recordings are not available.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from pathlib import Path

import pytest

from src.deploy import export_selftest as es
from src.deploy.parity import DSP_DIR, FIRMWARE, MODEL_COMPONENT, _env_for, find_gcc
from src.realtime.features import FEATURE_NAMES
from src.realtime.predict import OccupancyModel

GCC = find_gcc()
NODE_MAIN = FIRMWARE / "smartroom_node" / "main"
RUNNER = FIRMWARE / "tests" / "test_selftest.c"
HAVE_DATA = all((es.RAW_DIR / c).is_file() for c in es.DEFAULT_CASES)

pytestmark = [pytest.mark.skipif(GCC is None, reason="gcc not found"),
              pytest.mark.skipif(not HAVE_DATA, reason="recordings not present")]


@pytest.fixture(scope="module")
def cases() -> list[es.Case]:
    """The default cases, built once."""
    model = OccupancyModel(es.MODEL_DIR, follows_presence=True)
    return [es.build_case(c, model, es.DEFAULT_WINDOWS) for c in es.DEFAULT_CASES]


def run_selftest(work: Path, model_id: str, cases: list[es.Case]) -> subprocess.CompletedProcess:
    """Write the data, build the runner with node_selftest.c and both components, run it.

    node_selftest.c/.h are copied next to the data, because node_selftest.c includes
    "selftest_data.h" from its own folder first."""
    work.mkdir(parents=True, exist_ok=True)
    es.write_c(model_id, cases, work)
    for name in ("node_selftest.c", "node_selftest.h"):
        shutil.copy(NODE_MAIN / name, work / name)
    sources = [RUNNER, work / "node_selftest.c", work / es.SOURCE_NAME,
               *sorted(DSP_DIR.glob("*.c")), *sorted(MODEL_COMPONENT.glob("*.c"))]
    exe = work / "test_selftest.exe"
    cmd = [GCC, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
           f"-I{work}", f"-I{DSP_DIR / 'include'}", f"-I{MODEL_COMPONENT / 'include'}",
           *map(str, sources), "-lm", "-o", str(exe)]
    build = subprocess.run(cmd, env=_env_for(GCC), capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    return subprocess.run([str(exe)], env=_env_for(GCC), capture_output=True, text=True)


def with_window(case: es.Case, index: int, **changes) -> es.Case:
    """A copy of case with expected window `index` changed."""
    windows = list(case.windows)
    windows[index] = dataclasses.replace(windows[index], **changes)
    return dataclasses.replace(case, windows=tuple(windows))


def test_generated_files_are_current(cases):
    """The files in the firmware equal what the generator makes now (models and data unchanged)."""
    model_id = es.model_id_from_header()
    assert (NODE_MAIN / es.HEADER_NAME).read_text(encoding="utf-8") == es.render_header(model_id, len(cases))
    assert (NODE_MAIN / es.SOURCE_NAME).read_text(encoding="utf-8") == es.render_source(cases)


def test_cases_cover_both_classes(cases):
    """One empty case (count 0) and one occupied case (count 2), windows well away from the threshold."""
    counts = {w.count for c in cases for w in c.windows}
    assert counts == {0, 2}
    assert all(abs(w.p_occupied - 0.5) > 0.1 for c in cases for w in c.windows)


def test_selftest_passes_on_the_pc(cases, tmp_path):
    result = run_selftest(tmp_path, es.model_id_from_header(), cases)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("PASS cases=2 windows=4 failures=0")


def test_selftest_catches_a_wrong_probability(cases, tmp_path):
    bad = [with_window(cases[0], 1, p_occupied=cases[0].windows[1].p_occupied + 1e-5), cases[1]]
    result = run_selftest(tmp_path, es.model_id_from_header(), bad)
    assert result.returncode == 1
    assert "w1: p_occupied" in result.stdout


def test_selftest_catches_a_wrong_feature(cases, tmp_path):
    features = list(cases[1].windows[0].features)
    features[3] *= 1.0001
    bad = [cases[0], with_window(cases[1], 0, features=tuple(features))]
    result = run_selftest(tmp_path, es.model_id_from_header(), bad)
    assert result.returncode == 1
    assert f"w0: {FEATURE_NAMES[3]} =" in result.stdout


def test_selftest_catches_wrong_count_and_time(cases, tmp_path):
    bad = [with_window(cases[0], 0, count=1), with_window(cases[1], 1, end_s=cases[1].windows[1].end_s + 1e-9)]
    result = run_selftest(tmp_path, es.model_id_from_header(), bad)
    assert result.returncode == 1
    assert "failures=2" in result.stdout
    assert "count 0, expected 1" in result.stdout


def test_selftest_catches_missing_and_extra_windows(cases, tmp_path):
    longer = dataclasses.replace(cases[0], windows=cases[0].windows + (cases[0].windows[-1],))
    shorter = dataclasses.replace(cases[1], windows=cases[1].windows[:1])
    result = run_selftest(tmp_path, es.model_id_from_header(), [longer, shorter])
    assert result.returncode == 1
    assert "2 windows, expected 3" in result.stdout
    # second case: its extra window, then its window total (2, expected 1)
    assert "failures=3" in result.stdout


def test_selftest_catches_a_model_mismatch(cases, tmp_path):
    result = run_selftest(tmp_path, "roomA-00000000", cases)
    assert result.returncode == 1
    assert "rerun export_selftest" in result.stdout


def test_build_case_rejects_bad_requests(cases):
    model = OccupancyModel(es.MODEL_DIR, follows_presence=True)
    with pytest.raises(es.SelftestError):
        es.build_case(es.DEFAULT_CASES[0], model, 0)
    with pytest.raises(es.SelftestError):
        es.write_c("x", [], Path("unused"))
