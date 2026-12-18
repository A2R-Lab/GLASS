"""Pure-Python tests for bench/bench_common.py — no GPU, no nvcc.

Covers the --force baseline-PID subtraction: the mid-run foreign-process
check must tolerate compute PIDs that were present (and deliberately
accepted) before the harness launched, while still tripping on NEW ones.
This logic drifted once across four driver copies; it is unit-pinned here
and runs in the GPU-less contract-coverage CI job.

Also covers the experimental-capture rules for `tune.py --nvcc-extra` and the
receipt runner's refusal of `GLASS_TEST_NVCC_EXTRA`.
"""

import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "bench"))
import bench_common  # noqa: E402


def test_foreign_pids_subtracts_own_and_baseline():
    assert bench_common.foreign_pids({10, 20, 30}, own_pid=30,
                                     baseline={10}) == {20}


def test_foreign_pids_all_tolerated():
    assert bench_common.foreign_pids({10, 20}, own_pid=20,
                                     baseline={10}) == set()


def test_watch_process_tolerates_baseline_pids(monkeypatch):
    # The GPU "stays busy" with exactly the pre-launch PIDs → run completes.
    monkeypatch.setattr(bench_common, "compute_pids", lambda: {111, 222})
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    rc, foreign = bench_common.watch_process(proc, baseline={111, 222},
                                             poll_s=0.05)
    assert rc == 0
    assert foreign == set()


def test_watch_process_trips_on_new_pid(monkeypatch):
    # A NEW PID (not in baseline) appears mid-run → terminate + report it.
    monkeypatch.setattr(bench_common, "compute_pids", lambda: {111, 999})
    proc = subprocess.Popen([sys.executable, "-c",
                             "import time; time.sleep(30)"])
    rc, foreign = bench_common.watch_process(proc, baseline={111},
                                             poll_s=0.05)
    assert foreign == {999}
    assert rc != 0  # terminated, not a clean exit


# ── experimental captures (tune.py --nvcc-extra) ─────────────────────────────

REPO = pathlib.Path(__file__).resolve().parents[1]
HEADER = "# provenance_schema=2\n# arch=sm_120 decision_margin=0.050000{extra}\n\n"


def _capture(directory, name, extra=""):
    path = directory / name
    path.write_text(HEADER.format(extra=f" nvcc_extra={extra}" if extra else "")
                    + "dot   N=4   | BLOCK  tb32=1.0  || -> BLOCK\n")
    return path


def test_capture_nvcc_extra_reads_the_header(tmp_path):
    regular = _capture(tmp_path, "mega_sweep_20261217_050215.txt")
    fast = _capture(tmp_path, "mega_sweep_xusefastmath_20261217_065822.txt",
                    "-use_fast_math")
    assert bench_common.capture_nvcc_extra(regular) == ""
    assert bench_common.capture_nvcc_extra(fast) == "-use_fast_math"


def test_default_selection_skips_experimental_captures(tmp_path):
    # File names from the 2026-12-17 study: a plain name sort puts the
    # `_xusefastmath_` capture last, ahead of the newer regular one.
    _capture(tmp_path, "mega_sweep_20261217_050215.txt")
    _capture(tmp_path, "mega_sweep_xusefastmath_20261217_065822.txt",
             "-use_fast_math")
    newest = _capture(tmp_path, "mega_sweep_20261217_085325.txt")
    assert sorted(p.name for p in tmp_path.glob("mega_sweep_*.txt"))[-1] \
        == "mega_sweep_xusefastmath_20261217_065822.txt"
    assert bench_common.latest_default_capture("mega_sweep", tmp_path) == str(newest)


def test_default_selection_checks_the_header_of_a_renamed_capture(tmp_path):
    older = _capture(tmp_path, "solver_ladder_20261217_062112.txt")
    _capture(tmp_path, "solver_ladder_20261217_081645.txt", "-use_fast_math")
    assert bench_common.latest_default_capture("solver_ladder", tmp_path) == str(older)


def test_default_selection_with_only_experimental_captures(tmp_path):
    _capture(tmp_path, "mega_sweep_xusefastmath_20261217_065822.txt",
             "-use_fast_math")
    assert bench_common.latest_default_capture("mega_sweep", tmp_path) is None


def test_replaying_an_experimental_capture_forces_dry_run(tmp_path):
    fast = _capture(tmp_path, "mega_sweep_xusefastmath_20261217_065822.txt",
                    "-use_fast_math")
    solver = _capture(tmp_path, "solver_ladder_20261217_062112.txt")
    out = subprocess.run(
        [sys.executable, "-B", str(REPO / "bench" / "tune.py"), "--sm", "1200",
         "--legs", "figures", "--from-ladder", str(fast),
         "--from-solver-ladder", str(solver)],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "forcing --dry-run" in out.stdout
    assert "[dry-run] would render figures" in out.stdout


def test_receipt_runner_refuses_extra_compiler_flags():
    for args in ([], ["--lane", "sm87", "--unsigned"]):
        out = subprocess.run(
            ["bash", str(REPO / "test" / "run_gpu_proof.sh"), *args],
            env={**os.environ, "GLASS_TEST_NVCC_EXTRA": "-use_fast_math",
                 "GLASS_SKIP_PIP": "1"},
            capture_output=True, text=True, timeout=60)
        assert out.returncode == 2
        assert "GLASS_TEST_NVCC_EXTRA" in out.stderr
