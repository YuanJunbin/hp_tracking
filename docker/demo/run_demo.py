"""Headless demo of hp_tracking (hierarchical MCTS task planner + shifting-spiral coverage planner).

Steps (all CPU, no data download):
  1. Generate seeded release-format YAML cases with case_config/generate_cases.py
     (DEMO_COV_CASES 1-target cases and one 6-target case, profile "hetero").
  2. Coverage-estimator validation (scripts/cov_test_run.py): for every 1-target case compare the
     analytic catch probability / expected find time of the spiral path with a Monte Carlo
     simulation of DEMO_SIM_RUNS target trajectories.
  3. Multi-target tracking (scripts/auto_full_run_demo_vis.py): one full 900 s mission with the
     MCTS task planner (exploration constant DEMO_EXPLORATION_C, the README's 600), compared with
     the "no observation" baseline (every belief only propagated for the whole budget).
  4. Optional (DEMO_RENDER=1): render a subsampled GIF of the mission with scripts/render_recording.py.

Prints "[demo] RESULT: PASS" or "[demo] RESULT: FAIL" and exits with 0 or 1.
Outputs go to DEMO_OUTPUT_DIR (default: a new temporary directory).
"""
import os
import pickle  # nosec B403 - only reads the recording this script writes
import random
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

REPO = Path(os.environ.get("HP_TRACKING_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "case_config"))

import generate_cases  # noqa: E402
from auto_full_run_demo_vis import run_mcts_simulation  # noqa: E402
from cov_test_run import run_coverage_test  # noqa: E402
from kf_target_tracker import KfTargetTracker  # noqa: E402


def env_int(name, default):
    return int(os.environ.get(name, default))


def env_float(name, default):
    return float(os.environ.get(name, default))


def no_observation_uncertainty(case_path):
    """Overall uncertainty U = sum_i log det(P_i,pos) if no target were ever observed."""
    config = yaml.safe_load(Path(case_path).read_text(encoding="utf-8"))
    dt = config["dt"]
    total = 0.0
    for tgt in config["targets"]:
        tracker = KfTargetTracker(np.array(tgt["prop_covariance"]), dt)
        tracker.init_tracker(
            np.array([tgt["init_x"], tgt["init_y"], tgt["init_vx"], tgt["init_vy"]]),
            np.array(tgt["init_covariance"]),
        )
        tracker.propagate(config["drone"]["total_budget"])
        total += tracker.get_pos_std()
    return total


def set_planning_time(case_path, planning_time):
    config = yaml.safe_load(Path(case_path).read_text(encoding="utf-8"))
    config["drone"]["planning_time"] = planning_time
    Path(case_path).write_text(yaml.dump(config, default_flow_style=None, sort_keys=False), encoding="utf-8")


def main():
    seed = env_int("DEMO_SEED", 0)
    n_cov = env_int("DEMO_COV_CASES", 3)
    sim_runs = env_int("DEMO_SIM_RUNS", 1000)
    pre_dep = env_float("DEMO_PRE_DEP_TIME", 30.0)
    cov_tol = env_float("DEMO_COV_TOL", 0.1)
    n_targets = env_int("DEMO_NUM_TARGETS", 6)
    expl_c = env_float("DEMO_EXPLORATION_C", 600.0)
    plan_time = os.environ.get("DEMO_PLANNING_TIME")  # default: keep the case's 30 s
    render = os.environ.get("DEMO_RENDER", "0") == "1"

    out_dir = Path(os.environ.get("DEMO_OUTPUT_DIR") or tempfile.mkdtemp(prefix="hp_tracking_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[demo] output directory: {out_dir}")
    ok = True

    # 1. cases
    random.seed(seed)
    np.random.seed(seed)
    cov_dir = out_dir / "cases" / "1_targets_hetero"
    trk_dir = out_dir / "cases" / f"{n_targets}_targets_hetero"
    generate_cases.generate_multiple_test_cases(n_cov, 1, "hetero", str(cov_dir), generate_cases.DEFAULT_DT)
    generate_cases.generate_multiple_test_cases(1, n_targets, "hetero", str(trk_dir), generate_cases.DEFAULT_DT)
    trk_case = trk_dir / "test_case_0.yaml"
    if plan_time is not None:
        set_planning_time(trk_case, float(plan_time))
    print(f"[demo] generated {n_cov} 1-target cases and 1 {n_targets}-target case (seed {seed})")

    # 2. coverage-estimator validation
    print(f"[demo] coverage validation: pre-departure {pre_dep} s, {sim_runs} Monte Carlo runs per case")
    for idx in range(n_cov):
        t0 = time.time()
        est_p, est_t, emp_p, emp_t = run_coverage_test(
            run_index=idx, pre_dep_time=pre_dep, num_sim_runs=sim_runs,
            case_path=cov_dir / f"test_case_{idx}.yaml")
        diff = abs(est_p - emp_p)
        case_ok = bool(np.isfinite(est_p)) and diff <= cov_tol
        ok &= case_ok
        print(f"[demo] coverage case {idx}: est_catch_prob={est_p:.3f} emp_catch_prob={emp_p:.3f} "
              f"|diff|={diff:.3f} est_find_time={est_t:.1f}s emp_mean_time={emp_t:.1f}s "
              f"({time.time() - t0:.0f}s) {'OK' if case_ok else 'MISMATCH'}")

    # 3. multi-target tracking mission
    baseline_u = no_observation_uncertainty(trk_case)
    rec_path = out_dir / "recordings" / "mcts_0.pkl"
    print(f"[demo] MCTS tracking: {n_targets} targets, exploration_c={expl_c}, case {trk_case.name}")
    t0 = time.time()
    history, final_u = run_mcts_simulation(
        num_targets=n_targets, random_seed=0, run_index=0, exploration_c=expl_c,
        case_path=trk_case, save_record_path=rec_path, record_frames=True)
    found = sum(1 for _, res in history if res is True)
    lost = sum(1 for _, res in history if res is False)
    track_ok = len(history) > 0 and found > 0 and bool(np.isfinite(final_u)) and final_u < baseline_u
    ok &= track_ok
    print(f"[demo] MCTS mission ({time.time() - t0:.0f}s wall): history={history}")
    print(f"[demo] MCTS mission: searches={len(history)} found={found} lost={lost} "
          f"final_U={final_u:.2f} no_observation_U={baseline_u:.2f} reduction={baseline_u - final_u:.2f} "
          f"{'OK' if track_ok else 'FAIL'}")

    # 4. optional rendering
    if render:
        from render_recording import render_recording
        with rec_path.open("rb") as f:
            frames = pickle.load(f)  # nosec B301 - file written by this script above
        step = env_int("DEMO_RENDER_STEP", 20)
        sub_path = out_dir / "recordings" / "mcts_0_sub.pkl"
        with sub_path.open("wb") as f:
            pickle.dump(deepcopy(frames[::step]), f)
        gif = render_recording(sub_path, out_dir / "recordings" / "mcts_0.gif", fps=10)
        print(f"[demo] rendered {len(frames[::step])} frames to {gif}")

    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
