import argparse
from copy import deepcopy
from pathlib import Path
from typing import Optional, Union

import numpy as np
import yaml

from agent import agent_state
from coverage import est_prob_and_giveup_time_debug
from env_vis import generate_frame_visualization
from environment import Environment
from kf_info_map import KfInfoMap
from kf_target_tracker import KfTargetTracker
from spiral_planner import SpiralPlanner
from target import Target

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def _default_case_path(run_index: int) -> Path:
    return DEFAULT_ROOT / "case_config" / "generated_cases" / "1_targets" / f"test_case_{run_index}.yaml"


def run_coverage_test(
    run_index: int = 0,
    pre_dep_time=30,
    num_sim_runs: int = 10000,
    case_path: Optional[Union[str, Path]] = None,
    debug_vis: bool = False,
):
    if case_path is None:
        case_path = _default_case_path(run_index)
    else:
        case_path = Path(case_path).expanduser().resolve()

    with Path(case_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dt = config['dt']


    # initialize targets, not really needed, but for initialize the belief map
    targets = []
    for target_config in config['targets']:
        vx_std_ = np.sqrt(target_config['init_covariance'][2][2])
        vy_std_ = np.sqrt(target_config['init_covariance'][3][3])
        
        target = Target(
            id=target_config['id'],
            init_x=target_config['init_x'] + np.sqrt(target_config['init_covariance'][0][0]) * np.random.randn(), 
            init_y=target_config['init_y'] + np.sqrt(target_config['init_covariance'][1][1]) * np.random.randn(), 
            init_vx=target_config['init_vx'] + vx_std_ * np.random.randn(),  # Use vx_std for random initialization
            init_vy=target_config['init_vy'] + vy_std_ * np.random.randn(),  # Use vy_std for random initialization
            vx_std=vx_std_,
            vy_std=vy_std_,
            move_noise_cov=np.array(target_config['prop_covariance']),
            default_dt=dt)
        targets.append(target)
    
    initial_targets = [deepcopy(target) for target in targets]

    # initialize belief map, for path planner
    trackers = []
    for target_config in config['targets']:
        tracker = KfTargetTracker(np.array(target_config['prop_covariance']), dt)
        mean_state = np.array([target_config['init_x'], target_config['init_y'], target_config['init_vx'], target_config['init_vy']])
        tracker.init_tracker(mean_state, np.array(target_config['init_covariance']))
        trackers.append(tracker)

    info_map_start = KfInfoMap([], [], given_dict={t.id: tracker for t, tracker in zip(targets, trackers)})

    drone_speed = config['drone']['speed']
    total_budget = config['drone']['total_budget']
    sensor_width = config['drone']['sensor_width']

    start_pose_config = config['drone']['start_pose']
    drone_init_state = np.array(start_pose_config[:2])  # Use the first two elements (x, y)
    start_pose = agent_state(start_pose_config[0], start_pose_config[1], start_pose_config[2])

    # Doing something else for pre_dep_time, while things keep growing
    info_map_start.propagate_all(pre_dep_time)

    # next action
    next_action = 1
    
    # get spiral path
    tracker_to_cover = deepcopy(info_map_start.id_tracker[next_action])
    spiral_planner = SpiralPlanner(tracker_to_cover, start_pose, drone_speed, sensor_width, delta_t = dt)
    path = []
    while spiral_planner.extend_loop(path):
        pass

    tracker_before_cover = deepcopy(tracker_to_cover)
    tracker_before_cover.propagate(spiral_planner.time_intersect)

    catch_prob, spiral_giveup_time, time_values, p_find_t_values = est_prob_and_giveup_time_debug(tracker_before_cover, drone_speed, sensor_width, init_captured_area=np.pi / 4 * sensor_width**2)

    # plot for CDF
    # plt.figure()
    # plt.plot(time_values, p_find_t_values, linestyle='-', color='b', label='Probability of Finding Target')
    # plt.title('Probability of Finding Target Over Time')
    # plt.xlabel('Time Coverage (s)')
    # plt.ylabel('Probability (p_find_t)')
    # plt.grid()
    # plt.legend()
    # plt.show()

    _, intersect_time = spiral_planner.get_intersect_pose()
    normalized_cdf = np.array(p_find_t_values) / catch_prob
    time_pdf = np.diff(normalized_cdf, prepend = 0)
    expect_cov_time = np.sum(time_pdf * np.array(time_values))
    print(f"catch prob is {catch_prob}")
    print(f"expected find time is {expect_cov_time + intersect_time}")
    # print(f"extended a path of {len(path)} waypoints")

    # plot for coverage path

    x_coords = [state.x for state in path]
    y_coords = [state.y for state in path]

    # plt.figure(figsize=(10, 10))
    # plt.plot(x_coords, y_coords, marker='o', linestyle='-', color='b', label='Path')
    # plt.title('Agent Path Visualization')
    # plt.xlabel('X Coordinate')
    # plt.ylabel('Y Coordinate')
    # plt.grid()
    # plt.legend()
    # plt.axis('equal')  # Equal scaling for x and y axes
    # plt.show()

    detect_result = []
    cov_times = []

    uav_path_log = []
    target_path_log = []

    main_seed_seq = np.random.SeedSequence(run_index)
    child_seeds = main_seed_seq.spawn(num_sim_runs)

    for i in range(num_sim_runs):
        random_seed = child_seeds[i].generate_state(1)[0]  # Use pre-generated seed
        sim_rng = np.random.RandomState(random_seed)
        targets = []
        for target_config in config['targets']:
            vx_std_ = np.sqrt(target_config['init_covariance'][2][2])
            vy_std_ = np.sqrt(target_config['init_covariance'][3][3])
            
            target = Target(
                id=target_config['id'],
                init_x=target_config['init_x'] + np.sqrt(target_config['init_covariance'][0][0]) * sim_rng.randn(), 
                init_y=target_config['init_y'] + np.sqrt(target_config['init_covariance'][1][1]) * sim_rng.randn(), 
                init_vx=target_config['init_vx'] + vx_std_ * sim_rng.randn(),  # Use vx_std for random initialization
                init_vy=target_config['init_vy'] + vy_std_ * sim_rng.randn(),  # Use vy_std for random initialization
                vx_std=vx_std_,
                vy_std=vy_std_,
                move_noise_cov=np.array(target_config['prop_covariance']),
                default_dt=dt,
                random_seed=random_seed + target_config['id'])
            targets.append(target)

        env = Environment(list_of_target_dicts=targets, del_t0=dt, sense_range=config['drone']['sensor_width']/2)
        env.path = deepcopy(path)

        for i in range(int(pre_dep_time / dt)):
            env.move_targets()

        # start moving
        time_cov = 0

        while (True):
            if (env.path):
                time_cov += dt
                env.move_agent()
                env.move_targets()

                if (env.check_detection()):
                    detect_result.append(1)
                    cov_times.append(time_cov)
                    break
            else:
                detect_result.append(0)
                break

    # print(f"total run numbers: {len(detect_result)}")
    print(f"detection rate: {np.mean(detect_result)}")
    print(f"average cov time: {np.mean(cov_times)}")

    mean_cov_time = np.mean(cov_times)
    std_cov_time = np.std(cov_times)

    if debug_vis:
        import matplotlib.pyplot as plt

        vis_env = Environment(
            list_of_target_dicts=initial_targets,
            del_t0=dt,
            sense_range=sensor_width / 2,
            agent_speed=drone_speed,
            start_pose=start_pose,
        )
        for _ in range(int(pre_dep_time / dt)):
            vis_env.move_targets()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        generate_frame_visualization(axes[0], vis_env, info_map_start, path)
        axes[0].set_title("Coverage Spiral Path")

        if cov_times:
            weights = np.ones_like(cov_times) * (np.mean(detect_result) / len(cov_times))
            axes[1].hist(
                cov_times,
                bins=100,
                weights=weights,
                cumulative=True,
                alpha=0.45,
                color="orange",
                label="Monte Carlo CDF",
            )
        axes[1].plot(
            time_values + spiral_planner.time_intersect,
            p_find_t_values,
            linestyle="-",
            linewidth=2.5,
            color="red",
            label="Coverage Estimator CDF",
        )
        axes[1].set_title("Coverage Detection CDF")
        axes[1].set_xlabel("Elapsed Search Time (s)")
        axes[1].set_ylabel("Cumulative Probability")
        axes[1].grid(True)
        axes[1].legend(frameon=False)

        fig.tight_layout()
        plt.show()

    # plt.figure(figsize=(8.5, 4))
    # weights = np.ones_like(cov_times) * (np.mean(detect_result) / len(cov_times))
    # plt.hist(cov_times, bins=200, weights=weights, cumulative=True, alpha=0.5, color='orange', label='CDF from Simulation Statistics')
    # plt.plot(time_values + spiral_planner.time_intersect, p_find_t_values, linestyle='-', linewidth = 3, color='red', label='CDF from Coverage Estimator')
    # plt.title('Comparison between Target-Finding CDF', fontsize=12)
    # plt.xlabel('Elapsed Search Time', fontsize=12)
    # plt.ylabel('Cumulative Probability', fontsize=12)
    # plt.legend(fontsize=12, frameon=False)
    # plt.xticks(fontsize=12)
    # plt.yticks(fontsize=12)
    # plt.show()

    return catch_prob, expect_cov_time + intersect_time, np.mean(detect_result), mean_cov_time

def main():
    parser = argparse.ArgumentParser(description="Run a single coverage-estimator validation case.")
    parser.add_argument("--run-index", type=int, default=0, help="Case index used to resolve the default 1-target case path.")
    parser.add_argument("--pre-dep-time", type=float, default=30.0, help="Pre-departure belief propagation time.")
    parser.add_argument("--num-sim-runs", type=int, default=10000, help="Number of Monte Carlo runs for the empirical coverage statistics.")
    parser.add_argument("--case-path", type=str, default=None, help="Explicit 1-target case YAML path.")
    parser.add_argument("--debug-vis", action="store_true", help="Show the propagated belief, spiral path, and estimator-vs-simulation CDF plots.")
    args = parser.parse_args()

    results = run_coverage_test(
        run_index=args.run_index,
        pre_dep_time=args.pre_dep_time,
        num_sim_runs=args.num_sim_runs,
        case_path=args.case_path,
        debug_vis=args.debug_vis,
    )
    print(
        "coverage test summary:",
        {
            "estimated_catch_prob": results[0],
            "estimated_find_time": results[1],
            "empirical_catch_prob": results[2],
            "empirical_mean_time": results[3],
        },
    )


if __name__ == "__main__":
    main()
