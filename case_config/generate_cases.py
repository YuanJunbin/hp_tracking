import argparse
import os
import random

import numpy as np
import yaml


DEFAULT_DT = 0.5
DEFAULT_SENSOR_WIDTH = 100
DEFAULT_TOTAL_BUDGET = 900
DEFAULT_PLANNING_TIME = 30
DEFAULT_OBSERVATION_FRAMES = 4


def uniform(low, high):
    return float(random.uniform(low, high))


def build_process_covariance(q_value, dt):
    return [
        [q_value * dt**3 / 3, 0, q_value * dt**2 / 2, 0],
        [0, q_value * dt**3 / 3, 0, q_value * dt**2 / 2],
        [q_value * dt**2 / 2, 0, q_value * dt, 0],
        [0, q_value * dt**2 / 2, 0, q_value * dt],
    ]


def build_common_drone_config():
    return {
        "speed": 30,
        "total_budget": DEFAULT_TOTAL_BUDGET,
        "sensor_width": DEFAULT_SENSOR_WIDTH,
        "planning_time": DEFAULT_PLANNING_TIME,
        "observation_frames": DEFAULT_OBSERVATION_FRAMES,
        "start_pose": [0, 0, 0],
        "observation_cov": [[100, 0], [0, 100]],
    }


def generate_hetero_targets(num_targets, dt):
    targets = []
    for target_id in range(1, num_targets + 1):
        sigma_x2 = uniform(500, 2000)
        sigma_y2 = uniform(500, 2000)
        sigma_x = float(np.sqrt(sigma_x2))
        sigma_y = float(np.sqrt(sigma_y2))
        rho = uniform(-0.8, 0.8)
        sigma_xy = rho * sigma_x * sigma_y
        init_cov_xvel = uniform(0.25, 0.5)
        init_cov_yvel = uniform(0.25, 0.5)
        q_value = uniform(0.0001, 0.0005)

        targets.append(
            {
                "id": target_id,
                "init_x": uniform(-1000, 1000),
                "init_y": uniform(-1000, 1000),
                "init_vx": uniform(-3, 3),
                "init_vy": uniform(-3, 3),
                "init_covariance": [
                    [sigma_x2, sigma_xy, 0, 0],
                    [sigma_xy, sigma_y2, 0, 0],
                    [0, 0, init_cov_xvel, 0],
                    [0, 0, 0, init_cov_yvel],
                ],
                "prop_covariance": build_process_covariance(q_value, dt),
            }
        )
    return targets


def generate_homo_targets(num_targets, dt):
    shared_q = round(uniform(0.0001, 0.0005), 6)
    shared_cov_pos = round(uniform(100, 1000), 3)
    shared_cov_vel = round(uniform(0.0, 0.1), 4)
    shared_prop_covariance = build_process_covariance(shared_q, dt)

    targets = []
    for target_id in range(1, num_targets + 1):
        targets.append(
            {
                "id": target_id,
                "init_x": round(uniform(-1000, 1000), 3),
                "init_y": round(uniform(-1000, 1000), 3),
                "init_vx": round(uniform(-1, 1), 3),
                "init_vy": round(uniform(-1, 1), 3),
                "init_covariance": [
                    [shared_cov_pos, 0, 0, 0],
                    [0, shared_cov_pos, 0, 0],
                    [0, 0, shared_cov_vel, 0],
                    [0, 0, 0, shared_cov_vel],
                ],
                "prop_covariance": [row[:] for row in shared_prop_covariance],
            }
        )
    return targets


def generate_test_case(case_id, num_targets, profile, output_dir, dt):
    if profile == "hetero":
        targets = generate_hetero_targets(num_targets, dt)
    elif profile == "homo":
        targets = generate_homo_targets(num_targets, dt)
    else:
        raise ValueError(f"Unsupported profile: {profile}")

    test_case = {
        "dt": dt,
        "targets": targets,
        "drone": build_common_drone_config(),
    }

    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f"test_case_{case_id}.yaml")
    with open(file_path, "w", encoding="utf-8") as file:
        yaml.dump(test_case, file, default_flow_style=None, sort_keys=False)


def generate_multiple_test_cases(num_cases, num_targets, profile, output_dir, dt):
    for case_id in range(num_cases):
        generate_test_case(case_id, num_targets, profile, output_dir, dt)


def main():
    parser = argparse.ArgumentParser(
        description="Generate hp_tracking test cases in the release YAML format."
    )
    parser.add_argument(
        "--profile",
        choices=["hetero", "homo"],
        default="hetero",
        help="Case distribution profile. 'hetero' samples each target independently, while 'homo' uses one shared motion-noise and prior-covariance setting for all targets in a case.",
    )
    parser.add_argument(
        "--num-targets",
        type=int,
        default=6,
        help="Number of targets per generated case.",
    )
    parser.add_argument(
        "--num-cases",
        type=int,
        default=1,
        help="Number of cases to generate.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=DEFAULT_DT,
        help="Simulation time step.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Defaults to generated_cases/<num_targets>_targets_<profile>.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or f"generated_cases/{args.num_targets}_targets_{args.profile}"
    generate_multiple_test_cases(
        num_cases=args.num_cases,
        num_targets=args.num_targets,
        profile=args.profile,
        output_dir=output_dir,
        dt=args.dt,
    )


if __name__ == "__main__":
    main()
