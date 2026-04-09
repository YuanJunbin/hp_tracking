import argparse
import pickle
from copy import deepcopy
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import yaml

from agent import agent_state
from env_vis import generate_frame_visualization
from environment import Environment
from kf_info_map import KfInfoMap
from kf_target_tracker import KfTargetTracker
from mcts_mdp import mcts_mdp_planner, tree_node
from spiral_planner import SpiralPlanner
from target import Target, random_shift_observation, target_observation

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def _default_case_path(num_targets: int, run_index: int) -> Path:
    return DEFAULT_ROOT / "case_config" / "generated_cases" / f"{num_targets}_targets" / f"test_case_{run_index}.yaml"


def _infer_run_index(case_path: Path) -> Optional[int]:
    stem_parts = case_path.stem.split("_")
    try:
        return int(stem_parts[-1])
    except (TypeError, ValueError):
        return None


def _record_frame(recorded_frames, env, info_map):
    if recorded_frames is not None:
        recorded_frames.append({"env": deepcopy(env), "info_map": deepcopy(info_map)})


def run_mcts_simulation(
    num_targets: int = 6,
    random_seed=None,
    run_index: Optional[int] = None,
    exploration_c=6,
    case_path: Optional[Union[str, Path]] = None,
    save_record_path: Optional[Union[str, Path]] = None,
    record_frames: Optional[bool] = None,
    debug_vis: bool = False,
):
    if case_path is None:
        if run_index is None:
            raise ValueError("run_index is required when case_path is not provided.")
        case_path = _default_case_path(num_targets, run_index)
    else:
        case_path = Path(case_path).expanduser().resolve()
        if run_index is None:
            run_index = _infer_run_index(case_path)

    if not case_path.exists():
        raise FileNotFoundError(f"Case file not found: {case_path}")

    if record_frames is None:
        record_frames = save_record_path is not None

    with case_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    cov_estimation_rate = 1.0

    # Extract parameters from the config
    dt = config['dt']

    sim_rng = np.random.RandomState(random_seed) if random_seed is not None else np.random.RandomState()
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
            random_seed=random_seed + target_config['id'] if random_seed is not None else None)
        targets.append(target)

    env = Environment(list_of_target_dicts=targets, del_t0=dt, sense_range=config['drone']['sensor_width']/2, agent_speed=config['drone']['speed'])

    trackers = []
    for target_config in config['targets']:
        tracker = KfTargetTracker(np.array(target_config['prop_covariance']), dt)
        mean_state = np.array([target_config['init_x'], target_config['init_y'], target_config['init_vx'], target_config['init_vy']])
        tracker.init_tracker(mean_state, np.array(target_config['init_covariance']))
        trackers.append(tracker)

    # Create InfoMap with the trackers
    info_map_start = KfInfoMap([], [], given_dict={t.id: tracker for t, tracker in zip(targets, trackers)})

    drone_speed = config['drone']['speed']
    total_budget = config['drone']['total_budget']
    sensor_width = config['drone']['sensor_width']
    planning_time = config['drone']['planning_time']
    observation_cov = np.array(config['drone']['observation_cov'])
    observation_frames = config['drone'].get('observation_frames', 4)

    start_pose_config = config['drone']['start_pose']
    drone_init_state = np.array(start_pose_config[:2])  # Use the first two elements (x, y)
    start_pose = agent_state(start_pose_config[0], start_pose_config[1], start_pose_config[2])

    start_action_set = [target.id for target in targets]
    available_targets = [target.id for target in targets]

    if debug_vis:
        from tree_vis import create_vis_tree

        plt.ion()
        fig, ax = plt.subplots()

        generate_frame_visualization(ax, env, info_map_start, [])
        ax.set_title(f"Initial environment")
        plt.draw()
        plt.pause(0.1)
        input("Press Enter to continue...")

    # In the first planning procedure, the drone stay still/haven't launch until the plan is finished, but the env and infomap should propagate at the mean time
    info_map_start.propagate_all(planning_time)
    for i in range(int(planning_time / dt)):
        env.move_targets()

    # create node
    start_node = tree_node(info_map_start, 
                           0, 
                           drone_init_state, 
                           drone_speed, 
                           total_budget, 
                           sensor_width, 
                           est_param=cov_estimation_rate, 
                           observation_cov=observation_cov,
                           observation_frames=observation_frames,
                           c=exploration_c)
    start_node.init_action_set(start_action_set)

    # first round of search, generate next(first) target and what if next-next target
    test_planner = mcts_mdp_planner(start_node, planning_time)
    test_planner.search_until_plantime()

    history = []

    # vis
    if debug_vis:
        tree_path = create_vis_tree(start_node, view=True)
        print(f"saved tree visualization to {tree_path}")
        input("showing tree, press Enter to continue")

    next_action, if_miss_action, if_found_action =  test_planner.output_policy()

    # print(f"first target is {next_action}")
    # print(f"if target {next_action} is found, then go to {if_found_action}")
    # print(f"if target {next_action} is lost, then go to {if_miss_action}")

    # generate spiral path
    tracker_to_cover = deepcopy(info_map_start.id_tracker[next_action])
    spiral_planner = SpiralPlanner(tracker_to_cover, start_pose, drone_speed, sensor_width, delta_t = dt)
    path = []
    while spiral_planner.extend_loop(path):
        pass

    # print(f"extended a path of {len(path)} waypoints")
    # print(f"first waypoint is {path[0].x, path[0].y}")
    if debug_vis:
        generate_frame_visualization(ax, env, info_map_start, path)
        ax.set_title(f"First target {next_action}, with spiral path")
        plt.draw()
        plt.pause(0.1)
        input("Press Enter to continue...")

    # target moving 
    # flight execution and replans
    new_start_node:tree_node
    new_start_node = deepcopy(start_node)

    keep_last_target = False
    obs_random_seed = 0 if run_index is None else run_index

    recorded_frames = [] if record_frames else None
    _record_frame(recorded_frames, env, info_map_start)
    while env.time_spent <= total_budget:
        # this is the agent starting pose for the new global planning while the following execution is going
        new_init_state = np.array([env.agent_pose.x, env.agent_pose.y])
        new_start_node.reinit_as_replan_root(new_init_state, info_map_start, total_budget - env.time_spent, next_action)
        # print(f"replan with history {new_start_node.history}, and available actions {new_start_node.action_set}")
        
        env.path = deepcopy(path)

        search_result = False
        budget_depleted = False
        execution_time = 0.0
        while(True):
            if(env.path):
                execution_time += dt
                env.move_agent()
                env.move_targets()
                # run out of budget
                if (env.time_spent >= total_budget):
                    search_result = False
                    budget_depleted = True
                    history.append((next_action, "out of budget"))
                    # Record frame, after prop and move
                    info_map_start.propagate_all(dt)
                    _record_frame(recorded_frames, env, info_map_start)
                    # print(f"out of budget on the way to find target {next_action}")
                    break
                
                info_map_start.propagate_all(dt)

                # Check if there are other targets observed
                other_observed = [tgt for tgt in env.check_detection() if tgt != next_action]
                for tgt_id in other_observed:
                    tgt_obj = env.target_dict[tgt_id]
                    tgt_obs = target_observation(tgt_obj.id, np.array([tgt_obj.x, tgt_obj.y]), cov_state_=observation_cov)
                    random_shift_observation(tgt_obs, obs_random_seed)
                    obs_random_seed += 1
                    info_map_start.id_tracker[tgt_id].apply_observation(tgt_obs)

                # find target
                if (next_action in env.check_detection()):
                    search_result = True
                    target_obj = env.target_dict[next_action]
                    env.path = []
                    history.append((next_action, True))
                    
                    # Record frame, after move, prop and observation
                    target_obs = target_observation(target_obj.id, np.array([target_obj.x, target_obj.y]), cov_state_=observation_cov)
                    random_shift_observation(target_obs, obs_random_seed)
                    obs_random_seed += 1
                    
                    info_map_start.id_tracker[next_action].apply_observation(target_obs)
                    _record_frame(recorded_frames, env, info_map_start)

                    # Keep observation for some frames
                    for fr in range(observation_frames):
                        env.keep_obs(target_obs)
                        env.move_targets()

                        target_obs = target_observation(target_obj.id, np.array([target_obj.x, target_obj.y]), cov_state_=observation_cov)
                        random_shift_observation(target_obs, obs_random_seed)
                        obs_random_seed += 1

                        # Prop and observation
                        info_map_start.propagate_all(dt)
                        info_map_start.id_tracker[next_action].apply_observation(target_obs)

                        # Check if there are other targets observed
                        other_observed = [tgt for tgt in env.check_detection() if tgt != next_action]
                        for tgt_id in other_observed:
                            tgt_obj = env.target_dict[tgt_id]
                            tgt_obs = target_observation(tgt_obj.id, np.array([tgt_obj.x, tgt_obj.y]), cov_state_=observation_cov)
                            random_shift_observation(tgt_obs, obs_random_seed)
                            obs_random_seed += 1
                            info_map_start.id_tracker[tgt_id].apply_observation(tgt_obs)
                        
                        # Record frame
                        _record_frame(recorded_frames, env, info_map_start)
                        
                        
                        if (env.time_spent >= total_budget):
                            budget_depleted = True
                            break
                    # print(f"detect target {next_action}")
                    break

                # target not found but coverage not finished, record frame and keep going
                else:
                    _record_frame(recorded_frames, env, info_map_start)

            # miss the target, path delpleted have to giveup
            else:
                search_result = False
                history.append((next_action, False))
                # print(f"target {next_action} not detected")
                available_targets.remove(next_action)
                break
        
        if (budget_depleted):
            # print("budget depleted, end task")
            break

        prev_action = next_action
        # print(f"During {execution_time} seconds pursuing this target, a replan is processed \u2193")
        # when the drone is flying to such next target, replan for what-if conditions
        test_planner = mcts_mdp_planner(new_start_node, min(planning_time, execution_time))
        test_planner.search_until_plantime()

        # vis
        if debug_vis:
            from tree_vis import create_vis_tree

            tree_path = create_vis_tree(new_start_node, view=True)
            print(f"saved tree visualization to {tree_path}")
            input("showing tree, press Enter to continue")

        _, if_miss_action, if_found_action =  test_planner.output_policy()

        # print(f"pursued target is {next_action}")
        # print(f"if target {next_action} is found, then go to {if_found_action}")
        # if not available_targets:
        #     print(f"if target {next_action} is lost, then all targets are lost")
        # else:
        #     print(f"if target {next_action} is lost, then go to {if_miss_action}")

        if (not available_targets):
            # print("all targets lost, end task")
            break

        prev_start_node = deepcopy(new_start_node)

        if search_result:
            next_action = if_found_action
            new_start_node = prev_start_node.action_nodes[prev_action].result[1]
        else:
            next_action = if_miss_action
            new_start_node = prev_start_node.action_nodes[prev_action].result[0]

        if prev_action == next_action:
            keep_last_target = True
            break

        if debug_vis:
            generate_frame_visualization(ax, env, info_map_start, path)
            ax.set_title(f"target {prev_action} is {'found' if search_result else 'lost'}, next target {next_action}")
            plt.draw()
            plt.pause(0.1)
            input("Press Enter to continue...")

        # generate spiral path to the next target
        tracker_to_cover = deepcopy(info_map_start.id_tracker[next_action])
        spiral_planner = SpiralPlanner(tracker_to_cover, env.agent_pose, drone_speed, sensor_width, delta_t = dt)
        path = []
        while spiral_planner.extend_loop(path):
            pass

        if debug_vis:
            generate_frame_visualization(ax, env, info_map_start, path)
            ax.set_title(f"spiral path for next target {next_action}")
            plt.draw()
            plt.pause(0.1)
            input("Press Enter to continue...")

    if keep_last_target:
        history.append((next_action, "keep"))
        # print(f"keep tracking target {next_action} for the rest budget {total_budget - env.time_spent}")
        env.path = []
        _record_frame(recorded_frames, env, info_map_start)
        for i in range(int((total_budget - env.time_spent) / dt)):
            target_obj = env.target_dict[next_action]
            target_obs = target_observation(target_obj.id, np.array([target_obj.x, target_obj.y]), cov_state_=observation_cov)
            random_shift_observation(target_obs, obs_random_seed)
            obs_random_seed += 1
            info_map_start.propagate_all(dt)
            info_map_start.id_tracker[next_action].apply_observation(target_obs)
            env.keep_obs(target_obs)
            env.move_targets()

            _record_frame(recorded_frames, env, info_map_start)

    if (not available_targets):
        env.path = []
        _record_frame(recorded_frames, env, info_map_start)
        for i in range(int((total_budget - env.time_spent) / dt)):
            env.move_targets()
            info_map_start.propagate_all(dt)
            _record_frame(recorded_frames, env, info_map_start)

    print(f"simulation {run_index} end, with history {history}")
    print(f"final uncertainty: {info_map_start.get_overall_std()}")
    if recorded_frames is not None and save_record_path is not None:
        save_record_path = Path(save_record_path).expanduser()
        save_record_path.parent.mkdir(parents=True, exist_ok=True)
        with save_record_path.open("wb") as f:
            pickle.dump(recorded_frames, f)
        print(f"saved recording to {save_record_path}")

    return history, info_map_start.get_overall_std()


def main():
    parser = argparse.ArgumentParser(description="Run a single pure-MCTS multi-target tracking simulation.")
    parser.add_argument("--num-targets", type=int, default=6, help="Number of targets used to resolve the default case path.")
    parser.add_argument("--run-index", type=int, default=0, help="Case index used to resolve the default case path.")
    parser.add_argument("--random-seed", type=int, default=None, help="Random seed for target/observation sampling.")
    parser.add_argument("--exploration-c", type=float, default=6.0, help="MCTS exploration constant.")
    parser.add_argument("--case-path", type=str, default=None, help="Explicit YAML case file path. Overrides --num-targets/--run-index.")
    parser.add_argument("--debug-vis", action="store_true", help="Enable step-by-step interactive visualization.")
    parser.add_argument("--save-recording", action="store_true", help="Save recorded frames as a pickle file.")
    parser.add_argument("--recording-path", type=str, default=None, help="Explicit pickle output path for recorded frames.")
    args = parser.parse_args()

    random_seed = args.random_seed if args.random_seed is not None else args.run_index
    recording_path = args.recording_path
    if args.save_recording and recording_path is None:
        recording_path = DEFAULT_ROOT / "results" / "recordings" / f"mcts_{args.run_index}.pkl"

    history, final_uncertainty = run_mcts_simulation(
        num_targets=args.num_targets,
        random_seed=random_seed,
        run_index=args.run_index,
        exploration_c=args.exploration_c,
        case_path=args.case_path,
        save_record_path=recording_path,
        record_frames=args.save_recording or args.recording_path is not None,
        debug_vis=args.debug_vis,
    )
    print(f"simulation end, with history {history}")
    print(f"final uncertainty is {final_uncertainty}")


if __name__ == "__main__":
    main()
