import math
import random
#from turtle import heading
import numpy as np
from agent import *
from target import *
from copy import deepcopy
from agent import waypoint, agent_state

class Environment:
    def __init__(self, list_of_target_dicts = [], del_t0 = 1.0, sense_range = 50, agent_speed = 30, agent_in = None, start_pose = None):
        '''
        Setup simulation environment
        '''
        # drone pose
        self.agent = agent_in
        self.del_t = del_t0
        self.time_spent = 0
        if start_pose is None:
            self.agent_pose = agent_state(0, 0, 0)
        else:
            self.agent_pose = deepcopy(start_pose)

        # Generate targets
        # self.targets = self.generate_targets(list_of_target_dicts)
        self.targets = [deepcopy(target) for target in list_of_target_dicts]
        
        self.target_dict = {target.id : target for target in self.targets}
        self.sense_range = sense_range
        self.agent_speed = agent_speed
        self.agent_step = agent_speed * del_t0

        self.target_paths = None

        # self.prev_time = -1
        
        # agent policy
        self.path = [self.agent_pose]

    def generate_targets(self, list_of_target_dicts):
        targets = [
                Target(
                    id=target.id,
                    init_x=target.x, init_y=target.y,
                    init_vx = target.vx, init_vy = target.vy,
                    vx_std=target.vx_std,
                    vy_std=target.vy_std,
                    move_noise_cov=target.noise_cov,
                    default_dt = target.dt)
                    for target in list_of_target_dicts]
        return targets
    
    def load_target_paths(self, paths):
        self.target_paths = paths
    
    def move_targets(self):
        if self.target_paths:
            target_poses = self.target_paths.pop(0) # dict (id : pose)
            for i, pose in target_poses.items():
                self.target_dict[i].target_move(self.del_t) # for velocity prop only
                self.target_dict[i].x = pose[0] - 5000
                self.target_dict[i].y = pose[1] - 5000
        else:
            for target in self.targets:
                target.target_move(self.del_t)

    def move_agent(self):
        if self.path:
            self.agent_pose = self.path[0]
            self.path.pop(0)
            self.time_spent += self.del_t

    def keep_obs(self, target_observation):
        pose_diff = target_observation.mean_state - np.array([self.agent_pose.x, self.agent_pose.y])
        size_diff = np.linalg.norm(pose_diff)
        if size_diff <self.agent_step:
            next_pose = agent_state(target_observation.mean_state[0], target_observation.mean_state[1], 0)
        else:
            move_dist = pose_diff / size_diff * self.agent_step
            next_pose = agent_state(self.agent_pose.x + move_dist[0], self.agent_pose.y + move_dist[1], 0)
        self.agent_pose = next_pose
        self.time_spent += self.del_t

    def init_agent(self,id_num):
        return Agent(agent_num=id_num,
                        init_x=self.init_x,
                        init_y=self.init_y,
                        init_z=self.init_z,
                        init_yaw=self.init_yaw,
                        agent_l=self.agent_l,
                        hvel=self.hvel,
                        vvel=self.vvel)

    def init_sensor(self):
        return SensorModel(
            self.sensor_focal_length,
            self.sensor_width, self.sensor_height, self.sensor_pitch, self.sensor_max_range)
    
    def check_detection(self):
        detected_list = []
        for target in self.targets:
            dist_drone_target = (target.x - self.agent_pose.x) ** 2 + (target.y - self.agent_pose.y) ** 2
            if dist_drone_target < self.sense_range ** 2:
                # print(f"target {target.id} detected")
                detected_list.append(target.id)
        
        return detected_list

    def env_propagate(self):
        self.move_targets()
        self.move_agent()

    def get_ground_intersect(self, agent_pos, pitch, yaw):
        return self.sensor.project_camera_bounds_to_plane(agent_pos, self.sensor.rotated_camera_fov(pitch=pitch, yaw=yaw))
    
    def clear_path(self):
        next_waypoint = self.path[0]
        self.path.clear()
        self.path.append(next_waypoint)

    def get_sensor_measurements(self):
        '''
        Get sensor measurements from camera sensor
        '''
        detected_targets_list = []
        camera_projections_list = []
        for i in range(self.num_agents):
            camera_projection = self.get_ground_intersect(
            [self.agent[i].x, self.agent[i].y, self.agent[i].z], self.sensor_pitch,
            self.agent[i].yaw)
            detected_targets = []
            for target in self.targets:
                if self.sensor.is_point_inside_camera_projection([target.x, target.y],
                                                             camera_projection):
                    range_to_target = np.linalg.norm(
                    np.array([target.x, target.y, 0]) - np.array(
                        [self.agent[i].x, self.agent[i].y, self.agent[i].z]))
                    # is_detected = self.sensor.get_detection(range_to_target)
                    detection_prob = np.random.random()
                    sensor_tpr = self.sensor.tpr(range_to_target)
                    if detection_prob < sensor_tpr:
                        target.is_detected = True
                        detected_targets.append(target)
            detected_targets_list.append(detected_targets)
            camera_projections_list.append(camera_projection)
        return detected_targets_list, camera_projections_list

    def traverse(self, delta_t):
        '''
        Waypoint manager and agent state update- moves agent towards waypoints as long as waypoints exist in global_waypoint_list
        '''
        for i in range(self.num_agents):
            agent_waypoint_list = self.global_waypoint_list[i]
            if len(agent_waypoint_list.plan) == 0:
                continue
            else:
                next_position = np.array(
                    [agent_waypoint_list.plan[0].position.position.x,
                    agent_waypoint_list.plan[0].position.position.y,
                    agent_waypoint_list.plan[0].position.position.z])
                dist_to_waypoint = np.linalg.norm(
                    [self.agent[i].x, self.agent[i].y, self.agent[i].z] - next_position)
                # update waypoint list if reached waypoint
                if dist_to_waypoint < self.waypoint_threshold:
                    self.curr_waypoint_num[i] += 1
                    agent_waypoint_list.plan.pop(0)
                omega, z_d = self.agent[i].go_to_goal(self.max_omega, self.max_zvel,
                                                    next_position, self.K_p,
                                                    self.K_p_z)
                self.agent[i].yaw += delta_t * omega
                self.agent[i].x += delta_t * self.hvel * math.cos(self.agent[i].yaw)
                self.agent[i].y += delta_t * self.hvel * math.sin(self.agent[i].yaw)
                self.agent[i].z += delta_t * z_d
                delta_dist = np.linalg.norm(
                        np.array([self.agent[i].x, self.agent[i].y, self.agent[i].z]) - np.array(self.prev_agentxyz[i]))
                if delta_dist > self.agent[i].vel*2:
                    print("Jump for agent ", i, " of ", delta_dist, "m")
                    print("Ignoring jump and not changing remaining budget")
                else:
                    self.remaining_budget[i] -= delta_dist
                self.prev_agentxyz[i] = [self.agent[i].x, self.agent[i].y, self.agent[i].z]

    def update_waypoints(self, new_wpts, id_num):
        '''
        Receive new waypoints and send them to waypoint manager
        '''
        # self.global_waypoint_list.append(new_wpts)
        self.global_waypoint_list[id_num] = new_wpts
        self.curr_waypoint_num[id_num] = 0

    def update_states(self):
        '''
        Updates the environment states
        '''
        self.traverse(self.del_t)
        # update the states for all ships in the environment
        for target in self.targets:
            target.target_move(self.del_t)

    def get_agent_uncertainty(self,id_num):
        return self.agent[id_num].position_uncertainty()

    # function that gets target heading and return heading with gaussian noise
    def get_target_heading_noise(self, heading):
        # gaussian noise model for now
        return heading + np.random.normal(0, 0.05)
