from kf_target_tracker import KfTargetTracker
from agent import waypoint, agent_state
from coverage import est_prob_and_giveup_time_debug
import intersection
import numpy as np
import time
import matplotlib.pyplot as plt
from copy import deepcopy

class SpiralPlanner:
    def __init__(self, tracker: KfTargetTracker, start_pose: agent_state, drone_speed, sensor_width = 50, delta_t = 0.5, start_angle=0):
        self.start_x = start_pose.x
        self.start_y = start_pose.y
        self.start_yaw = start_pose.yaw
        
        self.tracker = deepcopy(tracker)

        self.speed = drone_speed
        self.delta_t = delta_t

        self.R = self.speed * self.delta_t

        # self.a = 0
        # self.b = 1

        # self.A = 5.6
        # self.B = 5.6
        cov_xy = tracker.cov_state[0:2, 0:2]

        eig_vals, eig_vecs = np.linalg.eigh(cov_xy)

        self.A = eig_vals[0]
        self.B = eig_vals[1]

        self.sinp = eig_vecs[1, 0]
        self.cosp = eig_vecs[0, 0]

        self.b = sensor_width / (2 * np.pi * max(self.A, self.B))
        self.a = -self.b * start_angle

        self.vx = None
        self.vy = None

        self.spiral_theta = 0
        self.spiral_progress = 0

        self.sensor_width = sensor_width
        self.sensor_size = np.pi / 4 * sensor_width**2

        self.spiral_giveup_time = None
        
        self.total_time = 1000

        self.target_intersect = None
        self.time_intersect = None
        self.intersect_vector = None
        self.intersect_dist = None
        self.intersect_step = None
        self.intersect_index = 0

        self.intersect_progress = 0.0
        self.start_spiral = False
        self.end_spiral = False

        self.path = [start_pose]
        self.thetas = [0]

        self.get_intersect_pose()

    def get_intersect_pose(self):
        tgt_start_pos = self.tracker.mean_state
        start_pose = np.array([self.start_x, self.start_y, self.start_yaw])
        intersect_point, intersect_time = intersection.calc_intersect(tgt_start_pos, start_pose, self.speed)

        # print(f"intersect_point is {intersect_point}")
        # print(f"intersect_time is {intersect_time}")

        # self.target_intersect = intersect_point
        # round to step size
        self.time_intersect = (np.ceil(intersect_time / self.delta_t)) * self.delta_t
        self.tracker_to_spiral = deepcopy(self.tracker)
        self.tracker_to_spiral.propagate(self.time_intersect)

        self.vx = self.tracker_to_spiral.mean_state[2]
        self.vy = self.tracker_to_spiral.mean_state[3]

        # Extreme case for testing
        if self.time_intersect == 0:
            return intersect_point, 0.0

        self.target_intersect = np.array([self.tracker_to_spiral.mean_state[0], self.tracker_to_spiral.mean_state[1]])
        # print(f"target intersect is {self.target_intersect}")
        # print(f"time intersect is {self.time_intersect}")

        self.intersect_vector = self.target_intersect - start_pose[0:2]
        self.intersect_dist = np.linalg.norm(self.intersect_vector)
        self.intersect_step = self.R / self.intersect_dist * self.intersect_vector
        self.intersect_rate = self.intersect_step / self.delta_t

        # print(f"target intersect_vector is {self.intersect_vector}")
        # print(f"target intersect_dist is {self.intersect_dist}")
        # print(f"target intersect_step is {self.intersect_step}")
        
        return intersect_point, intersect_time
    
    def reach_intersect_loop(self, outer_path=None):
        if self.intersect_progress >= self.time_intersect:
            self.start_spiral = True
            catch_prob, self.spiral_giveup_time, _, _ = est_prob_and_giveup_time_debug(self.tracker_to_spiral, self.speed, self.sensor_width, self.sensor_size)
            # print(f"in spiral planner: catch prob is {catch_prob} and the agent should give up at time {self.spiral_giveup_time}")
            # Note: the path inside spiral planner has the starting point, so the intersect_index is len - 1. Outside path that is extended without starting point, minus 1 for another time
            self.intersect_index = len(self.path) - 1
            return

        self.intersect_progress += self.delta_t
        # print(f"intersect progress is {self.intersect_progress}")
        next_xy = self.intersect_progress * self.intersect_rate
        # print(f"next waypoint is {next_xy}")
        next_waypoint = agent_state(next_xy[0] + self.start_x, next_xy[1] + self.start_y, 0)
        self.path.append(next_waypoint)

        if (outer_path is not None):
            outer_path.append(next_waypoint)
    
    def extend_spiral_loop(self, outer_path=None):
        (next_x, next_y), next_theta, _, _ = self.get_next_waypoint(self.spiral_theta, self.spiral_progress)
        self.spiral_progress += self.delta_t
        if (self.spiral_progress > self.spiral_giveup_time):
            self.end_spiral = True
            return False
        # print(f"spiral progress is {self.spiral_progress} of {self.spiral_giveup_time}")
        # print(f"extend spiral path step {len(self.path)}")
        self.spiral_theta = next_theta
        self.thetas.append(next_theta)
        next_waypoint = agent_state(next_x + self.tracker_to_spiral.mean_state[0], next_y + self.tracker_to_spiral.mean_state[1], 0)
        self.path.append(next_waypoint)
        if (outer_path is not None):
            outer_path.append(next_waypoint)
        return True

    def extend_loop(self, outer_path=None):
        if not self.start_spiral:
            self.reach_intersect_loop(outer_path)
            return True
            # print("approaching")
        else:
            if (self.extend_spiral_loop(outer_path)):
                return True
            else:
                self.smooth_path()
                return False
            # print("covering")


    def get_function_value(self, theta0, theta, debug=None):
        # Calculate the current and next waypoints
        x0 = (self.a + self.b * theta0) * np.cos(theta0) * self.A
        y0 = (self.a + self.b * theta0) * np.sin(theta0) * self.B
        x0_rot = x0 * self.cosp - y0 * self.sinp
        y0_rot = x0 * self.sinp + y0 * self.cosp

        x1 = (self.a + self.b * theta) * np.cos(theta) * self.A
        y1 = (self.a + self.b * theta) * np.sin(theta) * self.B
        x1_rot = x1 * self.cosp - y1 * self.sinp
        y1_rot = x1 * self.sinp + y1 * self.cosp

        # Adjust for linear motion
        x1_rot += self.vx * self.delta_t
        y1_rot += self.vy * self.delta_t

        # dist = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
        # print(f"in function step length is {dist}")
        # print(f"in function R is {self.R}")
        # (x1 - x0) ** 2 + (y1 - y0) ** 2 - self.R ** 2
        # Calculate squared distance minus R squared
        # print(f"return value is {(dist ** 2 - self.R ** 2)**2}")
            
        # return np.sqrt(((x1 - x0) ** 2 + (y1 - y0) ** 2 - self.R ** 2)**2)
        return (x1_rot - x0_rot) ** 2 + (y1_rot - y0_rot) ** 2 - self.R ** 2

    def debug_function_val(self, theta0, theta):
        x0 = (self.a + self.b * theta0) * np.cos(theta0) * self.A
        y0 = (self.a + self.b * theta0) * np.sin(theta0) * self.B

        x1 = (self.a + self.b * theta) * np.cos(theta) * self.A
        y1 = (self.a + self.b * theta) * np.sin(theta) * self.B

        x1 += self.vx * self.delta_t
        y1 += self.vy * self.delta_t

        print(f"start theta is {theta0}")
        print(f"start point is {x0}, {y0}")
        print(f"end theta is {theta}")
        print(f"end point is {x1}, {y1}")
        print(f"step size is {np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)}")
    
    def plot_function_values(self, theta0):
        thetas = np.linspace(theta0 - 0.2, theta0 + 0.2, 10000)
        f_vals = self.get_function_value(theta0, thetas)
        plt.figure()
        plt.grid()
        plt.plot(thetas, f_vals)

    def plot_derivative_values(self, theta0):
        thetas = np.linspace(theta0 - 0.2, theta0 + 0.2, 10000)
        f_vals = self.get_derivative(theta0, thetas)
        plt.figure()
        plt.grid()
        plt.plot(thetas, f_vals)
        plt.title(f"derivative, theta0 = {theta0}")

    def plot_optimization_seq(self, theta0, theta_seq):
        thetas = np.linspace(theta0 - 0.2, theta0 + 0.2, 10000)
        f_vals = self.get_function_value(theta0, thetas)
        plt.figure()
        plt.grid()
        plt.plot(thetas, f_vals, label="function around theta")
        seq_vals = self.get_function_value(theta0, theta_seq)
        plt.plot(theta_seq, seq_vals, label="opt path")
        plt.legend()
        plt.title(f"optimization path, theta0 = {theta0}")

    def plot_derivative_seq(self, theta0, theta_seq):
        thetas = np.linspace(theta0 - 0.2, theta0 + 0.2, 10000)
        f_vals = self.get_derivative(theta0, thetas)
        plt.figure()
        plt.grid()
        plt.plot(thetas, f_vals, label="derivative around theta")
        seq_vals = self.get_derivative(theta0, theta_seq)
        plt.plot(theta_seq, seq_vals, label="opt path")
        plt.legend()
        plt.title(f"derivative, theta0 = {theta0}")

    def get_derivative(self, theta0, theta):
        # Explicit derivative based on the previous discussion
        x0 = (self.a + self.b * theta0) * np.cos(theta0) * self.A
        y0 = (self.a + self.b * theta0) * np.sin(theta0) * self.B
        dx = self.A * (self.b * np.cos(theta) - (self.a + self.b * theta) * np.sin(theta))
        dy = self.B * (self.b * np.sin(theta) + (self.a + self.b * theta) * np.cos(theta))
        vx_dt = self.vx * self.delta_t
        vy_dt = self.vy * self.delta_t
        x1 = (self.a + self.b * theta) * np.cos(theta) * self.A + vx_dt
        y1 = (self.a + self.b * theta) * np.sin(theta) * self.B + vy_dt

        # Plug into the derivative formula
        derivative = 1/2 * 1 / np.sqrt(((x1 - x0) ** 2 + (y1 - y0) ** 2 - self.R ** 2)**2)
        derivative = 2 * ((x1 - x0) * dx + (y1 - y0) * dy)
        derivative *= ((x1 - x0) ** 2 + (y1 - y0) ** 2 - self.R ** 2)

        return derivative

    def get_next_waypoint(self, theta0, t_ref):
        move_rate = 0.1
        theta_seq = [theta0]

        # Newton-Raphson iteration

        # # Initial guess for theta_1
        # theta1 = theta0 + 0.15
        
        # for _ in range(10000):
        #     f_val = self.get_function_value(theta0, theta1)
        #     df_val = self.get_derivative(theta0, theta1)
            
        #     # debug

        #     # print(f"current theta step is {theta1 - theta0}")debug
        #     x0 = (self.a + self.b * theta0) * np.cos(theta0) * self.A
        #     y0 = (self.a + self.b * theta0) * np.sin(theta0) * self.B
        #     x1 = (self.a + self.b * theta1) * np.cos(theta1) * self.A
        #     y1 = (self.a + self.b * theta1) * np.sin(theta1) * self.B
            
        #     # Adjust for linear motion
        #     x1 += self.vx * self.delta_t
        #     y1 += self.vy * self.delta_t

        #     # dist = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
        #     # print(f"current step length is {dist}")
        #     # print(f"current f val is {f_val}")
        #     # print(f"current derivative is {df_val}")
            
        #     # debug end
            
        #     if abs(df_val) < 1e-2:
        #         break  # avoid division by zero
        #     theta1 -= move_rate * f_val / df_val  # Newton-Raphson update
        #     theta_seq.append(theta1)

        #     # print(f"next trial is {theta1}")
        #     # time.sleep(0.5)


        # Bisection method
        rad_step = 0.1
        theta_r = theta0 + rad_step
        theta_l = theta0

        if (self.get_function_value(theta0, theta0) > 0):
            raise Exception("spiral init failed: target moving too fast?")
        
        for _ in range(1000):
            f_val = self.get_function_value(theta0, theta_r)
            if (f_val < 0):
                theta_l = theta_r
                theta_r += rad_step
            else:
                break

        theta1 = theta0
        for _ in range(10000):
            theta_mid = (theta_r + theta_l) / 2

            f_mid = self.get_function_value(theta0, theta_mid)
            if (abs(f_mid) < 1e-4):
                theta1 = theta_mid
                break

            if (f_mid >= 0):
                theta_r = theta_mid
            else:
                theta_l = theta_mid

        # Calculate the coordinates of the next waypoint
        x1 = (self.a + self.b * theta1) * np.cos(theta1) * self.A
        y1 = (self.a + self.b * theta1) * np.sin(theta1) * self.B

        x1_rot = x1 * self.cosp - y1 * self.sinp
        y1_rot = x1 * self.sinp + y1 * self.cosp
        
        x1_rot += self.vx * (t_ref + self.delta_t)
        y1_rot += self.vy * (t_ref + self.delta_t)

        # x0 = (self.a + self.b * theta0) * np.cos(theta0) * self.A
        # y0 = (self.a + self.b * theta0) * np.sin(theta0) * self.B

        # x0 += self.vx * t_ref
        # y0 += self.vy * t_ref

        # print(f"old theta is {theta0}")
        # print(f"new theta is {theta1}")

        # print(f"old pos is {[x0, y0]}")
        # print(f"new pos is {[x1, y1]}")

        return (x1_rot, y1_rot), theta1, t_ref + self.delta_t, np.array([0])
    
    def generate_path(self, total_time):
        theta0 = 0
        path_x = [(self.a + self.b * theta0) * np.cos(theta0) * self.A]
        path_y = [(self.a + self.b * theta0) * np.sin(theta0) * self.B]
        path_theta = [theta0]
        t_ref = 0
        t_seq = [t_ref]
        
        steps = int(total_time / self.delta_t)
        # self.plot_function_values(theta0)
        for i in range(1, steps):
            (x, y), theta1, t_next, theta_log = self.get_next_waypoint(theta0, t_ref)
            
            # print(f"way point {i}")
            # print(f"new point is {x}, {y}")
            # print(f"theta step size is {theta1 - path_theta[-1]}")
            # print(f"step size is {np.sqrt((x - path_x[i - 1])**2 + (y - path_y[i - 1])**2)}")
            # self.debug_function_val(theta0, theta1)
            
            path_x.append(x)
            path_y.append(y)
            path_theta.append(theta1)
            t_seq.append(t_next)
            
            # self.plot_optimization_seq(theta0, theta_log)
            # self.plot_derivative_seq(theta0, theta_log)
            
            
            theta0 = theta1  # Update theta0 to the newly found theta1 for the next iteration
            t_ref = t_next
        return np.array(path_x), np.array(path_y), np.array(path_theta), np.array(t_seq)
    
    def smooth_path(self):
        if self.intersect_index < 1:
            return
        x_coords = [state.x for state in self.path[:self.intersect_index + 2]]
        y_coords = [state.y for state in self.path[:self.intersect_index + 2]]

        # print(f"intersect index is {self.intersect_index}")

        vx_pre = x_coords[self.intersect_index] - x_coords[self.intersect_index - 1]
        vy_pre = y_coords[self.intersect_index] - y_coords[self.intersect_index - 1]

        vx_post = x_coords[self.intersect_index + 1] - x_coords[self.intersect_index]
        vy_post = y_coords[self.intersect_index + 1] - y_coords[self.intersect_index]

        v_pre = np.array([vx_pre, vy_pre])
        v_post = np.array([vx_post, vy_post])

        v_pre = v_pre / np.linalg.norm(v_pre)
        v_post = v_post / np.linalg.norm(v_post)

        cr = np.cross(v_pre, v_post)
        # print(f"vpre is {v_pre}")
        # print(f"vpost is {v_post}")
        # print(f"cr is {cr}")
        if cr <= -0.5:
            start_coord = np.min(self.intersect_index - 20, 0)
            start_coord = 0
            x_coords = [state.x for state in self.path[start_coord:self.intersect_index + 2]]
            y_coords = [state.y for state in self.path[start_coord:self.intersect_index + 2]]
            x_start, y_start = x_coords[0], y_coords[0]
            x_end, y_end = x_coords[-1], y_coords[-1]

            # Generate a straight line with the same number of waypoints
            smooth_x_coords = np.linspace(x_start, x_end, len(x_coords))
            smooth_y_coords = np.linspace(y_start, y_end, len(y_coords))

            for i in range(start_coord, self.intersect_index + 1):
                self.path[i].x = smooth_x_coords[i - start_coord]
                self.path[i].y = smooth_y_coords[i - start_coord]