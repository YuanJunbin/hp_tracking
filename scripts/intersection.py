import numpy as np

class TargetCentroid:
    def __init__(self, x, y, speed, heading):
        self.x = x
        self.y = y
        self.speed = speed
        self.heading = heading

def calc_intersect(target_state, drone_state, drone_speed):
    # print(f"drone state is {drone_state}")
    # print(f"target state is {target_state}")
    # print(f"drone_speed is {drone_speed}")

    intersect_point = np.array([0., 0.])
    arrival_time = 0.

    drone_x = drone_state[0]
    drone_y = drone_state[1]

    target_pose = None

    if len(target_state == 4):
        target_speed = np.sqrt(target_state[2]**2 + target_state[3]**2)
        target_heading = np.arctan2(target_state[3], target_state[2])
        target_pose = TargetCentroid(target_state[0], target_state[1], target_speed, target_heading)
    elif len(target_state == 5):
        target_pose = TargetCentroid(target_state[0], target_state[1], target_state[2], target_state[3])
    else:
        raise("taret state sizing is wrong")

    intersect_x, intersect_y = solve_soonest_intersection_drone_to_target(drone_x, drone_y, drone_speed, target_pose)
    intersect_point = np.array([intersect_x, intersect_y])
    
    drone_distance = drone_state[0:2] - intersect_point
    arrival_time = np.linalg.norm(drone_distance) / drone_speed

    # print(f"intersect point is {intersect_point}")
    # print(f"intersect time is {arrival_time}")

    return intersect_point, arrival_time

def choose_best_time(t1, t2):
    positive_and_not_nan = lambda t: (t > 0) & ~np.isnan(t)
    
    if positive_and_not_nan(t1) and positive_and_not_nan(t2):
        return np.minimum(t1, t2)
    elif positive_and_not_nan(t1):
        return t1
    elif positive_and_not_nan(t2):
        return t2
    else:
        return np.nan

def solve_soonest_intersection_drone_to_target(drone_x, drone_y, drone_speed, target_pose):
    if np.isclose(drone_x, target_pose.x) and np.isclose(drone_y, target_pose.y):
        # print("Drone and target start at the same position.")
        return target_pose.x, target_pose.y
    P0x = target_pose.x
    P0y = target_pose.y
    s0 = target_pose.speed
    V0x = np.cos(target_pose.heading)
    V0y = np.sin(target_pose.heading)
    P1x = drone_x
    P1y = drone_y
    s1 = drone_speed

    # Quadratic formula coefficients
    a = (s0 ** 2) * (V0x ** 2 + V0y ** 2) - (s1 ** 2)
    b = 2 * s0 * ((P0x * V0x) + (P0y * V0y) - (P1x * V0x) - (P1y * V0y))
    c = (P0x ** 2) + (P0y ** 2) + (P1x ** 2) + (P1y ** 2) - 2 * (P1x * P0x + P1y * P0y)

    # Extreme case for testing
    if c == 0:
        # print(f"0 distance, intersect at starting point")
        return P1x, P1y

    t = np.nan
    if a == 0:
        t = -c / b
    else:
        discriminant = (b ** 2) - (4 * a * c)
        if discriminant >= 0:
            sqrt_discriminant = np.sqrt(discriminant)
            t1 = (-b + sqrt_discriminant) / (2 * a)
            t2 = (-b - sqrt_discriminant) / (2 * a)
            t = choose_best_time(t1, t2)

    if np.isnan(t):
        print(f"No solution for intersection: drone_x={drone_x}, drone_y={drone_y}, drone_speed={drone_speed}, target x= {P0x}, target y= {P0y}, target speed= {s0}, target heading= {target_pose.heading}")
        return None

    intersect_x = P0x + t * s0 * V0x
    intersect_y = P0y + t * s0 * V0y
    return intersect_x, intersect_y