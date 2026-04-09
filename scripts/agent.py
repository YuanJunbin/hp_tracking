import math
import numpy as np

class agent_state:
    def __init__(self, init_x, init_y, init_yaw):
        self.x = init_x
        self.y = init_y
        self.yaw = init_yaw

class waypoint(agent_state):
    pass

class sensor_model_circle:
    def __init__(self, radius):
        self.radius = radius
    
    def check_insight(self, agent_x, agent_y, target_x, target_y):
        if (agent_x - target_x)**2 + (agent_y - target_y)**2 < self.radius**2:
            return True
        else:
            return False

class Agent:
    def __init__(self, agent_num, sensor_model, init_x, init_y, init_yaw = 0):
        self.agent_num = agent_num
        self.x = init_x
        self.y = init_y
        self.sensor_model = sensor_model
        
        self.yaw = init_yaw
        self.planned_path = []

    def go_to_next_waypoint(self):
        if not self.planned_path:
            print("current planned path is empty, drone stay where it was")
            return
        
        next_waypoint = self.planned_path.pop(0)

        self.x = next_waypoint.x
        self.y = next_waypoint.y
        self.yaw = next_waypoint.yaw
        return

    def check_target_in_sight(self, target_x, target_y):
        return self.sensor_model.check_insight(self.x, self.y, target_x, target_y)
    
    def check_particle_in_sight(self, particle_x, particle_y):
        return self.sensor_model.check_insight(self.x, self.y, particle_x, particle_y)