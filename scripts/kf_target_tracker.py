import numpy as np
from target import target_observation

class KfTargetTracker:
    def __init__(self, cov_prop, time_step = 1):
        self.cov_prop = cov_prop
        self.time_step = time_step
        self.cov_state = None
        self.mean_state = None
        self.F = np.array([[1, 0, self.time_step, 0],
                           [0, 1, 0, self.time_step],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
                
    def init_tracker(self, mean_state_, cov_):
        self.cov_state = cov_
        self.mean_state = mean_state_

    def re_init_tracker(self, mean_state_, cov_):
        self.cov_state = cov_
        self.mean_state = mean_state_

    def re_init_to_mean(self, cov_):
        self.cov_state = cov_

    def propagate_onestep(self):
        self.mean_state = self.F @ self.mean_state
        self.cov_state = self.F @ self.cov_state @ self.F.T + self.cov_prop
    
    def propagate(self, total_time):
        num_steps = total_time / self.time_step
        for i in range(np.ceil(num_steps).astype(int)):
            self.propagate_onestep()
        
    def get_pos_var(self):
        return self.cov_state[0:2, 0:2]

    def get_pos_std(self):
        position_var = self.get_pos_var()
        return np.log(np.linalg.det(position_var))
        # return np.linalg.det(position_var)
        # return np.sqrt(position_var[0, 0] + position_var[1, 1])

    def pseudo_observation(self, cov_observation):
        Rmat = cov_observation
        Smat = self.H @ self.cov_state @ self.H.T + Rmat
        Kmat = self.cov_state @ self.H.T @ np.linalg.inv(Smat)
        self.cov_state = (np.eye(4) - Kmat @ self.H) @ self.cov_state
    
    def apply_observation(self, observation: target_observation):
        z = observation.mean_state
        Rmat = observation.cov_state
        y = z - self.H @ self.mean_state
        Smat = self.H @ self.cov_state @ self.H.T + Rmat
        Kmat = self.cov_state @ self.H.T @ np.linalg.inv(Smat)
        
        self.mean_state = self.mean_state + Kmat @ y
        self.cov_state = (np.eye(4) - Kmat @ self.H) @ self.cov_state