import time
import math
import numpy as np

class target_observation:
    def __init__(self, id_, mean_state_, cov_state_ = None):
        self.id = id_
        self.mean_state = mean_state_
        # Hacky way of observation cov
        if cov_state_ is None:
            self.cov_state = np.array([[10, 0],
                                        [0, 10]])
        else:
            self.cov_state = cov_state_

# simulate noise added to observation
def random_shift_observation(observation, random_seed=None):
    rng = np.random.RandomState(random_seed) if random_seed is not None else np.random.RandomState()
    noise = rng.multivariate_normal(np.zeros_like(observation.mean_state), observation.cov_state)
    observation.mean_state += noise
class Target:

    def __init__(self, id, init_x, init_y, init_vx, init_vy, vx_std, vy_std, move_noise_cov=None, default_dt=None, random_seed=None):
        self.id = id
        self.x = init_x
        self.y = init_y
        self.vx = init_vx
        self.vy = init_vy
        self.vx_std = vx_std
        self.vy_std = vy_std

        self.noise_cov = move_noise_cov
        self.dt = default_dt
        self.last_updated_time = 0

        self.rng = np.random.RandomState(random_seed) if random_seed is not None else np.random.RandomState()

        # log path if needed
        # self.path_log = [np.array([init_x, init_y])]

    def target_move(self, del_t):
        curr_time = time.time()
        delta_t = del_t

        state_vec = np.array([self.x, self.y, self.vx, self.vy])
        F = np.array([[1, 0, delta_t, 0],
                      [0, 1, 0, delta_t],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]])
        
        if self.noise_cov is not None:
            cov = self.noise_cov
            if self.dt != del_t:
                print(f"Propagation timestep is {del_t} but pre-set time step for propagation cov is {self.dt}.")
        else:
            cov = np.array([[0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, (self.vx_std * delta_t)**2, 0],
                            [0, 0, 0, (self.vy_std * delta_t)**2]])

        noise = self.rng.multivariate_normal(np.zeros_like(state_vec), cov)
        new_state_vec = F @ state_vec + noise

        self.x = new_state_vec[0]
        self.y = new_state_vec[1]
        self.vx = new_state_vec[2]
        self.vy = new_state_vec[3]

        self.last_updated_time += del_t

        # log path if needed
        # self.path_log.append(np.array([self.x, self.y]))
    
    def __str__(self) -> str:
        return "True Target {} at ({}, {}) with speed ({}, {})".format(self.id, self.x, self.y, self.vx, self.vy)