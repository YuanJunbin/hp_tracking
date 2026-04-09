import numpy as np
from kf_info_map import KfInfoMap
from intersection import calc_intersect
from coverage import expect_cov_time, est_prob_and_giveup_time_debug
from copy import deepcopy
import time

class tree_node:
    def __init__(self, infomap, visited_target_id, drone_state, drone_speed, remain_budget, sensor_width, 
                 parent_node=None, node_depth=0, replan_w_target = None, est_param = 1.0, observation_cov = None, c = 2, observation_frames = 4):
        self.type = "state"
        # param
        self.drone_speed = drone_speed
        self.sensor_width = sensor_width
        self.sensor_size = np.pi * (sensor_width ** 2) / 4

        self.reinit_cov = np.array([[400, 0, 0, 0],
                                    [0, 400, 0, 0],
                                    [0, 0, 0.005, 0],
                                    [0, 0, 0, 0.005]])
        
        if observation_cov is not None:
            self.reinit_cov = observation_cov

        self.c = c
        self.r = est_param
        self.obs_frames = observation_frames
        self.obs_cov = observation_cov

        # node info
        self.newly_added = True
        self.infomap : KfInfoMap = deepcopy(infomap)
        self.history = [] # list of (action, result_state)
        self.visited_target_id = visited_target_id # action
        self.visited_target_found = False
        self.parent_node = parent_node
        self.node_depth = node_depth
        self.uncertainty = self.infomap.get_overall_std()
        self.value = 0

        # for replan, the first policy is to focus on the current target (output from the last plan cycle)
        self.replan_w_target = replan_w_target
        
        # keep planning
        self.drone_state = drone_state
        self.action_set = [] # available actions
        self.action_nodes = {key: None for key in self.action_set}
        self.action_values = {key: 0 for key in self.action_set} # value of action V(a)
        self.action_count = {key: 0 for key in self.action_set} # visitation count N(a)
        self.total_visit_count = 0 # sum of action_count
        self.remain_budget = remain_budget

        self.edge_case = False

    def init_action_set(self, action_set_):
        self.action_set = action_set_
        self.action_nodes = {key: None for key in self.action_set}
        self.action_values = {key: 0 for key in self.action_set} # value of action V(a)
        self.action_count = {key: 0 for key in self.action_set} # visitation count N(a)
        
    def reinit_as_replan_root(self, new_drone_state, new_info_map, remain_budget_, pursuing_target):
        self.drone_state = new_drone_state
        self.infomap = deepcopy(new_info_map)
        self.remain_budget = remain_budget_
        self.replan_w_target = pursuing_target

        self.newly_added = True
        self.parent_node = None
        self.node_depth = 0
        self.action_nodes.clear()
        self.action_values.clear()
        self.action_count.clear()
        self.value = 0
        self.total_visit_count = 0


class action_node:
    # this means a node after an action is made, but no simulated execution yet, it will have children nodes in result
    def __init__(self, parent_node:tree_node, target_id, est_param=1.0):
        # start_time = time.time()
        self.type = "action"
        self.parent_node = parent_node
        self.action = target_id
        # 0: target lost, 1: target found
        self.result = {0 : None, 1 : None}
        self.value = 0
        self.visit_count = 0
        self.r = est_param

        # print(f"init action node of history {self.parent_node.history} and action {self.action}")

        # distribution of catch rate
        # get intersect time
        drone_start_state = parent_node.drone_state
        target_start_state = parent_node.infomap.id_tracker[target_id].mean_state
        intersect_point, arrival_time = calc_intersect(target_start_state, drone_start_state, parent_node.drone_speed)
        
        # prop infomap
        infomap_before_cov = deepcopy(parent_node.infomap)
        infomap_before_cov.propagate_all(arrival_time)
        tracker_to_cover = infomap_before_cov.id_tracker[target_id]
        
        # get p_max and distribution
        max_cover_p, giveup_time, time_values, cdf_values = est_prob_and_giveup_time_debug(tracker_to_cover, parent_node.drone_speed, parent_node.sensor_width, init_captured_area=parent_node.sensor_size)
        # print(f"max_cover_p is {max_cover_p}")
        normalized_cdf = np.array(cdf_values) / max_cover_p
        time_pdf = np.diff(normalized_cdf, prepend = 0)
        if (self.action == parent_node.visited_target_id) and (parent_node.visited_target_found):
            self.prob_catch = 1
        else:
            self.prob_catch = max_cover_p * self.r
        self.expect_cov_time = np.sum(time_pdf * np.array(time_values))
        self.catch_time = arrival_time + self.expect_cov_time
        self.loss_time = arrival_time + giveup_time
        
        # In rare edge case, the drone finds the target though remain budget < expected catch time
        # To make the tree still expandable for next action (most likely to keep)
        # We adjust catch prob for such limited budget
        # And make modification when such case is countered
        self.limit_budget_catch_prob = 0
        t_max = self.parent_node.remain_budget - arrival_time
        if self.parent_node.remain_budget < self.catch_time:
            # find even before the coverage, let's set such prob is 0.5%
            if t_max <= 0:
                cdf_at_t_max = 0.005
            else:
                cdf_at_t_max = None
                for i, time in enumerate(time_values):
                    if time >= t_max:
                        cdf_at_t_max = cdf_values[i]
                        break
                if cdf_at_t_max is None:
                    cdf_at_t_max = cdf_values[-1]
            self.limit_budget_catch_prob = cdf_at_t_max
        
        # print(f"init action node cost {time.time() - start_time} seconds")
    
    def set_edge_catch_prob(self):
        self.prob_catch = self.limit_budget_catch_prob


    

def action_to_next_state(node: tree_node, target_id, target_found: bool, time_spent):
    new_node = deepcopy(node)
    new_node.newly_added = True
    new_node.replan_w_target = None
    new_node.parent_node = node.action_nodes[target_id]
    dt = new_node.infomap.id_tracker[target_id].time_step
    # print(f"extend: history {node.history}, remain budget {node.remain_budget}, time_spent {time_spent}, available actions {node.action_set} and selected action {target_id}")

    # edge case: stick to the last visited target till budget depleted
    if target_id == node.visited_target_id:
        if not node.edge_case:
            new_node.infomap.propagate_all(node.remain_budget, except_id=target_id)
        new_node.history.append((target_id, 'keep'))
        new_node.visited_target_found = True

        # Found, apply observation immediately (KF update, already predict with propagate before)
        new_node.infomap.id_tracker[target_id].pseudo_observation(node.obs_cov)
        
        # stick to the last target, so this target is being observed all the time
        # to reduce computation time, take obs for 4 frames instead of all the way to depletion
        for i_frame in range(int(min(node.remain_budget / dt, 4))):
            new_node.infomap.propagate_all(dt)
            new_node.infomap.id_tracker[target_id].pseudo_observation(node.obs_cov)
            # new_node.infomap.id_tracker[target_id].re_init_to_mean(new_node.reinit_cov)
        
        new_node.visited_target_id = target_id
        new_node.action_nodes = {key: None for key in new_node.action_set}
        new_node.action_count = {key: 0 for key in new_node.action_set}
        new_node.action_values = {key: 0 for key in new_node.action_set}
        new_node.drone_state = new_node.infomap.id_tracker[target_id].mean_state[0:2]
        new_node.remain_budget = 0
        new_node.uncertainty = new_node.infomap.get_overall_std()
        # print(f"keep final uncertainty is {new_node.uncertainty}")
        new_node.node_depth += 1

        # print(f"expand node: keep last target, with new history {new_node.history}, time spent {time_spent} and remain budget {node.remain_budget}")

        return new_node
    
    # edge case: remain budget not enough to reach the next target, battery depleted halfway
    if (not target_found) and (node.remain_budget < time_spent):
        new_node.infomap.propagate_all(node.remain_budget)
        new_node.history.append((target_id, False))
        new_node.visited_target_found = False
        new_node.visited_target_id = -1
        new_node.action_set.remove(target_id)
        new_node.action_nodes = {key: None for key in new_node.action_set}
        new_node.action_count = {key: 0 for key in new_node.action_set}
        new_node.action_values = {key: 0 for key in new_node.action_set}

        # TODO: change to somewhere in the middle in the approximation path
        new_node.drone_state = new_node.infomap.id_tracker[target_id].mean_state[0:2]

        new_node.remain_budget = 0
        new_node.uncertainty = new_node.infomap.get_overall_std()
        new_node.node_depth += 1

        # print(f"expand node: budget deplete, with new history {new_node.history}, time spent {time_spent} and remain budget {node.remain_budget}")
        return new_node
    
    # rare edge case, catch it indeed before budget deplete, though remain budget < expected catch time
    # Just in case this happens, we want to make it still able to expand (most likely keep thisn target)
    # So we first make the remain budget 1, very small but enough to expand an action
    # Then we set the possibility of catch in the parent action
    if target_found and (node.remain_budget < time_spent):
        node.action_nodes[target_id].set_edge_catch_prob()

        new_node.infomap.propagate_all(node.remain_budget, except_id=target_id)
        
        # Found, apply observation immediately (KF update, already predict with propagate before)
        new_node.infomap.id_tracker[target_id].pseudo_observation(node.obs_cov)

        # For the frames to keep, predict and update
        for i in range(node.obs_frames):
            new_node.infomap.propagate_all(dt)
            new_node.infomap.id_tracker[target_id].pseudo_observation(node.obs_cov)
        # new_node.infomap.id_tracker[target_id].re_init_to_mean(new_node.reinit_cov)
        new_node.history.append((target_id, True))
        new_node.visited_target_found = True
        new_node.visited_target_id = target_id
        new_node.action_nodes = {key: None for key in new_node.action_set}
        new_node.action_count = {key: 0 for key in new_node.action_set}
        new_node.action_values = {key: 0 for key in new_node.action_set}

        new_node.drone_state = new_node.infomap.id_tracker[target_id].mean_state[0:2]

        # give it a second
        new_node.remain_budget = 1
        new_node.uncertainty = new_node.infomap.get_overall_std()
        new_node.node_depth += 1
        new_node.edge_case = True

        # print(f"expand node: budget deplete, with new history {new_node.history}, time spent {time_spent} and remain budget {node.remain_budget}")
        return new_node

    # env before approach and coverage
    infomap_action = deepcopy(node.infomap)
    # env after the time spent in action, either found or lost
    infomap_action.propagate_all(time_spent)

    # if target found, shrink the KF tracker to mean as expected observation, with an offset covariance matrix
    if target_found:
        # print(f"target {target_id} found")
        if new_node.remain_budget - time_spent > node.obs_frames * dt:
            time_keep = node.obs_frames * dt
            frame_keep = node.obs_frames
        else:
            time_keep = new_node.remain_budget - time_spent
            frame_keep = int(time_keep / dt)
        
        # Found, apply observation immediately (KF update, already predict with propagate before)
        infomap_action.id_tracker[target_id].pseudo_observation(node.obs_cov)

        # For the frames to keep, predict and update
        for i in range(frame_keep):
            infomap_action.propagate_all(dt)
            infomap_action.id_tracker[target_id].pseudo_observation(node.obs_cov)
        # infomap_action.id_tracker[target_id].re_init_to_mean(new_node.reinit_cov)
        new_node.history.append((target_id, True))
        new_node.visited_target_found = True
        new_node.remain_budget = new_node.remain_budget - time_spent - time_keep
    else:
        # if not found, remove the target from action list, never try it again
        new_node.history.append((target_id, False))
        # print(f"target {target_id} not found, remove it from the action list")
        new_node.action_set.remove(target_id)
        new_node.visited_target_found = False
        new_node.remain_budget = new_node.remain_budget - time_spent
    
    new_node.infomap = infomap_action
    new_node.visited_target_id = target_id
    new_node.action_count = {key: 0 for key in new_node.action_set}
    new_node.action_values = {key: 0 for key in new_node.action_set}
    new_node.action_nodes = {key: None for key in new_node.action_set}
    new_node.drone_state = infomap_action.id_tracker[target_id].mean_state[0:2]
    
    new_node.node_depth += 1
    new_node.uncertainty = infomap_action.get_overall_std()

    # edge case, all target missed after this action
    if not new_node.action_set:
        new_node.infomap.propagate_all(new_node.remain_budget)
        new_node.remain_budget = 0
        new_node.uncertainty = new_node.infomap.get_overall_std()

    # print(f"expand node: normal expand, with new history {new_node.history}, time spent {time_spent} and remain budget {node.remain_budget}")

    return new_node

def get_rollout_uncertainty(node:tree_node):
    # just in case the remain budget is not zero, let the end condition grow a bit with the remain budget
    rollout_value = 0
    time_left = node.remain_budget
    infomap_copy = deepcopy(node.infomap)

    if (time_left > 0):
        # print(f"rollout with all targets lost, no action")
        infomap_copy.propagate_all(time_left)

    return infomap_copy.get_overall_std()

def rollout(node:tree_node):
    # print(f"start rollout node with history {node.history} and budget {node.remain_budget}")
    # start_time = time.time()
    node_start = deepcopy(node)
    
    # stop when budget used up, or all targets lost
    while node_start.remain_budget > 1 and node_start.action_set:
        a_sample = np.random.choice(node_start.action_set)
        node_next = apply_action(node_start, a_sample)
        node_start = node_next
    
    end_value = get_rollout_uncertainty(node_start)

    # print(f"finish rollout in {time.time() - start_time} seconds")

    return end_value

# rollout apply action, not splitted in action and state nodes
def apply_action(node:tree_node, target_id, r = 1):
    # print(f"expand node to {target_id}")
    new_node = deepcopy(node)
    dt = new_node.infomap.id_tracker[target_id].time_step
    # stick to the last visited target till budget depleted
    if target_id == node.visited_target_id:
        new_node.infomap.propagate_all(node.remain_budget, except_id=target_id)
        for i_frame in range(int(min(node.remain_budget / dt, 4))):
            new_node.infomap.propagate_all(dt)
            new_node.infomap.id_tracker[target_id].pseudo_observation(node.obs_cov)
        # new_node.infomap.id_tracker[target_id].re_init_to_mean(new_node.reinit_cov)
        new_node.visited_target_id = target_id
        new_node.action_nodes = {key: None for key in new_node.action_set}
        new_node.action_count = {key: 0 for key in new_node.action_set}
        new_node.action_values = {key: 0 for key in new_node.action_set}
        new_node.drone_state = new_node.infomap.id_tracker[target_id].mean_state[0:2]
        new_node.remain_budget = 0
        new_node.parent_node = node
        new_node.node_depth += 1

        return new_node

    # go to other target, approach and coverage
    drone_start_state = new_node.drone_state
    target_start_state = new_node.infomap.id_tracker[target_id].mean_state
    intersect_point, arrival_time = calc_intersect(target_start_state, drone_start_state, new_node.drone_speed)
    
    # cannot even reach the target area, run out of budget in the middle
    if arrival_time > node.remain_budget:
        new_node.infomap.propagate_all(node.remain_budget)
        new_node.action_count = {key: 0 for key in new_node.action_set}
        new_node.action_values = {key: 0 for key in new_node.action_set}
        new_node.visited_target_id = -2

        # TODO: change to somewhere in the middle in the approximation path
        new_node.drone_state = new_node.infomap.id_tracker[target_id].mean_state[0:2]

        new_node.remain_budget = 0
        new_node.parent_node = node
        new_node.node_depth += 1

        return new_node
    
    # print(f"calculated intersection")
    
    # after approach, start coverage to find the target
    infomap_before_cov = deepcopy(new_node.infomap)
    infomap_before_cov.propagate_all(arrival_time)

    # print(f"propagated")

    tracker_to_cover = infomap_before_cov.id_tracker[target_id]
    max_cover_p, giveup_time, time_values, cdf_values = est_prob_and_giveup_time_debug(tracker_to_cover, new_node.drone_speed, node.sensor_width, init_captured_area=node.sensor_size)
    p_sample = np.random.uniform(0, 1)

    # max_cover_p is the upper bound of an estimation, multiply with a param < 1 to be more close to actual performance
    max_cover_p = max_cover_p * r

    # calculate time spent to success / fail
    if p_sample >= max_cover_p:
        # not found and give up
        time_spent = giveup_time
    else:
        # found, take the expectation of time spent
        normalized_cdf = np.array(cdf_values) / max_cover_p
        time_pdf = np.diff(normalized_cdf, prepend = 0)
        time_spent = np.sum(time_pdf * np.array(time_values))

    # if not enough budget, it will fail halfway, return depleted
    if time_spent > new_node.remain_budget:
        new_node.infomap.propagate_all(node.remain_budget)
        new_node.action_count = {key: 0 for key in new_node.action_set}
        new_node.action_values = {key: 0 for key in new_node.action_set}
        new_node.visited_target_id = -3

        # TODO: change to somewhere in the middle in the approximation path
        new_node.drone_state = new_node.infomap.id_tracker[target_id].mean_state[0:2]

        new_node.history.append((target_id, False))
        new_node.visited_target_found = False
        new_node.remain_budget = 0
        new_node.parent_node = node
        new_node.node_depth += 1

        return new_node
    
    infomap_after_cov = infomap_before_cov
    infomap_after_cov.propagate_all(time_spent)

    # if can finish this search, extend to next state
    # not found
    if p_sample >= max_cover_p:
        new_node.history.append((target_id, False))
        # failed to find this, not heading to it in the future
        new_node.action_set.remove(target_id)
        new_node.visited_target_found = False
        time_keep = 0
    # found, reinitialize after coverage if detected
    else:
        if new_node.remain_budget - arrival_time - time_spent > node.obs_frames * dt:
            time_keep = node.obs_frames * dt
            frame_keep = node.obs_frames
        else:
            time_keep = new_node.remain_budget - arrival_time - time_spent
            frame_keep = int(time_keep / dt)

        # Apply rollout observations to the propagated post-coverage belief.
        # Writing them into new_node.infomap here would be lost when we assign
        # new_node.infomap = infomap_after_cov below.
        infomap_after_cov.id_tracker[target_id].pseudo_observation(node.obs_cov)
        for i in range(frame_keep):
            infomap_after_cov.propagate_all(dt)
            infomap_after_cov.id_tracker[target_id].pseudo_observation(node.obs_cov)
        # infomap_after_cov.id_tracker[target_id].re_init_to_mean(new_node.reinit_cov)
        new_node.history.append((target_id, True))
        new_node.visited_target_found = True

    new_node.infomap = infomap_after_cov
    new_node.visited_target_id = target_id
    new_node.action_count = {key: 0 for key in new_node.action_set}
    new_node.action_values = {key: 0 for key in new_node.action_set}
    new_node.drone_state = infomap_after_cov.id_tracker[target_id].mean_state[0:2]
    new_node.remain_budget = new_node.remain_budget - arrival_time - time_spent - time_keep
    new_node.parent_node = node
    new_node.node_depth += 1
    new_node.uncertainty = infomap_after_cov.get_overall_std()

    # print(f"return new node")
    return new_node

def simulation(node:tree_node):
    if node.remain_budget <= 0.1:
        return node.uncertainty
    
    # history not in tree, node is newly added
    if node.newly_added:
        # print(f"newly added a node with history {node.history} and available actions {node.action_set}")
        node.newly_added = False
        if node.replan_w_target is None:
            # add all actions
            for action in node.action_set:
                node.action_nodes[action] = action_node(node, action, est_param=node.r)
                # print(f"add action {action} in tree for history {node.history}")
        else:
            node.action_nodes[node.replan_w_target] = action_node(node, node.replan_w_target, est_param=node.r)
            # print(f"rp: add action {node.replan_w_target} in tree")
        # return a rollout value of this node for the first time
        return rollout(node)
    
    # in case all targets are lost, no action to pick, just rollout this desparate state
    if not node.action_set:
        return rollout(node)

    def choose_action():
        # print(f"choose action with history {node.history}")
        # pick an action
        for action in node.action_nodes.values():
            if action.visit_count == 0:
                return action

        # print(f"total visit count {node.total_visit_count}")
        # print(f"c param is {node.c}")

        def action_priority(action: action_node):
            exploitation = action.value
            exploration = node.c * np.sqrt(np.log(node.total_visit_count) / action.visit_count)
            # print(f"action {action.action} value = {action.value}, vc = {action.visit_count}, explore = {exploration}")
            return exploitation + exploration

        best_action = max(node.action_nodes.values(), key=action_priority)
        return best_action
    a:action_node = choose_action()

    # print(f"choose action {a.action}")

    if not ((a.result[0] is None) ^ (a.result[1] is None)):
        # both found and not found tried, or neither tried, so sample with uni random
        p_sample = np.random.uniform(0, 1)
        # print(f"sampled p is {p_sample}")
        # print(f"prob catch is {a.prob_catch}")
    elif (a.result[0] is None) and (a.action != node.visited_target_id):
        # never tried not found case, force it to be not found
        # when the action is keep the target just found, then it must have found it
        p_sample = 1
    else:
        # never tried found case, force it to be found
        p_sample = a.prob_catch / 2

    if p_sample > a.prob_catch:
        time_cost = a.loss_time
        if a.result[0] is None:
            a.result[0] = action_to_next_state(node, a.action, False, time_cost)
        next_node = a.result[0]
        # print(f"miss case from sampling, action is {a.action} and time_cost is {time_cost}")
        # print(f"history is {node.history} and remain budget is {next_node.remain_budget}")
    else:
        if node.remain_budget < a.catch_time:
            time_cost = a.catch_time
            if a.result[1] is None:
                a.result[1] = action_to_next_state(node, a.action, True, time_cost)
            next_node = a.result[1]
            # print(f"miss case from catch time, action is {a.action} and time_cost is {time_cost}")
            # print(f"history is {node.history} and remain budget is {next_node.remain_budget}")
        else:
            time_cost = a.catch_time
            if a.result[1] is None:
                a.result[1] = action_to_next_state(node, a.action, True, time_cost)
            next_node = a.result[1]
            # print(f"find case")

    # if next_node.history[-1][1] == "keep":
    #     print(f"next node is {next_node.history}")
    # uncertainty, not reward
    R_cov = simulation(next_node)

    a.visit_count += 1
    a.value = a.value + (-R_cov - a.value) / a.visit_count

    # update it in the list
    node.action_values[a.action] = a.value
    node.action_count[a.action] = a.visit_count
    node.total_visit_count += 1

    # R_cov, rollout uncertainty stay consistent as uncertainty, and function returns, and inverted when calculate value.
    return R_cov

class mcts_mdp_planner:
    def __init__(self, init_node, plan_time):
        self.root_node:tree_node = init_node
        self.plan_time = plan_time

    def search_once(self):
        simulation(self.root_node)

    def search_until_plantime(self):
        time_start = time.time()
        last_sec = time.time()
        sec_display = 0
        while time.time() - time_start < self.plan_time:
            if time.time() - time_start >= sec_display:
                print(f"\rplanning... {sec_display}/{self.plan_time} sec", end="")
                sec_display += 1
            self.search_once()
        print(f"\rplanning... {sec_display}/{self.plan_time} sec")

    def output_policy(self):
        next_action = max(self.root_node.action_values, key=self.root_node.action_values.get)

        state_if_loss = self.root_node.action_nodes[next_action].result[0]
        state_if_find = self.root_node.action_nodes[next_action].result[1]
        if state_if_loss is not None:
            if len(self.root_node.action_set) == 1:
                if_not_found_action = -2
            else:
                if_not_found_action = max(state_if_loss.action_values, key=state_if_loss.action_values.get)
        else:
            if_not_found_action = None

        if state_if_find is not None:
            if_found_action = max(state_if_find.action_values, key=state_if_find.action_values.get)
        else:
            if_found_action = None

        return next_action, if_not_found_action, if_found_action
