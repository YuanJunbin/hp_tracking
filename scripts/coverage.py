import numpy as np
from scipy.stats import chi2
from copy import deepcopy

from kf_target_tracker import KfTargetTracker

def estimate_cov_time(tracker, drone_speed, sensor_width):
    time_coverage = 0
    p_incre_thres = 0.0
    max_prob_reached = False
    tracker_copy = deepcopy(tracker)
    p_find_t_1 = 0.0
    cdf_time = [0.0]
    while (not max_prob_reached):
        time_coverage += tracker.time_step
        tracker_copy.propagate_onestep()
        p_find_t = est_cov_prob_propagated_tracker(tracker, drone_speed, sensor_width, time_coverage)
        
        if (p_find_t < p_find_t_1 + p_incre_thres):
            max_prob_reached = True
            break
        
        cdf_time.append(p_find_t)
    cdf_time = np.array(cdf_time)
    pdf_time = np.array(cdf_time[1:] - cdf_time[:-1])
    return cdf_time, pdf_time, cdf_time[-1]

def expect_cov_time(tracker, drone_speed, sensor_width):
    time_coverage = 0
    p_incre_thres = 0.005
    max_prob_reached = False
    tracker_copy = deepcopy(tracker)
    p_find_t_1 = 0.0
    cdf_time = [0.0]
    
    while (not max_prob_reached):
        time_coverage += tracker.time_step
        tracker_copy.propagate_onestep()
        p_find_t = est_cov_prob_propagated_tracker(tracker_copy, drone_speed, sensor_width, time_coverage)
        
        if (p_find_t <= p_find_t_1 + p_incre_thres):
            max_prob_reached = True
            break

        # print(f"estimation: after time {time_coverage}, the probability of finding the target is {p_find_t}")
        
        cdf_time.append(p_find_t)
        p_find_t_1 = p_find_t
    
    dt = tracker.time_step
    cdf_time = np.array(cdf_time)
    max_cover_p = cdf_time[-1]
    cdf_time = cdf_time / max_cover_p
    pdf_time = np.diff(cdf_time) / dt

    E_time = np.sum([(t + 0.5) * dt * pd for t, pd in enumerate(pdf_time)]) * dt

    return E_time

def est_prob_and_giveup_time_debug(tracker, drone_speed, sensor_width, init_captured_area = 0.0, p_thres = 0.0005):
    time_coverage = 0
    giveup_time = 0
    p_effi_thres = p_thres
    p_incre_thres = p_effi_thres * tracker.time_step
    max_prob_reached = False
    tracker_copy = deepcopy(tracker)
    p_find_t_1 = 0.0
    p_find_t_values = [0.0]  # List to store p_find_t values (cdf with max p = max_cover_p < 1, not normalized)
    time_values = [0.0]  # List to store time coverage values
    
    while (not max_prob_reached):
        time_coverage += tracker.time_step
        tracker_copy.propagate_onestep()
        p_find_t = est_cov_prob_propagated_tracker(tracker_copy, drone_speed, sensor_width, time_coverage, init_captured_area)

        # Log the current time and probability, as long as it's increasing the prob
        if (p_find_t > p_find_t_1):
            p_find_t_values.append(p_find_t)
            time_values.append(time_coverage)

        # If the efficiency is low, quit coverage
        if (p_find_t <= p_find_t_1 + p_incre_thres):
            max_prob_reached = True
            giveup_time = time_values[-1]
            break

        p_find_t_1 = p_find_t
    
    max_cover_p = p_find_t_values[-1]

    return max_cover_p, giveup_time, time_values, p_find_t_values

def est_cov_prob_origin_tracker(tracker, drone_speed, sensor_width, time):
    tracker_copy = deepcopy(tracker)
    # Propagate the tracker state to the future time
    tracker_copy.propagate(time)

    # Calculate the area that the drone's sensor covers
    sensor_area = drone_speed * sensor_width * time

    # Extract the position covariance matrix (2x2) for x and y
    pos_cov = tracker_copy.get_pos_var()
    
    # Calculate the determinant of the position covariance matrix
    det_pos_cov = np.linalg.det(pos_cov)
    
    # Calculate the area of the confidence ellipse for a given p
    # A = pi * sqrt(det(Sigma_pos)) * chi2.ppf(p, df=2)
    # We rearrange the formula to solve for p: p = chi2.cdf(A / (pi * sqrt(det(Sigma_pos))), df=2)
    # Where A is the sensor_area and Sigma_pos is the position covariance matrix
    
    p = chi2.cdf(sensor_area / (np.pi * np.sqrt(det_pos_cov)), df=2)

    return p

def est_cov_prob_propagated_tracker(tracker, drone_speed, sensor_width, time, init_captured_area = 0):
    # Calculate the area that the drone's sensor covers
    sensor_area = drone_speed * sensor_width * time + init_captured_area

    # Extract the position covariance matrix (2x2) for x and y
    pos_cov = tracker.get_pos_var()
    
    # Calculate the determinant of the position covariance matrix
    det_pos_cov = np.linalg.det(pos_cov)
    
    # Calculate the area of the confidence ellipse for a given p
    # A = pi * sqrt(det(Sigma_pos)) * chi2.ppf(p, df=2)
    # We rearrange the formula to solve for p: p = chi2.cdf(A / (pi * sqrt(det(Sigma_pos))), df=2)
    # Where A is the sensor_area and Sigma_pos is the position covariance matrix
    
    p = chi2.cdf(sensor_area / (np.pi * np.sqrt(det_pos_cov)), df=2)

    return p