import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from kf_visualization import *
from matplotlib.patches import Ellipse, Circle
import numpy as np
import matplotlib.patches as patches

def setup_plot_targets(ax, env):
    ax.set_title('Target Positions and Velocities in Environment')
    ax.set_xlabel('X position')
    ax.set_ylabel('Y position')
    ax.grid(True)
    ax.axis('equal')

    num_targets = len(env.targets)
    colors = plt.cm.viridis(np.linspace(0, 1, num_targets))

    points = []
    quivers = []
    for target, color in zip(env.targets, colors):
        point, = ax.plot(target.x, target.y, 'o', color=color, markersize=10, markeredgecolor='black', label=f'Target ID: {target.id}')
        quiver = ax.quiver(target.x, target.y, target.vx, target.vy, color=color, angles='xy', scale_units='xy', scale=1, width=0.005)
        points.append(point)
        quivers.append(quiver)

    ax.legend()
    return points, quivers

def setup_plot_w_tracker(ax, env, infomap):
    ax.set_title('Target Positions and Velocities in Environment')
    ax.set_xlabel('X position')
    ax.set_ylabel('Y position')
    ax.grid(True)
    ax.axis('equal')

    num_targets = len(env.targets)
    colors = plt.cm.viridis(np.linspace(0, 1, num_targets))

    points = []
    quivers = []
    ellipses = []
    for target, color in zip(env.targets, colors):
        point, = ax.plot(target.x, target.y, 'o', color=color, markersize=10, markeredgecolor='black', label=f'Target ID: {target.id}')
        quiver = ax.quiver(target.x, target.y, target.vx, target.vy, color=color, angles='xy', scale_units='xy', scale=1, width=0.005)
        points.append(point)
        quivers.append(quiver)

    ellipses = vis_info_map(infomap)
    for ellipse in ellipses:
        ax.add_patch(ellipse)
    ax.legend()
    return points, quivers, ellipses

def generate_frame_visualization(ax, env, infomap, path, path2=[], planner = None):
    ax.clear()  # Clear the previous content of the axis
    ax.set_title('Target Positions and Velocities in Environment')
    ax.set_xlabel('X', fontsize = 14)
    ax.set_ylabel('Y', fontsize = 14)
    ax.grid(True)
    ax.axis('equal')

    num_targets = len(env.targets)
    colors = plt.cm.rainbow(np.linspace(0, 0.8, num_targets))

    # Plot targets
    for target, color in zip(env.targets, colors):
        ax.plot(target.x, target.y, 'o', color=color, markersize=8, markeredgecolor='black', label=f'Target {target.id}')
        ax.quiver(target.x, target.y, target.vx, target.vy, color=color, angles='xy', scale_units='xy', scale=1, width=0.005)

    # Plot ellipses from the info map
    ellipses = vis_info_map(infomap)
    for ellipse in ellipses:
        ax.add_patch(ellipse)

    if path and not path2:
        path_x = [pose.x for pose in path]
        path_y = [pose.y for pose in path]
        if planner == "mcts":
            ax.plot(path_x, path_y, 'g--', label='MCTS Path')  # Dotted line in black
        elif planner == "greedy":
            ax.plot(path_x, path_y, 'r--', label='Greedy Path')  # Dotted line in black
        else:
            ax.plot(path_x, path_y, 'k--', label='Agent Path')  # Dotted line in black
    
    if path and path2:
        path_x = [pose.x for pose in path]
        path_y = [pose.y for pose in path]
        ax.plot(path_x, path_y, 'r--', label='MCTS Path')  # Dotted line in black

        path_2x = [pose.x for pose in path2]
        path_2y = [pose.y for pose in path2]
        ax.plot(path_2x, path_2y, 'g--', label='Greedy Path')  # Dotted line in black

    agent_pose = env.agent_pose  # Assuming agent_pose has attributes x and y
    sense_range = env.sense_range  # Get the sense range from the environment

    # Add a dotted circle around the agent's pose
    circle = patches.Circle((agent_pose.x, agent_pose.y), sense_range, color='black', fill=False, linestyle='-', label='Agent FOV', zorder=4)
    ax.add_patch(circle)

    # Add a point marker for the drone pose at the center of the circle
    ax.plot(agent_pose.x, agent_pose.y, 'ko', markersize=2, label='Drone Pose', zorder=4)  # Red point marker

    # ax.legend()


def generate_simple_fig_visualization(ax, env, infomap, path):
    ax.clear()  # Clear the previous content of the axis
    # ax.set_title('Target Positions and Velocities in Environment')
    # ax.set_xlabel('X position')
    # ax.set_ylabel('Y position')
    ax.grid(True)
    ax.axis('equal')

    num_targets = len(env.targets)
    # colors = plt.cm.viridis(np.linspace(0, 1, num_targets))

    # # Plot targets
    # for target, color in zip(env.targets, colors):
    #     ax.plot(target.x, target.y, 'o', color=color, markersize=10, markeredgecolor='black', label=f'Target ID: {target.id}')
    #     ax.quiver(target.x, target.y, target.vx, target.vy, color=color, angles='xy', scale_units='xy', scale=1, width=0.005)

    # Plot ellipses from the info map
    ellipses = vis_info_map(infomap)
    # ellipses[3].set_facecolor("green")
    # ellipses[4].set_facecolor("green")
    # ellipses[5].set_facecolor("green")
    for ellipse in ellipses:
        ax.add_patch(ellipse)

    if path:
        path_x = [pose.x for pose in path]
        path_y = [pose.y for pose in path]
        ax.plot(path_x, path_y, linestyle='--', color='black', label='Agent Path')  # Dotted line in black

    agent_pose = env.agent_pose  # Assuming agent_pose has attributes x and y
    sense_range = env.sense_range  # Get the sense range from the environment

    # Add a dotted circle around the agent's pose
    circle = patches.Circle((agent_pose.x, agent_pose.y), sense_range, color='blue', fill=False, linestyle='--', label='Field of View')
    # ax.add_patch(circle)

    # Add a point marker for the drone pose at the center of the circle
    ax.plot(agent_pose.x, agent_pose.y, 'bo', markersize=8, label='Drone Pose')  # Red point marker

    # ax.legend()

def setup_plot_w_waypoints(ax, env, infomap, waypoints = []):
    ax.set_title('Target Positions and Velocities in Environment')
    ax.set_xlabel('X position')
    ax.set_ylabel('Y position')
    ax.grid(True)
    ax.axis('equal')

    num_targets = len(env.targets)
    colors = plt.cm.viridis(np.linspace(0, 1, num_targets))

    points = []
    quivers = []
    ellipses = []
    for target, color in zip(env.targets, colors):
        point, = ax.plot(target.x, target.y, 'o', color=color, markersize=10, markeredgecolor='black', label=f'Target ID: {target.id}')
        quiver = ax.quiver(target.x, target.y, target.vx, target.vy, color=color, angles='xy', scale_units='xy', scale=1, width=0.005)
        points.append(point)
        quivers.append(quiver)

    ellipses = vis_info_map(infomap)
    for ellipse in ellipses:
        ax.add_patch(ellipse)
    ax.legend()

    path, = ax.plot([], [], '--')
    return points, quivers, ellipses, path

def setup_plot_full(ax, env, infomap, waypoints = []):
    ax.set_title('Target Positions and Velocities in Environment')
    ax.set_xlabel('X position')
    ax.set_ylabel('Y position')
    ax.grid(True)
    ax.axis('equal')

    num_targets = len(env.targets)
    colors = plt.cm.viridis(np.linspace(0, 1, num_targets))

    points = []
    quivers = []
    ellipses = []
    for target, color in zip(env.targets, colors):
        point, = ax.plot(target.x, target.y, 'o', color=color, markersize=10, markeredgecolor='black', label=f'Target ID: {target.id}')
        quiver = ax.quiver(target.x, target.y, target.vx, target.vy, color=color, angles='xy', scale_units='xy', scale=1, width=0.005)
        points.append(point)
        quivers.append(quiver)

    ellipses = vis_info_map(infomap)
    for ellipse in ellipses:
        ax.add_patch(ellipse)
    ax.legend()

    dront_scan_r = 50
    drone_circle = Circle((0, 0), dront_scan_r, color='red', alpha=0.5)
    drone_point = ax.add_patch(drone_circle)

    path, = ax.plot([], [], '-')
    
    return points, quivers, ellipses, path, drone_point

def manual_update_targets(points, quivers, env, fig):
    for point, quiver, target in zip(points, quivers, env.targets):
        point.set_data(target.x, target.y)  # Update point position
        quiver.set_offsets([target.x, target.y])  # Update quiver position
        quiver.set_UVC(10 * target.vx, 10 * target.vy)  # Update quiver direction and magnitude
    print("drawing new frame")
    # plt.draw()
    fig.canvas.flush_events()  # Process GUI events

def manual_update_w_tracker(points, quivers, ellipses, env, infomap, fig):
    for point, quiver, target in zip(points, quivers, env.targets):
        point.set_data(target.x, target.y)  # Update point position
        quiver.set_offsets([target.x, target.y])  # Update quiver position
        quiver.set_UVC(10 * target.vx, 10 * target.vy)  # Update quiver direction and magnitude
    
    it = iter(ellipses)
    for id_, tracker in infomap.id_tracker.items():
        mean_x, mean_y = tracker.mean_state[:2]
        cov_xy = tracker.cov_state[:2, :2]
        confidence_levels = [0.3, 0.75, 0.98]
        chi_square_values = [chi2.ppf(confidence, 2) for confidence in confidence_levels]

        for chi_square_value, ellipse in zip(chi_square_values, it):
            eigenvalues, eigenvectors = np.linalg.eig(cov_xy)
            angle = np.arctan2(*eigenvectors[:,0][::-1])
            width, height = 2 * np.sqrt(eigenvalues * chi_square_value)
            ellipse.set_center((mean_x, mean_y))
            ellipse.width = width
            ellipse.height = height
            ellipse.angle = np.degrees(angle)
    
    fig.canvas.flush_events()  # Process GUI events

def manual_update_w_waypoints(points, quivers, ellipses, env, infomap, path, waypoints, fig):
    for point, quiver, target in zip(points, quivers, env.targets):
        point.set_data(target.x, target.y)  # Update point position
        quiver.set_offsets([target.x, target.y])  # Update quiver position
        quiver.set_UVC(10 * target.vx, 10 * target.vy)  # Update quiver direction and magnitude
    
    it = iter(ellipses)
    for id_, tracker in infomap.id_tracker.items():
        mean_x, mean_y = tracker.mean_state[:2]
        cov_xy = tracker.cov_state[:2, :2]
        confidence_levels = [0.3, 0.75, 0.98]
        chi_square_values = [chi2.ppf(confidence, 2) for confidence in confidence_levels]

        for chi_square_value, ellipse in zip(chi_square_values, it):
            eigenvalues, eigenvectors = np.linalg.eig(cov_xy)
            angle = np.arctan2(*eigenvectors[:,0][::-1])
            width, height = 2 * np.sqrt(eigenvalues * chi_square_value)
            ellipse.set_center((mean_x, mean_y))
            ellipse.width = width
            ellipse.height = height
            ellipse.angle = np.degrees(angle)
    
    x_data = [wp.x for wp in waypoints]
    y_data = [wp.y for wp in waypoints]

    path.set_data(x_data, y_data)
    
    fig.canvas.flush_events()

def manual_update_full(points, quivers, ellipses, drone_point, env, infomap, path, waypoints, fig, ax):
    for point, quiver, target in zip(points, quivers, env.targets):
        point.set_data(target.x, target.y)  # Update point position
        quiver.set_offsets([target.x, target.y])  # Update quiver position
        quiver.set_UVC(10 * target.vx, 10 * target.vy)  # Update quiver direction and magnitude
    
    it = iter(ellipses)
    for id_, tracker in infomap.id_tracker.items():
        mean_x, mean_y = tracker.mean_state[:2]
        cov_xy = tracker.cov_state[:2, :2]
        confidence_levels = [0.3, 0.75, 0.98]
        chi_square_values = [chi2.ppf(confidence, 2) for confidence in confidence_levels]

        for chi_square_value, ellipse in zip(chi_square_values, it):
            eigenvalues, eigenvectors = np.linalg.eig(cov_xy)
            angle = np.arctan2(*eigenvectors[:,0][::-1])
            width, height = 2 * np.sqrt(eigenvalues * chi_square_value)
            ellipse.set_center((mean_x, mean_y))
            ellipse.width = width
            ellipse.height = height
            ellipse.angle = np.degrees(angle)
    
    x_data = [wp.x for wp in waypoints]
    y_data = [wp.y for wp in waypoints]

    path.set_data(x_data, y_data)

    if waypoints:
        drone_point.set_center((x_data[0], y_data[0]))
    
    # half_width = 1750
    # ax.set_xlim(mean_x - half_width, mean_x + half_width)
    # ax.set_ylim(mean_y - half_width, mean_y + half_width)
    fig.canvas.flush_events()

def vis_env(environment):
    # Extract x and y coordinates and velocities of each target
    x_coords = [target.x for target in environment.targets]
    y_coords = [target.y for target in environment.targets]
    vx = [target.vx for target in environment.targets]
    vy = [target.vy for target in environment.targets]
    
    num_targets = len(environment.targets)
    colors = plt.cm.viridis(np.linspace(0, 1, num_targets))
    ids = [target.id for target in environment.targets]

    plt.figure(figsize=(10, 10))
    
    for i in range(num_targets):
        plt.scatter(x_coords[i], y_coords[i], color=[colors[i]], s=100, edgecolors='black', label=f'Target ID: {ids[i]}')
        plt.quiver(x_coords[i], y_coords[i], vx[i], vy[i], color=[colors[i]], angles='xy', scale_units='xy', scale=1, width=0.005)

    plt.title('Target Positions and Velocities in Environment')
    plt.xlabel('X position')
    plt.ylabel('Y position')
    plt.xlim(-20, 20)
    plt.ylim(-20, 20)
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.show()
