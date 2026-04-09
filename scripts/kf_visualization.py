import matplotlib.pyplot as plt
from scipy.stats import chi2
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Ellipse
import numpy as np

def vis_kf_ellipse(kf_tracker, color):
    mean_x, mean_y = kf_tracker.mean_state[:2]
    
    cov_xy = kf_tracker.cov_state[:2, :2]

    confidence_levels = [0.4, 0.9, 0.998]
    chi_square_values = [chi2.ppf(confidence, 2) for confidence in confidence_levels]

    ellipses = []
    alphas = [0.8, 0.5, 0.2]

    for chi_square_value, alpha in zip(chi_square_values, alphas):
        eigenvalues, eigenvectors = np.linalg.eig(cov_xy)
        angle = np.arctan2(*eigenvectors[:,0][::-1])
        
        width, height = 2 * np.sqrt(eigenvalues * chi_square_value)
        
        ellipse = Ellipse(xy=(mean_x, mean_y), width=width, height=height, angle=np.degrees(angle), edgecolor=None, facecolor=color, lw=1, alpha=alpha)
        ellipses.append(ellipse)
    
    return ellipses

def vis_info_map(info_map):
    """
    Visualize all particle tracker in an InfoMap with different colors.
    
    Args:
    - info_map: An instance of InfoMap.
    """
    artists = []
    colors = plt.cm.rainbow(np.linspace(0, 0.8, len(info_map.id_tracker)))
    for i, (id_, tracker) in enumerate(info_map.id_tracker.items()):
        ellipses = vis_kf_ellipse(tracker, colors[i])
        artists.extend(ellipses)

    # plt.axis('equal')
    # plt.grid(True)

    return artists

def animate_info_map_sequence(info_maps, xlim = (-1000, 1000), ylim = (-1000, 1000)):
    fig, ax = plt.subplots()
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # Animation update function
    num_frames = len(info_maps)
    def update(frame):
        ax.clear()  # Clear previous frame
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid(True)
        
        # Visualize the current InfoMap
        info_map = info_maps[frame]
        ellipses = vis_info_map(info_map)
        for ellipse in ellipses:
            ax.add_patch(ellipse)

    # Create animation
    ani = FuncAnimation(fig, update, frames=num_frames, repeat=True)

    plt.show()

def animate_node_sequence(nodes, xlim = (-1000, 1000), ylim = (-1000, 1000)):
    fig, ax = plt.subplots()
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # Animation update function
    num_frames = len(nodes)
    def update(frame):
        ax.clear()  # Clear previous frame
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid(True)
        
        # Visualize the current InfoMap
        info_map = nodes[frame].infomap
        ellipses = vis_info_map(info_map)
        for ellipse in ellipses:
            ax.add_patch(ellipse)

    # Create animation
    ani = FuncAnimation(fig, update, frames=num_frames, repeat=True, interval=1000)

    plt.show()