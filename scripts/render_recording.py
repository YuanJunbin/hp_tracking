import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from env_vis import generate_frame_visualization


def load_recording(recording_path):
    recording_path = Path(recording_path).expanduser().resolve()
    with recording_path.open("rb") as f:
        frames = pickle.load(f)

    if not frames:
        raise ValueError(f"Recording is empty: {recording_path}")

    return frames, recording_path


def compute_plot_limits(frames, padding=150.0):
    xs = []
    ys = []
    for frame in frames:
        env = frame["env"]
        xs.append(env.agent_pose.x)
        ys.append(env.agent_pose.y)
        for target in env.targets:
            xs.append(target.x)
            ys.append(target.y)

    x_min = min(xs) - padding
    x_max = max(xs) + padding
    y_min = min(ys) - padding
    y_max = max(ys) + padding
    return (x_min, x_max), (y_min, y_max)


def render_recording(recording_path, output_path=None, fps=10, interval_ms=100, show_uncertainty=True):
    recorded_frames, recording_path = load_recording(recording_path)

    dt = getattr(recorded_frames[0]["env"], "del_t", 0.5)
    time_values = dt * np.arange(len(recorded_frames))
    overall_uncertainty = [frame["info_map"].get_overall_std() for frame in recorded_frames]

    x_limits, y_limits = compute_plot_limits(recorded_frames)

    if show_uncertainty:
        fig, axes = plt.subplots(2, 1, figsize=(10, 12), gridspec_kw={"height_ratios": [2, 1]})
        ax_env, ax_uncertainty = axes
    else:
        fig, ax_env = plt.subplots(figsize=(10, 8))
        ax_uncertainty = None

    if ax_uncertainty is not None:
        ax_uncertainty.set_title("Overall Uncertainty Over Time")
        ax_uncertainty.set_xlabel("Time (s)")
        ax_uncertainty.set_ylabel("U")
        ax_uncertainty.set_xlim(time_values[0], time_values[-1] if len(time_values) > 1 else dt)

        y_min = min(overall_uncertainty)
        y_max = max(overall_uncertainty)
        if np.isclose(y_min, y_max):
            pad = max(1.0, abs(y_min) * 0.05)
        else:
            pad = 0.05 * (y_max - y_min)
        ax_uncertainty.set_ylim(y_min - pad, y_max + pad)
        ax_uncertainty.grid(True)

        uncertainty_trace, = ax_uncertainty.plot([], [], "b-")
        uncertainty_point, = ax_uncertainty.plot([], [], "ro")
    else:
        uncertainty_trace = None
        uncertainty_point = None

    def update(frame_index):
        frame_state = recorded_frames[frame_index]
        current_env = frame_state["env"]
        current_info_map = frame_state["info_map"]

        ax_env.clear()
        generate_frame_visualization(ax_env, current_env, current_info_map, path=current_env.path)
        ax_env.set_xlim(*x_limits)
        ax_env.set_ylim(*y_limits)
        ax_env.set_aspect("equal")
        ax_env.set_title(f"t = {frame_index * dt:.1f} s")

        artists = []
        if uncertainty_trace is not None and uncertainty_point is not None:
            uncertainty_trace.set_data(time_values[: frame_index + 1], overall_uncertainty[: frame_index + 1])
            uncertainty_point.set_data([time_values[frame_index]], [overall_uncertainty[frame_index]])
            artists.extend([uncertainty_trace, uncertainty_point])

        return artists

    animation = FuncAnimation(
        fig,
        update,
        frames=len(recorded_frames),
        repeat=False,
        interval=interval_ms,
        blit=False,
    )

    if output_path is not None:
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        suffix = output_path.suffix.lower()
        if suffix == ".gif":
            animation.save(str(output_path), writer="pillow", fps=fps)
        else:
            animation.save(str(output_path), writer="ffmpeg", fps=fps)
        plt.close(fig)
        return output_path

    plt.show()
    return None


def main():
    parser = argparse.ArgumentParser(description="Render a saved hp_tracking recording to a video or GIF.")
    parser.add_argument("--recording-path", type=str, required=True, help="Path to a pickle generated with --save-recording.")
    parser.add_argument("--output-path", type=str, default=None, help="Output media path. Use .mp4 or .gif. If omitted, opens an interactive preview.")
    parser.add_argument("--fps", type=int, default=10, help="Output frame rate for saved media.")
    parser.add_argument("--interval-ms", type=int, default=100, help="Playback interval between frames.")
    parser.add_argument("--no-uncertainty-plot", action="store_true", help="Render only the environment view without the uncertainty subplot.")
    args = parser.parse_args()

    render_recording(
        recording_path=args.recording_path,
        output_path=args.output_path,
        fps=args.fps,
        interval_ms=args.interval_ms,
        show_uncertainty=not args.no_uncertainty_plot,
    )


if __name__ == "__main__":
    main()
