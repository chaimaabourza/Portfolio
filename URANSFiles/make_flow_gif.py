#!/usr/bin/env python3
"""Create an animated GIF from the saved flow_U0002.npz cylinder-flow snapshots."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

WORK = Path(tempfile.gettempdir()) / "trainingdata_fvm"
WORK.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(WORK / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


DEFAULT_NPZ = Path("/Users/chaimaabourza/Desktop/URT/LaminarfloW/flow_U0002.npz")


def scalar(data: np.lib.npyio.NpzFile, name: str, default: float = 0.0) -> float:
    if name not in data:
        return default
    return float(np.asarray(data[name]).item())


def selected_indices(
    time_star: np.ndarray,
    start_star: float | None,
    end_star: float | None,
    stride: int,
) -> np.ndarray:
    mask = np.ones(time_star.shape, dtype=bool)
    if start_star is not None:
        mask &= time_star >= start_star
    if end_star is not None:
        mask &= time_star <= end_star
    indices = np.flatnonzero(mask)[::stride]
    if indices.size == 0:
        raise ValueError("No snapshots selected; adjust --start-star/--end-star/--frame-stride")
    return indices


def frame_fields(
    data: np.lib.npyio.NpzFile,
    shape: tuple[int, int],
    solid: np.ndarray,
    index: int,
) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    u = data["u"][index].reshape(shape).astype(float)
    v = data["v"][index].reshape(shape).astype(float)
    omega = data["vorticity"][index].reshape(shape).astype(float)
    speed = np.ma.masked_where(solid, np.hypot(u, v))
    omega_masked = np.ma.masked_where(solid, omega)
    return speed, omega_masked


def render_gif(args: argparse.Namespace) -> None:
    data = np.load(args.npz)
    shape = tuple(int(v) for v in data["grid_shape"])
    diameter = scalar(data, "diameter", 1.0)
    x_d = data["x_axis"].astype(float) / diameter
    y_d = data["y_axis"].astype(float) / diameter
    time_star = data["time_star"].astype(float)
    solid = data["solid_mask"].reshape(shape).astype(bool)
    indices = selected_indices(time_star, args.start_star, args.end_star, args.frame_stride)

    center = (0.0, 0.0)
    radius = 0.5
    extent = [x_d[0], x_d[-1], y_d[0], y_d[-1]]
    x_max = min(x_d[-1], args.plot_downstream_d) if args.plot_downstream_d is not None else x_d[-1]

    speed_samples: list[np.ndarray] = []
    omega_samples: list[np.ndarray] = []
    Xd, Yd = np.meshgrid(x_d, y_d)
    wake_region = (~solid) & (Xd > center[0] + 0.7) & (Xd < x_max) & (np.abs(Yd - center[1]) < 2.2)
    for idx in indices:
        u = data["u"][idx].reshape(shape).astype(float)
        v = data["v"][idx].reshape(shape).astype(float)
        omega = data["vorticity"][idx].reshape(shape).astype(float)
        speed_samples.append(np.hypot(u[~solid], v[~solid]))
        omega_samples.append(np.abs(omega[wake_region]))

    speed_values = np.concatenate(speed_samples)
    omega_values = np.concatenate([values[np.isfinite(values)] for values in omega_samples])
    speed_limit = max(float(np.percentile(speed_values, 99.0)), 1.0e-9)
    omega_limit = max(float(np.percentile(omega_values, 98.0)), 1.0e-9)

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.4), sharex=True, constrained_layout=True)
    first = int(indices[0])
    first_speed, first_omega = frame_fields(data, shape, solid, first)
    speed_image = axes[0].imshow(
        first_speed,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="turbo",
        vmin=0.0,
        vmax=speed_limit,
        interpolation="nearest",
    )
    omega_image = axes[1].imshow(
        first_omega,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="coolwarm",
        vmin=-omega_limit,
        vmax=omega_limit,
        interpolation="nearest",
    )
    for ax in axes:
        ax.add_patch(Circle(center, radius, facecolor="0.05", edgecolor="black", linewidth=0.9))
        ax.set_xlim(x_d[0], x_max)
        ax.set_ylim(args.y_min_d, args.y_max_d)
        ax.set_ylabel("y / D")
    axes[0].set_title("speed magnitude (m/s)")
    axes[1].set_title("out-of-plane vorticity / wake rotation (1/s)")
    axes[1].set_xlabel("x / D")
    fig.colorbar(speed_image, ax=axes[0], pad=0.012, label="speed magnitude (m/s)")
    fig.colorbar(omega_image, ax=axes[1], pad=0.012, label="vorticity (1/s)")

    frames: list[Image.Image] = []
    for idx in indices:
        speed, omega = frame_fields(data, shape, solid, int(idx))
        speed_image.set_data(speed)
        omega_image.set_data(omega)
        fig.suptitle(
            f"FVM circular-cylinder flow, Re_D={scalar(data, 'reynolds', 0.0):.1f}, "
            f"t*={time_star[idx]:.2f}",
            fontsize=13,
        )
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frame = Image.fromarray(rgba).convert("P", palette=Image.Palette.ADAPTIVE)
        frames.append(frame)

    plt.close(fig)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / args.fps))
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"wrote {args.output}")
    print(f"frames={len(frames)}, fps={args.fps:g}, t*={time_star[indices[0]]:.3g}..{time_star[indices[-1]]:.3g}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "npz",
        nargs="?",
        type=Path,
        default=DEFAULT_NPZ,
        help=f"saved cylinder-flow .npz dataset; default: {DEFAULT_NPZ}",
    )
    parser.add_argument("--output", type=Path, required=True, help="output GIF path")
    parser.add_argument("--start-star", type=float, default=5.0, help="first t* to include")
    parser.add_argument("--end-star", type=float, default=None, help="last t* to include")
    parser.add_argument("--frame-stride", type=int, default=1, help="use every Nth saved snapshot")
    parser.add_argument("--fps", type=float, default=8.0, help="animated GIF frames per second")
    parser.add_argument("--plot-downstream-d", type=float, default=18.0, help="crop plot at downstream x/D")
    parser.add_argument("--y-min-d", type=float, default=-5.0, help="lower y/D plot limit")
    parser.add_argument("--y-max-d", type=float, default=5.0, help="upper y/D plot limit")
    args = parser.parse_args()
    if args.frame_stride < 1:
        parser.error("--frame-stride must be at least 1")
    if args.fps <= 0.0:
        parser.error("--fps must be positive")
    if args.y_min_d >= args.y_max_d:
        parser.error("--y-min-d must be less than --y-max-d")
    return args


def main() -> None:
    render_gif(parse_args())


if __name__ == "__main__":
    main()