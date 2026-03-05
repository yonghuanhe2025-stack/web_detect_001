from __future__ import annotations

"""Trajectory visualization utilities.

Outputs required by the user spec:
1) Three comparison figures: GT / Pred / Overlay.
2) A merged trajectory video that shows only the latest 300 points and
   older points gradually fade.

The plotting is done in ENU (meters) for readability.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class TrajXY:
    x: np.ndarray  # East (m)
    y: np.ndarray  # North (m)


def _fade_colors(n: int, base: str, min_alpha: float = 0.08, max_alpha: float = 0.98):
    """Return RGBA colors with alpha increasing from old->new."""
    from matplotlib.colors import to_rgba

    if n <= 0:
        return []
    rgba = np.array(to_rgba(base))
    alphas = np.linspace(min_alpha, max_alpha, n)
    colors = []
    for a in alphas:
        c = rgba.copy()
        c[3] = float(a)
        colors.append(tuple(c))
    return colors


def plot_three(gt: TrajXY, pred: TrajXY, out_dir: Path, prefix: str = "traj") -> Tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_gt = out_dir / f"{prefix}_gt.png"
    p_pr = out_dir / f"{prefix}_pred.png"
    p_ov = out_dir / f"{prefix}_overlay.png"

    def _set_ax(ax):
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("E (m)")
        ax.set_ylabel("N (m)")

    # GT
    plt.figure(figsize=(5, 5))
    ax = plt.gca()
    _set_ax(ax)
    ax.plot(gt.x, gt.y, linewidth=1.2)
    ax.set_title("Ground Truth Trajectory")
    plt.tight_layout()
    plt.savefig(p_gt, dpi=170)
    plt.close()

    # Pred
    plt.figure(figsize=(5, 5))
    ax = plt.gca()
    _set_ax(ax)
    ax.plot(pred.x, pred.y, linewidth=1.2)
    ax.set_title("Predicted Trajectory")
    plt.tight_layout()
    plt.savefig(p_pr, dpi=170)
    plt.close()

    # Overlay
    plt.figure(figsize=(5, 5))
    ax = plt.gca()
    _set_ax(ax)
    ax.plot(gt.x, gt.y, linewidth=1.2, label="GT")
    ax.plot(pred.x, pred.y, linewidth=1.2, label="Pred")
    ax.legend()
    ax.set_title("Overlay (GT vs Pred)")
    plt.tight_layout()
    plt.savefig(p_ov, dpi=170)
    plt.close()

    return p_gt, p_pr, p_ov


def _draw_frame(gt: TrajXY, pred: TrajXY, i: int, max_points: int = 300) -> np.ndarray:
    """Create a merged (1x3) RGB frame as numpy array."""
    start = max(0, i - max_points + 1)
    gt_x = gt.x[start : i + 1]
    gt_y = gt.y[start : i + 1]
    pr_x = pred.x[start : i + 1]
    pr_y = pred.y[start : i + 1]
    n = len(gt_x)

    # Colors with fading tail
    gt_cols = _fade_colors(n, "green")
    pr_cols = _fade_colors(n, "red")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    titles = ["GT", "Pred", "Overlay"]
    for ax, title in zip(axes, titles):
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("E (m)")
        ax.set_ylabel("N (m)")
        ax.set_title(title)

    # GT scatter
    axes[0].scatter(gt_x, gt_y, s=10, c=gt_cols, linewidths=0)
    # Pred scatter
    axes[1].scatter(pr_x, pr_y, s=10, c=pr_cols, linewidths=0)
    # Overlay
    axes[2].scatter(gt_x, gt_y, s=10, c=gt_cols, linewidths=0)
    axes[2].scatter(pr_x, pr_y, s=10, c=pr_cols, linewidths=0)

    plt.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
    plt.close(fig)
    return img


def make_merged_video(
    gt: TrajXY,
    pred: TrajXY,
    out_path: Path,
    fps: int = 10,
    max_points: int = 300,
) -> Path:
    """Write a merged trajectory video.

    Prefer mp4; if ffmpeg isn't available, fall back to gif.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(gt.x), len(pred.x))
    if n <= 1:
        raise RuntimeError("Not enough points for video")

    # Try mp4
    try:
        import imageio.v2 as imageio

        mp4_path = out_path.with_suffix(".mp4")
        with imageio.get_writer(str(mp4_path), fps=fps) as writer:
            for i in range(n):
                frame = _draw_frame(gt, pred, i, max_points=max_points)
                writer.append_data(frame)
        return mp4_path
    except Exception:
        # Fallback to GIF
        import imageio.v2 as imageio

        gif_path = out_path.with_suffix(".gif")
        frames = [_draw_frame(gt, pred, i, max_points=max_points) for i in range(n)]
        imageio.mimsave(str(gif_path), frames, fps=fps)
        return gif_path
