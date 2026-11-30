"""Evaluate stereo occupancy on a fixed sweep of RoboTHOR viewpoints."""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

import roomtesting as rt

VIEWPOINT_SPACING_CELLS = 3  # Every reachable cell is within 0.75 m along the grid.


def select_viewpoints(free, start):
    """Choose reproducible, well-spaced viewpoints by distance along reachable cells."""
    distances = {tuple(cell): math.inf for cell in np.argwhere(free)}
    if start not in distances:
        raise ValueError("The simulator's reachable grid does not contain spawn.")

    viewpoints = []
    cell = start
    while distances[cell] > VIEWPOINT_SPACING_CELLS:
        viewpoints.append(cell)
        from_viewpoint = {cell: 0}
        for reachable, parent in rt.shortest_path_tree(free, cell).items():
            if parent is not None:
                from_viewpoint[reachable] = from_viewpoint[parent] + 1
            distances[reachable] = min(distances[reachable], from_viewpoint[reachable])
        cell = max(distances, key=lambda candidate: (distances[candidate], candidate))
    return viewpoints


def save_figure(grid, gt_free, viewpoints, scene, output):
    errors = rt.error_map(grid, gt_free)
    rows, cols = np.nonzero(gt_free | (grid != rt.UNKNOWN_CELL))
    estimated = ["#f5f7fa", "#344256", "#c6cbd1"]
    truth = ["#344256", "#f5f7fa"]
    error_colors = ["#c6cbd1", "#a4c5e9", "#85cda5", "#344256", "#da5556", "#ffb657"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    panels = (
        (grid, "Stereo occupancy", estimated, ("Free", "Blocked", "Unknown")),
        (gt_free, "Ground Truth", truth, ("Unreachable", "Reachable")),
        (errors, "Occupancy vs. ground truth", error_colors,
         ("Unknown", "Unmapped reachable", "Correct free", "Correct blocked", "False free", "False blocked")),
    )
    for ax, (data, title, colors, labels) in zip(axes, panels):
        ax.imshow(data, cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xlim(cols.min() - 1, cols.max() + 1)
        ax.set_ylim(rows.max() + 1, rows.min() - 1)
        ax.set_xticks([])
        ax.set_yticks([])
        handles = [Patch(facecolor=color, edgecolor="#88939f", label=label)
                   for color, label in zip(colors, labels)]
        if ax is axes[1]:
            view_rows, view_cols = zip(*viewpoints)
            dots = ax.scatter(view_cols, view_rows, s=9, color="#3464d6", label="Stereo viewpoint")
            handles.append(dots)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06),
                  ncol=2, fontsize=8, frameon=False)
    coverage = rt.grid_quality(grid, gt_free)["coverage"]
    fig.suptitle(f"{scene}  ·  {len(viewpoints)} viewpoints  ·  {coverage:.1%} reachable floor mapped as free")
    fig.subplots_adjust(left=0.035, right=0.97, top=0.85, bottom=0.23, wspace=0.23)
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def evaluate(scene, output):
    rt.SCENE_NAME = scene
    controller, grid, odds, start, _, pitch = rt.init_environment()
    try:
        gt = rt.capture_gt(controller)
        gt_free = gt["gt_free"]
        viewpoints = select_viewpoints(gt_free, start)
        first_frame, _ = rt.sync_stereo_rig(controller)
        mapper = rt.ClassicalStereoMapper.from_frame(first_frame, pitch_deg=pitch)
        # Score stereo evidence without the spawn lock or any motion-derived free cells.
        odds.fill(0)
        yaw = math.degrees(gt["spawn"][2])
        rotation = {"x": 0.0, "y": yaw, "z": 0.0}
        for index, cell in enumerate(viewpoints, 1):
            event = controller.step(action="TeleportFull", position=gt["positions"][cell],
                                    rotation=rotation, horizon=pitch, standing=True)
            pose = event.metadata["agent"]["position"]
            if not event.metadata["lastActionSuccess"] or rt.world_to_grid(gt["spawn"], pose) != cell:
                raise RuntimeError(f"Simulator could not place the camera at {cell}: {event.metadata.get('errorMessage')}")
            rt.scan_all_directions_stereo(controller, mapper, grid, odds, (), cell, None, 0)
            print(f"Viewpoint {index}/{len(viewpoints)}", flush=True)

        rt.threshold_grid(grid, odds, (), None, None)
        errors = rt.error_map(grid, gt_free)
        print(f"Reachable floor mapped as free: {rt.grid_quality(grid, gt_free)['coverage']:.1%}")
        print(f"Reachable cells: {np.count_nonzero(gt_free)}")
        print(f"Unmapped reachable: {np.count_nonzero(errors == rt.E_UNK_REACH)}")
        print(f"False free: {np.count_nonzero(errors == rt.E_FALSE_FREE)}")
        print(f"False blocked: {np.count_nonzero(errors == rt.E_PHANTOM)}")
        save_figure(grid, gt_free, viewpoints, scene, output)
        print(f"Saved {output}", flush=True)
    finally:
        controller.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=rt.SCENE_NAME)
    parser.add_argument("--output", type=Path, default=Path("occupancy_grid.png"))
    args = parser.parse_args()
    evaluate(args.scene, args.output)
