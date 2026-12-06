"""
eval_robothor_nav2_raft.py -- Batch evaluator for slam_test_2_raft.py on RoboTHOR Val1_1..Val3_5.
Supports both RAFT-Stereo (default: deep_raft / realtime preset) and classical SGBM via --method.
Reuses the loaded RAFT-Stereo model across all 15 scenes (with full per-episode state reset) and
reuses an AI2-THOR Controller across each 5-scene apartment group (Val1, Val2, Val3) via
controller.reset(scene=...), recycling once per group (3 Unity launches total) and on any
TimeoutError or frozen-camera detection.
"""
import argparse
import csv
import math
from collections import deque

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Headless rendering; must be set before importing slam_test_2_raft
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import slam_test_2_raft as rt

# =====================================================================
# BENCHMARK CONFIGURATION
# =====================================================================
SCENES = [f"FloorPlan_Val{i}_{j}" for i in range(1, 4) for j in range(1, 6)]
DEFAULT_METHOD = "deep_raft"
BASE_TURN_SEED = 2026
RECYCLE_EVERY = 5  # fresh Controller per apartment group (Val1, Val2, Val3) avoids post-reset camera freeze

ERR_COLORS = ["#d9d9d9", "#c6dbef", "#b8e6b8", "#2c3e50", "#e41a1c", "#ff9f1c"]
ERR_LABELS = [
    "unknown", "reachable unmapped", "free: correct",
    "blocked: correct", "FALSE-FREE (collision risk)", "PHANTOM (blocked, reachable)",
]


def _default_output_paths(method: str):
    prefix = "deep_raft_stereo" if method == "deep_raft" else f"{method}_stereo"
    return f"{prefix}_val_report.pdf", f"{prefix}_val_metrics.csv"


def _safe_stop(controller):
    if controller is not None:
        try:
            controller.stop()
        except Exception:
            pass


def _get_or_reset_mapper(cached_mapper, method: str, frame: np.ndarray, pitch_deg: float,
                         cam_fwd_off: float, preset=None, repo_dir=None,
                         device=None, num_iters=rt.RAFT_ITERS):
    """
    Create the mapper once (avoiding 15 redundant PyTorch checkpoint loads & CUDA warmups),
    then cleanly reset all per-episode state before every scene.
    """
    h, w = frame.shape[:2]
    if cached_mapper is None or cached_mapper.H != h or cached_mapper.W != w:
        mapper = rt.make_mapper(
            method, frame, pitch_deg=pitch_deg, cam_fwd_off=cam_fwd_off,
            preset=preset, repo_dir=repo_dir, device=device, num_iters=num_iters,
        )
    else:
        mapper = cached_mapper
        mapper.oracle_pitch = pitch_deg
        mapper.cam_fwd_off = None if cam_fwd_off is None else float(cam_fwd_off)
        mapper.rng = np.random.default_rng(0)
        mapper.plane, mapper.bad_fits = None, 0
        mapper.blind_frames = 0
        mapper.frozen_frames = 0
        mapper._prev_rgb_left = None
        mapper.last = {}
    if isinstance(mapper, rt.DeepStereoMapper):
        mapper.reset_gpu_peak()
    return mapper


def prepare_scene(controller, scene_name: str):
    """Initialize a Controller once, or reset the existing one to scene_name."""
    rt.SCENE_NAME = scene_name
    if controller is None:
        return rt.init_environment()

    prev_rig = getattr(controller, "_stereo_rig", None)
    controller.reset(scene=scene_name)

    def _horizon(ctrl):
        return float(ctrl.last_event.metadata["agent"].get("cameraHorizon", 0.0))

    # Re-apply LookDown after reset
    ev = controller.step(action="LookDown", degrees=rt.LOOK_DOWN_DEG)
    if not ev.metadata.get("lastActionSuccess", False) or abs(_horizon(controller) - rt.LOOK_DOWN_DEG) > 1.0:
        ev = controller.step(action="LookDown")
    if abs(_horizon(controller) - rt.LOOK_DOWN_DEG) > 1.0:
        rt.recover_sim_camera(controller, rt.LOOK_DOWN_DEG)

    meta = controller.last_event.metadata
    cam_pos = meta["cameraPosition"]
    ag_pos = meta["agent"]["position"]
    yaw_deg = float(meta["agent"]["rotation"]["y"])
    yaw_rad = math.radians(yaw_deg)
    horizon = _horizon(controller)

    # Preserve rig_fwd from initial init_environment() so slam_test_2_raft.py stays the single source of truth
    dx, dz = cam_pos["x"] - ag_pos["x"], cam_pos["z"] - ag_pos["z"]
    init_fwd = dx * math.sin(yaw_rad) + dz * math.cos(yaw_rad)
    cam_fwd_off = (
        float(prev_rig["fwd_off"])
        if prev_rig is not None
        else min(max(init_fwd + 0.04, 0.10), 0.11)
    )
    cam_y_off = float(cam_pos["y"] - ag_pos["y"])
    lever = math.hypot(dx, dz)
    print(f"[reset] {rt.IMG_W}x{rt.IMG_H} cameraHorizon={horizon:.1f} deg, camera_y={cam_pos['y']:.3f} m, "
          f"cam_lever={lever:.3f} m, rig_fwd={cam_fwd_off:.3f} m")

    fwd_x, fwd_z = math.sin(yaw_rad), math.cos(yaw_rad)
    rgt_x, rgt_z = math.cos(yaw_rad), -math.sin(yaw_rad)
    lx = ag_pos["x"] + cam_fwd_off * fwd_x
    lz = ag_pos["z"] + cam_fwd_off * fwd_z
    cy = ag_pos["y"] + cam_y_off
    rot = dict(x=horizon, y=yaw_deg, z=0.0)

    # Re-add the two stereo ThirdPartyCameras (reset clears them in AI2-THOR; guard if retained)
    existing = len(getattr(controller.last_event, "third_party_camera_frames", None) or [])
    if existing < 2:
        controller.step(
            action="AddThirdPartyCamera",
            position=dict(x=lx, y=cy, z=lz),
            rotation=rot,
            fieldOfView=rt.FOV,
        )
        controller.step(
            action="AddThirdPartyCamera",
            position=dict(x=lx + rt.BASELINE * rgt_x, y=cy, z=lz + rt.BASELINE * rgt_z),
            rotation=rot,
            fieldOfView=rt.FOV,
        )
    else:
        controller.step(
            action="UpdateThirdPartyCamera",
            thirdPartyCameraId=0,
            position=dict(x=lx, y=cy, z=lz),
            rotation=rot,
            fieldOfView=rt.FOV,
        )
        controller.step(
            action="UpdateThirdPartyCamera",
            thirdPartyCameraId=1,
            position=dict(x=lx + rt.BASELINE * rgt_x, y=cy, z=lz + rt.BASELINE * rgt_z),
            rotation=rot,
            fieldOfView=rt.FOV,
        )

    controller._stereo_rig = {
        "fwd_off": cam_fwd_off,
        "y_off": cam_y_off,
        "horizon": float(horizon),
        "left_id": 0,
        "right_id": 1,
    }

    size = 2 * rt.HALF_GRID_CELLS + 1
    grid = np.full((size, size), rt.UNKNOWN_CELL, dtype=int)
    log_odds = np.zeros((size, size), dtype=np.float32)
    rob_rc = (rt.HALF_GRID_CELLS, rt.HALF_GRID_CELLS)
    goal_dx, goal_dz = rt.GOAL_OFFSET_M
    exit_rc = (
        int(np.clip(rt.HALF_GRID_CELLS - round(goal_dz / rt.GRID_SIZE), 1, size - 2)),
        int(np.clip(rt.HALF_GRID_CELLS + round(goal_dx / rt.GRID_SIZE), 1, size - 2)),
    )
    log_odds[rob_rc] = rt.VISIT_LOCK
    grid[exit_rc] = rt.EXIT_LOCATION
    grid[rob_rc] = rt.ROBOT_LOCATION
    return controller, grid, log_odds, rob_rc, exit_rc, float(horizon)


# Goal selection and single-scene headless runner
def select_farthest_reachable_goal(gt_free: np.ndarray, start_rc: tuple[int, int]):
    """
    Finds the reachable grid cell in the same 4-connected component as start_rc
    that maximizes Euclidean distance from start_rc.
    Returns (goal_rc, goal_dx_m, goal_dz_m, goal_euclid_m).
    """
    rows, cols = gt_free.shape
    sr, sc = start_rc
    visited = {start_rc}
    q = deque([start_rc])
    while q:
        r, c = q.popleft()
        for dr, dc in rt.CARDINAL_MOVES.values():
            nb = (r + dr, c + dc)
            if 0 <= nb[0] < rows and 0 <= nb[1] < cols and gt_free[nb] and nb not in visited:
                visited.add(nb)
                q.append(nb)

    candidates = [rc for rc in visited if rc != start_rc]
    if not candidates:  # fallback if spawn cell had no 4-connected GT neighbors
        candidates = [
            (int(r), int(c)) for r, c in np.argwhere(gt_free) if (int(r), int(c)) != start_rc
        ]

    # Deterministic tie-breaking via (dist_sq, r, c)
    goal_rc = max(candidates, key=lambda rc: ((rc[0] - sr) ** 2 + (rc[1] - sc) ** 2, rc[0], rc[1]))
    goal_dx_m = (goal_rc[1] - sc) * rt.GRID_SIZE
    goal_dz_m = (sr - goal_rc[0]) * rt.GRID_SIZE
    goal_euclid_m = math.hypot(goal_dx_m, goal_dz_m)
    return goal_rc, goal_dx_m, goal_dz_m, goal_euclid_m


def run_scene(controller, scene_name: str, occ_grid, log_odds, rob_rc, default_exit_rc,
              pitch_deg: float, scene_idx: int = 0, method: str = DEFAULT_METHOD,
              cached_mapper=None, preset=None, repo_dir=None, device=None,
              num_iters=rt.RAFT_ITERS):
    # Deterministic per-scene physical turn noise regardless of scene subset/ordering
    rt.TURN_ACTION_RNG = np.random.default_rng(BASE_TURN_SEED + scene_idx)

    gt = rt.capture_gt(controller)
    true_cam_h = float(controller.last_event.metadata["cameraPosition"]["y"])

    # Override fixed GOAL_OFFSET_M with farthest Euclidean reachable point from spawn
    if default_exit_rc != rob_rc:
        occ_grid[default_exit_rc] = rt.UNKNOWN_CELL
    exit_rc, goal_dx_m, goal_dz_m, goal_euclid_m = select_farthest_reachable_goal(
        gt["gt_free"], rob_rc
    )
    occ_grid[exit_rc] = rt.EXIT_LOCATION

    initial_pair = rt.capture_stereo_pair(controller)
    cam_fwd_off = float(getattr(controller, "_stereo_rig", {}).get("fwd_off", 0.0))
    mapper = _get_or_reset_mapper(
        cached_mapper, method, initial_pair[0], pitch_deg=pitch_deg, cam_fwd_off=cam_fwd_off,
        preset=preset, repo_dir=repo_dir, device=device, num_iters=num_iters,
    )
    is_deep = isinstance(mapper, rt.DeepStereoMapper)

    vo = rt.StereoFeatureVO(mapper)
    pose_est = rt.GaussianMotionModel()
    rt.TIMES.clear()
    if is_deep:
        mapper.reset_gpu_peak()

    local_yaw = math.degrees(pose_est.yaw) % 360.0
    visited_free = {rob_rc}
    est_path = [rt.pose_to_grid_continuous(pose_est)]
    init_actual = rt.actual_pose_to_grid(controller, gt, occ_grid.shape)
    actual_path = [init_actual] if init_actual is not None else []
    frames = moves_ok = collisions = rotations = steps = 0
    dist_moved = 0.0
    repeated_bump = None
    repeated_bump_count = 0
    final_approach_attempts = 0
    final_approach_bumps = 0
    stop_reason = "step_limit"

    try:
        _, _, rob_rc, _, _ = rt.integrate_stereo_observation(
            controller, mapper, vo, pose_est, occ_grid, log_odds,
            visited_free, rob_rc, exit_rc, stereo_pair=initial_pair,
        )
        frames += 1

        _, _, rob_rc, local_yaw, nframes = rt.scan_all_directions_stereo(
            controller, mapper, vo, pose_est, occ_grid, log_odds,
            visited_free, rob_rc, exit_rc, local_yaw,
        )
        frames += nframes
        rotations += nframes
        scanned = {rob_rc}

        for step in range(rt.MAX_STEPS):
            steps = step + 1
            if rt.at_estimated_goal(pose_est, exit_rc):
                stop_reason = "est_goal"
                break
            if mapper.blind_frames >= rt.MAX_BLIND_FRAMES:
                stop_reason = "stereo_fail"
                break

            with rt.timed("planning"):
                move_name, path = rt.next_move(occ_grid)
                if move_name is None and not path:
                    strict = occ_grid.copy()
                    rt.threshold_grid(strict, log_odds, visited_free, rob_rc, exit_rc, strict=True)
                    move_name, path = rt.next_move(strict)

            # Continuous final approach for GOAL_STOP_TOL_M < dist <= FINAL_APPROACH_DIST_M
            dist_to_goal = rt.goal_distance(pose_est, exit_rc)
            near_goal_direct = (
                rt.GOAL_STOP_TOL_M < dist_to_goal <= rt.FINAL_APPROACH_DIST_M
                and (rob_rc == exit_rc or (len(path) == 2 and path[1] == exit_rc))
            )
            if near_goal_direct:
                moved, reached, rob_rc, local_yaw, step_m, nf, nr, _, _ = rt.step_final_approach(
                    controller, mapper, vo, pose_est, occ_grid, log_odds,
                    visited_free, rob_rc, exit_rc, local_yaw, bump_retry=final_approach_bumps,
                )
                frames += nf
                rotations += nr
                final_approach_attempts += 1
                if moved:
                    moves_ok += 1
                    dist_moved += step_m
                    final_approach_bumps = 0
                    est_path.append(rt.pose_to_grid_continuous(pose_est))
                    act_now = rt.actual_pose_to_grid(controller, gt, occ_grid.shape)
                    if act_now is not None:
                        actual_path.append(act_now)
                else:
                    collisions += 1
                    final_approach_bumps += 1
                if reached:
                    stop_reason = "est_goal"
                    break
                if final_approach_attempts >= 2:
                    stop_reason = "goal_blocked" if not moved else "est_goal"
                    break
                continue

            if move_name is None:
                if rob_rc not in scanned:
                    _, _, rob_rc, local_yaw, nframes = rt.scan_all_directions_stereo(
                        controller, mapper, vo, pose_est, occ_grid, log_odds,
                        visited_free, rob_rc, exit_rc, local_yaw,
                    )
                    frames += nframes
                    rotations += nframes
                    scanned.add(rob_rc)
                    continue
                stop_reason = "no_path"
                break

            target_yaw = float(rt.MOVE_TO_YAW[move_name])
            diff = (target_yaw - local_yaw + 180.0) % 360.0 - 180.0
            if abs(diff) > rt.YAW_ALIGN_TOL_DEG:
                turn_state = {"rob_rc": rob_rc}

                def _after_turn_observation():
                    _, _, rc_now, _, _ = rt.integrate_stereo_observation(
                        controller, mapper, vo, pose_est, occ_grid, log_odds,
                        visited_free, turn_state["rob_rc"], exit_rc,
                    )
                    turn_state["rob_rc"] = rc_now

                local_yaw, nframes = rt.turn_toward(
                    controller, move_name, local_yaw, pose_est, _after_turn_observation,
                    mapper=mapper,
                )
                rob_rc = turn_state["rob_rc"]
                frames += nframes
                rotations += nframes
                if nframes > 0:
                    continue

            old_rc = rob_rc
            success, target_rc, local_yaw = rt.execute_move(
                controller, move_name, occ_grid, log_odds, rob_rc, exit_rc, local_yaw
            )
            if success:
                visited_free.add(old_rc)
                repeated_bump = None
                repeated_bump_count = 0
                pose_est.predict_move(rt.GRID_SIZE)
                _, _, new_rc, _, _ = rt.integrate_stereo_observation(
                    controller, mapper, vo, pose_est, occ_grid, log_odds,
                    visited_free, rob_rc, exit_rc,
                )
                rob_rc = new_rc
                local_yaw = math.degrees(pose_est.yaw) % 360.0
                moves_ok += 1
                dist_moved += rt.GRID_SIZE
                frames += 1
                scanned.clear()
                est_path.append(rt.pose_to_grid_continuous(pose_est))
                act_now = rt.actual_pose_to_grid(controller, gt, occ_grid.shape)
                if act_now is not None:
                    actual_path.append(act_now)
            else:
                collisions += 1
                if target_rc != rob_rc:
                    visited_free.discard(target_rc)
                bump_key = (rob_rc, move_name)
                if bump_key == repeated_bump:
                    repeated_bump_count += 1
                else:
                    repeated_bump = bump_key
                    repeated_bump_count = 1
                _, _, rob_rc, _, _ = rt.integrate_stereo_observation(
                    controller, mapper, vo, pose_est, occ_grid, log_odds,
                    visited_free, rob_rc, exit_rc,
                )
                local_yaw = math.degrees(pose_est.yaw) % 360.0
                frames += 1
                if repeated_bump_count >= 3:
                    stop_reason = "goal_blocked" if target_rc == exit_rc else "obstructed"
                    break
    except RuntimeError as exc:
        print(f"   [warn] {scene_name} aborted early: {exc}")
        stop_reason = "runtime_err"

    rt.threshold_grid(occ_grid, log_odds, visited_free, rob_rc, exit_rc)
    res = rt.score_episode(
        controller, gt, occ_grid, exit_rc, moves_ok, collisions, rotations, frames, steps,
        path_m=dist_moved,
    )

    ag = controller.last_event.metadata["agent"]
    gt_x, gt_z = rt._to_local(gt["spawn"], ag["position"]["x"], ag["position"]["z"])
    gt_yaw = rt.actual_yaw_local(controller, gt)
    est_yaw = math.degrees(pose_est.yaw) % 360.0
    yaw_err_deg = abs((est_yaw - gt_yaw + 180.0) % 360.0 - 180.0)
    pose_err_m = math.hypot(pose_est.x - gt_x, pose_est.z - gt_z)

    vo_total = pose_est.vo_fused + pose_est.vo_rejected
    vo_accept_rate = pose_est.vo_fused / vo_total if vo_total > 0 else float("nan")
    vo_ms = 1e3 * float(np.mean(rt.TIMES["vo"])) if rt.TIMES["vo"] else float("nan")
    gpu_peak_mb = mapper.gpu_peak_mb() if is_deep else None

    ex = mapper.last
    res.update({
        "scene": scene_name,
        "method": method,
        "goal_dx_m": goal_dx_m,
        "goal_dz_m": goal_dz_m,
        "goal_euclid_m": goal_euclid_m,
        "stop_reason": "reached" if res["success"] else stop_reason,
        "pose_err_m": pose_err_m,
        "yaw_err_deg": yaw_err_deg,
        "vo_fused": pose_est.vo_fused,
        "vo_rejected": pose_est.vo_rejected,
        "vo_accept_rate": vo_accept_rate,
        "loop_closures": pose_est.loop_closures,
        "vo_ms_per_call": vo_ms,
        "gpu_peak_mb": float("nan") if gpu_peak_mb is None else float(gpu_peak_mb),
        "ransac_pitch_deg": ex.get("pitch_est", float("nan")),
        "pitch_err_deg": abs(ex["pitch_est"] - pitch_deg) if "pitch_est" in ex else float("nan"),
        "ransac_cam_h_m": ex.get("cam_h_est", float("nan")),
        "cam_h_err_m": abs(ex["cam_h_est"] - true_cam_h) if "cam_h_est" in ex else float("nan"),
    })
    err_img = rt.error_map(occ_grid, gt["gt_free"])
    traj = {"est_path": est_path, "actual_path": actual_path, "goal_rc": exit_rc}
    return res, err_img, traj, mapper


# METRIC AGGREGATION & PDF REPORT GENERATION

def _valid(rows, key):
    out = []
    for r in rows:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            out.append(float(v))
    return out


def _mean_or_nan(rows, key):
    v = _valid(rows, key)
    return float(np.mean(v)) if v else float("nan")


def _ms(rows, key, fmt="{:.3f}"):
    v = _valid(rows, key)
    return f"{fmt.format(np.mean(v))} ± {fmt.format(np.std(v))}" if v else "n/a"


def _fmt(v, fmt="{:.2f}"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return fmt.format(v)


def save_csv(rows, path):
    keys = [
        "scene", "method", "goal_dx_m", "goal_dz_m", "goal_euclid_m", "success", "stop_reason",
        "spl", "path_m", "optimal_m", "collisions", "rotations", "nav_steps", "frames",
        "pose_err_m", "yaw_err_deg", "vo_fused", "vo_rejected", "vo_accept_rate", "loop_closures",
        "blocked_precision", "blocked_recall", "blocked_f1",
        "false_free_rate", "phantom_rate", "coverage",
        "disparity_ms_per_call", "mapping_ms_per_call", "vo_ms_per_call",
        "planning_ms_per_call", "perception_ms_per_frame", "gpu_peak_mb",
        "ransac_pitch_deg", "pitch_err_deg", "ransac_cam_h_m", "cam_h_err_m",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def build_pdf(rows, err_maps, trajs, out_pdf, run_meta=None):
    n_all = len(rows)
    succ_all = sum(1 for r in rows if r["success"])
    meta = run_meta or {}
    is_deep = bool(meta.get("is_deep", True))
    preset = meta.get("preset") or rt.RAFT_PRESET
    num_iters = meta.get("num_iters") or (rt.DeepStereoMapper.PRESETS[preset][2] if is_deep else None)
    device_str = str(meta.get("device", "cuda/cpu"))

    if is_deep:
        title_method = f"RAFT-Stereo ({preset}) + VO"
        col_label = f"RAFT-Stereo ({preset}) + VO"
        timing_ylabel = (
            "Milliseconds (CUDA-synced perf_counter)"
            if "cuda" in device_str else "Milliseconds (CPU perf_counter)"
        )
        latency_title = f"Compute Latency Breakdown (RAFT-Stereo {preset})"
    else:
        title_method = "Classical Stereo + VO"
        col_label = "Classical Stereo + VO"
        timing_ylabel = "Milliseconds (CPU perf_counter)"
        latency_title = "Compute Latency Breakdown (Classical Baseline)"

    with PdfPages(out_pdf) as pdf:
        # ---- PAGE 1: OVERVIEW, CONFIG & AGGREGATE SUMMARY ----
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(
            f"{title_method} Navigation Benchmark - RoboTHOR Val1_1 to Val3_5",
            fontsize=15, fontweight="bold", y=0.96,
        )
        fig.text(
            0.5, 0.918,
            f"Source: slam_test_2_raft.py  |  Goal: Farthest Euclidean Reachable Point (r<={rt.ROBOT_RADIUS_M:.2f}m)  |  Noisy Motion + Stereo VO",
            ha="center", fontsize=9.8, color="#34495e",
        )

        # Left column: Active configuration & pipeline spec
        ax_txt = fig.add_axes([0.04, 0.06, 0.45, 0.82])
        ax_txt.axis("off")
        if is_deep:
            spec_text = (
                "ACTIVE DEEP STEREO & RUN SETTINGS\n"
                f"  Resolution    : {rt.IMG_W}x{rt.IMG_H} (FOV={rt.FOV:.0f} deg V)\n"
                f"  Stereo Model  : RAFT-Stereo '{preset}' ({num_iters} iters)\n"
                f"  Device        : {device_str} (AMP={'on' if 'cuda' in device_str else 'off'})\n"
                f"  Range (m)     : [{rt.MIN_RANGE:.2f}, {rt.MAX_RANGE:.2f}] (obs<={rt.OBS_MAX_Z:.2f}, flr<={rt.FLOOR_MAX_Z:.2f})\n"
                f"  Dense Filters : grad<={rt.DEEP_MAX_DISP_GRAD:.1f} px/px, photo<={rt.DEEP_PHOTO_ERR_MAX:.0f}\n"
                f"  Ray Occlusion : margin={rt.DEEP_RAY_MARGIN_M:.2f}m, clear<={rt.DEEP_CLEAR_MAX_M:.2f}m\n"
                f"  Cell Area     : obs>={rt.DEEP_AREA_OBS_M2:.3f}m^2, C-space r={rt.OBS_CSPACE_R:.2f}m\n"
                f"  Ground Plane  : RANSAC_GROUND={rt.USE_RANSAC_GROUND}\n"
                f"  Motion noise  : move sigma={rt.MOVE_NOISE_SIGMA_M:.2f} m, turn sigma={rt.TURN_NOISE_SIGMA_DEG:.1f} deg\n"
                f"  Turn segment  : {rt.TURN_SEGMENT_DEG:.0f} deg (align tol={rt.YAW_ALIGN_TOL_DEG:.1f} deg)\n"
                f"  Success tol   : <= {rt.ROBOT_RADIUS_M:.2f} m (robot radius)\n"
                f"  Final apprch  : continuous ({rt.GOAL_STOP_TOL_M:.2f}, {rt.FINAL_APPROACH_DIST_M:.2f}] m (<=2 steps)\n"
                f"  Step cap      : MAX_STEPS={rt.MAX_STEPS}, MAX_BLIND={rt.MAX_BLIND_FRAMES}\n\n"
                "PIPELINE SUMMARY\n"
                "  - Dual ThirdPartyCamera stereo rig (eliminates\n"
                "    FirstPersonCharacter collision desync)\n"
                f"  - RAFT-Stereo ({preset}) dense disparity + flying-\n"
                "    pixel & L->R photometric filtering\n"
                "  - RANSAC floor plane + continuous-pose polar\n"
                "    ray occlusion & clear-ray free-space updates\n"
                "  - ORB 3D-2D PnP + lever-arm turn gating +\n"
                "    360 deg visual panorama loop closure\n"
                "  - Split core/margin log-odds + 4-way A* +\n"
                "    bounded continuous final approach\n"
                "  - Ground truth used ONLY for metrics & plotting"
            )
        else:
            spec_text = (
                "ACTIVE ABLATION & RUN SETTINGS\n"
                f"  Resolution    : {rt.IMG_W}x{rt.IMG_H} (FOV={rt.FOV:.0f} deg V)\n"
                f"  Range (m)     : [{rt.MIN_RANGE:.2f}, {rt.MAX_RANGE:.2f}] (obs<={rt.OBS_MAX_Z:.2f}, flr<={rt.FLOOR_MAX_Z:.2f})\n"
                f"  C-space disk  : r={rt.OBS_CSPACE_R:.2f} m (z<={rt.OBS_CSPACE_MAX_Z:.2f} m, <L_STRICT)\n"
                f"  Ablations     : USE_CLAHE={rt.USE_CLAHE}, RANSAC_GROUND={rt.USE_RANSAC_GROUND}\n"
                f"  Motion noise  : move sigma={rt.MOVE_NOISE_SIGMA_M:.2f} m, turn sigma={rt.TURN_NOISE_SIGMA_DEG:.1f} deg\n"
                f"  Turn segment  : {rt.TURN_SEGMENT_DEG:.0f} deg (align tol={rt.YAW_ALIGN_TOL_DEG:.1f} deg)\n"
                f"  Success tol   : <= {rt.ROBOT_RADIUS_M:.2f} m (robot radius)\n"
                f"  Final apprch  : continuous ({rt.GOAL_STOP_TOL_M:.2f}, {rt.FINAL_APPROACH_DIST_M:.2f}] m (<=2 steps)\n"
                f"  Step cap      : MAX_STEPS={rt.MAX_STEPS}, MAX_BLIND={rt.MAX_BLIND_FRAMES}\n\n"
                "PIPELINE SUMMARY\n"
                "  - Dual ThirdPartyCamera stereo rig (eliminates\n"
                "    FirstPersonCharacter collision desync)\n"
                "  - StereoSGBM (3WAY) + CLAHE + RANSAC floor plane\n"
                "  - ORB 3D-2D PnP (3x3 disparity fallback) +\n"
                "    lever-arm turn gating + 360 deg loop closure\n"
                "  - Split core/margin log-odds + 4-way A* +\n"
                "    bounded continuous final approach\n"
                "  - Ground truth used ONLY for metrics & plotting"
            )
        ax_txt.text(
            0.0, 1.0, spec_text, va="top", ha="left", fontsize=7.8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f9fb", edgecolor="#cbd5e1"),
        )

        # Right column: Aggregate metrics table
        ax_kpi = fig.add_axes([0.52, 0.06, 0.45, 0.82])
        ax_kpi.axis("off")
        ax_kpi.set_title(f"Aggregate Metrics ({n_all} RoboTHOR Val Scenes)", fontsize=11, fontweight="bold", pad=8)

        kpi_data = [
            ["Success Rate (r <= 0.20 m)", f"{succ_all}/{n_all} ({100*succ_all/max(n_all,1):.1f}%)"],
            ["SPL (Success weighted by Path Len)", _ms(rows, "spl")],
            ["Goal Euclidean Distance (m)", _ms(rows, "goal_euclid_m", "{:.2f}")],
            ["Optimal GT Path Length (m)", _ms(rows, "optimal_m", "{:.2f}")],
            ["Robot Path Length (m)", _ms(rows, "path_m", "{:.2f}")],
            ["Collisions (Mean ± Std | Total)", f"{_ms(rows, 'collisions', '{:.1f}')} | {sum(r['collisions'] for r in rows)}"],
            ["Final Pose Error (m)", _ms(rows, "pose_err_m", "{:.2f}")],
            ["Final Yaw Error (deg)", _ms(rows, "yaw_err_deg", "{:.1f}")],
            ["VO Accept Rate", _ms(rows, "vo_accept_rate", "{:.2f}")],
            ["360° Loop Closures (Total)", str(sum(r["loop_closures"] for r in rows))],
            ["Rotations / Episode", _ms(rows, "rotations", "{:.1f}")],
            ["Nav Steps / Episode", _ms(rows, "nav_steps", "{:.1f}")],
            ["Stereo Frames / Episode", _ms(rows, "frames", "{:.1f}")],
            ["Blocked Precision (C-space)", _ms(rows, "blocked_precision")],
            ["Blocked Recall (C-space)", _ms(rows, "blocked_recall")],
            ["Blocked F1 (C-space)", _ms(rows, "blocked_f1")],
            ["False-Free Rate (Collision Risk)", _ms(rows, "false_free_rate")],
            ["Phantom Obstacle Rate", _ms(rows, "phantom_rate")],
            ["Reachable Coverage", _ms(rows, "coverage")],
            ["RANSAC |ΔPitch| / |ΔHeight|", f"{_ms(rows, 'pitch_err_deg', '{:.1f}')}° | {_ms(rows, 'cam_h_err_m', '{:.3f}')}m"],
            [
                "Disparity / Mapping / VO (ms)",
                f"{_fmt(_mean_or_nan(rows, 'disparity_ms_per_call'), '{:.1f}')} / "
                f"{_fmt(_mean_or_nan(rows, 'mapping_ms_per_call'), '{:.1f}')} / "
                f"{_fmt(_mean_or_nan(rows, 'vo_ms_per_call'), '{:.1f}')}",
            ],
            ["Total Perception (ms / frame)", _ms(rows, "perception_ms_per_frame", "{:.1f}")],
        ]
        if is_deep and _valid(rows, "gpu_peak_mb"):
            kpi_data.append([
                "Peak GPU VRAM (MB)",
                f"{max(_valid(rows, 'gpu_peak_mb')):.0f} max | {_ms(rows, 'gpu_peak_mb', '{:.0f}')}",
            ])

        tbl = ax_kpi.table(
            cellText=kpi_data, colLabels=["Metric", col_label],
            loc="center", cellLoc="left", colWidths=[0.57, 0.43],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.9)
        tbl.scale(1.0, 1.30 if len(kpi_data) > 22 else 1.36)
        for (r_i, c_i), cell in tbl.get_celld().items():
            cell.set_edgecolor("#d0d7de")
            if r_i == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", fontweight="bold")
            elif r_i % 2 == 0:
                cell.set_facecolor("#f8fafc")
        pdf.savefig(fig)
        plt.close(fig)

        # ---- PAGE 2: PER-SCENE METRICS TABLE ----
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        ax.set_title(
            f"Per-Scene Evaluation Results ({title_method}) - RoboTHOR Val1_1 to Val3_5 (Farthest Goal, r<={rt.ROBOT_RADIUS_M:.2f}m)",
            fontsize=12.5, fontweight="bold", pad=12,
        )

        cols = [
            "Scene", "Dist", "Succ", "Stop", "SPL", "Path/Opt",
            "Coll", "Frm", "Err(m)", "Yaw°", "VO%", "Prec", "Rec", "F1",
            "F-Free", "Phant", "Cov", "ms/fr", "|Δp|°",
        ]
        body = []
        for r in rows:
            short = r["scene"].replace("FloorPlan_", "")
            path_opt = f"{_fmt(r['path_m'], '{:.1f}')}/{_fmt(r['optimal_m'], '{:.1f}')}"
            vo_pct = _fmt(100.0 * r["vo_accept_rate"], "{:.0f}") if not math.isnan(r["vo_accept_rate"]) else "-"
            body.append([
                short,
                _fmt(r["goal_euclid_m"], "{:.2f}"),
                "PASS" if r["success"] else "FAIL",
                r["stop_reason"][:10],
                _fmt(r["spl"], "{:.2f}"),
                path_opt,
                str(r["collisions"]),
                str(r["frames"]),
                _fmt(r["pose_err_m"], "{:.2f}"),
                _fmt(r["yaw_err_deg"], "{:.1f}"),
                vo_pct,
                _fmt(r["blocked_precision"]),
                _fmt(r["blocked_recall"]),
                _fmt(r["blocked_f1"]),
                _fmt(r["false_free_rate"]),
                _fmt(r["phantom_rate"]),
                _fmt(r["coverage"]),
                _fmt(r["perception_ms_per_frame"], "{:.1f}"),
                _fmt(r["pitch_err_deg"], "{:.1f}"),
            ])

        m = lambda k, f="{:.2f}": _fmt(_mean_or_nan(rows, k), f)
        vo_mean = _valid(rows, "vo_accept_rate")
        body.append([
            "MEAN/TOT", m("goal_euclid_m"), f"{succ_all}/{n_all}", "-",
            m("spl"), f"{m('path_m', '{:.1f}')}/{m('optimal_m', '{:.1f}')}",
            str(sum(r["collisions"] for r in rows)),
            m("frames", "{:.0f}"),
            m("pose_err_m"),
            m("yaw_err_deg", "{:.1f}"),
            _fmt(100.0 * np.mean(vo_mean) if vo_mean else None, "{:.0f}"),
            m("blocked_precision"), m("blocked_recall"), m("blocked_f1"),
            m("false_free_rate"), m("phantom_rate"), m("coverage"),
            m("perception_ms_per_frame", "{:.1f}"),
            m("pitch_err_deg", "{:.1f}"),
        ])

        t2 = ax.table(cellText=body, colLabels=cols, loc="center", cellLoc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(7.3)
        t2.scale(1.0, 1.65)
        for (r_i, c_i), cell in t2.get_celld().items():
            cell.set_edgecolor("#d0d7de")
            if r_i == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", fontweight="bold")
            elif r_i == len(body):
                cell.set_facecolor("#e2e8f0")
                cell.set_text_props(fontweight="bold")
            else:
                if r_i % 2 == 0:
                    cell.set_facecolor("#f8fafc")
                if c_i == 2:
                    txt = cell.get_text().get_text()
                    cell.set_facecolor("#dcfce7" if txt == "PASS" else "#fee2e2")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- PAGE 3: DIAGNOSTIC CHARTS (2x2) ----
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        labels = [r["scene"].replace("FloorPlan_", "") for r in rows]
        x = np.arange(len(rows))

        # (1) SPL & Outcome
        ax = axes[0, 0]
        spls = [r["spl"] if r["spl"] is not None else 0.0 for r in rows]
        bar_c = ["#2ecc71" if r["success"] else "#e74c3c" for r in rows]
        ax.bar(x, spls, color=bar_c, edgecolor="#2c3e50", linewidth=0.5)
        ax.set_ylim(0, 1.08)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_ylabel("SPL"); ax.set_title("SPL by Scene (Green=Pass, Red=Fail)")
        ax.grid(axis="y", alpha=0.3)

        # (2) Occupancy Grid Quality (C-space)
        ax = axes[0, 1]
        for key, lbl, clr in [
            ("blocked_f1", "Blocked F1", "#2b83ba"),
            ("blocked_precision", "Precision", "#00a86b"),
            ("false_free_rate", "False-Free", "#e41a1c"),
            ("coverage", "Coverage", "#ff9f1c"),
        ]:
            ys = [r[key] if r[key] is not None else np.nan for r in rows]
            ax.plot(x, ys, marker="o", markersize=4, linewidth=1.6, label=lbl, color=clr)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_ylabel("Score / Rate"); ax.set_title("Occupancy Grid Quality (C-space)")
        ax.legend(fontsize=7.5, ncol=2); ax.grid(alpha=0.3)

        # (3) Collisions & Final Pose Error
        ax = axes[1, 0]
        ax.bar(x - 0.18, [r["collisions"] for r in rows], width=0.36, label="Collisions", color="#e74c3c")
        ax2 = ax.twinx()
        ax2.bar(x + 0.18, [r["pose_err_m"] for r in rows], width=0.36, label="Pose Err (m)", color="#8e44ad", alpha=0.75)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_ylabel("Collisions", color="#c0392b")
        ax2.set_ylabel("Final Pose Error (m)", color="#7d3c98")
        ax.set_title("Safety (Collisions) & Final VO Pose Drift (m)")
        ax.grid(axis="y", alpha=0.3)

        # (4) Stage Latency Breakdown
        ax = axes[1, 1]
        stages = [
            ("Disparity\n(ms/call)", "disparity_ms_per_call"),
            ("Mapping\n(ms/call)", "mapping_ms_per_call"),
            ("VO\n(ms/call)", "vo_ms_per_call"),
            ("Planning\n(ms/call)", "planning_ms_per_call"),
            ("Perception\n(ms/frame)", "perception_ms_per_frame"),
        ]
        means = [np.mean(_valid(rows, k)) if _valid(rows, k) else 0.0 for _, k in stages]
        stds = [np.std(_valid(rows, k)) if _valid(rows, k) else 0.0 for _, k in stages]
        ax.bar(range(len(stages)), means, yerr=stds, capsize=4,
               color=["#6366f1", "#0ea5e9", "#a855f7", "#10b981", "#f59e0b"],
               edgecolor="#2c3e50", linewidth=0.6)
        ax.set_xticks(range(len(stages))); ax.set_xticklabels([s[0] for s in stages], fontsize=8)
        ax.set_ylabel(timing_ylabel)
        ax.set_title(latency_title)
        ax.grid(axis="y", alpha=0.3)
        max_top = max((v + s for v, s in zip(means, stds)), default=1.0)
        if max_top > 0:
            ax.set_ylim(0, max_top * 1.18)
        pad_y = max(0.5, 0.025 * max_top)
        for i, val in enumerate(means):
            ax.text(i, val + stds[i] + pad_y, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8)

        fig.suptitle(f"Diagnostic Breakdown - {title_method} on RoboTHOR Val1_1 to Val3_5",
                     fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        pdf.savefig(fig)
        plt.close(fig)

        # ---- PAGE 4: 3x5 FINAL ERROR-MAP GALLERY WITH EST vs ACTUAL PATHS ----
        fig, axes = plt.subplots(3, 5, figsize=(11, 8.5))
        cmap = ListedColormap(ERR_COLORS)
        for idx in range(15):
            ax = axes[idx // 5, idx % 5]
            if idx >= len(rows):
                ax.axis("off")
                continue
            r, err, tr = rows[idx], err_maps[idx], trajs[idx]
            ax.imshow(err, cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
            if tr["est_path"]:
                ax.plot([p[1] for p in tr["est_path"]], [p[0] for p in tr["est_path"]],
                        color="#d62728", linewidth=1.0, alpha=0.9)
            if tr["actual_path"]:
                ax.plot([p[1] for p in tr["actual_path"]], [p[0] for p in tr["actual_path"]],
                        color="#0b927d", linewidth=1.0, linestyle="--", alpha=0.9)
            gr, gc = tr["goal_rc"]
            ax.plot(gc, gr, marker="*", color="#ffb441", markeredgecolor="#2c3e50",
                    markersize=6.5, linestyle="none")

            kr, kc = np.nonzero(err != rt.E_UNK)
            if len(kr):
                pad = 2
                ax.set_xlim(max(-0.5, kc.min() - pad), min(err.shape[1] - 0.5, kc.max() + pad))
                ax.set_ylim(min(err.shape[0] - 0.5, kr.max() + pad), max(-0.5, kr.min() - pad))
            tag = "OK" if r["success"] else "FAIL"
            ax.set_title(
                f"{r['scene'].replace('FloorPlan_', '')} [{tag}] d={r['goal_euclid_m']:.1f}m e={r['pose_err_m']:.2f}m",
                fontsize=7.3, color=("#15803d" if tag == "OK" else "#b91c1c"),
            )
            ax.set_xticks([]); ax.set_yticks([])

        handles = [
            *[Patch(color=c, label=l) for c, l in zip(ERR_COLORS, ERR_LABELS)],
            plt.Line2D([], [], color="#d62728", linewidth=1.2, label="Est. path"),
            plt.Line2D([], [], color="#0b927d", linewidth=1.2, linestyle="--", label="Actual path (GT)"),
            plt.Line2D([], [], marker="*", color="#ffb441", markeredgecolor="#2c3e50",
                       markersize=7, linestyle="none", label="Goal"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.0, frameon=True)
        fig.suptitle(f"Final Occupancy Grid vs. Ground Truth (C-space) - {title_method}",
                     fontsize=13, fontweight="bold", y=0.97)
        fig.tight_layout(rect=[0, 0.09, 1, 0.94])
        pdf.savefig(fig)
        plt.close(fig)


def run_benchmark(method: str = DEFAULT_METHOD, preset=None, repo_dir=None,
                  device=None, num_iters=rt.RAFT_ITERS, out_pdf=None, out_csv=None,
                  scenes=None):
    default_pdf, default_csv = _default_output_paths(method)
    out_pdf = out_pdf or default_pdf
    out_csv = out_csv or default_csv
    scene_list = list(scenes) if scenes is not None else list(SCENES)

    all_rows, all_errs, all_trajs = [], [], []
    controller = None
    cached_mapper = None
    try:
        for i, scene in enumerate(scene_list, 1):
            # Recycle Unity once per 5-scene apartment group (Val1, Val2, Val3) to avoid
            # post-reset camera freezes without triggering the 13-launch WSL2 handle timeout.
            if controller is not None and (i - 1) % RECYCLE_EVERY == 0:
                print(f"[lifecycle] Recycling AI2-THOR Controller before {scene} ...", flush=True)
                _safe_stop(controller)
                controller = None

            print(f"[{i:02d}/{len(scene_list)}] Evaluating {scene} ({method}) ...", flush=True)
            for attempt in range(2):
                try:
                    controller, occ_grid, log_odds, rob_rc, default_exit_rc, pitch_deg = prepare_scene(
                        controller, scene
                    )
                    res, err_img, traj, cached_mapper = run_scene(
                        controller, scene, occ_grid, log_odds, rob_rc, default_exit_rc,
                        pitch_deg, scene_idx=i, method=method, cached_mapper=cached_mapper,
                        preset=preset, repo_dir=repo_dir, device=device, num_iters=num_iters,
                    )
                    break
                except TimeoutError as exc:
                    print(
                        f"   [recover] {scene} hit backend/camera error ({exc}); "
                        f"recreating Controller (attempt {attempt + 1}/2)...",
                        flush=True,
                    )
                    _safe_stop(controller)
                    controller = None
                    if attempt == 1:
                        raise

            all_rows.append(res)
            all_errs.append(err_img)
            all_trajs.append(traj)
            gpu_str = (
                f" gpu={res['gpu_peak_mb']:.0f}MB"
                if not math.isnan(res.get("gpu_peak_mb", float("nan"))) else ""
            )
            print(
                f"   -> goal={res['goal_euclid_m']:.2f}m (dx={res['goal_dx_m']:+.2f}, dz={res['goal_dz_m']:+.2f}) "
                f"succ={res['success']} ({res['stop_reason']}) spl={_fmt(res['spl'])} coll={res['collisions']} "
                f"err={_fmt(res['pose_err_m'])}m yaw={_fmt(res['yaw_err_deg'], '{:.1f}')}deg "
                f"F1={_fmt(res['blocked_f1'])} perc={_fmt(res['perception_ms_per_frame'], '{:.1f}')}ms/fr{gpu_str}"
            )
    finally:
        _safe_stop(controller)

    is_deep = isinstance(cached_mapper, rt.DeepStereoMapper)
    run_meta = {
        "method": method,
        "is_deep": is_deep,
        "preset": cached_mapper.preset if is_deep else None,
        "num_iters": cached_mapper.num_iters if is_deep else None,
        "device": str(cached_mapper.device) if is_deep else "cpu",
    }

    save_csv(all_rows, out_csv)
    build_pdf(all_rows, all_errs, all_trajs, out_pdf, run_meta=run_meta)
    print(f"\nSaved PDF report -> {out_pdf}")
    print(f"Saved raw CSV    -> {out_csv}")
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch evaluator for slam_test_2_raft.py on RoboTHOR Val1_1..Val3_5"
    )
    parser.add_argument("--method", choices=list(rt.METHODS), default=DEFAULT_METHOD)
    parser.add_argument("--preset", choices=list(rt.DeepStereoMapper.PRESETS), default=None,
                        help="RAFT-Stereo preset override (default: realtime)")
    parser.add_argument("--raft-dir", default=None, help="Path to cloned RAFT-Stereo repository")
    parser.add_argument("--iters", type=int, default=rt.RAFT_ITERS,
                        help="Override RAFT refinement iterations")
    parser.add_argument("--device", default=None, help="PyTorch device (e.g., cuda, cpu)")
    parser.add_argument("--out-pdf", default=None, help="Output PDF report path")
    parser.add_argument("--out-csv", default=None, help="Output CSV metrics path")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional: run only the first N scenes (smoke test)")
    args = parser.parse_args()

    selected_scenes = SCENES[:args.limit] if args.limit else SCENES
    run_benchmark(
        method=args.method,
        preset=args.preset,
        repo_dir=args.raft_dir,
        device=args.device,
        num_iters=args.iters,
        out_pdf=args.out_pdf,
        out_csv=args.out_csv,
        scenes=selected_scenes,
    )
