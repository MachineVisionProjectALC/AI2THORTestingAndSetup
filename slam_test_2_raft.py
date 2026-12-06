# Classical CV algorithms for robot navigation around a RoboTHOR scene
# other file allows us to test on 15 scenes and then export to pdf
# this is the main file with algorithms

"""
KNOWN / CALIBRATED INPUTS:
- gridSize is the mean MoveAhead distance; RoboTHOR adds Gaussian motion noise
- each turn is sampled in Python from N(30 deg, rotate-noise sigma), then sent as
    an explicit RotateRight/RotateLeft degrees override; every segment stays < 90 deg
- snapToGrid=False keeps the physical translation pose continuous; A* independently
    quantizes the estimated metric pose into discrete occupancy-grid cells
- goal given as a relative (right, ahead) offset from spawn
- camera intrinsics / baseline (calibration)
ESTIMATED ONLINE:
- continuous x/z/yaw from nominal odometry fused with stereo visual odometry
- camera pitch and height from per-frame RANSAC on stereo points
    (USE_RANSAC_GROUND=False intentionally restores known values for an ablation).
Ground truth is used only for diagnostic plotting and final evaluation.
"""
import argparse
import heapq
import math
import os
import sys
import time
from collections import defaultdict, deque
from contextlib import contextmanager

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from ai2thor.controller import Controller

# Hyperparameters / configuration parameters / constants

SCENE_NAME      = "FloorPlan_Train6_5"
GRID_SIZE       = 0.25          # default grid size (also the mean MoveAhead distance)
IMG_W, IMG_H    = 640, 480      # 106.3 deg H-FOV at 90 deg V-FOV, fx=fy=240 px
FOV             = 90.0          # vertical FOV (Unity convention); horizontal is wider because the image is 4:3
BASELINE        = 0.12          # 12 cm between the two stereo cameras; wider helps far depth, but the right
                                # camera should stay inside the 0.2 m robot radius so it doesn't look into a wall
LOOK_DOWN_DEG   = 30            # floor blind spot = h / tan(30 + 45) ~ 0.23 m at the LoCoBot's ~0.87 m camera height
CAMERA_HEIGHT   = 1.576         # ONLY used when USE_RANSAC_GROUND = False (oracle)
MIN_RANGE       = 0.2           # set to the robot radius
MAX_RANGE       = 3.5           # depth error grows with z^2, so a larger MAX_RANGE adds noisier far points

GOAL_OFFSET_M   = (2.50, 1.50)  # (meters right, meters ahead) of spawn
HALF_GRID_CELLS = 40            # 81x81 local grid (+/-10 m); robot spawns in the middle of the grid
MAX_STEPS       = 300           # should be enough to explore the entire map for any RoboTHOR scene
ROBOT_RADIUS_M  = 0.20          # evaluation success radius (standard RoboTHOR PointNav)
GOAL_STOP_TOL_M       = 0.09    # continuous estimated-pose stop tolerance (safe margin inside 0.20 m)
FINAL_APPROACH_DIST_M = 0.38    # guarantees adjacent-cell approaches trigger continuous MoveAhead (<=2 steps)

# ---- ablation switches ----
USE_CLAHE         = True
# CLAHE improved results in an ablation (run on the earlier 300x300 setup).
# Equalization helps when walls are blank/similar like in RoboTHOR: it adds contrast,
# making it easier for StereoSGBM to find correspondences between the left and right images.
USE_RANSAC_GROUND = True
# RANSAC estimates the ground plane from the stereo points, which gives the height of
# each point above the floor without ground-truth camera pitch/height.

# stereo (NUM_DISP is also auto-scaled in ClassicalStereoMapper from fx * baseline / MIN_RANGE)
# NUM_DISP is the number of disparity levels to consider,
# BLOCK is the size of the block used for matching,
# MIN_TEXTURE is a threshold for horizontal texture in the image,
# and EPSILON_D is the assumed disparity noise.
# BLOCK = 7 is a compromise: a larger block helps low-texture areas but blurs fine detail,
# a smaller block captures more detail but is more sensitive to noise.
# max disparity in pixels = min(fx * baseline / MIN_RANGE, num_disp - 4 pixel buffer)
# why is epsilon_d 0.4?
# why is min texture 5.5 mathematically?
# why is block 7 mathematically?
NUM_DISP         = 160
BLOCK            = 7
MIN_TEXTURE      = 5.5          # preserves faint vertical drywall seams after 7x7 box-filter
EPSILON_D        = 0.4          # assumed disparity noise -> height noise sigma_h(z) = z^2/(f*b) * sigma_d
MAX_BLIND_FRAMES = 3            # abort instead of driving blind on A* if stereo fails repeatedly

# ---- deep learning (RAFT-Stereo) ----
RAFT_PRESET        = "realtime"  # "realtime" (7 iters), "middlebury" (32), or "eth3d" (32)
RAFT_ITERS         = None        # None -> use the preset's default iteration count
DEFAULT_METHOD     = "deep_raft" # "classical" or "deep_raft"
DEEP_MAX_DISP_GRAD = 1.5         # px/px: reject depth-discontinuity "flying pixels" (doorway/edge smearing)
DEEP_PHOTO_ERR_MAX = 25.0        # max mean-abs RGB reprojection error (0..255) for L->R warped pixel
DEEP_AREA_OBS_M2   = 0.008       # denser than SGBM -> require ~13% of a 0.25m cell to count as an obstacle hit
DEEP_RAY_MARGIN_M  = 0.35        # suppress hits > 1 cell behind the nearest obstacle along the same ray
DEEP_CLEAR_MAX_M   = 2.20        # max range for gentle free-space ray clearing in front of observed surfaces

# ---- RANSAC ground plane (no known pitch / height) ----
RANSAC_ITERS      = 200     # number of plane hypotheses tested
RANSAC_ROW_FRAC   = 0.5     # candidates come from the lower half of the image (we only want the floor plane)
RANSAC_MAX_Z      = 2.8     # candidates must be relatively close, cutting out noisy far points
RANSAC_MAX_PTS    = 2000    # subsample so plane fitting stays fast
RANSAC_MIN_INL    = 150     # minimum inlier count to accept a plane; stops fitting a small flat surface like a table/chair
MIN_UP            = 0.75    # floor normal must be mostly along camera-up (camera tilted down < ~40 deg).
                            # Loose design prior: it rejects wall planes, it does not give the exact pitch.
HEIGHT_RANGE      = (0.55, 1.30)  # keeps RANSAC on the floor instead of tables/sofas (~0.87 m nominal)
                                  # plane is n . p + d = 0; d is the perpendicular distance camera -> plane = camera height
PLANE_GATE_DEG    = 5.0     # camera mount is rigid -> floor plane in camera coords is constant across frames;
PLANE_GATE_M      = 0.15    # fits are blended (EMA) if consistent, ignored if not (reset after 10 in a row)
PLANE_EMA         = 0.3     # EMA = exponential moving average weight of the new fit

# ---- point classification (heights above the estimated floor plane) ----
OBS_MIN_H        = 0.07         # catches baseboards along blank drywall corridors (assumes clear floors, true in RoboTHOR)
OBS_MAX_H        = 1.50         # ignore points higher than the robot could hit
OBS_MAX_Z        = 2.80         # soft obstacle range (far hits cap < L_STRICT so doorways can reopen)
OBS_STRICT_MAX_Z = 1.80         # only crisp near/mid-range obstacle hits can lock >= L_STRICT
FLOOR_MAX_Z      = 1.80         # keeps floor depth sigma <= 0.045 m at 640x480
OBS_CSPACE_R     = 0.16         # metric C-space margin radius (capped below L_STRICT)
OBS_CSPACE_MAX_Z = 1.60         # apply C-space margin only to crisp close-range obstacle hits
K_OBS            = 3.0          # obstacle: h > K_OBS * sigma_h
AREA_OBS_M2      = 0.004        # observed obstacle surface per cell (~6% of a cell) -> counts as a hit
AREA_FLOOR_M2    = 0.006        # observed floor per cell (~10% of a cell) -> counts as seen floor

# Bayesian log-odds inverse sensor model (Thrun ch. 9), updated once per cell per frame
def _logit(p): return math.log(p / (1.0 - p))   # log-odds representation of a probability
P_HIT, P_FLOOR, P_CLAMP = 0.72, 0.36, 0.97
P_OCC_THR, P_FREE_THR, P_STRICT = 0.80, 0.37, 0.95   # 2 hits -> L_OCC, 4 hits -> L_STRICT, 1 floor view -> L_FREE
L_HIT, L_FLOOR = _logit(P_HIT), _logit(P_FLOOR)
L_MAX, L_OCC, L_FREE, L_STRICT = _logit(P_CLAMP), _logit(P_OCC_THR), _logit(P_FREE_THR), _logit(P_STRICT)
BUMP_LOCK       = 4.0    # log-odds written ONLY by a confirmed physical collision (> L_MAX, never touched by vision)
VISIT_LOCK      = -4.0   # log-odds of cells the robot has stood on

# occupancy grid tiles
ROBOT_LOCATION  = -2
EXIT_LOCATION   = -1
FREE_CELL       = 0
BLOCKED_CELL    = 1
UNKNOWN_CELL    = 2

CARDINAL_MOVES = {
    "up":    (-1,  0),  # +Z (local forward at spawn)
    "right": ( 0,  1),  # +X
    "down":  ( 1,  0),
    "left":  ( 0, -1),
}
MOVE_TO_YAW = {"up": 0, "right": 90, "down": 180, "left": 270}
TURN_SEGMENT_DEG = 30.0   # small turns preserve overlap with a 90-degree vertical FOV
YAW_ALIGN_TOL_DEG = 2.5   # shared tolerance across planner, turn_toward, and panorama scan
MOVE_NOISE_SIGMA_M = 0.02
TURN_NOISE_SIGMA_DEG = 2.0
# Physical turn noise RNG (the estimator never reads this draw).
TURN_ACTION_RNG = np.random.default_rng(2026)
# Innovation gates matched to physical noise (sigma_t=0.02 m, sigma_r=2.0 deg) plus VO measurement noise.
VO_MAX_TRANSLATION_INNOVATION_M = 0.12
VO_MAX_TURN_TRANSLATION_M = 0.20
VO_MAX_ROTATION_INNOVATION_DEG = 8.0
VO_MAX_VERTICAL_MOTION_M = 0.12

TIMES = defaultdict(list)   # stage -> seconds per call (plain perf_counter; add torch.cuda.synchronize() on the DL side)


def _no_sync():
    pass


@contextmanager
def timed(stage, sync=None):
    if sync is not None:
        sync()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if sync is not None:
            sync()
        TIMES[stage].append(time.perf_counter() - t0)
# records how long each pipeline stage takes, so we can report times at the end
# and compare with a deep learning approach


def goal_xy(exit_rc):
    """Spawn-relative metric (x, z) coordinates of the goal cell center."""
    return ((exit_rc[1] - HALF_GRID_CELLS) * GRID_SIZE,
            (HALF_GRID_CELLS - exit_rc[0]) * GRID_SIZE)


def goal_distance(pose, exit_rc):
    gx, gz = goal_xy(exit_rc)
    return math.hypot(gx - pose.x, gz - pose.z)


def at_estimated_goal(pose, exit_rc, tol_m=GOAL_STOP_TOL_M):
    return goal_distance(pose, exit_rc) <= tol_m


# Robot stereo (dual ThirdPartyCamera rig locked to agent pose to prevent FirstPersonCharacter desync)

# The rig is our fixed arrangement of cameras: a horizontal stereo pair only, with the right
# camera shifted BASELINE to the right of the left one at the same height.
def sync_stereo_rig(controller: Controller, baseline: float = BASELINE):
    # metadata from the last simulator event: agent position, rotation, camera pitch (horizon)
    meta = controller.last_event.metadata
    ag = meta["agent"]
    yaw_deg = float(ag["rotation"]["y"])
    yaw_rad = math.radians(yaw_deg)
    rig = getattr(controller, "_stereo_rig", None)

    if rig is not None:
        pos = ag["position"]
        fwd_x, fwd_z = math.sin(yaw_rad), math.cos(yaw_rad)
        rgt_x, rgt_z = math.cos(yaw_rad), -math.sin(yaw_rad)
        lx = pos["x"] + rig["fwd_off"] * fwd_x
        lz = pos["z"] + rig["fwd_off"] * fwd_z
        cy = pos["y"] + rig["y_off"]
        rot = dict(x=float(rig["horizon"]), y=yaw_deg, z=0.0)
        left_id, right_id = rig["left_id"], rig["right_id"]

        with timed("capture"):
            ev_l = controller.step(
                action="UpdateThirdPartyCamera",
                thirdPartyCameraId=left_id,
                position=dict(x=lx, y=cy, z=lz),
                rotation=rot,
                fieldOfView=FOV,
            )
            ev_r = controller.step(
                action="UpdateThirdPartyCamera",
                thirdPartyCameraId=right_id,
                position=dict(x=lx + baseline * rgt_x, y=cy, z=lz + baseline * rgt_z),
                rotation=rot,
                fieldOfView=FOV,
            )
        if not ev_l.metadata.get("lastActionSuccess", True) or not ev_r.metadata.get("lastActionSuccess", True):
            raise RuntimeError("Dual UpdateThirdPartyCamera failed; refusing unsynchronized stereo frames")

        # Verify Unity actually applied the ThirdPartyCamera pose update (catches post-reset camera freeze)
        cams = ev_r.metadata.get("thirdPartyCameras")
        if isinstance(cams, list) and len(cams) > left_id:
            cam_l = cams[left_id]
            cyaw = float(cam_l.get("rotation", {}).get("y", yaw_deg))
            dyaw = abs((cyaw - yaw_deg + 180.0) % 360.0 - 180.0)
            cpos = cam_l.get("position", {})
            dpos = math.hypot(float(cpos.get("x", lx)) - lx, float(cpos.get("z", lz)) - lz)
            if dyaw > 2.0 or dpos > 0.05:
                raise TimeoutError(
                    f"ThirdPartyCamera pose ignored by Unity (dyaw={dyaw:.1f} deg, dpos={dpos:.2f} m)"
                )

        frames = getattr(ev_r, "third_party_camera_frames", None)
        if not frames or len(frames) <= max(left_id, right_id):
            raise RuntimeError("Dual ThirdPartyCamera capture did not return both left and right frames")
        left, right = frames[left_id], frames[right_id]
    else:
        # Backward-compatible fallback if an external harness constructed a single-camera controller
        cam_pos = meta["cameraPosition"]
        horizon = ag.get("cameraHorizon", 0.0)
        # rx, rz are the right camera's world x and z; y stays the same (horizontal stereo pair)
        rx = cam_pos["x"] + baseline * math.cos(yaw_rad)
        rz = cam_pos["z"] - baseline * math.sin(yaw_rad)
        with timed("capture"):
            event = controller.step(
                action="UpdateThirdPartyCamera",
                thirdPartyCameraId=0,
                position=dict(x=rx, y=cam_pos["y"], z=rz),
                rotation=dict(x=horizon, y=yaw_deg, z=0.0),
                fieldOfView=FOV,
            )
        if not event.metadata.get("lastActionSuccess", True):
            raise RuntimeError("UpdateThirdPartyCamera failed; refusing to pair unsynchronized stereo frames")
        right_frames = getattr(event, "third_party_camera_frames", None)
        if event.frame is None or not right_frames:
            raise RuntimeError("Stereo capture did not return both left and right camera images")
        left, right = event.frame, right_frames[0]

    if left.shape[:2] != right.shape[:2]:
        raise RuntimeError(f"Stereo image dimensions differ: left={left.shape}, right={right.shape}")
    return left, right


def recover_sim_camera(controller: Controller, target_horizon: float = LOOK_DOWN_DEG):
    """In-place simulator pose/camera reset if Unity desyncs after a collision."""
    ag = controller.last_event.metadata["agent"]
    try:
        controller.step(
            action="Teleport",
            position=ag["position"],
            rotation=dict(x=0.0, y=float(ag["rotation"]["y"]), z=0.0),
            horizon=float(target_horizon),
            forceAction=True,
        )
    except Exception:
        try:
            controller.step(
                action="Teleport",
                position=ag["position"],
                rotation=ag["rotation"],
                horizon=float(target_horizon),
            )
        except Exception:
            pass


def init_environment(render_depth=False):
    if TURN_SEGMENT_DEG <= 0.0 or TURN_SEGMENT_DEG >= FOV:
        raise ValueError("TURN_SEGMENT_DEG must be positive and strictly smaller than camera FOV")
    controller = Controller(
        agentMode="locobot", scene=SCENE_NAME, gridSize=GRID_SIZE,
        snapToGrid=False,
        movementGaussianSigma=MOVE_NOISE_SIGMA_M,
        rotateStepDegrees=90.0,
        rotateGaussianSigma=0.0,
        renderDepthImage=render_depth,   # only for the optional depth-error check; slows the simulator
        width=IMG_W, height=IMG_H, fieldOfView=FOV,
    )

    def _horizon(ctrl):
        return float(ctrl.last_event.metadata["agent"].get("cameraHorizon", 0.0))

    ev = controller.step(action="LookDown", degrees=LOOK_DOWN_DEG)
    if not ev.metadata.get("lastActionSuccess", False) or abs(_horizon(controller) - LOOK_DOWN_DEG) > 1.0:
        ev = controller.step(action="LookDown")
    if abs(_horizon(controller) - LOOK_DOWN_DEG) > 1.0:
        recover_sim_camera(controller, LOOK_DOWN_DEG)

    meta = controller.last_event.metadata
    cam_pos = meta["cameraPosition"]
    ag_pos = meta["agent"]["position"]
    yaw_deg = float(meta["agent"]["rotation"]["y"])
    yaw_rad = math.radians(yaw_deg)
    horizon = _horizon(controller)

    # Mount both stereo ThirdPartyCameras 0.10 m ahead of agent center:
    # clears the LoCoBot top plate while preserving close-wall headroom and low turn parallax
    dx, dz = cam_pos["x"] - ag_pos["x"], cam_pos["z"] - ag_pos["z"]
    init_fwd = dx * math.sin(yaw_rad) + dz * math.cos(yaw_rad)
    cam_fwd_off = min(max(init_fwd + 0.04, 0.10), 0.11)
    cam_y_off = float(cam_pos["y"] - ag_pos["y"])
    lever = math.hypot(dx, dz)
    print(f"[init] {IMG_W}x{IMG_H} cameraHorizon={horizon:.1f} deg, camera_y={cam_pos['y']:.3f} m, "
          f"cam_lever={lever:.3f} m, rig_fwd={cam_fwd_off:.3f} m")

    fwd_x, fwd_z = math.sin(yaw_rad), math.cos(yaw_rad)
    rgt_x, rgt_z = math.cos(yaw_rad), -math.sin(yaw_rad)
    lx, lz, cy = ag_pos["x"] + cam_fwd_off * fwd_x, ag_pos["z"] + cam_fwd_off * fwd_z, ag_pos["y"] + cam_y_off
    rot = dict(x=horizon, y=yaw_deg, z=0.0)

    # id=0 -> left stereo eye, id=1 -> right stereo eye
    controller.step(
        action="AddThirdPartyCamera",
        position=dict(x=lx, y=cy, z=lz),
        rotation=rot,
        fieldOfView=FOV,
    )
    controller.step(
        action="AddThirdPartyCamera",
        position=dict(x=lx + BASELINE * rgt_x, y=cy, z=lz + BASELINE * rgt_z),
        rotation=rot,
        fieldOfView=FOV,
    )
    controller._stereo_rig = {
        "fwd_off": cam_fwd_off,
        "y_off": cam_y_off,
        "horizon": float(horizon),
        "left_id": 0,
        "right_id": 1,
    }

    # MAP SETUP
    size = 2 * HALF_GRID_CELLS + 1                              # +1 is the center cell the robot starts in
    grid     = np.full((size, size), UNKNOWN_CELL, dtype=int)   # occupancy grid
    log_odds = np.zeros((size, size), dtype=np.float32)         # log-odds of every occupancy grid cell
    rob_rc = (HALF_GRID_CELLS, HALF_GRID_CELLS)                 # robot row/col = grid center
    goal_dx, goal_dz = GOAL_OFFSET_M
    # exit row/col converted from the metric offset; np.clip keeps it inside the grid
    exit_rc = (int(np.clip(HALF_GRID_CELLS - round(goal_dz / GRID_SIZE), 1, size - 2)),
               int(np.clip(HALF_GRID_CELLS + round(goal_dx / GRID_SIZE), 1, size - 2)))
    log_odds[rob_rc] = VISIT_LOCK                               # start cell is known free (robot stands on it)
    grid[exit_rc] = EXIT_LOCATION
    grid[rob_rc]  = ROBOT_LOCATION
    return controller, grid, log_odds, rob_rc, exit_rc, float(horizon)


def threshold_grid(grid, log_odds, visited_free, rob_rc, exit_rc, strict=False):
    """Discrete planning grid from log-odds. strict=True: blocked only if very confident."""
    # converts continuous log-odds into labels for the A* planner;
    # strict mode is the no-path fallback and prevents false blockages
    rows, cols = grid.shape
    grid[:] = UNKNOWN_CELL
    grid[log_odds <= L_FREE] = FREE_CELL
    grid[log_odds >= (L_STRICT if strict else L_OCC)] = BLOCKED_CELL
    if visited_free:   # cells the robot stood on are free, unless a later bump locked them
        safe_visited = [
            (r, c) for (r, c) in visited_free
            if 0 <= r < rows and 0 <= c < cols and log_odds[r, c] < BUMP_LOCK
        ]
        if safe_visited:
            vr, vc = zip(*safe_visited)
            grid[list(vr), list(vc)] = FREE_CELL
    grid[exit_rc] = EXIT_LOCATION
    grid[rob_rc]  = ROBOT_LOCATION


# Geometry Primitives

def ransac_plane(P, sig, rng):
    # Estimate the floor plane with RANSAC: guess a plane from 3 random points, count inliers
    # near it, repeat, keep the best guess, then refit using that guess's inliers.
    # With the floor plane we know how high 3D points are, without ground-truth camera height.
    # Plane is n . p + d = 0 (n unit normal, d scalar). For a point p, n . p + d is its signed
    # distance from the plane; with n pointing up that is the point's height above the floor.
    # At the camera origin the height is just d (camera height); the tilt of n gives camera pitch.
    i = rng.integers(0, len(P), (RANSAC_ITERS, 3))   # 3 random point indices per trial (seeded rng)
    nrm = np.cross(P[i[:, 1]] - P[i[:, 0]], P[i[:, 2]] - P[i[:, 0]])   # plane normal per trial
    ln = np.linalg.norm(nrm, axis=1)                 # each normal's length
    nrm /= np.maximum(ln, 1e-9)[:, None]
    nrm *= np.where(nrm[:, 1] < 0, -1.0, 1.0)[:, None]
    # makes every normal point up so the sign of n . p + d means above or below
    off = -np.einsum("ij,ij->i", nrm, P[i[:, 0]])   # solves n . p + d = 0 for d
    tol = 0.02 + 0.5 * sig
    # inlier tolerance per point: 2 cm plus half the point's expected noise,
    # so far points with more noise can sit farther from the plane and still count
    dist = np.abs(P @ nrm.T + off)                   # (N, iters) every point against every candidate plane
    score = (dist < tol[:, None]).sum(0) * ((ln > 1e-6) & (nrm[:, 1] >= MIN_UP))
    # inliers counted per hypothesis; degenerate (tiny normal) or too-tilted hypotheses score zero
    k = int(np.argmax(score))                        # best hypothesis
    if score[k] < RANSAC_MIN_INL:
        return None
    inl = P[dist[:, k] < tol]                        # refit using all of the plane's inliers
    ctr = inl.mean(0)                                # subtract the centroid
    n = np.linalg.svd(inl - ctr, full_matrices=False)[2][-1]
    # right singular vector with the smallest singular value is the best-fit plane normal
    n = n if n[1] >= 0 else -n                       # re-orient upward
    d = float(-n @ ctr)                              # plane passes through the centroid
    ok = n[1] >= MIN_UP and HEIGHT_RANGE[0] <= d <= HEIGHT_RANGE[1]
    # sanity check: floor-like angle and plausible camera height
    return (n, d) if ok else None


# Main Pipeline for Classical Vision using StereoSGBM, RANSAC for ground plane, CLAHE

class ClassicalStereoMapper:
    def __init__(self, src_w: int, src_h: int, pitch_deg=None, fov=FOV,
                 baseline=BASELINE, cam_fwd_off=None, seed=0):
        """pitch_deg is used ONLY if USE_RANSAC_GROUND is False (oracle plane)."""
        self.H, self.W = src_h, src_w
        self.baseline = baseline
        self.cam_fwd_off = None if cam_fwd_off is None else float(cam_fwd_off)
        self.oracle_pitch = pitch_deg
        self.fy = (self.H / 2.0) / math.tan(math.radians(fov) / 2.0)   # focal length in pixels
        self.fx = self.fy                                             # square pixels
        self.cx, self.cy = self.W / 2.0, self.H / 2.0                 # image center = principal point
        self.fb = self.fx * baseline
        # focal length times baseline converts pixel disparity into depth:
        # a point at depth z appears in different columns in L and R; the column difference is
        # disparity d = f * b / z  -->  z = fb / d

        # Auto-scale disparity range and speckle filter to resolution so close walls never clip
        self.num_disp = int(math.ceil((self.fb / MIN_RANGE + 4.0) / 16.0)) * 16
        self.d_lo = self.fb / MAX_RANGE
        self.d_hi = min(self.fb / MIN_RANGE, self.num_disp - 4)   # disparity limits kept from SGBM output
        self.rng = np.random.default_rng(seed)      # seeded so RANSAC is reproducible
        self.plane, self.bad_fits = None, 0         # smoothed floor plane
        self.blind_frames = 0
        self.frozen_frames = 0
        self._prev_rgb_left = None
        self.last = {}                              # diagnostics of the last frame (shown in the plot title)

        scale2 = (self.H / 300.0) ** 2
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        # CLAHE brings out texture in low-contrast regions like blank walls so SGBM finds more
        # reliable matches. The image is divided into 8x8 = 64 tiles, each tile's histogram is
        # equalized, and contrast is capped (clipLimit=2, which works for natural images).
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=self.num_disp, blockSize=BLOCK,
            P1=8 * 3 * BLOCK ** 2, P2=32 * 3 * BLOCK ** 2,
            disp12MaxDiff=1, uniquenessRatio=15,
            speckleWindowSize=int(round(100 * scale2)), speckleRange=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        # Semi-Global (Block) Matching: OpenCV's implementation of Hirschmueller's SGM.
        # The original uses pixel-wise matching cost; StereoSGBM matches blocks (blockSize=1 == pixels).
        # https://docs.opencv.org/3.4.1/d2/d85/classcv_1_1StereoSGBM.html
        # minDisparity=0: minimum possible horizontal pixel shift
        # numDisparities: positive and divisible by 16
        # blockSize: odd square matching window, typically 3 to 11
        # P1: penalty when neighbouring disparity changes by +-1 pixel
        # P2: penalty when disparity jumps by more than 1 pixel
        # disp12MaxDiff: max allowed difference (integer pixels) in the left-right consistency check
        # uniquenessRatio: margin (%) by which the best cost must beat the second best; 5-15 is typical
        # speckleWindowSize: max size of smooth regions treated as noise speckles (scaled here with
        #   image area from the 100 used at 300x300); 50-200 is typical, 0 disables
        # speckleRange: max disparity variation within a connected component (implicitly x16); 1 or 2 is typical

    @classmethod
    def from_frame(cls, frame: np.ndarray, **kw):
        h, w = frame.shape[:2]
        return cls(src_w=w, src_h=h, **kw)

    # converts RGB to LAB (luminance L, a = green-red, b = blue-yellow) so CLAHE only
    # equalizes brightness, not colour
    # https://stackoverflow.com/questions/25008458/how-to-apply-clahe-on-rgb-color-images
    def _prep(self, rgb):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        if USE_CLAHE:
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return lab

    def compute_clean_disparity(self, img_l, img_r):
        # OpenCV leaves the left num_disp columns of the left-referenced map invalid (pixel x looks at
        # x - d in the right image); padding recovers them (far points at the left edge match fine).
        pad = self.num_disp
        L = cv2.copyMakeBorder(img_l, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        R = cv2.copyMakeBorder(img_r, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        d = self.sgbm.compute(L, R)[:, pad:].astype(np.float32) / 16.0
        # divide by 16: SGBM returns fixed-point disparity with 4 fractional bits
        # a horizontal baseline only constrains horizontal gradients -> gate on window-mean |dI/dx|
        # (.max(axis=2) takes the strongest channel, boxFilter averages over a BLOCK x BLOCK window).
        # Blank wall regions have no horizontal gradient so they get rejected.
        # https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html
        gx = np.abs(cv2.Sobel(img_l, cv2.CV_32F, 1, 0, ksize=3)).max(axis=2)
        tex = cv2.boxFilter(gx, -1, (BLOCK, BLOCK))
        tex_ok = tex >= MIN_TEXTURE
        self.last["tex_frac"] = float(tex_ok.mean())
        # Count valid matches BEFORE upper d_hi clip so nose-to-wall frames don't trip watchdog
        self.last["raw_valid_pts"] = int(((d >= self.d_lo) & tex_ok).sum())
        ok = (d >= self.d_lo) & (d <= self.d_hi) & tex_ok
        return np.where(ok, d, 0.0).astype(np.float32)

    # back-projection: camera coordinates X, Y, Z relative to the camera
    # z = fb / d (fb = 28.8 at 640x480 -> d = 28.8 px at 1 m, 14.4 px at 2 m)
    # pinhole model: (u - cx) is how many pixels right of center (negative = left),
    # / fx converts pixels to a ratio, * z scales that ratio by distance to get meters
    def points(self, disp):
        v, u = np.nonzero(disp > 0)
        z = self.fb / disp[v, u].astype(np.float64)
        k = (z >= MIN_RANGE) & (z <= MAX_RANGE)   # filter points by min and max range
        u, v, z = u[k], v[k], z[k]
        pts = np.stack([(u - self.cx) * z / self.fx, -(v - self.cy) * z / self.fy, z], axis=1)  # x right, y up, z fwd
        return pts, z, v
    # also returns pixel row v so RANSAC can restrict to the lower half of the image

    def estimate_ground(self, pts, z, v, sig):
        # z: depth of each point [m], v: image row of each point, sig: expected noise per point [m]
        # returns (n, d): floor plane unit normal and offset (= camera height above floor [m])
        if not USE_RANSAC_GROUND:   # oracle: known pitch + known height
            p = math.radians(self.oracle_pitch)
            return np.array([0.0, math.cos(p), -math.sin(p)]), CAMERA_HEIGHT
        cand = np.flatnonzero((v >= RANSAC_ROW_FRAC * self.H) & (z <= RANSAC_MAX_Z))
        # candidates: lower half of the image and within RANSAC_MAX_Z, subsampled to RANSAC_MAX_PTS
        fit = None
        if len(cand) >= RANSAC_MIN_INL:
            if len(cand) > RANSAC_MAX_PTS:
                cand = self.rng.choice(cand, RANSAC_MAX_PTS, replace=False)
            fit = ransac_plane(pts[cand], sig[cand], self.rng)
        self.last["ransac_ok"] = fit is not None
        if fit is not None:
            if self.plane is None:
                self.plane = fit   # accept the first fit as is
            else:
                # ignore inconsistent fits, but after 10 in a row replace the plane
                # (so a wrong first fit cannot stick forever)
                n0, d0 = self.plane
                ang = math.degrees(math.acos(float(np.clip(fit[0] @ n0, -1, 1))))
                if ang < PLANE_GATE_DEG and abs(fit[1] - d0) < PLANE_GATE_M:
                    n1 = (1 - PLANE_EMA) * n0 + PLANE_EMA * fit[0]
                    self.plane, self.bad_fits = (n1 / np.linalg.norm(n1), (1 - PLANE_EMA) * d0 + PLANE_EMA * fit[1]), 0
                else:
                    self.bad_fits += 1
                    if self.bad_fits >= 10:
                        self.plane, self.bad_fits = fit, 0
        return self.plane   # None until the first successful fit

    def extract_points_and_plane(self, disp):
        """Run back-projection and RANSAC floor estimation once per frame."""
        pts, z, v = self.points(disp)
        self.last["n_points"] = len(pts)
        if len(pts) < 50:   # too few points: skip the frame
            return None
        sig = z ** 2 / self.fb * EPSILON_D   # expected stereo depth error per point
        plane = self.estimate_ground(pts, z, v, sig)
        if plane is None:   # no floor model yet -> skip, never guess
            return None
        n, d = plane
        pitch_est = math.degrees(math.atan2(-n[2], n[1]))
        self.last.update(pitch_est=pitch_est, cam_h_est=d)
        return pts, z, sig, n, d, pitch_est

    # camera frame -> map frame: undo the downward tilt, shift by the rig's forward offset,
    # then rotate/translate into the self-tracked local world frame
    def to_local(self, pts, pitch_deg, yaw_deg, rob_xz):
        p, a = math.radians(pitch_deg), math.radians(yaw_deg)
        fwd_off = 0.0 if self.cam_fwd_off is None else self.cam_fwd_off
        z_h = pts[:, 1] * math.sin(p) + pts[:, 2] * math.cos(p) + fwd_off
        x_l = pts[:, 0]
        return (rob_xz[0] + x_l * math.cos(a) + z_h * math.sin(a),
                rob_xz[1] - x_l * math.sin(a) + z_h * math.cos(a))

    def cell_evidence(self, grid_shape, x, zl, h, z, sig):
        # for each cell: did this frame see an obstacle, or did it see floor (range invariant)
        rows, cols = grid_shape
        w = (z / self.fx) ** 2
        # w is the physical area one pixel covers at depth z; weighting by area instead of
        # counting pixels keeps evidence independent of range
        obs = (h >= np.maximum(OBS_MIN_H, K_OBS * sig)) & (h <= OBS_MAX_H) & (z <= OBS_MAX_Z)
        # obstacle: height above floor between max(OBS_MIN_H, 3 sigma) and OBS_MAX_H, so far floor
        # points measured slightly too high are not trusted as obstacles; upper bound ignores high points
        flr = (h >= -0.08) & (h <= 0.05) & (z <= FLOOR_MAX_Z)
        # floor: thin height band around the plane, only claimed at close range

        # bin_round sums area per cell: x and zl are metric positions in the local map frame,
        # / GRID_SIZE converts to cell units, + HALF_GRID_CELLS shifts the origin to the grid
        # center, rounding picks the cell (row has a minus because array rows increase downward
        # while forward is up on the map), out-of-grid points are dropped, and
        # np.bincount(flat_index, weights) adds up the area of every point sharing a cell
        def bin_round(mask):
            xm, zm, wm = x[mask], zl[mask], w[mask]
            if xm.size == 0:
                return np.zeros((rows, cols), dtype=np.float64)
            r = np.round(HALF_GRID_CELLS - zm / GRID_SIZE).astype(int)
            c = np.round(HALF_GRID_CELLS + xm / GRID_SIZE).astype(int)
            ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
            if not np.any(ok):
                return np.zeros((rows, cols), dtype=np.float64)
            return np.bincount(r[ok] * cols + c[ok], wm[ok], minlength=rows * cols).reshape(rows, cols)

        # Only close, crisp obstacle hits (z <= OBS_STRICT_MAX_Z) may lock >= L_STRICT
        a_strict = bin_round(obs & (z <= OBS_STRICT_MAX_Z))
        a_core = bin_round(obs)

        # Exact metric C-space disk for crisp close-range obstacle hits (0.16 m < 0.25 m -> <= 4 cell centers)
        if OBS_CSPACE_R > 0.0:
            obs_near = obs & (z <= OBS_CSPACE_MAX_Z)
            a_cspace = np.zeros((rows, cols), dtype=np.float64)
            if np.any(obs_near):
                xm, zm, wm = x[obs_near], zl[obs_near], w[obs_near]
                rf = HALF_GRID_CELLS - zm / GRID_SIZE
                cf = HALF_GRID_CELLS + xm / GRID_SIZE
                r0 = np.floor(rf).astype(int)
                c0 = np.floor(cf).astype(int)
                r_cells_sq = (OBS_CSPACE_R / GRID_SIZE) ** 2
                acc = np.zeros(rows * cols, dtype=np.float64)
                for dr in (0, 1):
                    for dc in (0, 1):
                        r = r0 + dr
                        c = c0 + dc
                        d2 = (r - rf) ** 2 + (c - cf) ** 2
                        ok = (d2 <= r_cells_sq) & (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
                        if np.any(ok):
                            acc += np.bincount(r[ok] * cols + c[ok], wm[ok], minlength=rows * cols)
                a_cspace = acc.reshape(rows, cols)
            a_total = np.maximum(a_core, a_cspace)
        else:
            a_total = a_core

        a_flr = bin_round(flr)
        hit_strict = a_strict >= AREA_OBS_M2
        hit_soft = (a_total >= AREA_OBS_M2) & ~hit_strict
        floor = (a_flr >= AREA_FLOOR_M2) & (a_total < 0.5 * AREA_OBS_M2)
        # floor requires enough floor surface AND almost no obstacle surface: a cell with a
        # chair leg in it shouldn't be declared free just because the floor around it is visible
        return hit_strict, hit_soft, floor

    def update_grid_from_disparity(self, grid, log_odds, visited_free, rob_rc, exit_rc, local_yaw,
                                   disp, pose_xz=None, pose_yaw_deg=None, precomputed=None):
        """Method-agnostic part: any disparity map (0 = invalid) -> log-odds."""
        with timed("mapping"):
            extracted = precomputed if precomputed is not None else self.extract_points_and_plane(disp)
            if extracted is None:
                return
            pts, z, sig, n, d, pitch_est = extracted
            h = pts @ n + d   # height of every point above the estimated floor plane

            rob_xz = pose_xz if pose_xz is not None else (
                (rob_rc[1] - HALF_GRID_CELLS) * GRID_SIZE,
                (HALF_GRID_CELLS - rob_rc[0]) * GRID_SIZE,
            )
            map_yaw_deg = local_yaw if pose_yaw_deg is None else pose_yaw_deg
            x, zl = self.to_local(pts, pitch_est, map_yaw_deg, rob_xz)
            hit_strict, hit_soft, floor = self.cell_evidence(grid.shape, x, zl, h, z, sig)

            # cells vision may not change: collisions, robot cell, goal, and cells the robot drove on
            mutable = log_odds < BUMP_LOCK   # collisions are final
            mutable[rob_rc] = mutable[exit_rc] = False
            if visited_free:
                vr, vc = zip(*visited_free)
                mutable[list(vr), list(vc)] = False

            # Close core hits accumulate up to L_MAX (protected under strict=True and from floor clearing);
            # far obstacle hits (1.80-2.80 m) and C-space margin hits cap below L_STRICT so
            # normal A* keeps clearance while strict=True and floor observations can reopen smeared doorways.
            margin_cap = L_STRICT - 0.15
            log_odds[floor & mutable & ~hit_strict & ~hit_soft & (log_odds < L_STRICT)] += L_FLOOR
            log_odds[hit_strict & mutable] += L_HIT
            soft_idx = hit_soft & mutable & (log_odds < margin_cap)
            log_odds[soft_idx] = np.minimum(log_odds[soft_idx] + L_HIT, margin_cap)

            log_odds[mutable] = np.clip(log_odds[mutable], -L_MAX, L_MAX)
            # clip to L_MAX, then re-threshold and update the grid
            threshold_grid(grid, log_odds, visited_free, rob_rc, exit_rc)

    def update_grid_from_stereo(self, grid, log_odds, visited_free, rob_rc, exit_rc, local_yaw,
                                rgb_left, rgb_right, pose_xz=None, pose_yaw_deg=None):
        with timed("disparity"):
            disp = self.compute_clean_disparity(self._prep(rgb_left), self._prep(rgb_right))
        self.update_grid_from_disparity(
            grid, log_odds, visited_free, rob_rc, exit_rc, local_yaw, disp,
            pose_xz=pose_xz, pose_yaw_deg=pose_yaw_deg,
        )
        return disp


# =====================================================================
# DEEP VISION: RAFT-STEREO (REALTIME) FOR CONTINUOUS-POSE STEREO SLAM
# =====================================================================
class DeepStereoMapper(ClassicalStereoMapper):
    """
    Drop-in replacement for ClassicalStereoMapper that swaps StereoSGBM + CLAHE
    for RAFT-Stereo (default: realtime preset) in the continuous-pose noisy-motion
    SLAM pipeline. Reuses the same RANSAC floor estimation, metric C-space,
    log-odds map, StereoFeatureVO, GaussianMotionModel, and A* planner.

    Includes dense-stereo safeguards for indoor corridors:
      - Disparity gradient filter (removes depth-jump "flying pixels" across doorways)
      - Photometric L->R consistency check (removes occluded strips & catches camera desync)
      - 2D polar ray-occlusion & gentle free-space clearing from the continuous camera pose
        (prevents textureless-wall depth drift from filling walls behind real walls)

    One-time setup:
      git clone https://github.com/princeton-vl/RAFT-Stereo   (next to this file)
      Place raftstereo-realtime.pth in RAFT-Stereo/models/
      (or override with RAFT_STEREO_DIR / RAFT_STEREO_CKPT env vars).
    """
    # name -> (checkpoint file, architecture flags, default refinement iterations)
    PRESETS = {
        "middlebury": ("raftstereo-middlebury.pth", dict(), 32),
        "eth3d":      ("raftstereo-eth3d.pth", dict(), 32),
        "realtime":   ("raftstereo-realtime.pth",
                       dict(shared_backbone=True, n_downsample=3, n_gru_layers=2, slow_fast_gru=True), 7),
    }

    def __init__(self, *args, preset: str = RAFT_PRESET, num_iters=RAFT_ITERS,
                 repo_dir=None, device=None, **kw):
        super().__init__(*args, **kw)
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vv, self.uu = [a.astype(np.float32) for a in np.mgrid[0:self.H, 0:self.W]]
        self.d_hi_deep = self.fb / MIN_RANGE      # RAFT has no NUM_DISP cap
        self.d_hi = self.d_hi_deep                # StereoFeatureVO uses RAFT's full close-range span
        self.num_disp = self.d_hi_deep            # LiveStereoPlotter disparity scale
        self.cuda_sync = (
            (lambda: torch.cuda.synchronize(self.device))
            if self.device.type == "cuda" else _no_sync
        )
        self._load_raft(preset, num_iters, repo_dir)
        self._warmup()

    def _load_raft(self, preset, num_iters, repo_dir):
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown RAFT preset '{preset}'. Choose from: {list(self.PRESETS)}")
        torch = self.torch
        ckpt_name, arch, default_iters = self.PRESETS[preset]
        self.preset = preset
        self.num_iters = num_iters or default_iters

        repo = os.path.abspath(repo_dir or os.environ.get(
            "RAFT_STEREO_DIR",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "RAFT-Stereo"),
        ))
        ckpt = os.environ.get("RAFT_STEREO_CKPT") or os.path.join(repo, "models", ckpt_name)
        if not os.path.isdir(os.path.join(repo, "core")):
            raise FileNotFoundError(
                f"RAFT-Stereo repo not found at {repo}. Run "
                "`git clone https://github.com/princeton-vl/RAFT-Stereo` "
                "next to this script (or set RAFT_STEREO_DIR)."
            )
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"Checkpoint {ckpt} not found. Download '{ckpt_name}' from the "
                "RAFT-Stereo README (models.zip) and place it there, or set RAFT_STEREO_CKPT."
            )

        if repo not in sys.path:
            sys.path.insert(0, repo)
        from core.raft_stereo import RAFTStereo
        from core.utils.utils import InputPadder
        self._InputPadder = InputPadder

        use_amp = self.device.type == "cuda"
        model_args = argparse.Namespace(
            hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=False,
            corr_levels=4, corr_radius=4, n_downsample=2, context_norm="batch",
            slow_fast_gru=False, n_gru_layers=3, mixed_precision=use_amp,
        )
        for k, v in arch.items():
            setattr(model_args, k, v)

        model = RAFTStereo(model_args)
        try:
            state = torch.load(ckpt, map_location=self.device, weights_only=True)
        except TypeError:
            state = torch.load(ckpt, map_location=self.device)
        state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(state)
        self.raft = model.to(self.device).eval()
        print(f"[deep] RAFT-Stereo '{preset}' loaded from {ckpt} on {self.device} ({self.num_iters} iters)")

    def _warmup(self):
        """Run one dummy pass so CUDA / cuDNN init does not skew frame timings."""
        dummy = np.zeros((self.H, self.W, 3), np.uint8)
        self._raft_raw(dummy, dummy)
        self.cuda_sync()
        self.reset_gpu_peak()

    def gpu_peak_mb(self):
        if self.device.type != "cuda":
            return None
        return self.torch.cuda.max_memory_allocated(self.device) / (2 ** 20)

    def reset_gpu_peak(self):
        if self.device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def _prep(self, rgb):
        return np.ascontiguousarray(rgb)          # RAFT-Stereo normalizes RGB internally (no LAB/CLAHE)

    def _raft_raw(self, rgb_l, rgb_r):
        """Raw RGB pair -> float32 HxW disparity (pixels, left-referenced)."""
        torch = self.torch
        to_t = lambda rgb: (
            torch.from_numpy(np.ascontiguousarray(rgb))
            .permute(2, 0, 1)
            .float()[None]
            .to(self.device)
        )
        left, right = to_t(rgb_l), to_t(rgb_r)    # RAFT-Stereo expects float RGB in [0, 255]
        padder = self._InputPadder(left.shape, divis_by=32)
        left, right = padder.pad(left, right)
        with torch.inference_mode():
            _, flow_up = self.raft(left, right, iters=self.num_iters, test_mode=True)
            flow_up = padder.unpad(flow_up)
        return (-flow_up[0, 0]).float().cpu().numpy()  # RAFT-Stereo outputs negative disparity

    def _stereo_ok(self, d, img_l=None, img_r=None):
        """
        Usable RAFT-Stereo disparity:
          1. Finite, inside [MIN_RANGE, MAX_RANGE], and matched inside the right image.
          2. Low disparity gradient (removes smeared "flying pixels" across doorway/furniture edges).
          3. Photometrically consistent when warping right RGB to left view (removes occluded strips
             and catches desynchronized cameras for the perception watchdog).
        """
        finite = np.isfinite(d)
        in_bounds = finite & (d >= self.d_lo) & ((self.uu - d) >= 0)

        # 1) Flying-pixel filter at depth discontinuities
        d_safe = np.where(finite, d, 0.0).astype(np.float32)
        gx = cv2.Sobel(d_safe, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(d_safe, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        edge = np.hypot(gx, gy) > DEEP_MAX_DISP_GRAD
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

        # 2) Photometric reprojection consistency (L(u,v) vs R(u - d, v))
        photo_ok = np.ones(d.shape, dtype=bool)
        if img_l is not None and img_r is not None:
            map_x = (self.uu - d_safe).astype(np.float32)
            map_y = self.vv
            warped_r = cv2.remap(
                img_r, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            photo_err = np.abs(img_l.astype(np.float32) - warped_r.astype(np.float32)).mean(axis=2)
            photo_ok = photo_err <= DEEP_PHOTO_ERR_MAX

        # Watchdog count BEFORE upper d_hi_deep clip so nose-to-wall frames don't trip watchdog,
        # while still checking photometric agreement so desynced Unity cameras ARE caught.
        self.last["raw_valid_pts"] = int((in_bounds & photo_ok).sum())
        return in_bounds & (d <= self.d_hi_deep) & ~edge & photo_ok

    def compute_clean_disparity(self, img_l, img_r):
        gx = np.abs(cv2.Sobel(img_l, cv2.CV_32F, 1, 0, ksize=3)).max(axis=2)
        tex = cv2.boxFilter(gx, -1, (BLOCK, BLOCK))
        self.last["tex_frac"] = float((tex >= MIN_TEXTURE).mean())
        d = self._raft_raw(img_l, img_r)
        return np.where(self._stereo_ok(d, img_l, img_r), d, 0.0).astype(np.float32)

    @staticmethod
    def _filter_occluded_and_clear_rays(hit_strict, hit_soft, floor, log_odds, cam_xz, n_bins=180):
        """
        Enforce physical line-of-sight on the 2D grid from the continuous camera position `cam_xz`:
          - Never paint new obstacle hits behind the nearest obstacle along the same ray
            (prevents textureless-wall depth drift from filling thick walls behind real walls).
          - Mark cells strictly in front of an observed surface along a clear ray as free-ray
            evidence so transient false obstacles (< L_STRICT) in doorways can reopen.
        """
        rows, cols = hit_strict.shape
        cam_x, cam_z = cam_xz
        cam_r = HALF_GRID_CELLS - cam_z / GRID_SIZE
        cam_c = HALF_GRID_CELLS + cam_x / GRID_SIZE

        rad_cells = int(math.ceil(OBS_MAX_Z / GRID_SIZE)) + 2
        r0 = max(0, int(math.floor(cam_r)) - rad_cells)
        r1 = min(rows, int(math.ceil(cam_r)) + rad_cells + 1)
        c0 = max(0, int(math.floor(cam_c)) - rad_cells)
        c1 = min(cols, int(math.ceil(cam_c)) + rad_cells + 1)
        if r0 >= r1 or c0 >= c1:
            return hit_strict, hit_soft, np.zeros_like(hit_strict, dtype=bool)

        ys, xs = np.mgrid[r0:r1, c0:c1]
        cell_x = (xs - HALF_GRID_CELLS).astype(np.float32) * GRID_SIZE
        cell_z = (HALF_GRID_CELLS - ys).astype(np.float32) * GRID_SIZE
        dx = cell_x - np.float32(cam_x)
        dz = cell_z - np.float32(cam_z)
        dist = np.hypot(dx, dz)
        ang = np.arctan2(dz, dx)
        bins = np.floor((ang + math.pi) / (2.0 * math.pi) * n_bins).astype(np.int32) % n_bins

        sub_strict = hit_strict[r0:r1, c0:c1]
        sub_soft = hit_soft[r0:r1, c0:c1]
        sub_hit = sub_strict | sub_soft
        sub_flr = floor[r0:r1, c0:c1]
        sub_occ = log_odds[r0:r1, c0:c1] >= L_OCC

        # Nearest obstacle distance per angular bin (current hits OR already-confirmed obstacles)
        obs_mask = (sub_hit | sub_occ) & (dist > 0.10) & (dist <= OBS_MAX_Z + GRID_SIZE)
        min_obs = np.full(n_bins, np.inf, dtype=np.float32)
        if obs_mask.any():
            np.minimum.at(min_obs, bins[obs_mask], dist[obs_mask])

        # Suppress any new hit lying more than DEEP_RAY_MARGIN_M behind the nearest obstacle in its ray
        occluded = sub_hit & (dist > (min_obs[bins] + DEEP_RAY_MARGIN_M))
        strict_out = hit_strict.copy()
        soft_out = hit_soft.copy()
        strict_out[r0:r1, c0:c1] = sub_strict & ~occluded
        soft_out[r0:r1, c0:c1] = sub_soft & ~occluded
        sub_hit_out = strict_out[r0:r1, c0:c1] | soft_out[r0:r1, c0:c1]

        # Max observed surface distance per angular bin for gentle free-space clearing
        seen_mask = (sub_hit_out | sub_flr) & (dist > 0.10) & (dist <= DEEP_CLEAR_MAX_M)
        max_seen = np.zeros(n_bins, dtype=np.float32)
        if seen_mask.any():
            np.maximum.at(max_seen, bins[seen_mask], dist[seen_mask])

        clear_limit = np.minimum(max_seen[bins], min_obs[bins]) - 0.5 * GRID_SIZE
        sub_clear = (dist > 0.10) & (dist < clear_limit) & ~sub_hit_out
        clear_ray = np.zeros_like(hit_strict, dtype=bool)
        clear_ray[r0:r1, c0:c1] = sub_clear
        return strict_out, soft_out, clear_ray

    def cell_evidence(self, grid_shape, x, zl, h, z, sig):
        rows, cols = grid_shape
        w = (z / self.fx) ** 2
        obs = (h >= np.maximum(OBS_MIN_H, K_OBS * sig)) & (h <= OBS_MAX_H) & (z <= OBS_MAX_Z)
        flr = (h >= -0.08) & (h <= 0.05) & (z <= FLOOR_MAX_Z)

        def bin_round(mask):
            xm, zm, wm = x[mask], zl[mask], w[mask]
            if xm.size == 0:
                return np.zeros((rows, cols), dtype=np.float64)
            r = np.round(HALF_GRID_CELLS - zm / GRID_SIZE).astype(int)
            c = np.round(HALF_GRID_CELLS + xm / GRID_SIZE).astype(int)
            ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
            if not np.any(ok):
                return np.zeros((rows, cols), dtype=np.float64)
            return np.bincount(r[ok] * cols + c[ok], wm[ok], minlength=rows * cols).reshape(rows, cols)

        a_strict = bin_round(obs & (z <= OBS_STRICT_MAX_Z))
        a_core = bin_round(obs)

        if OBS_CSPACE_R > 0.0:
            obs_near = obs & (z <= OBS_CSPACE_MAX_Z)
            a_cspace = np.zeros((rows, cols), dtype=np.float64)
            if np.any(obs_near):
                xm, zm, wm = x[obs_near], zl[obs_near], w[obs_near]
                rf = HALF_GRID_CELLS - zm / GRID_SIZE
                cf = HALF_GRID_CELLS + xm / GRID_SIZE
                r0 = np.floor(rf).astype(int)
                c0 = np.floor(cf).astype(int)
                r_cells_sq = (OBS_CSPACE_R / GRID_SIZE) ** 2
                acc = np.zeros(rows * cols, dtype=np.float64)
                for dr in (0, 1):
                    for dc in (0, 1):
                        r = r0 + dr
                        c = c0 + dc
                        d2 = (r - rf) ** 2 + (c - cf) ** 2
                        ok = (d2 <= r_cells_sq) & (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
                        if np.any(ok):
                            acc += np.bincount(r[ok] * cols + c[ok], wm[ok], minlength=rows * cols)
                a_cspace = acc.reshape(rows, cols)
            a_total = np.maximum(a_core, a_cspace)
        else:
            a_total = a_core

        a_flr = bin_round(flr)
        hit_strict = a_strict >= DEEP_AREA_OBS_M2
        hit_soft = (a_total >= DEEP_AREA_OBS_M2) & ~hit_strict
        floor = (a_flr >= AREA_FLOOR_M2) & (a_total < 0.5 * DEEP_AREA_OBS_M2)
        return hit_strict, hit_soft, floor

    def update_grid_from_disparity(self, grid, log_odds, visited_free, rob_rc, exit_rc, local_yaw,
                                   disp, pose_xz=None, pose_yaw_deg=None, precomputed=None):
        with timed("mapping"):
            extracted = precomputed if precomputed is not None else self.extract_points_and_plane(disp)
            if extracted is None:
                return
            pts, z, sig, n, d, pitch_est = extracted
            h = pts @ n + d

            rob_xz = pose_xz if pose_xz is not None else (
                (rob_rc[1] - HALF_GRID_CELLS) * GRID_SIZE,
                (HALF_GRID_CELLS - rob_rc[0]) * GRID_SIZE,
            )
            map_yaw_deg = local_yaw if pose_yaw_deg is None else pose_yaw_deg
            x, zl = self.to_local(pts, pitch_est, map_yaw_deg, rob_xz)
            hit_strict, hit_soft, floor = self.cell_evidence(grid.shape, x, zl, h, z, sig)

            # Ray-occlusion origin is the continuous camera pose (including forward lever arm)
            yaw_rad = math.radians(map_yaw_deg)
            fwd_off = 0.0 if self.cam_fwd_off is None else self.cam_fwd_off
            cam_xz = (rob_xz[0] + fwd_off * math.sin(yaw_rad), rob_xz[1] + fwd_off * math.cos(yaw_rad))
            hit_strict, hit_soft, clear_ray = self._filter_occluded_and_clear_rays(
                hit_strict, hit_soft, floor, log_odds, cam_xz
            )

            mutable = log_odds < BUMP_LOCK
            mutable[rob_rc] = mutable[exit_rc] = False
            if visited_free:
                vr, vc = zip(*visited_free)
                mutable[list(vr), list(vc)] = False

            margin_cap = L_STRICT - 0.15
            log_odds[floor & mutable & ~hit_strict & ~hit_soft & (log_odds < L_STRICT)] += L_FLOOR
            log_odds[hit_strict & mutable] += L_HIT
            soft_idx = hit_soft & mutable & (log_odds < margin_cap)
            log_odds[soft_idx] = np.minimum(log_odds[soft_idx] + L_HIT, margin_cap)
            # Gentle free-space update along clear rays (only clears non-locked cells < L_STRICT)
            log_odds[clear_ray & ~floor & ~hit_strict & ~hit_soft & mutable & (log_odds < L_STRICT)] += 0.5 * L_FLOOR

            log_odds[mutable] = np.clip(log_odds[mutable], -L_MAX, L_MAX)
            threshold_grid(grid, log_odds, visited_free, rob_rc, exit_rc)

    def update_grid_from_stereo(self, grid, log_odds, visited_free, rob_rc, exit_rc, local_yaw,
                                rgb_left, rgb_right, pose_xz=None, pose_yaw_deg=None):
        with timed("disparity", sync=self.cuda_sync):
            disp = self.compute_clean_disparity(self._prep(rgb_left), self._prep(rgb_right))
        self.update_grid_from_disparity(
            grid, log_odds, visited_free, rob_rc, exit_rc, local_yaw, disp,
            pose_xz=pose_xz, pose_yaw_deg=pose_yaw_deg,
        )
        return disp


METHODS = {
    "classical": dict(kind="classical", label="Classical SGBM + SLAM"),
    "deep_raft": dict(kind="deep", label="RAFT-Stereo (realtime) + SLAM", preset="realtime"),
}


def make_mapper(method: str, frame: np.ndarray, pitch_deg=None, cam_fwd_off=None,
                preset=None, **kw):
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from: {list(METHODS)}")
    cfg = METHODS[method]
    if cfg["kind"] == "classical":
        return ClassicalStereoMapper.from_frame(frame, pitch_deg=pitch_deg, cam_fwd_off=cam_fwd_off)
    return DeepStereoMapper.from_frame(
        frame, pitch_deg=pitch_deg, cam_fwd_off=cam_fwd_off,
        preset=preset or cfg.get("preset", RAFT_PRESET), **kw
    )


def stereo_is_broken(mapper, rgb_left, disp):
    """Detect epipolar failure: plenty of horizontal edges in RGB, yet almost zero stereo matches."""
    tex_frac = mapper.last.get("tex_frac")
    if tex_frac is None and rgb_left is not None:
        gx = np.abs(cv2.Sobel(mapper._prep(rgb_left), cv2.CV_32F, 1, 0, ksize=3)).max(axis=2)
        tex_frac = float((cv2.boxFilter(gx, -1, (BLOCK, BLOCK)) >= MIN_TEXTURE).mean())
    valid_pts = mapper.last.get("raw_valid_pts")
    if valid_pts is None:
        valid_pts = int((disp > 0).sum()) if disp is not None else 0
    return bool(tex_frac is not None and tex_frac > 0.05 and valid_pts < 50)


def capture_stereo_pair(controller):
    """Capture left/right images from the same simulator event."""
    return sync_stereo_rig(controller)


def compute_disparity(mapper, stereo_pair):
    """Compute disparity from exactly the RGB pair returned by capture_stereo_pair."""
    rgb_left, rgb_right = stereo_pair
    with timed("disparity", sync=getattr(mapper, "cuda_sync", None)):
        return mapper.compute_clean_disparity(mapper._prep(rgb_left), mapper._prep(rgb_right))


def observe_forward(controller, mapper, grid, log_odds, visited_free, rob_rc, exit_rc,
                    local_yaw, pose_xz=None, pose_yaw_deg=None):
    """One synchronized stereo observation in the current heading (legacy helper)."""
    # look once, run disparity -> points -> floor plane -> cell evidence -> log-odds -> re-threshold
    if mapper.cam_fwd_off is None:
        mapper.cam_fwd_off = float(getattr(controller, "_stereo_rig", {}).get("fwd_off", 0.0))
    pair = capture_stereo_pair(controller)
    disp = compute_disparity(mapper, pair)
    mapper.update_grid_from_disparity(
        grid, log_odds, visited_free, rob_rc, exit_rc, local_yaw, disp,
        pose_xz=pose_xz, pose_yaw_deg=pose_yaw_deg,
    )
    return pair[0], disp


# A* algorithm, 4 way movement, Manhattan distance, soft obstacle clearance
def next_move(grid: np.ndarray):   # robot occupies one cell, so we treat it as a point in the grid
    rows, cols = grid.shape
    robot_pts = np.argwhere(grid == ROBOT_LOCATION)
    exit_pts  = np.argwhere(grid == EXIT_LOCATION)
    if robot_pts.size == 0 or exit_pts.size == 0:
        return None, []   # None = no path
    start, goal = tuple(int(v) for v in robot_pts[0]), tuple(int(v) for v in exit_pts[0])

    # soft clearance: discourages hugging walls on a 0.25 m grid without hard-blocking 0.5 m doorways
    near_blocked = cv2.dilate((grid == BLOCKED_CELL).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    heuristic = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    # h(n) = Manhattan distance to the exit; every step costs >= 1, so it never overestimates
    pq = [(heuristic(start), 0.0, start)]   # min-heap of (estimated total cost, cost to reach, cell)
    cost_to_reach, came_from = {start: 0.0}, {}   # best known cost per cell / predecessor per cell
    while pq:
        _, g_cost, curr = heapq.heappop(pq)   # cell with the lowest estimated total cost
        if curr == goal:   # reached the exit: reconstruct the path by following came_from
            path = [curr]
            while path[-1] != start:
                path.append(came_from[path[-1]])
            path.reverse()
            if len(path) < 2:   # already at the exit, no next move
                return None, path
            delta = (path[1][0] - start[0], path[1][1] - start[1])
            # the first step's delta gives the move name the robot turns toward
            return next(k for k, v in CARDINAL_MOVES.items() if v == delta), path
        if g_cost > cost_to_reach[curr]:   # a better path to this cell exists, skip
            continue
        for dr, dc in CARDINAL_MOVES.values():
            nb = (curr[0] + dr, curr[1] + dc)
            if not (0 <= nb[0] < rows and 0 <= nb[1] < cols) or grid[nb] == BLOCKED_CELL:
                continue   # stay inside the grid and off blocked cells
            # Keep free-near-wall (1.60) strictly cheaper than unknown (2.20) so A*
            # stays inside mapped corridors instead of cutting into blank-wall gaps.
            step = 2.20 if grid[nb] == UNKNOWN_CELL else 1.0
            if near_blocked[nb] and nb != goal:
                step += 0.60
            # unknown cells cost +1.20 (prefer known free), cells next to an obstacle +0.60 (unless goal)
            if g_cost + step < cost_to_reach.get(nb, float("inf")):
                # cheaper route to nb found: record it and push with its estimated total cost
                cost_to_reach[nb] = g_cost + step
                came_from[nb] = curr
                heapq.heappush(pq, (g_cost + step + heuristic(nb), g_cost + step, nb))
    return None, []   # no path to the exit


# Self-Tracked Motion Execution

def rotate_one_segment(controller, direction, nominal_degrees=None):
    """Rotate one sub-90-degree segment and return the measured yaw delta."""
    action = "RotateRight" if direction > 0 else "RotateLeft"
    if direction not in (-1, 1):
        raise ValueError(f"direction must be -1 or +1, got {direction!r}")

    if nominal_degrees is None:
        lo = max(1.0, TURN_SEGMENT_DEG - 3.0 * TURN_NOISE_SIGMA_DEG)
        hi = min(FOV - 5.0, TURN_SEGMENT_DEG + 3.0 * TURN_NOISE_SIGMA_DEG)
        requested_degrees = float(np.clip(
            TURN_ACTION_RNG.normal(TURN_SEGMENT_DEG, TURN_NOISE_SIGMA_DEG), lo, hi
        ))
    else:
        requested_degrees = float(abs(nominal_degrees))

    if not (0.0 < requested_degrees < FOV - 5.0):
        raise ValueError(
            f"Rotation segment must be in (0, {FOV - 5.0:.1f}) degrees; "
            f"got {requested_degrees:.2f}"
        )

    before = float(controller.last_event.metadata["agent"]["rotation"]["y"])
    with timed("capture"):
        event = controller.step(action=action, degrees=requested_degrees)
    if not event.metadata.get("lastActionSuccess", True):
        raise RuntimeError(
            f"AI2-THOR rejected {action}({requested_degrees:.2f} deg); "
            "the robot may be obstructed or the action may be unsupported."
        )
    after = float(event.metadata["agent"]["rotation"]["y"])
    delta = (after - before + 180.0) % 360.0 - 180.0
    min_expected = min(0.5, 0.5 * requested_degrees)
    if abs(delta) < min_expected:
        raise RuntimeError(
            f"{action}(degrees={requested_degrees:.2f}) reported success but changed yaw "
            f"only {delta:.2f} deg (before={before:.2f}, after={after:.2f})."
        )
    if direction * delta <= 0.0:
        raise RuntimeError(
            f"{action} rotated in the unexpected direction ({delta:.1f} deg; "
            f"requested {requested_degrees:.1f} deg)"
        )
    if abs(delta) > min(60.0, FOV - 5.0):
        raise RuntimeError(
            f"{action} rotated {delta:.1f} degrees; too large for overlapping FOV."
        )
    return delta


def turn_to_yaw(controller, target_yaw_deg, local_yaw, motion_model=None,
                observe_callback=None, mapper=None):
    """Turn in <=30-degree increments to any continuous heading, observing/fusing after each segment."""
    target = float(target_yaw_deg) % 360.0
    if motion_model is not None and observe_callback is None:
        raise ValueError("VO-enabled turns require an observation callback after every segment")
    obs_count = 0
    small_adjustments = 0
    max_segments = int(math.ceil(180.0 / TURN_SEGMENT_DEG)) + 6

    while obs_count < max_segments:
        diff = (target - local_yaw + 180.0) % 360.0 - 180.0
        if abs(diff) <= YAW_ALIGN_TOL_DEG:
            break
        direction = 1 if diff > 0 else -1
        final_alignment = abs(diff) <= TURN_SEGMENT_DEG
        commanded_degrees = abs(diff) if final_alignment else TURN_SEGMENT_DEG
        if final_alignment and commanded_degrees < 10.0:
            small_adjustments += 1
            if small_adjustments > 2:
                break
        rotate_one_segment(
            controller, direction,
            nominal_degrees=commanded_degrees if final_alignment else None,
        )
        if motion_model is not None:
            motion_model.predict_turn(math.radians(direction * commanded_degrees))
        local_yaw = (
            math.degrees(motion_model.yaw) % 360.0
            if motion_model is not None
            else (local_yaw + direction * commanded_degrees) % 360.0
        )
        if observe_callback is not None:
            observe_callback()
            if motion_model is not None:
                local_yaw = math.degrees(motion_model.yaw) % 360.0
        obs_count += 1
        if mapper is not None and mapper.blind_frames >= MAX_BLIND_FRAMES:
            break
    return local_yaw, obs_count


def turn_toward(controller, move_name, local_yaw, motion_model=None,
                observe_callback=None, mapper=None):
    """Turn in <=30-degree increments toward a cardinal direction."""
    return turn_to_yaw(
        controller, float(MOVE_TO_YAW[move_name]), local_yaw,
        motion_model=motion_model, observe_callback=observe_callback,
        mapper=mapper,
    )


def execute_move(controller, move_name, grid, log_odds, rob_rc, exit_rc, local_yaw):
    # caller has already turned to face `move_name`
    rows, cols = grid.shape
    dr, dc = CARDINAL_MOVES[move_name]
    nr, nc = rob_rc[0] + dr, rob_rc[1] + dc
    if not (0 <= nr < rows and 0 <= nc < cols):
        return False, rob_rc, local_yaw
    with timed("capture"):
        event = controller.step(action="MoveAhead")
    if event.metadata["lastActionSuccess"]:
        grid[rob_rc] = FREE_CELL
        log_odds[rob_rc] = VISIT_LOCK
        return True, (nr, nc), local_yaw
    # Two-bump BUMP_LOCK: 1st bump soft-blocks (< L_STRICT) so normal A* detours while
    # strict=True can retry shoulder-clipped 1-cell doorways; 2nd bump permanently locks.
    if log_odds[nr, nc] < L_OCC:
        log_odds[nr, nc] = L_STRICT - 0.10
    else:
        log_odds[nr, nc] = BUMP_LOCK
    grid[nr, nc] = BLOCKED_CELL
    return False, (nr, nc), local_yaw


def step_final_approach(controller, mapper, vo, pose, grid, log_odds, visited_free,
                        rob_rc, exit_rc, local_yaw, bump_retry=0):
    """Continuous bearing + variable-magnitude MoveAhead for 0.09 m < dist <= 0.38 m.

    Attempt 0 takes a direct step of size min(dist, GRID_SIZE); a single retry after a bump
    falls back to min(0.10, dist) without corner-wall grinding.
    """
    gx, gz = goal_xy(exit_rc)
    dx, dz = gx - pose.x, gz - pose.z
    dist = math.hypot(dx, dz)
    if dist <= GOAL_STOP_TOL_M:
        return True, True, rob_rc, local_yaw, 0.0, 0, 0, None, None

    target_yaw = math.degrees(math.atan2(dx, dz)) % 360.0
    step_mag = float(np.clip(dist if bump_retry == 0 else min(0.10, dist), 0.05, GRID_SIZE))

    frames = rotations = 0
    last_rgb = last_disp = None

    diff = (target_yaw - local_yaw + 180.0) % 360.0 - 180.0
    if abs(diff) > YAW_ALIGN_TOL_DEG:
        turn_state = {"rgb": None, "disp": None, "rob_rc": rob_rc}

        def _after_turn():
            rgb_now, disp_now, rc_now, _vo, _fused = integrate_stereo_observation(
                controller, mapper, vo, pose, grid, log_odds,
                visited_free, turn_state["rob_rc"], exit_rc,
            )
            turn_state.update(rgb=rgb_now, disp=disp_now, rob_rc=rc_now)

        local_yaw, n_turn = turn_to_yaw(
            controller, target_yaw, local_yaw, pose, _after_turn, mapper=mapper
        )
        rob_rc = turn_state["rob_rc"]
        last_rgb, last_disp = turn_state["rgb"], turn_state["disp"]
        frames += n_turn
        rotations += n_turn
        if mapper.blind_frames >= MAX_BLIND_FRAMES:
            return False, False, rob_rc, local_yaw, 0.0, frames, rotations, last_rgb, last_disp

    with timed("capture"):
        event = controller.step(action="MoveAhead", moveMagnitude=step_mag)
    moved = bool(event.metadata.get("lastActionSuccess", False))
    if moved:
        visited_free.add(rob_rc)
        pose.predict_move(step_mag)
    last_rgb, last_disp, rob_rc, _vo, _fused = integrate_stereo_observation(
        controller, mapper, vo, pose, grid, log_odds, visited_free, rob_rc, exit_rc
    )
    local_yaw = math.degrees(pose.yaw) % 360.0
    frames += 1
    reached = at_estimated_goal(pose, exit_rc)
    return moved, reached, rob_rc, local_yaw, (step_mag if moved else 0.0), frames, rotations, last_rgb, last_disp


# EVALUATION (ground truth; evaluation + visualisation only, never seen by the navigator)

def _to_local(spawn, x, z):
    sx, sz, yaw = spawn
    dx, dz = x - sx, z - sz
    return dx * math.cos(yaw) - dz * math.sin(yaw), dx * math.sin(yaw) + dz * math.cos(yaw)


def capture_gt(controller):
    # gt_free[r, c]: robot centre can stand there (AI2-THOR reachable positions). Call right after spawn.
    # These are configuration-space (C-space) cells: positions of the robot's reference point (its
    # center) where it does not collide, i.e. obstacles effectively inflated by the robot's radius.
    ag = controller.last_event.metadata["agent"]
    spawn = (ag["position"]["x"], ag["position"]["z"], math.radians(ag["rotation"]["y"]))
    reach = controller.step(action="GetReachablePositions").metadata["actionReturn"] or []
    n = 2 * HALF_GRID_CELLS + 1
    free = np.zeros((n, n), bool)
    for p in reach:
        lx, lz = _to_local(spawn, p["x"], p["z"])
        r, c = round(HALF_GRID_CELLS - lz / GRID_SIZE), round(HALF_GRID_CELLS + lx / GRID_SIZE)
        if 0 <= r < n and 0 <= c < n:
            free[r, c] = True
    return dict(spawn=spawn, gt_free=free)


def _eval_masks(grid):
    free_p = np.isin(grid, (FREE_CELL, ROBOT_LOCATION, EXIT_LOCATION))
    blk = grid == BLOCKED_CELL
    return free_p, blk, blk, free_p | blk


# categories of the error map
E_UNK, E_UNK_REACH, E_TRUE_FREE, E_TRUE_BLK, E_FALSE_FREE, E_PHANTOM = range(6)


def error_map(grid, gt_free):
    free_p, blk, blk_cs, known = _eval_masks(grid)
    pred_blk, pred_free = blk_cs & known, known & ~(blk_cs & known)
    e = np.full(grid.shape, E_UNK, int)
    e[~known & gt_free] = E_UNK_REACH
    e[pred_free & gt_free] = E_TRUE_FREE
    e[pred_blk & ~gt_free] = E_TRUE_BLK
    e[pred_free & ~gt_free] = E_FALSE_FREE      # believes free, robot cannot stand there -> collision
    e[pred_blk & gt_free] = E_PHANTOM           # believes blocked, reachable -> detour / dead end
    return e


def grid_quality(grid, gt_free):
    """Only cells the method labelled are scored (UNKNOWN is not penalised); coverage is reported separately."""
    e = error_map(grid, gt_free)
    tp, fp = int((e == E_TRUE_BLK).sum()), int((e == E_PHANTOM).sum())
    fn, tn = int((e == E_FALSE_FREE).sum()), int((e == E_TRUE_FREE).sum())
    div = lambda a, b: a / b if b else float("nan")
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    free_p = _eval_masks(grid)[0]
    return dict(blocked_precision=prec, blocked_recall=rec, blocked_f1=div(2 * prec * rec, prec + rec),
                false_free_rate=div(fn, fn + tn),     # of predicted-FREE cells, share the robot cannot stand on
                phantom_rate=div(fp, tp + fp),        # = 1 - precision
                coverage=float((free_p & gt_free).sum() / max(int(gt_free.sum()), 1)))


def bfs_cells(free, start, goal):
    # shortest 4-connected path in cells on the GT free mask (same action space as the robot),
    # used as the optimal path length for SPL
    if not (free[start] and free[goal]):
        return None
    dist, q = {start: 0}, deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            return dist[cur]
        for dr, dc in CARDINAL_MOVES.values():
            nb = (cur[0] + dr, cur[1] + dc)
            if 0 <= nb[0] < free.shape[0] and 0 <= nb[1] < free.shape[1] and free[nb] and nb not in dist:
                dist[nb] = dist[cur] + 1
                q.append(nb)
    return None


def score_episode(controller, gt, grid, exit_rc, moves_ok, collisions, rotations, frames, steps,
                  path_m=None):
    pos = controller.last_event.metadata["agent"]["position"]
    lx, lz = _to_local(gt["spawn"], pos["x"], pos["z"])
    goal_x, goal_z = goal_xy(exit_rc)
    success = math.hypot(lx - goal_x, lz - goal_z) <= ROBOT_RADIUS_M   # GT pose, not the estimated pose
    L = float(path_m) if path_m is not None else moves_ok * GRID_SIZE
    cells = bfs_cells(gt["gt_free"], (HALF_GRID_CELLS, HALF_GRID_CELLS), exit_rc)
    L_star = None if cells is None else cells * GRID_SIZE
    spl = float(success) * L_star / max(L, L_star) if L_star else None
    out = dict(success=success, path_m=L, optimal_m=L_star, spl=spl, collisions=collisions, rotations=rotations,
               nav_steps=steps, frames=frames, **grid_quality(grid, gt["gt_free"]))
    for stage in ("disparity", "mapping", "vo", "planning"):
        if TIMES[stage]:
            out[f"{stage}_ms_per_call"] = 1e3 * float(np.mean(TIMES[stage]))
    out["perception_ms_per_frame"] = 1e3 * (sum(TIMES["disparity"]) + sum(TIMES["mapping"])) / max(frames, 1)
    return out


# LIVE PLOT: occupancy grid, grid vs ground truth, left camera, disparity, GT overview

class LiveStereoPlotter:
    def __init__(self, grid, work_w, work_h, gt_free, goal, max_disp=NUM_DISP,
                 disp_title="SGBM disparity (black = rejected)"):
        plt.ion()
        self.gt_free = gt_free
        self.max_disp = max_disp
        self.disp_title = disp_title
        # Search from the goal once to find the next step for each cell on the overview.
        self.gt_next_step = {goal: None} if gt_free[goal] else {}
        queue = deque(self.gt_next_step)
        rows, cols = gt_free.shape
        while queue:
            row, col = queue.popleft()
            for dr, dc in CARDINAL_MOVES.values():
                r, c = row + dr, col + dc
                neighbor = (r, c)
                if 0 <= r < rows and 0 <= c < cols and gt_free[neighbor] and neighbor not in self.gt_next_step:
                    self.gt_next_step[neighbor] = (row, col)
                    queue.append(neighbor)

        # Give the two map panels the full top row within the 1300 x 850 window.
        self.fig, axes = plt.subplot_mosaic(
            [["grid", "grid", "grid", "errors", "errors", "errors"],
             ["rgb", "rgb", "disparity", "disparity", "ground_truth", "ground_truth"]],
            height_ratios=(2, 1), figsize=(13, 8.5), dpi=100,
        )
        self.ax_grid, self.ax_err, self.ax_gt = axes["grid"], axes["errors"], axes["ground_truth"]
        self.ax_rgb, self.ax_disp = axes["rgb"], axes["disparity"]
        self.ax_err.sharex(self.ax_grid)
        self.ax_err.sharey(self.ax_grid)

        self.cmap = ListedColormap(["#2b83ba", "#fdae61", "#ffffff", "#2c3e50", "#bdc3c7"])   # robot, exit, free, blocked, unknown
        self.im_grid = self.ax_grid.imshow(grid, cmap=self.cmap, vmin=-2.5, vmax=2.5, interpolation="nearest")
        self.path_line, = self.ax_grid.plot([], [], color="#00a86b", linewidth=1.8, marker=".", markersize=4, label="A* planned")
        self.taken_line, = self.ax_grid.plot([], [], color="#d62728", linewidth=2.0, marker=".", markersize=4, label="Est. path")
        self.actual_taken_line, = self.ax_grid.plot(
            [], [], color="#0b927d", linewidth=1.6, linestyle="--", alpha=0.85, label="Actual path (GT)"
        )
        self.drift_line, = self.ax_grid.plot(
            [], [], color="#111111", linewidth=1.5, linestyle=":", zorder=5, label="Pose drift"
        )
        self.grid_actual_robot, = self.ax_grid.plot(
            [], [], marker="^", markersize=10, markerfacecolor="#0b927d",
            markeredgecolor="white", linestyle="none", zorder=6, label="Actual pose (GT)"
        )
        self.grid_est_robot, = self.ax_grid.plot(
            [], [], marker="^", markersize=8, markerfacecolor="#e67e22",
            markeredgecolor="white", linestyle="none", zorder=7, label="Est. pose"
        )

        grid_key = [Patch(facecolor=color, edgecolor="#8d99a3", label=label)
                    for color, label in zip(self.cmap.colors, ("Est. cell", "Goal", "Free", "Blocked", "Unknown"))]
        self.ax_grid.legend(
            handles=[
                *grid_key, self.path_line, self.taken_line, self.actual_taken_line,
                self.grid_est_robot, self.grid_actual_robot, self.drift_line,
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4,
            fontsize=7.5, columnspacing=0.9, handletextpad=0.4,
        )

        self.err_cmap = ListedColormap(["#d9d9d9", "#c6dbef", "#b8e6b8", "#2c3e50", "#e41a1c", "#ff9f1c"])
        self.im_err = self.ax_err.imshow(np.zeros(grid.shape, int), cmap=self.err_cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
        self.ax_err.legend(
            handles=[Patch(color=c, label=l) for c, l in zip(
                self.err_cmap.colors,
                ["Unknown", "Reachable, unmapped", "Correct free", "Correct blocked",
                 "False free", "False blocked"])],
            loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8,
        )
        for ax in (self.ax_grid, self.ax_err):
            ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
            ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
            ax.grid(which="minor", color="#95a5a6", linestyle="-", linewidth=0.3)

        self.im_rgb = self.ax_rgb.imshow(np.zeros((work_h, work_w, 3), dtype=np.uint8))
        self.ax_rgb.axis("off")
        self.ax_rgb.set_title("Left stereo camera (RGB)")
        self.im_disp = self.ax_disp.imshow(np.zeros((work_h, work_w), dtype=np.float32), cmap="plasma", vmin=0, vmax=self.max_disp)
        self.ax_disp.axis("off")
        self.ax_disp.set_title(self.disp_title)

        # Draw the reachable map, route line, and robot and goal markers in the overview.
        gt_cmap = ListedColormap(["#344256", "#f3f5f8"])
        self.ax_gt.imshow(self.gt_free, cmap=gt_cmap, vmin=0, vmax=1, interpolation="nearest")
        self.gt_path, = self.ax_gt.plot([], [], color="#3b63ed", linewidth=2.5, label="Shortest route")
        self.gt_actual_robot, = self.ax_gt.plot([], [], marker="^", markersize=10, markerfacecolor="#0b927d",
                                                markeredgecolor="white", linestyle="none", label="Actual robot (GT)")
        self.gt_est_robot, = self.ax_gt.plot([], [], marker="D", markersize=7, markerfacecolor="#e67e22",
                                             markeredgecolor="white", linestyle="none", label="Estimated robot")
        self.ax_gt.plot(goal[1], goal[0], marker="*", color="#ffb441", markeredgecolor="#344256",
                        markersize=11, linestyle="none", label="Goal")
        self.ax_gt.set(xticks=[], yticks=[])
        self.ax_gt.set_title("Ground truth\n ", fontsize=10)
        self.ax_gt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, fontsize=8)
        # Keep the overview focused on the reachable area, including spawn and goal.
        rows, cols = np.nonzero(self.gt_free)
        rows = [*rows, HALF_GRID_CELLS, goal[0]]
        cols = [*cols, HALF_GRID_CELLS, goal[1]]
        self.ax_gt.set(xlim=(min(cols) - 2, max(cols) + 2), ylim=(max(rows) + 2, min(rows) - 2))
        # Fix both map views at startup, leaving a stereo-range margin around the room.
        padding = math.ceil(MAX_RANGE / GRID_SIZE) + 0.5
        self.ax_grid.set(xlim=(max(-0.5, min(cols) - padding), min(grid.shape[1] - 0.5, max(cols) + padding)),
                         ylim=(min(grid.shape[0] - 0.5, max(rows) + padding), max(-0.5, min(rows) - padding)))
        # Reserve space for both lines of the live map titles before laying out the figure.
        self.ax_grid.set_title("Occupancy grid · Collisions: 0\n ", fontsize=10)
        self.ax_err.set_title("Grid vs ground truth (robot-radius C-space)\n ", fontsize=10)
        plt.tight_layout()

    def update(self, grid, path, rgb_frame, disp_frame, step_idx, status, taken_path=(), extra="",
               *, rob_rc, local_yaw, collisions, actual_robot_rc=None,
               est_pose_rc=None, actual_yaw=None, actual_taken_path=()):
        self.im_grid.set_data(grid)
        self.path_line.set_data([p[1] for p in path], [p[0] for p in path])
        self.taken_line.set_data([p[1] for p in taken_path], [p[0] for p in taken_path])
        self.actual_taken_line.set_data(
            [p[1] for p in actual_taken_path], [p[0] for p in actual_taken_path]
        )
        # Show the same running collision count that the episode reports.
        self.ax_grid.set_title(f"Occupancy grid (step {step_idx}) · Collisions: {collisions}\n{status}", fontsize=10)
        if self.gt_free is not None:
            self.im_err.set_data(error_map(grid, self.gt_free))
            q = grid_quality(grid, self.gt_free)
            self.ax_err.set_title(f"Grid vs ground truth (robot-radius C-space)\nprec={q['blocked_precision']:.2f}  "
                                  f"false-free={q['false_free_rate']:.2f}  coverage={q['coverage']:.2f}", fontsize=10)

        est_row, est_col = est_pose_rc if est_pose_rc is not None else rob_rc
        self.grid_est_robot.set_data([est_col], [est_row])
        self.grid_est_robot.set_marker((3, 0, -local_yaw))
        self.gt_est_robot.set_data([est_col], [est_row])
        self.gt_est_robot.set_marker((3, 0, -local_yaw))

        if actual_robot_rc is not None:
            actual_row, actual_col = actual_robot_rc
            actual_marker = (3, 0, -actual_yaw) if actual_yaw is not None else "^"
            self.grid_actual_robot.set_data([actual_col], [actual_row])
            self.grid_actual_robot.set_marker(actual_marker)
            self.drift_line.set_data([est_col, actual_col], [est_row, actual_row])
            self.gt_actual_robot.set_data([actual_col], [actual_row])
            self.gt_actual_robot.set_marker(actual_marker)

            # Follow the stored steps to draw the remaining route from the actual (GT) cell.
            actual_cell = (int(round(actual_row)), int(round(actual_col)))
            route, cell = [], actual_cell
            while cell in self.gt_next_step:
                route.append(cell)
                cell = self.gt_next_step[cell]
            self.gt_path.set_data([c for r, c in route], [r for r, c in route])
            remaining = f"{(len(route) - 1) * GRID_SIZE:.2f} m actual remaining" if route else "actual pose cell unreachable"
            pose_error = math.hypot((actual_row - est_row) * GRID_SIZE, (actual_col - est_col) * GRID_SIZE)
            self.ax_gt.set_title(f"Reachability + pose diagnostics\n{remaining} · est. error={pose_error:.2f} m", fontsize=10)
        else:
            self.grid_actual_robot.set_data([], [])
            self.drift_line.set_data([], [])
            self.gt_actual_robot.set_data([], [])
            self.gt_path.set_data([], [])
            self.ax_gt.set_title("Reachability + pose diagnostics\nactual pose unavailable", fontsize=10)

        if rgb_frame is not None:
            self.im_rgb.set_data(rgb_frame)
        if disp_frame is not None:
            self.im_disp.set_data(np.clip(disp_frame, 0, self.max_disp))
        if extra:
            self.ax_disp.set_title(f"{self.disp_title}\n{extra}", fontsize=9)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        # Process GUI events without raising the plot window on each update.
        self.fig.canvas.start_event_loop(0.05)

    def save(self, path="occupancy_final.png"):
        self.fig.savefig(path, dpi=140)
        print(f"[plot] saved {path}")


class GaussianMotionModel:
    """Continuous planar pose fused from nominal odometry and stereo visual odometry.

    Pose convention: x is right, z is forward, yaw=0 faces +z and positive yaw turns right.
    - During `move`: physical yaw does not change, so VO refines only (x, z).
    - During `turn`: physical base position does not change, so VO refines only yaw.
    """
    def __init__(self, sigma_translation=MOVE_NOISE_SIGMA_M,
                 sigma_rotation_deg=TURN_NOISE_SIGMA_DEG, seed=7,
                 vo_translation_gain=0.20, vo_rotation_gain=0.92):
        self.rng = np.random.default_rng(seed)
        self.sigma_translation = float(sigma_translation)
        self.sigma_rotation = math.radians(float(sigma_rotation_deg))
        self.x, self.z, self.yaw = 0.0, 0.0, 0.0
        self.vo_translation_gain = float(vo_translation_gain)
        self.vo_rotation_gain = float(vo_rotation_gain)
        self._prior = None
        self._predicted = None
        self._pending_kind = None
        self.vo_fused = 0
        self.vo_rejected = 0
        self.loop_closures = 0

    @property
    def has_pending_prediction(self):
        return self._prior is not None and self._predicted is not None

    def predict_move(self, distance=GRID_SIZE):
        self._prior = (self.x, self.z, self.yaw)
        self._pending_kind = "move"
        d = float(distance)
        self.x += d * math.sin(self.yaw)
        self.z += d * math.cos(self.yaw)
        self._predicted = (self.x, self.z, self.yaw)

    def predict_turn(self, radians, add_noise=False):
        self._prior = (self.x, self.z, self.yaw)
        self._pending_kind = "turn"
        delta = float(radians)
        if add_noise:
            delta += self.rng.normal(0.0, self.sigma_rotation)
        self.yaw = (self.yaw + delta) % (2.0 * math.pi)
        self._predicted = (self.x, self.z, self.yaw)

    @staticmethod
    def _vo_to_body_motion(result, camera_pitch_deg):
        R_cv = np.asarray(result["rotation"], dtype=np.float64).reshape(3, 3)
        t_cv = np.asarray(result["translation"], dtype=np.float64).reshape(3)
        R_inv_cv = R_cv.T
        t_move_cv = -R_inv_cv @ t_cv
        cv_to_y_up = np.diag([1.0, -1.0, 1.0])
        R_move_cam = cv_to_y_up @ R_inv_cv @ cv_to_y_up
        t_move_cam = cv_to_y_up @ t_move_cv

        pitch = math.radians(float(camera_pitch_deg))
        c, sn = math.cos(pitch), math.sin(pitch)
        cam_to_body = np.array([[1.0, 0.0, 0.0],
                                [0.0, c, -sn],
                                [0.0, sn, c]], dtype=np.float64)
        R_move_body = cam_to_body @ R_move_cam @ cam_to_body.T
        t_move_body = cam_to_body @ t_move_cam
        vo_dx = float(t_move_body[0])
        vo_dy = float(t_move_body[1])
        vo_dz = float(t_move_body[2])
        vo_dyaw = math.atan2(float(R_move_body[0, 2]), float(R_move_body[2, 2]))
        return vo_dx, vo_dy, vo_dz, vo_dyaw

    def fuse_vo(self, result, camera_pitch_deg=0.0, cam_fwd_off=0.0):
        if not self.has_pending_prediction:
            return False
        prior = self._prior
        pred = self._predicted
        kind = self._pending_kind
        if result is None:
            self.vo_rejected += 1
            self.clear_prediction()
            return False

        mode = result.get("mode", "pnp")
        min_inliers = 12 if mode == "pure_rotation" else 15
        inliers = int(result.get("inliers", 0))
        inlier_ratio = float(result.get("inlier_ratio", 0.0))
        reproj = float(result.get("reprojection_error", float("inf")))
        if inliers < min_inliers or inlier_ratio < 0.30 or reproj > 3.5:
            self.vo_rejected += 1
            self.clear_prediction()
            return False

        vo_dx, vo_dy, vo_dz, vo_dyaw = self._vo_to_body_motion(result, camera_pitch_deg)

        px, pz, prior_yaw = prior
        pred_x, pred_z, pred_yaw = pred
        wx = vo_dx * math.cos(prior_yaw) + vo_dz * math.sin(prior_yaw)
        wz = -vo_dx * math.sin(prior_yaw) + vo_dz * math.cos(prior_yaw)
        odom_dx, odom_dz = pred_x - px, pred_z - pz
        odom_dyaw = (pred_yaw - prior_yaw + math.pi) % (2.0 * math.pi) - math.pi
        yaw_innovation = (vo_dyaw - odom_dyaw + math.pi) % (2.0 * math.pi) - math.pi
        trans_innovation = math.hypot(wx - odom_dx, wz - odom_dz)

        if abs(yaw_innovation) > math.radians(VO_MAX_ROTATION_INNOVATION_DEG):
            self.vo_rejected += 1
            self.clear_prediction()
            return False

        if mode != "pure_rotation":
            if kind == "turn":
                # Account for rigid lever-arm arc of camera mounted cam_fwd_off ahead of base
                exp_dx = float(cam_fwd_off) * math.sin(odom_dyaw)
                exp_dz = float(cam_fwd_off) * (math.cos(odom_dyaw) - 1.0)
                turn_trans_err = math.hypot(vo_dx - exp_dx, vo_dz - exp_dz)
                if turn_trans_err > VO_MAX_TURN_TRANSLATION_M or abs(vo_dy) > VO_MAX_VERTICAL_MOTION_M:
                    self.vo_rejected += 1
                    self.clear_prediction()
                    return False
            else:
                if trans_innovation > VO_MAX_TRANSLATION_INNOVATION_M or abs(vo_dy) > VO_MAX_VERTICAL_MOTION_M:
                    self.vo_rejected += 1
                    self.clear_prediction()
                    return False

        quality = float(np.clip((inlier_ratio - 0.25) / 0.55, 0.0, 1.0))
        alpha_t = self.vo_translation_gain * (0.55 + 0.45 * quality)
        alpha_r = self.vo_rotation_gain * (0.75 + 0.25 * quality)

        if kind == "turn":
            self.x, self.z = px, pz
            self.yaw = (prior_yaw + odom_dyaw + alpha_r * yaw_innovation) % (2.0 * math.pi)
        else:
            # MoveAhead does not rotate the robot; keep yaw immune to SGBM-PnP rotation noise.
            self.x = px + odom_dx + alpha_t * (wx - odom_dx)
            self.z = pz + odom_dz + alpha_t * (wz - odom_dz)
            self.yaw = prior_yaw
        self.vo_fused += 1
        self.clear_prediction()
        return True

    def fuse_loop_yaw(self, result, ref_yaw_rad, camera_pitch_deg=0.0, max_correction_deg=25.0):
        """Close a 360-degree in-place panorama loop by matching directly to the scan's start frame."""
        if result is None:
            return False
        mode = result.get("mode", "pnp")
        min_inliers = 12 if mode == "pure_rotation" else 15
        if (int(result.get("inliers", 0)) < min_inliers or
                float(result.get("inlier_ratio", 0.0)) < 0.30 or
                float(result.get("reprojection_error", float("inf"))) > 3.5):
            return False
        _dx, _dy, _dz, loop_dyaw = self._vo_to_body_motion(result, camera_pitch_deg)
        target_yaw = (float(ref_yaw_rad) + loop_dyaw) % (2.0 * math.pi)
        correction = (target_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        if abs(correction) > math.radians(max_correction_deg):
            return False
        self.yaw = target_yaw
        self.loop_closures += 1
        return True

    def clear_prediction(self):
        self._prior = None
        self._predicted = None
        self._pending_kind = None


def pose_to_grid(pose, grid_shape, clamp=False):
    """Quantize continuous spawn-relative metres to the discrete A* occupancy grid."""
    row = int(round(HALF_GRID_CELLS - pose.z / GRID_SIZE))
    col = int(round(HALF_GRID_CELLS + pose.x / GRID_SIZE))
    if clamp:
        row = int(np.clip(row, 0, grid_shape[0] - 1))
        col = int(np.clip(col, 0, grid_shape[1] - 1))
        return row, col
    if not (0 <= row < grid_shape[0] and 0 <= col < grid_shape[1]):
        raise RuntimeError(
            f"Estimated pose ({pose.x:.2f}, {pose.z:.2f}) m left the occupancy-map bounds; "
            "increase HALF_GRID_CELLS or inspect VO drift."
        )
    return row, col


def pose_to_grid_continuous(pose):
    """Continuous spawn-relative grid coordinates for diagnostic plotting."""
    return (HALF_GRID_CELLS - pose.z / GRID_SIZE, HALF_GRID_CELLS + pose.x / GRID_SIZE)


def actual_pose_to_grid(controller, gt, grid_shape):
    """Continuous ground-truth map coordinates for diagnostics only; never navigation."""
    pos = controller.last_event.metadata["agent"]["position"]
    lx, lz = _to_local(gt["spawn"], float(pos["x"]), float(pos["z"]))
    row = HALF_GRID_CELLS - lz / GRID_SIZE
    col = HALF_GRID_CELLS + lx / GRID_SIZE
    if -0.5 <= row < grid_shape[0] - 0.5 and -0.5 <= col < grid_shape[1] - 0.5:
        return float(row), float(col)
    return None


def actual_yaw_local(controller, gt):
    """Ground-truth yaw relative to spawn (degrees); visualization/diagnostics only."""
    ag_yaw = float(controller.last_event.metadata["agent"]["rotation"]["y"])
    return (ag_yaw - math.degrees(gt["spawn"][2])) % 360.0


class StereoFeatureVO:
    """ORB VO: 3D-2D PnP/RANSAC with 3x3 disparity fallback and far-ray Kabsch for turns/loop closure."""
    def __init__(self, mapper):
        self.mapper = mapper
        # Higher feature budget + lower FAST threshold preserves yaw lock on low-contrast walls
        self.orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8, fastThreshold=6)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.rng = np.random.default_rng(0)
        self.prev_kp = None
        self.prev_desc = None
        self.prev_points3d = None
        self.K = np.array([[mapper.fx, 0.0, mapper.cx],
                           [0.0, mapper.fy, mapper.cy],
                           [0.0, 0.0, 1.0]], dtype=np.float64)

    def snapshot(self):
        if self.prev_kp is None or self.prev_desc is None:
            return None
        return (self.prev_kp, self.prev_desc, self.prev_points3d)

    def _feature_points_3d(self, keypoints, disparity):
        points = [None] * len(keypoints)
        if disparity is None or len(keypoints) == 0:
            return points
        h, w = disparity.shape[:2]
        uv = np.asarray([kp.pt for kp in keypoints], dtype=np.float64)
        u_px = np.rint(uv[:, 0]).astype(int)
        v_px = np.rint(uv[:, 1]).astype(int)
        inside = (u_px >= 0) & (u_px < w) & (v_px >= 0) & (v_px < h)
        ids = np.flatnonzero(inside)
        if ids.size == 0:
            return points

        d = disparity[v_px[ids], u_px[ids]].astype(np.float64)
        valid = np.isfinite(d) & (d >= self.mapper.d_lo) & (d <= self.mapper.d_hi) & (d > 0.0)

        # ORB corners sit on edges where SGBM often drops single pixels; fall back to 3x3 patch median
        missing = np.flatnonzero(~valid)
        if missing.size > 0:
            m_ids = ids[missing]
            mu, mv = u_px[m_ids], v_px[m_ids]
            interior = (mu >= 1) & (mu < w - 1) & (mv >= 1) & (mv < h - 1)
            if np.any(interior):
                sub_pos = missing[interior]
                su, sv = mu[interior], mv[interior]
                patch = np.stack([
                    disparity[sv + dv, su + du]
                    for dv in (-1, 0, 1) for du in (-1, 0, 1)
                ], axis=1).astype(np.float64)
                p_ok = (
                    np.isfinite(patch)
                    & (patch >= self.mapper.d_lo)
                    & (patch <= self.mapper.d_hi)
                    & (patch > 0.0)
                )
                has_any = p_ok.any(axis=1)
                if np.any(has_any):
                    vals = np.where(p_ok[has_any], patch[has_any], np.nan)
                    fill_pos = sub_pos[has_any]
                    d[fill_pos] = np.nanmedian(vals, axis=1)
                    valid[fill_pos] = True

        ids, d = ids[valid], d[valid]
        if ids.size == 0:
            return points
        z = self.mapper.fb / d
        x = (uv[ids, 0] - self.mapper.cx) * z / self.mapper.fx
        y_up = -(uv[ids, 1] - self.mapper.cy) * z / self.mapper.fy
        for idx, point in zip(ids, np.column_stack((x, y_up, z))):
            points[int(idx)] = point.astype(np.float64)
        return points

    def _to_unit_rays(self, pts):
        x = (pts[:, 0] - self.mapper.cx) / self.mapper.fx
        y = (pts[:, 1] - self.mapper.cy) / self.mapper.fy
        rays = np.column_stack((x, y, np.ones(len(pts), dtype=np.float64)))
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    @staticmethod
    def _kabsch(P, Q):
        """Solve R in SO(3) minimizing sum ||q_i - R p_i||^2."""
        U, _, Vt = np.linalg.svd(Q.T @ P)
        det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
        return U @ np.diag([1.0, 1.0, det_sign]) @ Vt

    def _estimate_pure_rotation(self, pts1, pts2):
        n = len(pts1)
        if n < 12:
            return None
        P = self._to_unit_rays(pts1)
        Q = self._to_unit_rays(pts2)
        cos_tol = math.cos(math.radians(0.8))  # ~3.3 px at fx=240

        best_inl = None
        best_count = 0
        for _ in range(150):
            i, j = self.rng.choice(n, 2, replace=False)
            if abs(float(P[i] @ P[j])) > 0.995:
                continue
            R = self._kabsch(P[[i, j]], Q[[i, j]])
            pred = P @ R.T
            inl = np.einsum("ij,ij->i", pred, Q) >= cos_tol
            cnt = int(inl.sum())
            if cnt > best_count:
                best_count = cnt
                best_inl = inl

        if best_inl is None or best_count < 12:
            return None

        R = self._kabsch(P[best_inl], Q[best_inl])
        pred_all = P @ R.T
        inl = (pred_all[:, 2] > 1e-3) & (np.einsum("ij,ij->i", pred_all, Q) >= cos_tol)
        idx = np.flatnonzero(inl)
        if idx.size < 12:
            return None

        pred = pred_all[idx]
        u_hat = self.mapper.fx * (pred[:, 0] / pred[:, 2]) + self.mapper.cx
        v_hat = self.mapper.fy * (pred[:, 1] / pred[:, 2]) + self.mapper.cy
        reproj = float(np.median(np.hypot(u_hat - pts2[idx, 0], v_hat - pts2[idx, 1])))
        inlier_ratio = float(idx.size / max(n, 1))
        if reproj > 3.5 or inlier_ratio < 0.30:
            return None
        return {
            "rotation": R,
            "translation": np.zeros(3, dtype=np.float64),
            "inliers": int(idx.size),
            "inlier_ratio": inlier_ratio,
            "reprojection_error": reproj,
            "mode": "pure_rotation",
        }

    def _estimate_between(self, kp1, desc1, pts3d1, kp2, desc2, pure_rotation=False):
        if desc1 is None or desc2 is None or kp1 is None or kp2 is None:
            return None
        if len(desc1) < 2 or len(desc2) < 2:
            return None

        raw = self.matcher.knnMatch(desc1, desc2, k=2)
        good = []
        used_train = set()
        for pair in raw:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance and m.trainIdx not in used_train:
                good.append(m)
                used_train.add(m.trainIdx)

        # 1) Try 3D-2D PnP first (solves camera lever-arm offset explicitly during turns).
        obj_y_up, image_points = [], []
        if pts3d1 is not None:
            for match in good:
                point = pts3d1[match.queryIdx]
                if point is not None:
                    obj_y_up.append(point)
                    image_points.append(kp2[match.trainIdx].pt)

        if len(obj_y_up) >= 20:
            obj_y_up = np.asarray(obj_y_up, dtype=np.float64)
            obj_cv = obj_y_up.copy()
            obj_cv[:, 1] *= -1.0
            img = np.asarray(image_points, dtype=np.float64)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_cv, img, self.K, None, iterationsCount=180, reprojectionError=2.0,
                confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
            )
            if ok and inliers is not None and len(inliers) >= 15:
                idx = inliers.reshape(-1)
                try:
                    ok_ref, rvec_ref, tvec_ref = cv2.solvePnP(
                        obj_cv[idx], img[idx], self.K, None, rvec.copy(), tvec.copy(), True,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ok_ref and np.all(np.isfinite(rvec_ref)) and np.all(np.isfinite(tvec_ref)):
                        rvec, tvec = rvec_ref, tvec_ref
                except cv2.error:
                    pass
                if np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec)):
                    projected, _ = cv2.projectPoints(obj_cv[idx], rvec, tvec, self.K, None)
                    errors = np.linalg.norm(projected.reshape(-1, 2) - img[idx], axis=1)
                    reproj = float(np.median(errors)) if errors.size else float("inf")
                    inlier_ratio = float(len(idx) / max(len(obj_cv), 1))
                    if reproj <= 3.5 and inlier_ratio >= 0.30:
                        R, _ = cv2.Rodrigues(rvec)
                        return {
                            "rotation": R,
                            "translation": tvec.reshape(3),
                            "inliers": int(len(idx)),
                            "inlier_ratio": inlier_ratio,
                            "reprojection_error": reproj,
                            "mode": "pnp",
                        }

        # 2) For turns without enough 3D matches, use depth-free Kabsch ONLY on far features
        # (z >= 1.8 m or beyond MAX_RANGE) so close-wall lever-arm parallax cannot bias yaw.
        if pure_rotation and len(good) >= 12:
            far_matches = [
                m for m in good
                if pts3d1 is None or pts3d1[m.queryIdx] is None or pts3d1[m.queryIdx][2] >= 1.8
            ]
            if len(far_matches) >= 12:
                pts1 = np.asarray([kp1[m.queryIdx].pt for m in far_matches], dtype=np.float64)
                pts2 = np.asarray([kp2[m.trainIdx].pt for m in far_matches], dtype=np.float64)
                return self._estimate_pure_rotation(pts1, pts2)

        return None

    def match_snapshot(self, ref_snapshot, pure_rotation=True):
        """Estimate transform from a saved reference snapshot to the most recent frame."""
        if ref_snapshot is None or self.prev_kp is None or self.prev_desc is None:
            return None
        kp1, desc1, pts3d1 = ref_snapshot
        return self._estimate_between(
            kp1, desc1, pts3d1, self.prev_kp, self.prev_desc, pure_rotation=pure_rotation
        )

    def update(self, rgb, disparity, pure_rotation=False):
        """Return a prior-to-current camera transform, or None when quality is insufficient."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if USE_CLAHE:
            gray = self.mapper.clahe.apply(gray)
        keypoints, desc = self.orb.detectAndCompute(gray, None)
        points3d = self._feature_points_3d(keypoints, disparity)

        result = self._estimate_between(
            self.prev_kp, self.prev_desc, self.prev_points3d,
            keypoints, desc, pure_rotation=pure_rotation,
        )

        self.prev_kp = keypoints
        self.prev_desc = desc
        self.prev_points3d = points3d
        return result


def integrate_stereo_observation(controller, mapper, vo, pose, grid, log_odds,
                                 visited_free, rob_rc, exit_rc, stereo_pair=None):
    """Single authoritative sequence: capture -> freeze check -> disparity -> watchdog -> plane -> VO -> pose -> map."""
    if mapper.cam_fwd_off is None:
        mapper.cam_fwd_off = float(getattr(controller, "_stereo_rig", {}).get("fwd_off", 0.0))

    if stereo_pair is None:
        stereo_pair = capture_stereo_pair(controller)
    rgb_left, _rgb_right = stereo_pair

    # Detect frozen Unity render textures (pixel-identical frame after a physical move/turn)
    if pose.has_pending_prediction and mapper._prev_rgb_left is not None:
        if np.array_equal(rgb_left, mapper._prev_rgb_left):
            mapper.frozen_frames += 1
            if mapper.frozen_frames >= 2:
                raise TimeoutError("Stereo camera frames frozen across physical motion")
        else:
            mapper.frozen_frames = 0
    mapper._prev_rgb_left = rgb_left

    disp = compute_disparity(mapper, stereo_pair)

    # Perception watchdog: recover camera in place if textured RGB yields empty disparity
    broken = stereo_is_broken(mapper, rgb_left, disp)
    if broken:
        rig = getattr(controller, "_stereo_rig", None)
        horizon = rig["horizon"] if rig is not None else LOOK_DOWN_DEG
        print("[watchdog] Textured RGB produced empty disparity; resetting camera in place and retrying.")
        recover_sim_camera(controller, horizon)
        stereo_pair = capture_stereo_pair(controller)
        rgb_left, _rgb_right = stereo_pair
        mapper._prev_rgb_left = rgb_left
        disp = compute_disparity(mapper, stereo_pair)
        broken = stereo_is_broken(mapper, rgb_left, disp)

    mapper.last["stereo_broken"] = broken
    mapper.blind_frames = (mapper.blind_frames + 1) if broken else 0

    if broken:
        pose.clear_prediction()
        estimated_rc = pose_to_grid(pose, grid.shape)
        threshold_grid(grid, log_odds, visited_free, estimated_rc, exit_rc)
        return rgb_left, disp, estimated_rc, None, False

    with timed("mapping"):
        extracted = mapper.extract_points_and_plane(disp)

    with timed("vo"):
        vo_result = vo.update(rgb_left, disp, pure_rotation=(pose._pending_kind == "turn"))

    pitch_deg = extracted[5] if extracted is not None else mapper.last.get("pitch_est")
    fused = False
    if pitch_deg is not None:
        fused = pose.fuse_vo(
            vo_result,
            camera_pitch_deg=float(pitch_deg),
            cam_fwd_off=float(mapper.cam_fwd_off or 0.0),
        )
    if not fused:
        pose.clear_prediction()

    estimated_rc = pose_to_grid(pose, grid.shape)
    if extracted is not None:
        mapper.update_grid_from_disparity(
            grid, log_odds, visited_free, estimated_rc, exit_rc, math.degrees(pose.yaw), disp,
            pose_xz=(pose.x, pose.z), pose_yaw_deg=math.degrees(pose.yaw),
            precomputed=extracted,
        )
    threshold_grid(grid, log_odds, visited_free, estimated_rc, exit_rc)
    return rgb_left, disp, estimated_rc, vo_result, fused


def scan_all_directions_stereo(controller, mapper, vo, pose, grid, log_odds,
                               visited_free, rob_rc, exit_rc, local_yaw,
                               frame_callback=None):
    """A full scan made of 12 observed 30-degree turns with 360-degree visual loop closure."""
    last_rgb = last_disp = None
    frames = 0
    start_yaw = local_yaw
    start_yaw_rad = pose.yaw
    start_snapshot = vo.snapshot()

    for _ in range(int(round(360.0 / TURN_SEGMENT_DEG))):
        rotate_one_segment(controller, +1)
        pose.predict_turn(math.radians(TURN_SEGMENT_DEG))
        last_rgb, last_disp, rob_rc, _vo, _fused = integrate_stereo_observation(
            controller, mapper, vo, pose, grid, log_odds, visited_free, rob_rc, exit_rc
        )
        local_yaw = math.degrees(pose.yaw) % 360.0
        frames += 1
        if frame_callback is not None:
            frame_callback(last_rgb, last_disp, rob_rc)
        if mapper.blind_frames >= MAX_BLIND_FRAMES:
            return last_rgb, last_disp, rob_rc, local_yaw, frames

    # Close the 360-degree panorama loop directly against the pre-scan frame to cancel turn drift.
    pitch_deg = mapper.last.get("pitch_est")
    if start_snapshot is not None and pitch_deg is not None:
        loop_res = vo.match_snapshot(start_snapshot, pure_rotation=True)
        if pose.fuse_loop_yaw(loop_res, start_yaw_rad, camera_pitch_deg=float(pitch_deg)):
            local_yaw = math.degrees(pose.yaw) % 360.0

    residual = (start_yaw - local_yaw + 180.0) % 360.0 - 180.0
    correction_segments = 0
    while abs(residual) > YAW_ALIGN_TOL_DEG and correction_segments < 4:
        direction = 1 if residual > 0 else -1
        correction = min(TURN_SEGMENT_DEG, abs(residual))
        rotate_one_segment(controller, direction, nominal_degrees=correction)
        pose.predict_turn(math.radians(direction * correction))
        last_rgb, last_disp, rob_rc, _vo, _fused = integrate_stereo_observation(
            controller, mapper, vo, pose, grid, log_odds, visited_free, rob_rc, exit_rc
        )
        local_yaw = math.degrees(pose.yaw) % 360.0
        residual = (start_yaw - local_yaw + 180.0) % 360.0 - 180.0
        correction_segments += 1
        frames += 1
        if frame_callback is not None:
            frame_callback(last_rgb, last_disp, rob_rc)
        if mapper.blind_frames >= MAX_BLIND_FRAMES:
            break
    return last_rgb, last_disp, rob_rc, local_yaw, frames


# MAIN iterates through finding the next best move and executing it,
# using the A* planner and the vision pipeline above
# TODO: full SLAM (VO + panorama loop closure exist; still needs map-level loop closure, etc.)

def run_episode(method: str = DEFAULT_METHOD, preset=None, repo_dir=None, device=None,
                num_iters=RAFT_ITERS, show_plot: bool = True):
    controller, occ_grid, log_odds, rob_rc, exit_rc, pitch_deg = init_environment()
    gt = capture_gt(controller)   # evaluation + diagnostic panels only
    true_cam_h = float(controller.last_event.metadata["cameraPosition"]["y"])

    initial_pair = capture_stereo_pair(controller)
    cam_fwd_off = float(getattr(controller, "_stereo_rig", {}).get("fwd_off", 0.0))
    stereo_mapper = make_mapper(
        method, initial_pair[0], pitch_deg=pitch_deg, cam_fwd_off=cam_fwd_off,
        preset=preset, repo_dir=repo_dir, device=device, num_iters=num_iters,
    )   # pitch used only if USE_RANSAC_GROUND=False
    is_deep = isinstance(stereo_mapper, DeepStereoMapper)
    method_label = (
        f"RAFT-Stereo ({stereo_mapper.preset}) + SLAM"
        if is_deep else METHODS[method]["label"]
    )
    disp_title = (
        f"RAFT-Stereo ({stereo_mapper.preset}) disparity (black = rejected)"
        if is_deep else "SGBM disparity (black = rejected)"
    )

    stereo_vo = StereoFeatureVO(stereo_mapper)
    pose_est = GaussianMotionModel()
    plotter = LiveStereoPlotter(
        occ_grid, stereo_mapper.W, stereo_mapper.H, gt["gt_free"], exit_rc,
        max_disp=stereo_mapper.num_disp, disp_title=disp_title,
    )
    TIMES.clear()
    if is_deep:
        stereo_mapper.reset_gpu_peak()

    local_yaw = math.degrees(pose_est.yaw) % 360.0
    visited_free = {rob_rc}
    taken_path = [rob_rc]
    init_actual_rc = actual_pose_to_grid(controller, gt, occ_grid.shape)
    actual_taken_path = [init_actual_rc] if init_actual_rc is not None else []
    frames = moves_ok = collisions = rotations = steps = 0
    dist_moved = 0.0
    repeated_bump = None
    repeated_bump_count = 0
    final_approach_attempts = 0
    final_approach_bumps = 0

    last_rgb, last_disp, rob_rc, _vo, _fused = integrate_stereo_observation(
        controller, stereo_mapper, stereo_vo, pose_est, occ_grid, log_odds,
        visited_free, rob_rc, exit_rc, stereo_pair=initial_pair,
    )
    frames += 1

    last_rgb, last_disp, rob_rc, local_yaw, nframes = scan_all_directions_stereo(
        controller, stereo_mapper, stereo_vo, pose_est, occ_grid, log_odds,
        visited_free, rob_rc, exit_rc, local_yaw,
    )
    frames += nframes
    rotations += nframes
    scanned = {rob_rc}

    for step in range(MAX_STEPS):
        steps = step + 1
        if at_estimated_goal(pose_est, exit_rc):
            break
        if stereo_mapper.blind_frames >= MAX_BLIND_FRAMES:
            print(f"[Step {step}] Stereo perception failed {stereo_mapper.blind_frames} times in a row; "
                  "aborting instead of driving blind on A*.")
            break

        with timed("planning"):
            move_name, path = next_move(occ_grid)
            if move_name is None and not path:   # no path: plan on confident obstacles only (does NOT erase map)
                strict = occ_grid.copy()
                threshold_grid(strict, log_odds, visited_free, rob_rc, exit_rc, strict=True)
                move_name, path = next_move(strict)

        actual_rc = actual_pose_to_grid(controller, gt, occ_grid.shape)
        extra = (f"RANSAC floor: pitch={stereo_mapper.last['pitch_est']:.1f} deg, "
                 f"cam h={stereo_mapper.last['cam_h_est']:.2f} m"
                 if "pitch_est" in stereo_mapper.last else "")
        plotter.update(
            occ_grid, path, last_rgb, last_disp, step,
            f"[{method_label}] Estimated {rob_rc} -> Goal {exit_rc} | next: {move_name}",
            taken_path, extra,
            rob_rc=rob_rc, local_yaw=local_yaw, collisions=collisions,
            actual_robot_rc=actual_rc,
            est_pose_rc=pose_to_grid_continuous(pose_est),
            actual_yaw=actual_yaw_local(controller, gt),
            actual_taken_path=actual_taken_path,
        )

        # Continuous final approach for 0.09 m < dist <= 0.38 m (at most 2 attempts / 1 bump retry)
        dist_to_goal = goal_distance(pose_est, exit_rc)
        near_goal_direct = (
            GOAL_STOP_TOL_M < dist_to_goal <= FINAL_APPROACH_DIST_M
            and (rob_rc == exit_rc or (len(path) == 2 and path[1] == exit_rc))
        )
        if near_goal_direct:
            moved, reached, rob_rc, local_yaw, step_m, nf, nr, rgb_f, disp_f = step_final_approach(
                controller, stereo_mapper, stereo_vo, pose_est, occ_grid, log_odds,
                visited_free, rob_rc, exit_rc, local_yaw, bump_retry=final_approach_bumps,
            )
            if rgb_f is not None:
                last_rgb, last_disp = rgb_f, disp_f
            frames += nf
            rotations += nr
            final_approach_attempts += 1
            print(f"[Step {step:03d}] final ok={str(moved):<5} step={step_m:.2f}m "
                  f"rem={goal_distance(pose_est, exit_rc):.2f}m")
            if moved:
                moves_ok += 1
                dist_moved += step_m
                final_approach_bumps = 0
                taken_path.append(rob_rc)
                actual_now = actual_pose_to_grid(controller, gt, occ_grid.shape)
                if actual_now is not None:
                    actual_taken_path.append(actual_now)
            else:
                collisions += 1
                final_approach_bumps += 1
            if reached or final_approach_attempts >= 2:
                break
            continue

        if move_name is None:
            if rob_rc not in scanned:   # stuck: one 360 scan per cell
                last_rgb, last_disp, rob_rc, local_yaw, nframes = scan_all_directions_stereo(
                    controller, stereo_mapper, stereo_vo, pose_est, occ_grid, log_odds,
                    visited_free, rob_rc, exit_rc, local_yaw,
                )
                frames += nframes
                rotations += nframes
                scanned.add(rob_rc)
                continue
            print(f"[Step {step}] No valid path found!")
            break

        target_yaw = float(MOVE_TO_YAW[move_name])
        diff = (target_yaw - local_yaw + 180.0) % 360.0 - 180.0
        if abs(diff) > YAW_ALIGN_TOL_DEG:   # turn (observing after every segment), then re-plan
            turn_state = {"rgb": last_rgb, "disp": last_disp, "rob_rc": rob_rc, "frames": 0}
            def _after_turn_observation():
                rgb_now, disp_now, rc_now, _vo, _fused = integrate_stereo_observation(
                    controller, stereo_mapper, stereo_vo, pose_est, occ_grid, log_odds,
                    visited_free, turn_state["rob_rc"], exit_rc
                )
                turn_state.update(rgb=rgb_now, disp=disp_now, rob_rc=rc_now)
                turn_state["frames"] += 1
            local_yaw, nframes = turn_toward(
                controller, move_name, local_yaw, pose_est, _after_turn_observation,
                mapper=stereo_mapper,
            )
            last_rgb, last_disp, rob_rc = turn_state["rgb"], turn_state["disp"], turn_state["rob_rc"]
            frames += nframes
            rotations += nframes
            if nframes > 0:
                continue

        old_rc = rob_rc
        success, target_rc, local_yaw = execute_move(
            controller, move_name, occ_grid, log_odds, rob_rc, exit_rc, local_yaw
        )
        print(f"[Step {step:03d}] {move_name:<5} ok={str(success):<5} cell={rob_rc} steps left={len(path) - 1}")
        if success:
            visited_free.add(old_rc)
            repeated_bump = None
            repeated_bump_count = 0
            pose_est.predict_move(GRID_SIZE)
            last_rgb, last_disp, new_rc, _vo, _fused = integrate_stereo_observation(
                controller, stereo_mapper, stereo_vo, pose_est, occ_grid, log_odds,
                visited_free, rob_rc, exit_rc
            )
            rob_rc = new_rc
            local_yaw = math.degrees(pose_est.yaw) % 360.0
            moves_ok += 1
            dist_moved += GRID_SIZE
            taken_path.append(rob_rc)
            actual_now = actual_pose_to_grid(controller, gt, occ_grid.shape)
            if actual_now is not None:
                actual_taken_path.append(actual_now)
            frames += 1
            scanned.clear()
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
            last_rgb, last_disp, rob_rc, _vo, _fused = integrate_stereo_observation(
                controller, stereo_mapper, stereo_vo, pose_est, occ_grid, log_odds,
                visited_free, rob_rc, exit_rc
            )
            local_yaw = math.degrees(pose_est.yaw) % 360.0
            frames += 1
            if repeated_bump_count >= 3:
                print(f"[Step {step}] Repeatedly obstructed moving {move_name} from {rob_rc} (target={target_rc}); stopping.")
                break

    threshold_grid(occ_grid, log_odds, visited_free, rob_rc, exit_rc)
    actual_rc = actual_pose_to_grid(controller, gt, occ_grid.shape)
    status_final = (
        f"[{method_label}] " + (
            "ESTIMATED GOAL REACHED"
            if at_estimated_goal(pose_est, exit_rc)
            else ("STOPPED (stereo camera failure)" if stereo_mapper.blind_frames >= MAX_BLIND_FRAMES
                  else "STOPPED (no path / step limit)")
        )
    )
    # Show the final robot pose and remaining route in the saved dashboard.
    plotter.update(
        occ_grid, [], last_rgb, last_disp, steps,
        status_final, taken_path,
        rob_rc=rob_rc, local_yaw=local_yaw, collisions=collisions,
        actual_robot_rc=actual_rc,
        est_pose_rc=pose_to_grid_continuous(pose_est),
        actual_yaw=actual_yaw_local(controller, gt),
        actual_taken_path=actual_taken_path,
    )
    plotter.save(f"occupancy_final_slam_{method}.png")

    res = score_episode(
        controller, gt, occ_grid, exit_rc, moves_ok, collisions, rotations, frames, steps,
        path_m=dist_moved,
    )
    if is_deep and stereo_mapper.gpu_peak_mb() is not None:
        res["gpu_peak_mb"] = stereo_mapper.gpu_peak_mb()

    ag = controller.last_event.metadata["agent"]
    gt_x, gt_z = _to_local(gt["spawn"], ag["position"]["x"], ag["position"]["z"])
    gt_yaw = (float(ag["rotation"]["y"]) - math.degrees(gt["spawn"][2])) % 360.0
    print(f"\n===== RESULT ({method_label}) =====")
    for k, v in res.items():
        print(f"  {k:<26}{v:.3f}" if isinstance(v, float) else f"  {k:<26}{v}")
    ex = stereo_mapper.last
    if "pitch_est" in ex:
        print(f"  RANSAC pitch {ex['pitch_est']:.2f} deg vs true {pitch_deg:.1f} | "
              f"RANSAC cam height {ex['cam_h_est']:.3f} m vs {true_cam_h:.3f} m")
    print(f"  Estimated pose            x={pose_est.x:.3f} m, z={pose_est.z:.3f} m, "
          f"yaw={math.degrees(pose_est.yaw):.1f} deg")
    print(f"  True pose (GT)            x={gt_x:.3f} m, z={gt_z:.3f} m, yaw={gt_yaw:.1f} deg")
    print(f"  VO fusion                 accepted={pose_est.vo_fused}, rejected={pose_est.vo_rejected}, "
          f"loop_closures={pose_est.loop_closures}")

    plt.ioff()
    if show_plot:
        plt.show()
    else:
        plt.close(plotter.fig)
    controller.stop()
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RoboTHOR continuous-pose stereo SLAM & A* navigation")
    parser.add_argument("--method", choices=list(METHODS), default=DEFAULT_METHOD)
    parser.add_argument("--preset", choices=list(DeepStereoMapper.PRESETS), default=None,
                        help="RAFT-Stereo preset override (default: realtime)")
    parser.add_argument("--raft-dir", default=None, help="Path to cloned RAFT-Stereo repository")
    parser.add_argument("--iters", type=int, default=RAFT_ITERS, help="Override RAFT refinement iterations")
    parser.add_argument("--device", default=None, help="PyTorch device (e.g., cuda, cpu)")
    parser.add_argument("--no-show", action="store_true", help="Save plot PNG without blocking on plt.show()")
    args = parser.parse_args()

    run_episode(
        method=args.method,
        preset=args.preset,
        repo_dir=args.raft_dir,
        device=args.device,
        num_iters=args.iters,
        show_plot=not args.no_show,
    )
