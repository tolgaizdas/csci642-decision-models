"""SkillTable-3D: the SkillTable tasks executed by a simulated Franka Panda in MuJoCo, observed through a camera.

The symbolic task logic (goals, oracle labels) lives in goals.py. Here the world is physical:
  * objects are rigid bodies (blocks, balls, cans) with gravity and contacts; trays are static containers;
  * pick(obj) / place(dest) are executed by the arm (IK + joint-space trajectories, physical gripper, a weld
    constraint once the fingers close on the object so fast motions do not drop it);
  * after every primitive the symbolic state (in tray / stacked / on table, positions) is re-read from physics,
    so a block that bounces out of a tray or a tower that topples is what the policy sees next;
  * observations are RGB images from a fixed camera with Set-of-Mark labels (numbers on objects, letters on trays).
Coordinates in text are the robot frame in cm: x < 0 is the robot's left, y is the distance from the robot base.
"""

from __future__ import annotations

import math
import os
import random

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Franka Panda model from MuJoCo Menagerie (setup.sh downloads it). The scene XML is written next to panda.xml,
# so this folder must be writable.
PANDA_DIR = os.environ.get("PANDA_DIR", os.path.join(HERE, "..", "..", "work", "assets", "panda"))

COLORS = {
    "red": (0.85, 0.12, 0.12),
    "green": (0.15, 0.65, 0.2),
    "blue": (0.12, 0.3, 0.9),
    "yellow": (0.95, 0.82, 0.1),
    "purple": (0.55, 0.2, 0.75),
    "orange": (1.0, 0.5, 0.05),
    "white": (0.93, 0.93, 0.93),
    "black": (0.12, 0.12, 0.12),
    "gray": (0.55, 0.55, 0.58),
    "brown": (0.5, 0.32, 0.16),
}

# Half-extents in metres (cans: radius, half-height).
SIZE_M = {
    "block": {"small": 0.016, "medium": 0.02, "large": 0.025},
    "ball": {"small": 0.018, "medium": 0.022, "large": 0.026},
    "can": {"small": (0.016, 0.026), "medium": (0.019, 0.03), "large": (0.022, 0.036)},
}
TRAY_IN, TRAY_WALL_H, TRAY_T = 0.072, 0.03, 0.006  # inner half-width, wall height, wall thickness
X_RANGE, Y_RANGE = (0.30, 0.72), (-0.32, 0.32)  # table workspace in the robot frame (m)
TCP_OFF = 0.1034  # hand origin -> fingertip centre, along the hand z axis
OBS_Q = np.array([2.6, -0.35, 0.0, -2.5, 0.0, 2.2, 0.785])  # arm folded behind the base, out of the camera's view
HOME_Q = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785])


def to_cm(X, Y):
    """Robot frame (m) -> text coordinates (cm): x positive to the robot's right, y = distance from the base."""
    return -Y * 100.0, X * 100.0


def from_cm(x, y):
    return y / 100.0, -x / 100.0


# Cameras: (position, look-at point, vertical field of view).
OBS_CAM = ("0.16 0 1.0", "0.51 0 0", 40)
VIDEO_CAM = ("1.45 -1.05 1.3", "0.33 0.02 0.18", 42)


def _xyaxes(pos, at, fovy=None):
    p, a = np.array(pos.split(), float), np.array(at.split(), float)
    fwd = (a - p) / np.linalg.norm(a - p)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return " ".join(f"{v:.4f}" for v in [*right, *up])


# --- Scene XML ---


def scene_xml(objs, recs, cam_w=640, cam_h=480):
    """Build the MJCF scene.

    objs: dicts {oid, shape, size, color, pos: (X, Y), yaw}
    recs: dicts {rid, color, pos: (X, Y)}  (trays)
    """
    b = []
    for o in objs:
        r, g, bl = COLORS[o["color"]]
        X, Y = o["pos"]
        z0 = o.get("z", 0.0)
        if o["shape"] == "block":
            h = SIZE_M["block"][o["size"]]
            geom = f'<geom type="box" size="{h} {h} {h}" rgba="{r} {g} {bl} 1" mass="0.06" friction="1.2 0.01 0.001" condim="4"/>'
            z = h
        elif o["shape"] == "ball":
            h = SIZE_M["ball"][o["size"]]
            geom = f'<geom type="sphere" size="{h}" rgba="{r} {g} {bl} 1" mass="0.05" friction="1.2 0.02 0.004" condim="6"/>'
            z = h
        else:
            rad, hh = SIZE_M["can"][o["size"]]
            geom = f'<geom type="cylinder" size="{rad} {hh}" rgba="{r} {g} {bl} 1" mass="0.07" friction="1.2 0.01 0.001" condim="4"/>'
            z = hh
        q = f"{math.cos(o['yaw'] / 2)} 0 0 {math.sin(o['yaw'] / 2)}"
        b.append(
            f'<body name="{o["oid"]}" pos="{X} {Y} {z0 + z + 0.001}" quat="{q}"><freejoint name="{o["oid"]}_j"/>{geom}</body>'
        )

    # Each tray is a thin floor plus four walls.
    for rc in recs:
        r, g, bl = COLORS[rc["color"]]
        X, Y = rc["pos"]
        a, t, hgt = TRAY_IN, TRAY_T, TRAY_WALL_H / 2
        rgba = f"{r} {g} {bl} 1"
        b.append(
            f'<body name="{rc["rid"]}" pos="{X} {Y} 0">'
            f'<geom type="box" size="{a + t} {a + t} 0.003" pos="0 0 0.003" rgba="{rgba}"/>'
            f'<geom type="box" size="{t / 2} {a + t} {hgt}" pos="{a + t / 2} 0 {hgt}" rgba="{rgba}"/>'
            f'<geom type="box" size="{t / 2} {a + t} {hgt}" pos="{-a - t / 2} 0 {hgt}" rgba="{rgba}"/>'
            f'<geom type="box" size="{a} {t / 2} {hgt}" pos="0 {a + t / 2} {hgt}" rgba="{rgba}"/>'
            f'<geom type="box" size="{a} {t / 2} {hgt}" pos="0 {-a - t / 2} {hgt}" rgba="{rgba}"/></body>'
        )

    # One inactive weld per object; attach() switches it on while the object is held.
    welds = "".join(
        f'<weld name="grasp_{o["oid"]}" body1="hand" body2="{o["oid"]}" active="false" solref="0.01 1"/>' for o in objs
    )
    return f"""<mujoco model="skilltable3d">
  <include file="panda.xml"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><headlight diffuse="0.4 0.4 0.4" ambient="0.3 0.3 0.3" specular="0.05 0.05 0.05"/>
    <global offwidth="{cam_w}" offheight="{cam_h}"/><quality shadowsize="4096"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.82 0.86 0.9" rgb2="0.45 0.5 0.56" width="256" height="1536"/>
    <material name="table" rgba="0.72 0.69 0.64 1" reflectance="0"/>
    <texture type="2d" name="floor" builtin="checker" rgb1="0.32 0.34 0.38" rgb2="0.28 0.3 0.34" width="300" height="300"/>
    <material name="floor" texture="floor" texrepeat="6 6"/>
  </asset>
  <worldbody>
    <light pos="0.4 -0.6 1.6" dir="0 0.4 -1" directional="true" castshadow="true" diffuse="0.45 0.45 0.45"/>
    <light pos="0.6 0.6 1.4" dir="0 -0.3 -1" directional="false" castshadow="false" diffuse="0.25 0.25 0.25"/>
    <geom name="floor" type="plane" size="3 3 0.05" pos="0 0 -0.75" material="floor"/>
    <geom name="table" type="box" size="0.55 0.5 0.02" pos="0.38 0 -0.02" material="table" friction="1 0.01 0.001"/>
    <camera name="obs" pos="{OBS_CAM[0]}" xyaxes="{_xyaxes(*OBS_CAM)}" fovy="{OBS_CAM[2]}"/>
    <camera name="video" pos="{VIDEO_CAM[0]}" xyaxes="{_xyaxes(*VIDEO_CAM)}" fovy="{VIDEO_CAM[2]}"/>
    {"".join(b)}
  </worldbody>
  <equality>{welds}</equality>
</mujoco>"""


# --- Simulator ---


class Sim:
    def __init__(
        self, objs, recs, rng: random.Random, img_size=(512, 384), video=False, video_size=(640, 480), video_fps=25
    ):
        self.objs_spec, self.recs_spec, self.rng = objs, recs, rng

        if not os.path.exists(os.path.join(PANDA_DIR, "panda.xml")):
            raise FileNotFoundError(f"Panda model not found in {PANDA_DIR}: run setup.sh or set PANDA_DIR")
        path = os.path.join(PANDA_DIR, "_scene_tmp_%d.xml" % os.getpid())
        with open(path, "w") as f:
            f.write(scene_xml(objs, recs, max(img_size[0], video_size[0]), max(img_size[1], video_size[1])))
        self.m = mujoco.MjModel.from_xml_path(path)
        os.remove(path)

        self.d = mujoco.MjData(self.m)
        self.kd = mujoco.MjData(self.m)  # scratch data for IK
        self.hand = self.m.body("hand").id
        self.arm_qadr = [self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        self.arm_dadr = [self.m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        self.bid = {o["oid"]: self.m.body(o["oid"]).id for o in objs}
        self.jadr = {o["oid"]: self.m.joint(o["oid"] + "_j").qposadr[0] for o in objs}
        self.vadr = {o["oid"]: self.m.joint(o["oid"] + "_j").dofadr[0] for o in objs}
        self.weld = {o["oid"]: self.m.equality("grasp_" + o["oid"]).id for o in objs}
        self.spec = {o["oid"]: o for o in objs}
        self.rec = {r["rid"]: r for r in recs}

        self.held = None
        self.held_view = None  # close-up of the held object from before the pick (set by Episode3)
        self.view_d = None  # scratch state used to render the camera image while something is held
        self.t = 0.0
        self.img_size, self.video, self.video_size, self.video_fps = img_size, video, video_size, video_fps
        self.frames, self._next_frame = [], 0.0
        self.renderer = None
        self.vrenderer = None
        self.overlay = None  # callable(frame, sim) -> frame, for captions in the video

        # Start in the observation pose with the gripper open.
        self.d.qpos[self.arm_qadr] = OBS_Q
        self.d.qpos[7:9] = 0.04
        self.d.ctrl[:7] = OBS_Q
        self.d.ctrl[7] = 255
        mujoco.mj_forward(self.m, self.d)
        self.step_for(0.5, record=False)

    # --- Low level ---

    def step_for(self, secs, record=True):
        n = int(round(secs / self.m.opt.timestep))
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            self.t += self.m.opt.timestep
            if record and self.video and self.t >= self._next_frame:
                # While the robot only waits, render every k-th frame and repeat it (same timeline, k times cheaper).
                k = max(1, int(getattr(self, "frame_stride", 1)))
                self._next_frame = self.t + k / self.video_fps
                fr = self.render_video()
                self.frames.extend([fr] * k)

    def tcp(self, d=None):
        d = d or self.d
        R = d.xmat[self.hand].reshape(3, 3)
        return d.xpos[self.hand] + R[:, 2] * TCP_OFF, R

    def ik(self, pos, yaw, q0=None, iters=200):
        """Joint angles that put the fingertip centre at pos, gripper pointing down and rotated by yaw."""
        kd = self.kd
        kd.qpos[:] = self.d.qpos
        if q0 is None:
            # Seed with a comfortable posture turned toward the target (the obs pose is far from any grasp).
            q0 = HOME_Q.copy()
            q0[0] = math.atan2(pos[1], pos[0])
        q = q0.copy()

        # Target rotation: hand z points down, fingers (hand y) close across the object.
        c, s = math.cos(yaw), math.sin(yaw)
        Rt = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]], dtype=float)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        lo = self.m.jnt_range[[self.m.joint(f"joint{i}").id for i in range(1, 8)], 0]
        hi = self.m.jnt_range[[self.m.joint(f"joint{i}").id for i in range(1, 8)], 1]

        # Damped least squares, with a null-space pull toward HOME_Q.
        for _ in range(iters):
            kd.qpos[self.arm_qadr] = q
            mujoco.mj_kinematics(self.m, kd)
            mujoco.mj_comPos(self.m, kd)
            p, R = self.tcp(kd)
            ep = pos - p
            Re = Rt @ R.T
            er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break

            mujoco.mj_jac(self.m, kd, jacp, jacr, p, self.hand)
            J = np.vstack([jacp[:, self.arm_dadr], jacr[:, self.arm_dadr]])
            e = np.concatenate([ep, er])
            lam = 0.05
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
            N = np.eye(7) - np.linalg.pinv(J) @ J
            dq += N @ (0.05 * (HOME_Q - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo + 1e-3, hi - 1e-3)

        self.ik_err = float(np.linalg.norm(ep))
        return q

    def move_q(self, q_target, secs, grip=None):
        q_start = self.d.ctrl[:7].copy()
        n = max(1, int(secs / 0.02))
        for i in range(1, n + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / n)
            self.d.ctrl[:7] = q_start + a * (q_target - q_start)
            if grip is not None:
                self.d.ctrl[7] = grip
            self.step_for(0.02)

    def move_to(self, pos, yaw, secs):
        self.move_q(self.ik(np.asarray(pos, float), yaw), secs)

    def gripper(self, close, secs=0.4):
        self.d.ctrl[7] = 0 if close else 255
        self.step_for(secs)

    def obj_pos(self, oid):
        return self.d.xpos[self.bid[oid]].copy()

    def obj_yaw(self, oid):
        R = self.d.xmat[self.bid[oid]].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def half_h(self, oid):
        o = self.spec[oid]
        v = SIZE_M[o["shape"]][o["size"]]
        return v[1] if o["shape"] == "can" else v

    def attach(self, oid):
        """Switch on the hand-object weld at their current relative pose."""
        e = self.weld[oid]
        ph, Rh = self.d.xpos[self.hand], self.d.xmat[self.hand].reshape(3, 3)
        po, Ro = self.d.xpos[self.bid[oid]], self.d.xmat[self.bid[oid]].reshape(3, 3)
        rel_p = Rh.T @ (po - ph)
        rel_R = Rh.T @ Ro
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, rel_R.flatten())

        # Weld data: anchor(3), relpose pos(3) + quat(4) of body2 in body1's frame, torquescale
        self.m.eq_data[e, 0:3] = 0
        self.m.eq_data[e, 3:6] = rel_p
        self.m.eq_data[e, 6:10] = q
        self.m.eq_data[e, 10] = 1
        self.d.eq_active[e] = 1

    def detach(self):
        for e in self.weld.values():
            self.d.eq_active[e] = 0

    def teleport(self, oid, X, Y):
        a = self.jadr[oid]
        self.d.qpos[a : a + 3] = [X, Y, self.half_h(oid) + 0.002]
        yaw = self.rng.uniform(-math.pi, math.pi)
        self.d.qpos[a + 3 : a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.d.qvel[self.vadr[oid] : self.vadr[oid] + 6] = 0
        mujoco.mj_forward(self.m, self.d)

    # --- Primitives (each returns the sim seconds it used) ---

    def pick(self, oid, seen=None, slip_p=0.0):
        """Pick oid, aiming at `seen` = (X, Y, yaw, z), where the policy believed it was.

        Returns (ok, seconds, reason).
        """
        t0 = self.t
        p = self.obj_pos(oid)
        X, Y, yaw, zt = seen if seen is not None else (p[0], p[1], self.obj_yaw(oid), p[2])
        yaw = ((yaw + math.pi / 4) % (math.pi / 2)) - math.pi / 4  # symmetric grasp: nearest of the 4 face angles

        # Approach from above, descend, close.
        self.gripper(False, 0.05)
        self.move_to([X, Y, zt + 0.12], yaw, 1.0)
        self.move_to([X, Y, max(zt - 0.004, 0.012)], yaw, 0.6)
        self.gripper(True, 0.45)

        # The grasp holds if the object is between the fingers (and the random slip does not fire).
        tcp, _ = self.tcp()
        q = self.obj_pos(oid)
        width = self.d.qpos[7] + self.d.qpos[8]
        between = np.linalg.norm((q - tcp)[:2]) < 0.025 and abs(q[2] - tcp[2]) < 0.04 and width > 0.01
        ok, reason = between, "" if between else "nothing was there to grasp"
        if ok and self.rng.random() < slip_p:
            ok, reason = False, "the grasp slipped"

        if ok:
            self.attach(oid)
            self.held = oid
        else:
            self.gripper(False, 0.3)
        self.move_to([X, Y, zt + 0.14], yaw, 0.6)
        if not ok:
            self.move_q(OBS_Q, 1.0)
        return ok, self.t - t0, reason

    def place(self, target_xy, z_surface):
        """Put the held object down at target_xy, its bottom just above z_surface."""
        t0 = self.t
        oid = self.held
        tcp, _ = self.tcp()
        off = tcp[2] - self.obj_pos(oid)[2]  # fingertip height above object centre
        h = self.half_h(oid)
        X, Y = target_xy
        yaw = 0.0
        zc = z_surface + h + 0.008  # object centre at release

        self.move_to([X, Y, zc + off + 0.12], yaw, 1.0)
        self.move_to([X, Y, zc + off], yaw, 0.6)
        self.detach()
        self.gripper(False, 0.3)
        self.held = None
        self.move_to([X, Y, zc + off + 0.12], yaw, 0.5)
        self.move_q(OBS_Q, 1.0)
        self.step_for(0.3)
        return self.t - t0

    # --- Rendering ---

    def _cam_matrix(self, cam, W, H):
        c = self.m.camera(cam).id
        pos = self.d.cam_xpos[c]
        R = self.d.cam_xmat[c].reshape(3, 3)
        f = 0.5 * H / math.tan(math.radians(self.m.cam_fovy[c]) / 2)
        return pos, R, f

    def project(self, p, cam="obs", size=None):
        W, H = size or self.img_size
        pos, R, f = self._cam_matrix(cam, W, H)
        v = R.T @ (np.asarray(p) - pos)  # camera frame: x right, y up, -z forward
        if v[2] >= 0:
            return None
        return (W / 2 + f * v[0] / -v[2], H / 2 - f * v[1] / -v[2])

    def render(self, cam="obs"):
        W, H = self.img_size
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, height=H, width=W)
        self.renderer.update_scene(self._camera_state(), camera=cam)
        return self.renderer.render()

    def _camera_state(self):
        """State to render the observation camera from.

        While something is held the arm is over the table and would block the view, so we render a copy of the state
        with the arm in the observation pose and the held object moved out of frame. The physics is untouched
        (physically swinging the arm away made cans tilt in the soft weld and fall over when placed).
        """
        if not self.held:
            return self.d
        if self.view_d is None:
            self.view_d = mujoco.MjData(self.m)
        v = self.view_d
        v.qpos[:] = self.d.qpos
        v.qpos[self.arm_qadr] = OBS_Q
        a = self.jadr[self.held]
        v.qpos[a : a + 3] = [0.0, 0.0, -5.0]
        mujoco.mj_forward(self.m, v)
        return v

    def render_video(self):
        W, H = self.video_size
        if self.vrenderer is None:
            self.vrenderer = mujoco.Renderer(self.m, height=H, width=W)
        self.vrenderer.update_scene(self.d, camera="video")
        fr = self.vrenderer.render()
        return self.overlay(fr, self) if self.overlay else fr
