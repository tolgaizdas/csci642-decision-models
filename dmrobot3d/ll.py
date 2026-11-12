"""Learned low-level control for SkillTable-3D (phase 3).

A goal-conditioned closed-loop policy replaces the scripted pick/place motions of sim3d.Sim:
    action  = (dx, dy, dz) fingertip velocity in [-1, 1] (x 3 cm per 0.1 s step) + gripper (>0 close)
    obs     = proprioception + held-object / goal positions relative to the fingertip (privileged object state)
The arm tracks the commanded fingertip pose through damped-least-squares IK each step (operational-space style).
Grasping keeps phase 2's weld assist: closing the fingers with the object between them attaches it (slip_p chance
that this closure fails, so the policy has to reopen and try again).

Skills (same signature as sim3d.Sim, so World3 / Episode3 run unchanged on top):
    pick(oid)            succeeds when the object is held and lifted 6 cm
    place(target_xy, z)  succeeds when the object rests within 2 cm of the target and the hand has backed off
A fixed "ready" move (arm turned toward the target, gripper 15 cm above the table) starts each skill and a fixed
retract to the camera pose ends it; everything in between is the policy.
"""
from __future__ import annotations

import math

import numpy as np

from sim3d import HOME_Q, OBS_Q, Sim

DT = 0.1             # control period (s)
VMAX = 0.03          # m per step at |a| = 1
OBS_DIM = 16
ACT_DIM = 4
MAX_STEPS = {"pick": 50, "place": 50}
Z_MIN = 0.012


# ------------------------------------------------------------------------------------------- state / control
class Skill:
    """one skill segment: mode 'pick' (oid) or 'place' (goal = object-centre position at release)"""

    def __init__(self, sim: Sim, mode, oid, goal=None, slip_p=0.0, rng=None):
        self.sim, self.mode, self.oid, self.goal = sim, mode, oid, None if goal is None else np.asarray(goal, float)
        self.slip_p, self.rng = slip_p, rng or np.random.default_rng()
        self.k, self.closed_steps, self.grip_cmd = 0, 0, (1.0 if mode == "place" else -1.0)
        self.z0 = sim.obj_pos(oid)[2]
        self.target, _ = sim.tcp()
        self.attempts, self.done, self.success = 0, False, False
        self.released = False

    # -- observation
    def obs(self):
        s = self.sim
        tcp, _ = s.tcp()
        p = s.obj_pos(self.oid)
        g = p if self.mode == "pick" else self.goal
        width = s.d.qpos[7] + s.d.qpos[8]
        o = np.concatenate([
            [1.0 if self.mode == "place" else 0.0, 1.0 if s.held == self.oid else 0.0, self.grip_cmd, width * 10],
            (tcp - np.array([0.4, 0.0, 0.1])) * 4,
            np.clip(p - tcp, -0.3, 0.3) * 6,
            np.clip(g - tcp, -0.3, 0.3) * 6,
            [s.half_h(self.oid) * 20, (p[2] - self.z0) * 10, self.k / MAX_STEPS[self.mode]],
        ])
        return o.astype(np.float32)

    # -- one control step
    def step(self, a):
        s = self.sim
        a = np.clip(np.asarray(a, float), -1, 1)
        tcp, _ = s.tcp()
        # integrate the commanded target from the *current* fingertip so the target never runs far ahead of the arm
        self.target = np.clip(tcp + a[:3] * VMAX, [0.1, -0.45, Z_MIN], [0.75, 0.45, 0.45])
        q = s.ik(self.target, 0.0, q0=s.d.ctrl[:7].copy(), iters=30)
        s.d.ctrl[:7] = q
        close = a[3] > 0
        self.grip_cmd = 1.0 if close else -1.0
        s.d.ctrl[7] = 0 if close else 255
        s.step_for(DT)
        self.k += 1
        self._contacts(close)
        self._check()
        return self.done

    def _contacts(self, close):
        s = self.sim
        if close and s.held is None and not self.released:
            self.closed_steps += 1
            if self.closed_steps == 3:          # fingers have closed: is the object between them?
                tcp, _ = s.tcp()
                q = s.obj_pos(self.oid)
                width = s.d.qpos[7] + s.d.qpos[8]
                between = np.linalg.norm((q - tcp)[:2]) < 0.025 and abs(q[2] - tcp[2]) < 0.04 and width > 0.01
                self.attempts += 1
                if between and self.rng.random() >= self.slip_p:
                    s.attach(self.oid); s.held = self.oid
        elif not close:
            self.closed_steps = 0
            if s.held == self.oid:
                s.detach(); s.held = None
                if self.mode == "place": self.released = True

    def _check(self):
        s = self.sim
        tcp, _ = s.tcp()
        p = s.obj_pos(self.oid)
        if self.mode == "pick":
            if s.held == self.oid and p[2] - self.z0 > 0.06:
                self.done = self.success = True
        else:
            if s.held is None:
                self.released = True
                near = np.linalg.norm((p - self.goal)[:2]) < 0.02
                resting = abs(p[2] - (self.goal[2] - 0.008)) < 0.015
                backed = tcp[2] - p[2] > 0.06
                if backed:
                    self.done, self.success = True, bool(near and resting)
        if self.k >= MAX_STEPS[self.mode]: self.done = True


# ------------------------------------------------------------------------------------------- scripted expert
def expert(sk: Skill):
    """reactive waypoint controller computed from the current state (used for demos and DAgger relabels)"""
    s = sk.sim
    tcp, _ = s.tcp()
    p = s.obj_pos(sk.oid)
    held = s.held == sk.oid

    def go(t, grip):
        return np.concatenate([np.clip((np.asarray(t) - tcp) / VMAX, -1, 1), [grip]])

    if sk.mode == "pick":
        if held:
            return go([tcp[0], tcp[1], sk.z0 + 0.12], 1)
        if sk.grip_cmd > 0:
            if sk.closed_steps < 3:              # still closing: hold still
                return go(tcp, 1)
            return go([tcp[0], tcp[1], tcp[2] + 0.03], -1)   # closed on nothing (miss or slip): open, back off
        dxy = np.linalg.norm((p - tcp)[:2])
        zg = max(p[2] - 0.004, Z_MIN)
        hover = p[2] + 0.08
        if dxy > 0.008:
            z = max(tcp[2], hover) if dxy > 0.03 and tcp[2] < p[2] + 0.04 else hover
            return go([p[0], p[1], z], -1)
        if tcp[2] - zg > 0.006:
            return go([p[0], p[1], zg], -1)
        return go([p[0], p[1], zg], 1)
    # place
    off = tcp - p                                   # hand relative to the held object
    if held:
        dxy = np.linalg.norm((sk.goal - p)[:2])
        if dxy > 0.008:
            z = max(tcp[2], sk.goal[2] + off[2] + 0.06)
            return go([sk.goal[0] + off[0], sk.goal[1] + off[1], z], 1)
        tz = sk.goal[2] + off[2]
        if tcp[2] - tz > 0.006:
            return go([sk.goal[0] + off[0], sk.goal[1] + off[1], tz], 1)
        return go(tcp, -1)
    return go([tcp[0], tcp[1], p[2] + 0.10], -1)


# ------------------------------------------------------------------------------------------- fixed moves
def ready(sim: Sim, xy):
    """turn toward the target and hover 15 cm above the table, gripper open (not learned)"""
    q = sim.ik(np.array([xy[0], xy[1], 0.15]), 0.0)
    sim.d.ctrl[7] = 255
    sim.move_q(q, 0.8)


def retract(sim: Sim):
    sim.move_q(OBS_Q, 1.0)


def run_skill(sim, policy, mode, oid, goal=None, slip_p=0.0, rng=None, record=None, beta=0.0, on_step=None):
    """roll out one skill. policy(obs)->action. beta: probability of executing the expert action instead (DAgger).
    record: list to append (obs, expert_action) pairs to. Returns the Skill."""
    rng = rng or np.random.default_rng()
    sk = Skill(sim, mode, oid, goal, slip_p, rng)
    while not sk.done:
        o = sk.obs()
        ae = expert(sk) if (record is not None or beta > 0 or policy is None) else None
        if record is not None: record.append((o, ae))
        a = ae if (policy is None or (beta > 0 and rng.random() < beta)) else policy(o)
        sk.step(a)
        if on_step: on_step(sk)
    return sk


class LearnedSkills:
    """drop-in replacement for Sim.pick / Sim.place driven by a learned policy"""

    def __init__(self, sim: Sim, policy, rng=None, on_step=None):
        self.sim, self.policy, self.rng, self.on_step = sim, policy, rng or np.random.default_rng(), on_step
        self.log = []

    def pick(self, oid, seen=None, slip_p=0.0):
        s, t0 = self.sim, self.sim.t
        p = s.obj_pos(oid)
        ready(s, p[:2])
        sk = run_skill(s, self.policy, "pick", oid, slip_p=slip_p, rng=self.rng, on_step=self.on_step)
        self.log.append(("pick", oid, sk.success, sk.k, sk.attempts))
        if not sk.success and s.held == oid:
            s.detach(); s.held = None
        if not sk.success:
            s.d.ctrl[7] = 255
            retract(s)
        return sk.success, s.t - t0, "" if sk.success else "the learned grasp failed"

    def place(self, target_xy, z_surface):
        s, t0 = self.sim, self.sim.t
        oid = s.held
        h = s.half_h(oid)
        goal = np.array([target_xy[0], target_xy[1], z_surface + h + 0.008])
        sk = run_skill(s, self.policy, "place", oid, goal, rng=self.rng, on_step=self.on_step)
        self.log.append(("place", oid, sk.success, sk.k, 0))
        if s.held is not None:                  # timed out while still holding: let go where it is
            s.detach(); s.held = None
        s.d.ctrl[7] = 255
        retract(s)
        s.step_for(0.3)
        return s.t - t0
