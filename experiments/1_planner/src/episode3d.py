"""Episodes in SkillTable-3D: observation -> decision -> physical execution, with latency charged in sim time.

Episode3 is stepped from outside (so many episodes can share one batched model call):
    it = ep.item(mode)          # decision item (state text, options, valid answers, image)
    ep.apply(choice, latency)   # charge latency (world moves on while thinking if realtime), execute the primitive
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from tasks3d import _font, build_sim, make_task3, marked_image, object_view, oid_num, question3, rid_letter, valid3


@dataclass
class Cfg3:
    slip_p: float = 0.1
    disturb_rate: float = 0.0  # person-moves-an-object events per simulated second
    realtime: bool = False  # the world keeps moving while the policy thinks
    time_limit: float = 600.0
    max_steps_mult: float = 3.0


class Episode3:
    def __init__(self, family, seed, cfg: Cfg3, video=False, caption=""):
        self.rng = random.Random(seed)
        self.task = make_task3(family, self.rng)
        self.family, self.cfg, self.seed = family, cfg, seed
        self.sim = build_sim(self.task, self.rng, video=video)
        self.w = self.task.w
        self.history, self.log = [], []
        self.max_steps = int(cfg.max_steps_mult * self.task.optimal_steps()) + 4
        self.steps = self.n_correct = self.n_escalated = 0
        self.think = 0.0
        self.result = None
        self.caption, self.status = caption, ""
        self.event, self.event_until = "", -1.0  # video-only banner for disturbances
        self.trace = []  # (choice, latency) per decision, for offline replay / video rendering
        self.pick_frame = None
        if video:
            self.sim.overlay = self._overlay

    # ---------------------------------------------------------------- observation
    def item(self, mode="image"):
        w, s = self.w, self.sim
        q = question3(w, mode)

        # Object poses as the policy sees them now; a pick aims here even if the object moves later.
        self.seen = {oid: (*s.obj_pos(oid)[:2], s.obj_yaw(oid), s.obj_pos(oid)[2]) for oid in w.objs}
        it = {
            "state": w.describe3(self.task.instruction, self.history, mode),
            "kind": q["kind"],
            "instructions": q["instructions"],
            "options": [{"key": k, "desc": d} for k, d in q["options"]],
            "valid": valid3(w, self.task),
            "family": self.family,
            "mode": mode,
        }

        if mode in ("image", "both"):
            it["image"] = marked_image(w, s)
            if not w.held:
                self.pick_frame = s.render("obs")  # kept for the close-up of whatever gets picked
        self.cur = it
        return it

    # ---------------------------------------------------------------- execution
    def _advance_idle(self, secs):
        """The robot waits while the policy thinks; people may move objects meanwhile."""
        if secs <= 0:
            return
        s = self.sim
        s.frame_stride = 5
        try:
            self._idle(secs)
        finally:
            s.frame_stride = 1

    def _idle(self, secs):
        cfg, s = self.cfg, self.sim
        if cfg.disturb_rate <= 0:
            s.step_for(secs)
            return
        t_end = s.t + secs
        while True:
            gap = self.rng.expovariate(cfg.disturb_rate)
            if s.t + gap > t_end:
                s.step_for(t_end - s.t)
                return
            s.step_for(gap)
            moved = self.w.disturb()
            if moved:
                self.log.append(("disturb", round(s.t, 2), moved))
                self.status = f"{self.status}  |  a person moved object {oid_num(moved)}!"
                self._flag(moved)

    def _disturb_during(self, t0):
        """Apply Poisson disturbances for the time spent executing a primitive (after it finishes)."""
        if self.cfg.disturb_rate <= 0:
            return
        n = np.random.default_rng(self.rng.randrange(1 << 30)).poisson(self.cfg.disturb_rate * (self.sim.t - t0))
        for _ in range(n):
            moved = self.w.disturb()
            if moved:
                self.log.append(("disturb", round(self.sim.t, 2), moved))
                self._flag(moved)

    def _flag(self, moved):
        msg = f"a person moved object {oid_num(moved)}"
        self.event = msg if self.sim.t >= self.event_until or not self.event else f"{self.event}, {oid_num(moved)}"
        self.event_until = self.sim.t + 3.0

    def finish(self, ended):
        self.result = dict(
            family=self.family,
            seed=self.seed,
            success=ended == "done" and self.task.satisfied(),
            ended=ended,
            steps=self.steps,
            acc=self.n_correct / max(self.steps, 1),
            sim_time=self.sim.t,
            think_time=self.think,
            escalated=self.n_escalated,
            disturbances=sum(1 for l in self.log if l[0] == "disturb"),
            trace=self.trace,
        )
        self.status = "SUCCESS" if self.result["success"] else f"FAILED ({ended})"
        if self.sim.video:
            self.sim.step_for(1.0)

    def apply(self, choice, latency, escalated=False):
        it, w, cfg, s = self.cur, self.w, self.cfg, self.sim
        self.trace.append((choice, round(float(latency), 4)))
        self.steps += 1
        self.n_correct += choice in it["valid"]
        self.n_escalated += escalated
        self.think += latency

        # An invalid answer falls back to the safe default for the question.
        keys = [o["key"] for o in it["options"]]
        if choice not in keys:
            choice = "table" if it["kind"] == "place" else "done"

        self.status = f"thinking {latency:.2f}s"
        if cfg.realtime:
            self._advance_idle(latency)
        elif s.video:
            s.step_for(min(latency, 0.3))

        t0 = s.t
        if it["kind"] == "pick":
            if choice == "done":
                return self.finish("done")
            if not w.held:
                self.status = f"pick {self._name(choice)}"
                w.do_pick(choice, seen=self.seen[choice], slip_p=cfg.slip_p)
                if w.held and self.pick_frame is not None:
                    s.held_view = object_view(
                        self.pick_frame, s, self.seen[choice][:2] + self.seen[choice][3:], s.half_h(choice)
                    )
                self.history.append((f"pick the {w.objs[choice].label()}", f"pick object {oid_num(choice)}"))
        else:
            if w.held:
                self.status = f"place {self._dest(choice)}"
                w.do_place(choice)
                self.history.append((f"place it {self._dest(choice, 'text')}", f"place it {self._dest(choice)}"))

        self._disturb_during(t0)
        if s.t >= cfg.time_limit:
            return self.finish("timeout")
        if self.steps >= self.max_steps:
            return self.finish("step_limit")

    def _name(self, oid):
        return f"object {oid_num(oid)} ({self.w.objs[oid].label()})"

    def _dest(self, d, mode="image"):
        if d == "table":
            return "on the table"
        if d.startswith("on:"):
            return f"on object {oid_num(d[3:])}" if mode == "image" else f"on top of the {self.w.objs[d[3:]].label()}"
        return f"in tray {rid_letter(d)}" if mode == "image" else f"in the {self.w.recs[d].label()}"

    # ---------------------------------------------------------------- video caption
    def _overlay(self, frame, sim):
        img = Image.fromarray(frame)
        dr = ImageDraw.Draw(img, "RGBA")
        W = img.width
        dr.rectangle([0, 0, W, 54], fill=(0, 0, 0, 150))
        f = _font(15)

        # Top banner: caption, clock and instruction.
        header = (self.caption + "  |  " if self.caption else "") + f"t = {sim.t:5.1f} s"
        instr = self.task.instruction
        dr.text((10, 6), header, fill=(255, 255, 255), font=f)
        dr.text((10, 28), instr if len(instr) < 85 else instr[:82] + "...", fill=(230, 230, 230), font=f)

        # Bottom bar: current status, coloured by outcome.
        if self.status == "SUCCESS":
            col = (120, 230, 120)
        elif self.status.startswith("FAILED"):
            col = (255, 120, 120)
        else:
            col = (255, 220, 120)
        dr.rectangle([0, img.height - 30, W, img.height], fill=(0, 0, 0, 150))
        dr.text((10, img.height - 24), self.status, fill=col, font=f)

        # Red badge while a disturbance is recent.
        if self.event and sim.t < self.event_until:
            tw = dr.textlength(self.event, font=f)
            dr.rounded_rectangle([W - tw - 30, 64, W - 10, 92], radius=6, fill=(200, 60, 40, 220))
            dr.text((W - tw - 20, 69), self.event, fill=(255, 255, 255), font=f)
        return np.asarray(img)


def oracle_choice(it, rng, eps=0.0):
    keys = [o["key"] for o in it["options"]]
    if rng.random() < eps:
        return rng.choice([k for k in keys if k != "done"] or keys)
    v = [k for k in it["valid"] if k in keys]
    return rng.choice(v) if v else keys[-1]
