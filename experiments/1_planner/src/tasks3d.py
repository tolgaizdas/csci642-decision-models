"""SkillTable-3D tasks: the goal/oracle classes (goals.py) on top of the MuJoCo world (sim3d.Sim).

World3 keeps the symbolic view the oracle needs (in tray / stacked / on table, x-y in cm) and re-reads it from physics
after every primitive. Observations come in three flavours:
  image : camera image with number labels on objects and letter labels on trays; the text names no attributes
          (this is what every reported experiment uses)
  text  : the privileged text description (attributes + coordinates), no image
  both  : image + the text description
"""

from __future__ import annotations

import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from goals import SIZE_RANK, AssignTask, CountTask, Obj, PredicateTask, Rec, StackTask, World
from sim3d import SIZE_M, TRAY_IN, X_RANGE, Y_RANGE, Sim, from_cm, to_cm

SHAPES = ["block", "ball", "can"]
OBJ_COLORS = ["red", "green", "blue", "yellow", "purple", "orange"]
TRAY_NEUTRAL = ["white", "black", "gray", "brown"]
SIZES = ["small", "medium", "large"]
FAMILIES3 = ["color_match", "shape_sort", "attribute", "negation", "stack_order", "region", "proximity", "count"]
HELDOUT3 = {"negation", "proximity"}
TRAY_SLOTS_CM = [(-21, 62), (21, 62), (-21, 40), (21, 40), (0, 66)]  # (x, y) cm in the robot frame

# Ranges (cm) objects are placed in: the table workspace minus a margin.
XC, YC = (-Y_RANGE[1] * 100 + 4, -Y_RANGE[0] * 100 - 4), (X_RANGE[0] * 100 + 3, X_RANGE[1] * 100 - 3)


class Obj3(Obj):
    def label(self):
        return f"{self.size} {self.color} {self.name}"


class Rec3(Rec):
    def label(self):
        return f"{self.color} tray"


def oid_num(oid):  # o0 -> 1
    return int(oid[1:]) + 1


def rid_letter(rid):  # r0 -> A
    return "ABCDEFG"[int(rid[1:])]


class World3(World):
    """SkillTable World whose dynamics are the MuJoCo simulation."""

    sim: Sim = None

    def free_spot(self, near=None):
        """A random table spot (cm) clear of trays and of other objects (except `near`)."""
        for _ in range(300):
            x = self.rng.uniform(*XC)
            y = self.rng.uniform(*YC)
            if (
                all(max(abs(x - r.x), abs(y - r.y)) > 13.5 for r in self.recs.values())
                and all(
                    o.loc not in ("table",) or o.oid == near or math.hypot(x - o.x, y - o.y) > 7.5
                    for o in self.objs.values()
                )
                and all(
                    o.loc == "table" or not o.loc.startswith("on:") or math.hypot(x - o.x, y - o.y) > 7.5
                    for o in self.objs.values()
                )
            ):
                return x, y
        return self.rng.uniform(*XC), self.rng.uniform(*YC)

    # --- Physics -> symbols ---

    def sync(self):
        """Re-read every object's location (tray / stacked / table / held) from the physics state."""
        s = self.sim
        pos = {oid: s.obj_pos(oid) for oid in self.objs}
        for oid, o in self.objs.items():
            p = pos[oid]
            o.x, o.y = to_cm(p[0], p[1])
            if s.held == oid:
                o.loc = "held"
                continue

            loc = "table"
            for r in self.recs.values():
                X, Y = from_cm(r.x, r.y)
                if max(abs(p[0] - X), abs(p[1] - Y)) < TRAY_IN + 0.004 and p[2] < 0.12:
                    loc = r.rid

            # Not in a tray: is it stacked on a block? (A stack in a tray counts as in the tray only for its bottom.)
            if loc == "table":
                h, best = s.half_h(oid), -1.0
                for b, q in pos.items():  # the highest block directly below this object
                    if b == oid or s.held == b or self.objs[b].name != "block":
                        continue
                    hb = s.half_h(b)
                    if (
                        max(abs(p[0] - q[0]), abs(p[1] - q[1])) < hb + 0.006
                        and p[2] - h > q[2] + hb * 0.6
                        and q[2] > best
                    ):
                        loc, best = f"on:{b}", q[2]
            o.loc = loc
        self.held = s.held

    # --- Primitives through the simulator ---

    def do_pick(self, oid, seen=None, slip_p=0.0):
        prev = self.objs[oid].loc
        if not self.accessible(oid):
            ok, dt, why = False, 0.5, "something is on top of it"
            self.sim.step_for(0.5)
        else:
            ok, dt, why = self.sim.pick(oid, seen=seen, slip_p=slip_p)
        self.sync()
        if ok:
            self.held_from = prev
        self.event = ("picked up", oid, None) if ok else ("pick failed", oid, why)
        self.t = self.sim.t
        return ok, dt

    def do_place(self, dest):
        oid = self.held
        o = self.objs[oid]
        X, Y, z = self.place_target(dest)
        dt = self.sim.place((X, Y), z)
        self.sync()
        landed = o.loc
        self.event = ("placed", oid, landed)
        self.t = self.sim.t
        return True, dt

    def place_target(self, dest):
        """(X, Y, z_surface) the place controller aims at for a destination option."""
        oid = self.held
        if dest.startswith("on:") and (not self.accessible(dest[3:]) or dest[3:] == oid):
            dest = "table"
        if dest == "table":
            x, y = self.free_spot(near=oid)
            X, Y = from_cm(x, y)
            z = 0.0
        elif dest.startswith("on:"):
            q = self.sim.obj_pos(dest[3:])
            X, Y = q[0], q[1]
            z = q[2] + self.sim.half_h(dest[3:])
        else:
            # Aim at the emptiest of 9 spots inside the tray, preferring the centre.
            r = self.recs[dest]
            Xc, Yc = from_cm(r.x, r.y)
            inside = [self.sim.obj_pos(b)[:2] for b, ob in self.objs.items() if ob.loc == dest and b != oid]
            cands = [(Xc + dx, Yc + dy) for dx in (-0.038, 0, 0.038) for dy in (-0.038, 0, 0.038)]

            def clear(c):
                gap = min([np.hypot(c[0] - q[0], c[1] - q[1]) for q in inside] or [1.0])
                return gap - 0.15 * np.hypot(c[0] - Xc, c[1] - Yc)

            X, Y = max(cands, key=clear)
            X += self.rng.uniform(-0.006, 0.006)
            Y += self.rng.uniform(-0.006, 0.006)
            z = 0.006
        return X, Y, z

    def disturb(self):
        """A person moves one free object to a random table spot (usually one that was already placed)."""
        cands = [o for o in self.objs.values() if o.oid != self.held and self.accessible(o.oid)]
        if not cands:
            return None
        placed = [o for o in cands if o.loc != "table"]
        o = self.rng.choice(placed if placed and self.rng.random() < 0.8 else cands)
        x, y = self.free_spot(near=o.oid)
        self.sim.teleport(o.oid, *from_cm(x, y))
        self.sync()
        self.event = ("moved by a person", o.oid, "table")
        return o.oid

    # --- Text ---

    def event_text(self, mode):
        ev = getattr(self, "event", None)
        if ev is None:
            return "episode started"
        kind, oid, extra = ev
        name = f"object {oid_num(oid)}" if mode == "image" else f"the {self.objs[oid].label()}"
        if kind == "picked up":
            return f"picked up {name}"
        if kind == "pick failed":
            return f"pick of {name} failed: {extra}"
        if kind == "moved by a person":
            return f"a person moved {name} to another spot on the table"
        return f"placed {name}; it ended up {self.where_phrase(extra, mode)}"

    def where_phrase(self, loc, mode):
        if loc == "table":
            return "on the table"
        if loc.startswith("on:"):
            b = loc[3:]
            return f"on top of object {oid_num(b)}" if mode == "image" else f"on top of the {self.objs[b].label()}"
        if loc == "held":
            return "in the gripper"
        return f"in tray {rid_letter(loc)}" if mode == "image" else f"in the {self.recs[loc].label()}"

    def describe3(self, instruction, history, mode):
        held = self.held
        if mode == "image":
            lines = [
                f"Task instruction: {instruction}",
                "",
                "Camera image (top-down view from behind the robot; the robot's left is the image's left, the robot base is "
                "at the bottom edge). Objects carry white number labels and trays carry letter labels: <image:1>",
                f"Robot gripper: holding {('object ' + str(oid_num(held))) if held else 'nothing'}.",
                f"Last event: {self.event_text(mode)}.",
            ]
            if held and self.sim.held_view is not None:
                lines.insert(
                    3,
                    f"The inset in the top-left corner of the image is a close-up of object {oid_num(held)}, "
                    "cut from the camera image taken just before it was picked up.",
                )
        else:
            lines = [
                f"Task instruction: {instruction}",
                "",
                "Coordinates are (x, y) in cm: x < 0 is the robot's left, x > 0 its right; y is the distance from the robot base.",
                f"Robot gripper: holding {('the ' + self.objs[held].label()) if held else 'nothing'}.",
                f"Last event: {self.event_text(mode)}.",
                "",
                "Trays (fixed):",
            ]
            for r in self.recs.values():
                lines.append(f"- {r.label()} at ({r.x:+.0f}, {r.y:.0f})")
            lines.append("Objects:")
            for o in self.objs.values():
                lines.append(f"- {o.label()}: {self.where(o)}")
            if mode == "both":
                lines.insert(
                    2,
                    "Camera image (top-down view from behind the robot; the robot's left is the image's left): <image:1>",
                )
        if history:
            lines += ["", "Recent robot actions: " + "; ".join(h[mode == "image"] for h in history[-4:])]
        return "\n".join(lines)

    def where(self, o):
        if self.held == o.oid:
            return "held by the robot gripper"
        if o.loc == "table":
            return f"on the table at ({o.x:+.0f}, {o.y:.0f})"
        if o.loc.startswith("on:"):
            return f"stacked on top of the {self.objs[o.loc[3:]].label()} at ({o.x:+.0f}, {o.y:.0f})"
        return f"inside the {self.recs[o.loc].label()}"


# --- Questions ---


def pick_question3(w, mode):
    def name(oid):
        return f"object {oid_num(oid)}" if mode == "image" else f"the {w.objs[oid].label()}"

    opts = [(oid, f"pick up {name(oid)}") for oid in w.objs if w.accessible(oid)]
    opts.append(("done", "the task is complete; stop"))
    return {
        "kind": "pick",
        "options": opts,
        "instructions": "Which single action should the robot take next to make progress on the task instruction? "
        "Choose an object to pick up, or choose done only if the instruction is already fully satisfied.",
    }


def place_question3(w, mode):
    o = w.objs[w.held]

    def name(oid):
        return f"object {oid_num(oid)}" if mode == "image" else f"the {w.objs[oid].label()}"

    def tray(rid):
        return f"tray {rid_letter(rid)}" if mode == "image" else f"the {w.recs[rid].label()}"

    opts = [(r.rid, f"put it in {tray(r.rid)}") for r in w.recs.values()]
    opts += [
        (f"on:{oid}", f"stack it on top of {name(oid)}")
        for oid in w.objs
        if oid != o.oid and w.accessible(oid) and o.name == "block" and w.objs[oid].name == "block"
    ]
    opts.append(("table", "put it down on a free spot on the table"))
    return {
        "kind": "place",
        "options": opts,
        "instructions": f"The robot is holding {name(o.oid)}. Where should it put it to make progress on the task instruction?",
    }


def question3(w, mode):
    return place_question3(w, mode) if w.held else pick_question3(w, mode)


def valid3(w, task):
    return task.valid_places(w.held) if w.held else task.valid_picks()


# --- Set-of-Mark labels ---


_FONT = None


def _font(sz):
    global _FONT
    if _FONT is None:
        for p in [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]:
            if os.path.exists(p):
                _FONT = ImageFont.truetype(p, sz)
                break
        else:
            try:
                _FONT = ImageFont.load_default(size=sz)
            except TypeError:
                _FONT = ImageFont.load_default()
    return _FONT


VIEW_CROP, VIEW_SIZE = 40, 80  # px: square cut around an object, and the size it is shown at


def object_view(frame, sim, pos, half_h):
    """Close-up of the object at pos, cut from an unlabelled camera frame."""
    u, v = sim.project([pos[0], pos[1], pos[2] + 0.5 * half_h])
    h = VIEW_CROP // 2
    box = (round(u) - h, round(v) - h, round(u) + h, round(v) + h)
    return Image.fromarray(frame).crop(box).resize((VIEW_SIZE, VIEW_SIZE), Image.LANCZOS)


def marked_image(w, sim, objs_too=True):
    """Camera image with Set-of-Mark labels (letters on trays, numbers on objects), as a PIL image."""
    img = Image.fromarray(sim.render("obs"))
    dr = ImageDraw.Draw(img)
    f = _font(15)

    for r in w.recs.values():
        X, Y = from_cm(r.x, r.y)
        uv = sim.project([X - TRAY_IN - 0.012, Y + TRAY_IN + 0.012, 0.03])
        if uv is None:
            continue
        u, v = uv
        dr.rectangle([u - 9, v - 9, u + 9, v + 9], fill=(20, 20, 20), outline=(255, 255, 255))
        dr.text((u, v), rid_letter(r.rid), fill=(255, 255, 255), font=f, anchor="mm")

    if objs_too:
        for oid in w.objs:
            if sim.held == oid:
                continue
            p = sim.obj_pos(oid)
            uv = sim.project([p[0], p[1], p[2] + sim.half_h(oid)])
            if uv is None:
                continue
            u, v = uv[0] + 13, uv[1] - 13
            if not (0 <= u < img.width and 0 <= v < img.height):
                continue
            dr.ellipse([u - 9, v - 9, u + 9, v + 9], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
            dr.text((u, v + 0.5), str(oid_num(oid)), fill=(0, 0, 0), font=f, anchor="mm")

    # Inset: what the held object looked like before it was picked, with its number.
    if sim.held and sim.held_view is not None:
        img.paste(sim.held_view, (2, 2))
        dr.rectangle([1, 1, VIEW_SIZE + 2, VIEW_SIZE + 2], outline=(255, 255, 255), width=2)
        dr.ellipse([4, 4, 22, 22], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        dr.text((13, 13.5), str(oid_num(sim.held)), fill=(0, 0, 0), font=f, anchor="mm")
    return img


# --- Task generation ---


def _objs(rng, k, shapes=SHAPES, colors=OBJ_COLORS):
    out = []
    while len(out) < k:
        o = Obj3(f"o{len(out)}", rng.choice(shapes), rng.choice(colors), rng.choice(SIZES), "")
        o.category = o.name
        if (o.name, o.color) in {(a.name, a.color) for a in out}:
            continue  # labels stay unambiguous without size
        out.append(o)
    return out


def _recs(rng, colors):
    slots = TRAY_SLOTS_CM[:]
    rng.shuffle(slots)
    return [Rec3(f"r{i}", "tray", c, *slots[i]) for i, c in enumerate(colors)]


def make_task3(family, rng: random.Random):
    """Returns a task whose world is a World3 (simulator not yet attached)."""
    if family == "color_match":
        cols = rng.sample(OBJ_COLORS, rng.randint(2, 3))
        recs = _recs(rng, cols)
        objs = _objs(rng, rng.randint(4, 6))
        if not any(o.color in cols for o in objs):
            objs[0].color = cols[0]
        w = World3(objs, recs, rng)
        target = {o.oid: [r.rid for r in recs if r.color == o.color] for o in objs if o.color in cols}
        forbid = {o.oid: [r.rid for r in recs] for o in objs if o.color not in cols}
        instr = rng.choice(
            [
                "Put every object into the tray that has the same color as the object; objects without a matching tray stay on the table.",
                "Sort the objects by color: each object goes into the tray of its own color. Leave objects whose color has no tray on the table.",
                "Place each object in the matching-color tray, if there is one.",
            ]
        )
        t = AssignTask(w, instr, target, forbid)
    elif family == "shape_sort":
        a, b = rng.sample(SHAPES, 2)
        recs = _recs(rng, rng.sample(TRAY_NEUTRAL, 2))
        objs = _objs(rng, rng.randint(5, 6))
        if not any(o.name in (a, b) for o in objs):
            objs[0].name = a
        w = World3(objs, recs, rng)
        target = {o.oid: [recs[0].rid] if o.name == a else [recs[1].rid] for o in objs if o.name in (a, b)}
        forbid = {o.oid: [r.rid for r in recs] for o in objs if o.name not in (a, b)}
        pl = {"block": "blocks", "ball": "balls", "can": "cans"}
        instr = f"Put all the {pl[a]} into the {recs[0].label()} and all the {pl[b]} into the {recs[1].label()}. Leave everything else on the table."
        t = AssignTask(w, instr, target, forbid)
    elif family in ("attribute", "negation"):
        recs = _recs(rng, [rng.choice(TRAY_NEUTRAL)])
        objs = _objs(rng, rng.randint(5, 6))
        w = World3(objs, recs, rng)
        r = recs[0]
        kind = rng.choice(["color", "size", "shape"])
        if kind == "color":
            c = rng.choice(sorted({o.color for o in objs}))
            pred = lambda o, c=c: o.color == c
            phrase = f"{c} objects"
        elif kind == "size":
            s = rng.choice(SIZES)
            pred = lambda o, s=s: o.size == s
            phrase = f"{s} objects"
        else:
            s = rng.choice(sorted({o.name for o in objs}))
            pred = lambda o, s=s: o.name == s
            phrase = {"block": "blocks", "ball": "balls", "can": "cans"}[s]
        if family == "attribute":
            instr = f"Put all the {phrase} into the {r.label()}; nothing else should go in it."
            sel = pred
        else:
            instr = f"Put everything except the {phrase} into the {r.label()}."
            sel = lambda o, p=pred: not p(o)
        target = {o.oid: [r.rid] for o in objs if sel(o)}
        forbid = {o.oid: [r.rid] for o in objs if not sel(o)}
        if not target or not forbid:
            return make_task3(family, rng)
        t = AssignTask(w, instr, target, forbid)
    elif family == "stack_order":
        n = rng.randint(3, 4)
        cols = rng.sample(OBJ_COLORS, n)
        sizes = ["large", "medium", "small"] if n == 3 else ["large", "large", "medium", "small"]
        objs = [Obj3(f"o{i}", "block", cols[i], sizes[i], "block") for i in range(n)]
        w = World3(objs, [], rng)
        if n == 3 and rng.random() < 0.5:
            order = [o.oid for o in sorted(objs, key=lambda o: -SIZE_RANK[o.size])]
            instr = "Stack all the blocks into a single tower with the largest block at the bottom and the smallest block on top."
        else:
            order = [o.oid for o in objs]
            rng.shuffle(order)
            # Keep it physically sensible: never a large block on top of a small one.
            order = sorted(order, key=lambda i: -SIZE_RANK[w.objs[i].size])
            instr = (
                "Build one tower: "
                + ", then ".join(f"the {w.objs[i].color} block" for i in order)
                + " (first named at the bottom, last named on top)."
            )
        t = StackTask(w, instr, order)
        t._prestack = rng.random() < 0.4
    elif family == "region":
        recs = _recs(rng, [rng.choice(TRAY_NEUTRAL)])
        objs = _objs(rng, rng.randint(5, 6))
        w = World3(objs, recs, rng)
        side = rng.choice(["left", "right", "front", "back"])
        pred = {
            "left": lambda o: o.x < 0,
            "right": lambda o: o.x > 0,
            "front": lambda o: o.y < 48,
            "back": lambda o: o.y > 54,
        }[side]
        desc = {
            "left": "on the robot's left half of the table",
            "right": "on the robot's right half of the table",
            "front": "in the half of the table nearer to the robot",
            "back": "in the half of the table farther from the robot",
        }[side]
        instr = f"Clear the {side} side: every object lying on the table {desc} must be put into the {recs[0].label()}."
        t = PredicateTask(w, instr, pred, recs[0].rid, "region")
    elif family == "proximity":
        recs = _recs(rng, rng.sample(OBJ_COLORS, 2))
        objs = _objs(rng, rng.randint(5, 6))
        w = World3(objs, recs, rng)
        r = recs[0]
        rad = rng.choice([20, 25])
        pred = lambda o, r=r, rad=rad: math.hypot(o.x - r.x, o.y - r.y) < rad
        instr = f"Every object lying on the table within {rad} cm of the {r.label()} must be put into the {r.label()}."
        t = PredicateTask(w, instr, pred, r.rid, "proximity")
    elif family == "count":
        recs = _recs(rng, [rng.choice(TRAY_NEUTRAL)])
        shape = rng.choice(SHAPES)
        objs = _objs(rng, 3, [shape]) + _objs(rng, 3, [s for s in SHAPES if s != shape])
        for i, o in enumerate(objs):
            o.oid = f"o{i}"
        w = World3(objs, recs, rng)
        members = [o.oid for o in objs if o.name == shape]
        n = rng.randint(1, 2)
        pl = {"block": "blocks", "ball": "balls", "can": "cans"}[shape]
        instr = f"The {recs[0].label()} must end up containing exactly {n} {pl} (any of them). Do not put anything else in it."
        t = CountTask(w, instr, members, recs[0].rid, n)
        t._prefill = rng.random() < 0.3
    else:
        raise ValueError(family)
    t.family = family
    return t


def build_sim(task, rng, **kw):
    """Lay the objects out, create the MuJoCo world and attach it to the task's World3."""
    w = task.w
    for o in w.objs.values():
        o.loc = "pending"
    specs = []

    # Some stack tasks start with one block already on another; some count tasks start with a full tray.
    pre = {}
    if getattr(task, "_prestack", False):
        a, b = rng.sample(task.order, 2)
        if SIZE_RANK[w.objs[b].size] <= SIZE_RANK[w.objs[a].size]:
            pre[b] = a
    prefill = []
    if getattr(task, "_prefill", False):
        prefill = task.members[: task.n + 1]

    tray_spots = {}
    for o in w.objs.values():
        if o.oid in pre:
            continue
        if o.oid in prefill:
            r = w.recs[task.rid]
            k = tray_spots.get(r.rid, 0)
            tray_spots[r.rid] = k + 1
            dx, dy = [(-3, -3), (3, 3), (-3, 3), (3, -3)][k % 4]
            o.x, o.y, o.loc = r.x + dx, r.y + dy, r.rid
            z = 0.006
        else:
            o.x, o.y = w.free_spot()
            o.loc = "table"
            z = 0.0
        X, Y = from_cm(o.x, o.y)
        specs.append(
            dict(
                oid=o.oid, shape=o.name, size=o.size, color=o.color, pos=(X, Y), z=z, yaw=rng.uniform(-math.pi, math.pi)
            )
        )

    # Pre-stacked blocks go directly on top of their base.
    for b, a in pre.items():
        sa = next(s for s in specs if s["oid"] == a)
        ha = SIZE_M["block"][w.objs[a].size]
        specs.append(
            dict(
                oid=b,
                shape="block",
                size=w.objs[b].size,
                color=w.objs[b].color,
                pos=sa["pos"],
                z=sa["z"] + 2 * ha + 0.001,
                yaw=sa["yaw"],
            )
        )

    specs.sort(key=lambda s: int(s["oid"][1:]))
    recs = [dict(rid=r.rid, color=r.color, pos=from_cm(r.x, r.y)) for r in w.recs.values()]
    sim = Sim(specs, recs, rng, **kw)
    w.sim = sim
    w.sync()
    w.t = sim.t
    return sim
