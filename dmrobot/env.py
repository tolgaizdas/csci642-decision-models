"""SkillTable: a skill-level, language-conditioned tabletop rearrangement simulator.

The robot acts through two primitives, pick(object) and place(destination), executed by an assumed low-level
controller (motion takes simulated time). Every step the policy answers one discrete question:
  * pick:  which object to pick next (or "done")
  * place: where to put the object it is holding
Task families express goals in natural language; each family owns an oracle that returns the set of actions that
make progress, so we can score any decision and auto-label data. Dynamic events (grasp slips, a "human" moving
objects) make the task non-stationary, which is where decision latency starts to matter.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------------------------- vocabulary
# name -> (category, colors it can take, default size, tags)
ITEMS = {
    "apple": ("fruit", ["red", "green"], "small", {"edible"}),
    "banana": ("fruit", ["yellow"], "medium", {"edible"}),
    "lemon": ("fruit", ["yellow"], "small", {"edible"}),
    "orange": ("fruit", ["orange"], "small", {"edible"}),
    "strawberry": ("fruit", ["red"], "small", {"edible"}),
    "pear": ("fruit", ["green"], "small", {"edible"}),
    "plum": ("fruit", ["purple"], "small", {"edible"}),
    "peach": ("fruit", ["orange"], "small", {"edible"}),
    "cookie": ("snack", ["brown"], "small", {"edible"}),
    "bread roll": ("snack", ["brown"], "medium", {"edible"}),
    "hammer": ("tool", ["gray", "red"], "large", set()),
    "wrench": ("tool", ["gray"], "medium", set()),
    "screwdriver": ("tool", ["yellow", "red", "blue"], "medium", {"sharp"}),
    "pliers": ("tool", ["red", "blue"], "medium", set()),
    "tape measure": ("tool", ["yellow"], "small", set()),
    "knife": ("kitchenware", ["gray"], "medium", {"sharp"}),
    "scissors": ("stationery", ["blue", "orange"], "medium", {"sharp"}),
    "mug": ("kitchenware", ["white", "blue", "green"], "medium", {"fragile"}),
    "wine glass": ("kitchenware", ["clear"], "medium", {"fragile"}),
    "egg": ("food", ["white", "brown"], "small", {"fragile", "edible"}),
    "spoon": ("kitchenware", ["gray"], "small", set()),
    "rubber duck": ("toy", ["yellow"], "small", set()),
    "toy car": ("toy", ["red", "blue", "green"], "small", set()),
    "tennis ball": ("toy", ["green", "yellow"], "small", set()),
    "teddy bear": ("toy", ["brown"], "large", set()),
    "marker": ("stationery", ["red", "blue", "green", "purple"], "small", set()),
    "stapler": ("stationery", ["black", "red"], "medium", set()),
}
# held-out object names (never used when generating training data)
HELDOUT_ITEMS = {"peach", "bread roll", "tape measure", "wine glass", "teddy bear", "stapler"}
BLOCK_COLORS = ["red", "green", "blue", "yellow", "purple", "orange"]
SIZES = ["small", "medium", "large"]
SIZE_RANK = {"small": 0, "medium": 1, "large": 2}
REC_KINDS = ["bowl", "basket", "box", "tray", "bin"]

TABLE_X, TABLE_Y = (-45.0, 45.0), (30.0, 85.0)  # cm; x<0 is the robot's left, y is distance from the robot base
GRIPPER_HOME = (0.0, 20.0)


@dataclass
class Obj:
    oid: str
    name: str            # e.g. "apple", "block"
    color: str
    size: str
    category: str
    tags: set = field(default_factory=set)
    x: float = 0.0
    y: float = 0.0
    loc: str = "table"   # "table", a receptacle id, or "on:<oid>" (stacked on another object)

    def label(self):
        return f"{self.size} {self.color} {self.name}" if self.name == "block" else f"{self.color} {self.name}"


@dataclass
class Rec:
    rid: str
    kind: str
    color: str
    x: float
    y: float

    def label(self):
        return f"{self.color} {self.kind}"


class World:
    def __init__(self, objs, recs, rng):
        self.objs = {o.oid: o for o in objs}
        self.recs = {r.rid: r for r in recs}
        self.rng = rng
        self.held: str | None = None
        self.held_from: str | None = None
        self.gripper = GRIPPER_HOME
        self.t = 0.0                  # simulated seconds
        self.last_event = "episode started"

    # ---- queries
    def on_top_of(self, oid):
        return [o for o in self.objs.values() if o.loc == f"on:{oid}"]

    def accessible(self, oid):
        o = self.objs[oid]
        return self.held != oid and not self.on_top_of(oid)

    def stack_below(self, oid):
        """objects under oid, bottom first"""
        chain, o = [], self.objs[oid]
        while o.loc.startswith("on:"):
            o = self.objs[o.loc[3:]]
            chain.append(o.oid)
        return list(reversed(chain))

    def tower_of(self, oid):
        """the full tower containing oid, bottom first"""
        bottom = (self.stack_below(oid) or [oid])[0]
        chain, cur = [bottom], bottom
        while True:
            up = self.on_top_of(cur)
            if not up: return chain
            cur = up[0].oid; chain.append(cur)

    def free_spot(self, near=None):
        for _ in range(200):
            x = self.rng.uniform(*TABLE_X); y = self.rng.uniform(*TABLE_Y)
            if all(math.hypot(x - r.x, y - r.y) > 14 for r in self.recs.values()) and \
               all(o.loc != "table" or math.hypot(x - o.x, y - o.y) > 7 for o in self.objs.values()):
                return x, y
        return self.rng.uniform(*TABLE_X), self.rng.uniform(*TABLE_Y)

    def where(self, o: Obj):
        if self.held == o.oid: return "held by the robot gripper"
        if o.loc == "table": return f"on the table at ({o.x:+.0f}, {o.y:.0f})"
        if o.loc.startswith("on:"): return f"stacked on top of the {self.objs[o.loc[3:]].label()} at ({o.x:+.0f}, {o.y:.0f})"
        return f"inside the {self.recs[o.loc].label()}"

    def describe(self, instruction, history=None):
        lines = [f"Task instruction: {instruction}", "",
                 "Coordinates are (x, y) in cm: x < 0 is the robot's left, x > 0 its right; y is the distance from the robot base.",
                 f"Robot gripper: holding {('the ' + self.objs[self.held].label()) if self.held else 'nothing'}.",
                 f"Last event: {self.last_event}.", "", "Containers (fixed):"]
        for r in self.recs.values():
            lines.append(f"- {r.label()} at ({r.x:+.0f}, {r.y:.0f})")
        lines.append("Objects:")
        for o in self.objs.values():
            extra = f", {o.size}" if o.name != "block" else ""
            lines.append(f"- {o.label()}{extra}: {self.where(o)}")
        if history:
            lines += ["", "Recent robot actions: " + "; ".join(history[-4:])]
        return "\n".join(lines)

    # ---- dynamics
    def move_time(self, x, y):
        d = math.hypot(x - self.gripper[0], y - self.gripper[1])
        self.gripper = (x, y)
        return 1.2 + d / 30.0  # fixed grasp/release overhead + travel at 30 cm/s

    def pos_of_dest(self, dest):
        if dest == "table": return self.free_spot()
        if dest.startswith("on:"):
            b = self.objs[dest[3:]]; return b.x, b.y
        r = self.recs[dest]; return r.x, r.y

    def do_pick(self, oid, seen_xy=None, slip_p=0.0):
        """Returns (ok, seconds). seen_xy: where the policy believed the object was (stale observations miss)."""
        o = self.objs[oid]
        tx, ty = seen_xy if seen_xy is not None else (o.x, o.y)
        dt = self.move_time(tx, ty)
        if not self.accessible(oid) or math.hypot(tx - o.x, ty - o.y) > 3.0:
            self.last_event = f"pick of the {o.label()} failed: nothing was there to grasp"
            return False, dt
        if self.rng.random() < slip_p:
            self.last_event = f"pick of the {o.label()} failed: the grasp slipped and the object stayed where it was"
            return False, dt
        self.held = oid
        self.held_from = o.loc
        o.loc = "held"
        self.last_event = f"picked up the {o.label()}"
        return True, dt

    def do_place(self, dest):
        o = self.objs[self.held]
        if dest.startswith("on:") and (not self.accessible(dest[3:]) or dest[3:] == o.oid):
            dest = "table"
        x, y = self.pos_of_dest(dest)
        dt = self.move_time(x, y)
        o.x, o.y, o.loc = x, y, dest
        if dest in self.recs:  # jitter inside the container
            o.x += self.rng.uniform(-3, 3); o.y += self.rng.uniform(-3, 3)
        self.held = None
        self.last_event = f"placed the {o.label()} {dest_phrase(self, dest)}"
        return True, dt

    def disturb(self):
        """A person moves one random object (prefer ones inside containers/towers) to a random table spot."""
        cands = [o for o in self.objs.values() if o.oid != self.held and self.accessible(o.oid)]
        if not cands: return None
        placed = [o for o in cands if o.loc != "table"]
        o = self.rng.choice(placed if placed and self.rng.random() < 0.8 else cands)
        o.x, o.y = self.free_spot(); o.loc = "table"
        self.last_event = f"a person moved the {o.label()} to the table at ({o.x:+.0f}, {o.y:.0f})"
        return o.oid


def dest_phrase(w, dest):
    if dest == "table": return "on the table"
    if dest.startswith("on:"): return f"on top of the {w.objs[dest[3:]].label()}"
    return f"in the {w.recs[dest].label()}"


# ----------------------------------------------------------------------------------------------- task families
class Task:
    family = "base"
    max_steps_factor = 2.5

    def __init__(self, w: World, instruction: str):
        self.w, self.instruction = w, instruction

    # oracle API --------------------------------------------------------------------------------
    def bad_objects(self):  # objects whose current location violates the goal
        raise NotImplementedError

    def good_dests(self, oid):  # destinations that satisfy the goal for this object
        raise NotImplementedError

    def satisfied(self):
        return self.w.held is None and not self.bad_objects()

    def valid_picks(self):
        if self.satisfied(): return ["done"]
        if self.w.held: return []
        return [oid for oid in self.bad_objects() if self.w.accessible(oid) and self.can_pick_now(oid)] or self.unblockers()

    def can_pick_now(self, oid):
        return True

    def unblockers(self):  # objects whose removal unblocks a bad object (e.g., things stacked on it)
        out = []
        for oid in self.bad_objects():
            for top in self.w.tower_of(oid)[::-1]:
                if self.w.accessible(top) and top != oid: out.append(top); break
        return sorted(set(out))

    def valid_places(self, oid):
        g = self.good_dests(oid)
        return g if g else ["table"]

    def optimal_steps(self):
        return 2 * len(self.bad_objects()) + 1


def _in(w, oid, rid):
    return w.objs[oid].loc == rid


class AssignTask(Task):
    """Each object has a set of acceptable containers (target) or must stay out of some (forbid)."""
    def __init__(self, w, instruction, target: dict, forbid: dict | None = None):
        super().__init__(w, instruction)
        self.target, self.forbid = target, forbid or {}

    def bad_objects(self):
        bad = []
        for oid, o in self.w.objs.items():
            if oid == self.w.held: continue
            if oid in self.target and o.loc not in self.target[oid]: bad.append(oid)
            elif oid in self.forbid and o.loc in self.forbid[oid]: bad.append(oid)
        return bad

    def good_dests(self, oid):
        if oid in self.target: return list(self.target[oid])
        return ["table"]


class PredicateTask(AssignTask):
    """Goal recomputed from the current state (spatial / region tasks): pred(obj) -> must go into rec."""
    def __init__(self, w, instruction, pred, rid, family):
        Task.__init__(self, w, instruction)
        self.pred, self.rid, self.family = pred, rid, family
        self.forbid = {}

    @property
    def target(self):
        return {oid: [self.rid] for oid, o in self.w.objs.items()
                if o.loc == "table" and self.pred(o) and not self.w.on_top_of(oid)}

    def bad_objects(self):
        return [oid for oid in self.target if oid != self.w.held]

    def good_dests(self, oid):
        o = self.w.objs[oid]
        return [self.rid] if (self.pred(o) or self.w.held_from == self.rid) else ["table"]


class StackTask(Task):
    family = "stack_order"

    def __init__(self, w, instruction, order):
        super().__init__(w, instruction)
        self.order = order  # bottom -> top

    def correct_prefix(self):
        w, n = self.w, 0
        if w.objs[self.order[0]].loc == "table":
            n = 1
            for a, b in zip(self.order, self.order[1:]):
                if w.objs[b].loc == f"on:{a}": n += 1
                else: break
        return n

    def bad_objects(self):
        k = self.correct_prefix()
        return [oid for oid in self.order[k:] if oid != self.w.held] if k < len(self.order) else []

    def valid_picks(self):
        if self.satisfied(): return ["done"]
        if self.w.held: return []
        k = self.correct_prefix()
        if k == 0:
            # the base is not on the table: it is stacked on something / elsewhere -> clear it
            base = self.order[0]
            tower = self.w.tower_of(base)
            top = tower[-1]
            return [top] if top != base or self.w.accessible(base) else [top]
        nxt = self.order[k]
        # anything sitting on the correct prefix must be removed first
        top_prefix = self.order[k - 1]
        blockers = self.w.on_top_of(top_prefix)
        if blockers:
            return [self.w.tower_of(blockers[0].oid)[-1]]
        if self.w.accessible(nxt): return [nxt]
        return [self.w.tower_of(nxt)[-1]]

    def good_dests(self, oid):
        k = self.correct_prefix()
        if k == 0:
            return ["table"]
        if k < len(self.order) and oid == self.order[k]:
            return [f"on:{self.order[k - 1]}"]
        return ["table"]

    def optimal_steps(self):
        return 2 * len(self.order) + 1


class CountTask(Task):
    family = "count"

    def __init__(self, w, instruction, members, rid, n):
        super().__init__(w, instruction)
        self.members, self.rid, self.n = members, rid, n

    def count(self):
        return sum(_in(self.w, m, self.rid) for m in self.members)

    def bad_objects(self):
        c = self.count()
        if c < self.n: return [m for m in self.members if not _in(self.w, m, self.rid) and m != self.w.held]
        if c > self.n: return [m for m in self.members if _in(self.w, m, self.rid)]
        return []

    def satisfied(self):
        return self.w.held is None and self.count() == self.n

    def valid_picks(self):
        if self.satisfied(): return ["done"]
        if self.w.held: return []
        return [m for m in self.bad_objects() if self.w.accessible(m)]

    def good_dests(self, oid):
        return [self.rid] if (oid in self.members and self.count() < self.n) else ["table"]

    def optimal_steps(self):
        return 2 * abs(self.count() - self.n) + 1


# ----------------------------------------------------------------------------------------------- scene/task generation
FAMILIES = ["color_match", "category_sort", "attribute", "negation", "stack_order", "region", "proximity",
            "commonsense", "count"]
# families held out from fine-tuning data (to test generalisation)
HELDOUT_FAMILIES = {"negation", "proximity", "commonsense"}


def _mk_item(rng, oid, allowed_names):
    name = rng.choice(allowed_names)
    cat, colors, size, tags = ITEMS[name]
    return Obj(oid, name, rng.choice(colors), size, cat, set(tags))


def _place_recs(rng, kinds_colors):
    slots = [(-32, 75), (32, 75), (-32, 38), (32, 38), (0, 80)]
    rng.shuffle(slots)
    return [Rec(f"r{i}", k, c, *slots[i]) for i, (k, c) in enumerate(kinds_colors)]


def _scatter(w):
    for o in w.objs.values():
        o.x, o.y = w.free_spot(); o.loc = "table"


def _names(split):
    return [n for n in ITEMS if (n in HELDOUT_ITEMS) == (split == "heldout_items")] if split == "heldout_items" else \
           [n for n in ITEMS if n not in HELDOUT_ITEMS]


def make_task(family, rng: random.Random, item_split="train"):
    task, fam = _make_task(family, rng, item_split)
    task.family = fam
    return task, fam


def _make_task(family, rng: random.Random, item_split="train"):
    names = [n for n in ITEMS if n not in HELDOUT_ITEMS] if item_split == "train" else list(ITEMS)

    def items(k, pool=None):
        pool = pool or names
        out, used = [], set()
        while len(out) < k:
            o = _mk_item(rng, f"o{len(out)}", pool)
            if o.label() in used: continue
            used.add(o.label()); out.append(o)
        return out

    if family == "color_match":
        cols = rng.sample(BLOCK_COLORS, rng.randint(2, 3))
        recs = _place_recs(rng, [("bowl", c) for c in cols])
        objs = []
        for i in range(rng.randint(4, 6)):
            objs.append(Obj(f"o{i}", "block", rng.choice(BLOCK_COLORS), rng.choice(SIZES), "block"))
        # ensure labels unique
        seen = set()
        for o in objs:
            while o.label() in seen: o.color, o.size = rng.choice(BLOCK_COLORS), rng.choice(SIZES)
            seen.add(o.label())
        w = World(objs, recs, rng); _scatter(w)
        target = {o.oid: [r.rid for r in recs if r.color == o.color] for o in objs if o.color in cols}
        instr = rng.choice(["Put every block into the bowl that has the same color as the block.",
                            "Sort the blocks by color: each block goes into the bowl of its own color; blocks without a matching bowl stay on the table.",
                            "Place each block in the matching-color bowl."])
        return AssignTask(w, instr, target, {o.oid: [r.rid for r in recs] for o in objs if o.color not in cols}), "color_match"

    if family == "category_sort":
        cats = rng.choice([("fruit", "tool"), ("toy", "tool"), ("fruit", "toy"), ("kitchenware", "stationery")])
        recs = _place_recs(rng, [(k, rng.choice(["brown", "white", "black", "gray"])) for k in rng.sample(["basket", "box", "bin", "tray"], 2)])
        pool = [n for n in names if ITEMS[n][0] in cats] + rng.sample([n for n in names if ITEMS[n][0] not in cats], 3)
        objs = items(rng.randint(5, 7), pool)
        w = World(objs, recs, rng); _scatter(w)
        target = {o.oid: [recs[cats.index(o.category)].rid] for o in objs if o.category in cats}
        forbid = {o.oid: [r.rid for r in recs] for o in objs if o.category not in cats}
        plural = {"fruit": "fruit", "tool": "tools", "toy": "toys", "kitchenware": "kitchenware items", "stationery": "stationery items"}
        instr = f"Put all the {plural[cats[0]]} into the {recs[0].label()} and all the {plural[cats[1]]} into the {recs[1].label()}. Leave everything else on the table."
        return AssignTask(w, instr, target, forbid), "category_sort"

    if family in ("attribute", "negation"):
        rec = _place_recs(rng, [(rng.choice(REC_KINDS), rng.choice(["brown", "white", "black", "gray"]))])
        objs = items(rng.randint(5, 7))
        w = World(objs, rec, rng); _scatter(w)
        r = rec[0]
        colors = sorted({o.color for o in objs})
        kind = rng.choice(["color", "size", "category"])
        if kind == "color":
            c = rng.choice(colors); pred = lambda o, c=c: o.color == c; phrase = f"{c}"
        elif kind == "size":
            s = rng.choice(["small", "medium", "large"]); pred = lambda o, s=s: o.size == s; phrase = f"{s}"
        else:
            c = rng.choice(sorted({o.category for o in objs})); pred = lambda o, c=c: o.category == c; phrase = {"fruit": "fruit", "tool": "tool"}.get(c, c)
        if family == "attribute":
            instr = f"Put every {phrase} object into the {r.label()}; nothing else should go in it." if kind != "category" else \
                    f"Put every {phrase} item into the {r.label()}; nothing else should go in it."
            sel = pred
        else:
            instr = f"Put everything except the {phrase} objects into the {r.label()}." if kind != "category" else \
                    f"Put every item that is not a {phrase} into the {r.label()}."
            sel = lambda o, p=pred: not p(o)
        target = {o.oid: [r.rid] for o in objs if sel(o)}
        forbid = {o.oid: [r.rid] for o in objs if not sel(o)}
        if not target: return _make_task(family, rng, item_split)
        return AssignTask(w, instr, target, forbid), family

    if family == "stack_order":
        n = rng.randint(3, 4)
        cols = rng.sample(BLOCK_COLORS, n)
        objs = [Obj(f"o{i}", "block", cols[i], SIZES[min(i, 2)] if n == 3 else ["small", "medium", "large", "large"][i], "block") for i in range(n)]
        if rng.random() < 0.5 and n == 3:
            order = sorted([o.oid for o in objs], key=lambda i: -SIZE_RANK[w_size(objs, i)])
            instr = "Stack all the blocks into a single tower with the largest block at the bottom and the smallest block on top."
        else:
            order = [o.oid for o in objs]; rng.shuffle(order)
            lab = {o.oid: f"{o.color}" for o in objs}
            instr = "Build one tower: " + ", then ".join(f"the {lab[i]} block" for i in order) + " (first named at the bottom, last named on top)."
        for o in objs: o.size = o.size
        w = World(objs, [], rng); _scatter(w)
        # sometimes start with a wrong partial tower
        if rng.random() < 0.4:
            a, b = rng.sample(order, 2)
            w.objs[b].loc = f"on:{a}"; w.objs[b].x, w.objs[b].y = w.objs[a].x, w.objs[a].y
        return StackTask(w, instr, order), "stack_order"

    if family == "region":
        rec = _place_recs(rng, [(rng.choice(REC_KINDS), rng.choice(["brown", "white", "black", "gray"]))])
        objs = items(rng.randint(5, 7))
        w = World(objs, rec, rng); _scatter(w)
        side = rng.choice(["left", "right", "front", "back"])
        pred = {"left": lambda o: o.x < 0, "right": lambda o: o.x > 0, "front": lambda o: o.y < 55, "back": lambda o: o.y > 60}[side]
        desc = {"left": "on the left half of the table (x < 0)", "right": "on the right half of the table (x > 0)",
                "front": "in the front part of the table (y < 55)", "back": "in the back part of the table (y > 60)"}[side]
        instr = f"Clear the {side} side: every object lying on the table {desc} must be put into the {rec[0].label()}."
        return PredicateTask(w, instr, pred, rec[0].rid, "region"), "region"

    if family == "proximity":
        recs = _place_recs(rng, [("bowl", c) for c in rng.sample(BLOCK_COLORS, 2)])
        objs = items(rng.randint(5, 7))
        w = World(objs, recs, rng); _scatter(w)
        r = recs[0]; rad = rng.choice([25, 30, 35])
        pred = lambda o, r=r, rad=rad: math.hypot(o.x - r.x, o.y - r.y) < rad
        instr = f"Every object lying on the table within {rad} cm of the {r.label()} (straight-line distance) must be put into the {r.label()}."
        t = PredicateTask(w, instr, pred, r.rid, "proximity")
        if not t.bad_objects(): return _make_task(family, rng, item_split)
        return t, "proximity"

    if family == "commonsense":
        recs = _place_recs(rng, [(k, rng.choice(["brown", "white", "black", "gray"])) for k in rng.sample(["box", "bin", "basket", "tray"], 2)])
        objs = items(rng.randint(5, 7))
        w = World(objs, recs, rng); _scatter(w)
        q = rng.choice(["edible", "sharp_fragile"])
        if q == "edible":
            sel = lambda o: "edible" in o.tags
            instr = f"Put everything that a person could eat into the {recs[0].label()}. Leave the rest on the table."
        else:
            sel = lambda o: bool({"sharp", "fragile"} & o.tags)
            instr = f"A toddler is coming: put every object that is sharp or could break into the {recs[0].label()}. Leave the rest on the table."
        target = {o.oid: [recs[0].rid] for o in objs if sel(o)}
        if not target: return _make_task(family, rng, item_split)
        forbid = {o.oid: [r.rid for r in recs] for o in objs if not sel(o)}
        return AssignTask(w, instr, target, forbid), "commonsense"

    if family == "count":
        rec = _place_recs(rng, [(rng.choice(REC_KINDS), rng.choice(["brown", "white", "black", "gray"]))])
        cat = rng.choice(["fruit", "tool", "toy"])
        pool_c = [n for n in names if ITEMS[n][0] == cat]
        objs = items(rng.randint(3, 4), pool_c) + []
        others = items(3, [n for n in names if ITEMS[n][0] != cat])
        for i, o in enumerate(others): o.oid = f"o{len(objs) + i}"
        seen = {o.label() for o in objs}
        objs += [o for o in others if o.label() not in seen]
        w = World(objs, rec, rng); _scatter(w)
        members = [o.oid for o in objs if o.category == cat]
        n = rng.randint(1, min(3, len(members) - 1))
        # sometimes start with too many inside
        if rng.random() < 0.3:
            for m in members[: n + 1]: w.objs[m].loc = rec[0].rid; w.objs[m].x, w.objs[m].y = rec[0].x, rec[0].y
        plural = {"fruit": "pieces of fruit", "tool": "tools", "toy": "toys"}[cat]
        instr = f"The {rec[0].label()} must end up containing exactly {n} {plural} (any of them). Do not put anything else in it."
        return CountTask(w, instr, members, rec[0].rid, n), "count"

    raise ValueError(family)


def w_size(objs, oid):
    return next(o.size for o in objs if o.oid == oid)


# ----------------------------------------------------------------------------------------------- decision questions
def pick_question(w: World, task: Task):
    opts = [(oid, f"pick up the {w.objs[oid].label()}") for oid in w.objs if w.accessible(oid)]
    opts.append(("done", "the task is complete; stop"))
    return {"kind": "pick",
            "instructions": "Which single action should the robot take next to make progress on the task instruction? "
                            "Choose an object to pick up, or choose done only if the instruction is already fully satisfied.",
            "options": opts}


def place_questions(w: World, task: Task):
    o = w.objs[w.held]
    opts = [(r.rid, f"put it in the {r.label()}") for r in w.recs.values()]
    opts += [(f"on:{oid}", f"stack it on top of the {w.objs[oid].label()}") for oid in w.objs
             if oid != o.oid and w.accessible(oid) and (o.name == "block" and w.objs[oid].name == "block")]
    opts.append(("table", "put it down on a free spot on the table"))
    return {"kind": "place",
            "instructions": f"The robot is holding the {o.label()}. Where should it put it to make progress on the task instruction?",
            "options": opts}


def current_question(w, task):
    return place_questions(w, task) if w.held else pick_question(w, task)


def valid_answers(w, task):
    return task.valid_places(w.held) if w.held else task.valid_picks()
