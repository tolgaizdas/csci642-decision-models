"""Task goals and the always-correct ("oracle") labels for SkillTable.

These classes decide, from the current symbolic state, which pick / place options make progress toward the goal.
The simulator uses them to label training data, to score every decision and to check success.
Copied unchanged from the phase-1 simulator (dmrobot/env.py); only the parts the 3D world uses are kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SIZE_RANK = {"small": 0, "medium": 1, "large": 2}


@dataclass
class Obj:
    oid: str
    name: str  # e.g. "block", "ball", "can"
    color: str
    size: str
    category: str
    tags: set = field(default_factory=set)
    x: float = 0.0
    y: float = 0.0
    loc: str = "table"  # "table", a tray id, or "on:<oid>" (stacked on another object)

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
    """Symbolic world state. The 3D subclass (tasks3d.World3) re-reads it from the physics after every action."""

    def __init__(self, objs, recs, rng):
        self.objs = {o.oid: o for o in objs}
        self.recs = {r.rid: r for r in recs}
        self.rng = rng
        self.held: str | None = None
        self.held_from: str | None = None
        self.t = 0.0  # simulated seconds

    def on_top_of(self, oid):
        return [o for o in self.objs.values() if o.loc == f"on:{oid}"]

    def accessible(self, oid):
        return self.held != oid and not self.on_top_of(oid)

    def stack_below(self, oid):
        """Objects under oid, bottom first."""
        chain, o = [], self.objs[oid]
        while o.loc.startswith("on:"):
            o = self.objs[o.loc[3:]]
            chain.append(o.oid)
        return list(reversed(chain))

    def tower_of(self, oid):
        """The full tower containing oid, bottom first."""
        bottom = (self.stack_below(oid) or [oid])[0]
        chain, cur = [bottom], bottom
        while True:
            up = self.on_top_of(cur)
            if not up:
                return chain
            cur = up[0].oid
            chain.append(cur)


# --- Task families ---


class Task:
    family = "base"

    def __init__(self, w: World, instruction: str):
        self.w, self.instruction = w, instruction

    def bad_objects(self):
        """Objects whose current location violates the goal."""
        raise NotImplementedError

    def good_dests(self, oid):
        """Destinations that satisfy the goal for this object."""
        raise NotImplementedError

    def satisfied(self):
        return self.w.held is None and not self.bad_objects()

    def valid_picks(self):
        if self.satisfied():
            return ["done"]
        if self.w.held:
            return []
        return [
            oid for oid in self.bad_objects() if self.w.accessible(oid) and self.can_pick_now(oid)
        ] or self.unblockers()

    def can_pick_now(self, oid):
        return True

    def unblockers(self):
        """Objects whose removal unblocks a bad object (e.g. things stacked on it)."""
        out = []
        for oid in self.bad_objects():
            for top in self.w.tower_of(oid)[::-1]:
                if self.w.accessible(top) and top != oid:
                    out.append(top)
                    break
        return sorted(set(out))

    def valid_places(self, oid):
        g = self.good_dests(oid)
        return g if g else ["table"]

    def optimal_steps(self):
        return 2 * len(self.bad_objects()) + 1


def _in(w, oid, rid):
    return w.objs[oid].loc == rid


class AssignTask(Task):
    """Each object has a set of acceptable trays (target) or must stay out of some (forbid)."""

    def __init__(self, w, instruction, target: dict, forbid: dict | None = None):
        super().__init__(w, instruction)
        self.target, self.forbid = target, forbid or {}

    def bad_objects(self):
        bad = []
        for oid, o in self.w.objs.items():
            if oid == self.w.held:
                continue
            if oid in self.target and o.loc not in self.target[oid]:
                bad.append(oid)
            elif oid in self.forbid and o.loc in self.forbid[oid]:
                bad.append(oid)
        return bad

    def good_dests(self, oid):
        if oid in self.target:
            return list(self.target[oid])
        return ["table"]


class PredicateTask(AssignTask):
    """Goal recomputed from the current state (spatial / region tasks): pred(obj) -> must go into rec."""

    def __init__(self, w, instruction, pred, rid, family):
        Task.__init__(self, w, instruction)
        self.pred, self.rid, self.family = pred, rid, family
        self.forbid = {}

    @property
    def target(self):
        return {
            oid: [self.rid]
            for oid, o in self.w.objs.items()
            if o.loc == "table" and self.pred(o) and not self.w.on_top_of(oid)
        }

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
                if w.objs[b].loc == f"on:{a}":
                    n += 1
                else:
                    break
        return n

    def bad_objects(self):
        k = self.correct_prefix()
        return [oid for oid in self.order[k:] if oid != self.w.held] if k < len(self.order) else []

    def valid_picks(self):
        if self.satisfied():
            return ["done"]
        if self.w.held:
            return []
        k = self.correct_prefix()
        if k == 0:
            # The base is not on the table (stacked on something or elsewhere): clear it.
            return [self.w.tower_of(self.order[0])[-1]]

        # Anything sitting on the correct prefix must be removed first.
        nxt = self.order[k]
        blockers = self.w.on_top_of(self.order[k - 1])
        if blockers:
            return [self.w.tower_of(blockers[0].oid)[-1]]
        if self.w.accessible(nxt):
            return [nxt]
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
        if c < self.n:
            return [m for m in self.members if not _in(self.w, m, self.rid) and m != self.w.held]
        if c > self.n:
            return [m for m in self.members if _in(self.w, m, self.rid)]
        return []

    def satisfied(self):
        return self.w.held is None and self.count() == self.n

    def valid_picks(self):
        if self.satisfied():
            return ["done"]
        if self.w.held:
            return []
        return [m for m in self.bad_objects() if self.w.accessible(m)]

    def good_dests(self, oid):
        return [self.rid] if (oid in self.members and self.count() < self.n) else ["table"]

    def optimal_steps(self):
        return 2 * abs(self.count() - self.n) + 1
