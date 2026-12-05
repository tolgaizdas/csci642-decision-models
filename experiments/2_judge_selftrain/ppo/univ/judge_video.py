"""Judge comparison video: final photos of trained policies, each judge's verdict next to the simulator's.

    python judge_video.py --raw work/maniskill_univ --summary results/maniskill_univ/new/summary.json --out judges.mp4

Photos and scores come from run_univ.sh probe (64 final photos per saved policy per task, every judge's raw score kept;
UNIV_PROBE_BASELINES=1 adds zero-shot Qwen3.5-4B and RoboReward-8B). Examples are picked by fixed rules, never by hand:

  1  near-misses the reward model accepts: simulator failure, off by at least MIN_DIST[task] cm (dist_cm, and for stacking
     not a real stack that only failed the static check), the Qwen reward model says success, and both fine-tuned
     decision models (Elephant-1 yes/no, Joey-1 margin: the PPO rewards) say failure. Largest distance first.
  2  an unseen two-arm task: simulator success that the Qwen reward model rejects and both fine-tuned decision models
     accept. Lowest reward-model score (most confident rejection) first.
  3  where the decision models are wrong: the same comparisons reversed (decision models wrong, reward model right).

Each section card states how many photos match the rule and how many match the reverse rule, so the examples can be
weighed against what was left out. The closing cards give accuracy on all probe photos and PickCube PPO results.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 15
BG, INK, INK2, RULE = (248, 247, 244), (25, 25, 25), (102, 102, 102), (222, 220, 214)
OK, BAD = (34, 139, 76), (200, 48, 40)
FONT = "/usr/share/fonts/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"

# (judge key in the probe scores, label, group, color). The decision-model variants are the ones used as PPO rewards.
JUDGES = [
    ("elephant_zs_yes", "Elephant-1, zero-shot", "Decision models", (37, 125, 224)),
    ("elephant_yesft_yes", "Elephant-1, fine-tuned", "Decision models", (244, 114, 48)),
    ("joey_zs_yes", "Joey-1, zero-shot", "Decision models", (0, 160, 128)),
    ("joey_outcomeft_margin", "Joey-1, fine-tuned (margin)", "Decision models", (214, 150, 0)),
    ("qwen4b_rm", "Qwen3.5-4B reward model", "Baselines", (220, 100, 150)),
    ("qwen9b_rm", "Qwen3.5-9B reward model", "Baselines", (160, 50, 110)),
    ("qwen_zs_yes", "Qwen3.5-4B, zero-shot", "Baselines", (120, 120, 120)),
    ("roboreward_progress", "RoboReward-8B, zero-shot", "Baselines", (80, 80, 80)),
]
FT = ("elephant_yesft_yes", "joey_outcomeft_margin")  # the fine-tuned decision models compared with the RM
RM = "qwen4b_rm"
# A failure counts as visible only if the object is at least this far (cm) from success
MIN_DIST = {"PickCube-v1": 4.0, "StackCube-v1": 3.0, "PullCube-v1": 2.0, "PlaceSphere-v1": 3.0}
TASK_NAME = {
    "PickCube-v1": "PickCube",
    "StackCube-v1": "StackCube",
    "PullCube-v1": "PullCube",
    "PlaceSphere-v1": "PlaceSphere",
    "TwoRobotStackCube-v1": "TwoRobotStackCube",
    "PokeCube-v1": "PokeCube",
    "PushCube-v1": "PushCube",
    "LiftPegUpright-v1": "LiftPegUpright",
}
NEW = {"PickCube-v1", "PlaceSphere-v1", "TwoRobotStackCube-v1"}  # tasks no judge was trained on

# PPO reward -> how the video names the policy trained with it
POLICY = {
    "start": "start policy",
    "priv": "ground-truth reward",
    "dense": "dense reward",
    "mlp": "state-MLP reward",
    "rm_qwen": "Qwen RM reward",
    "zs_elephant_yes": "Elephant-1 zs reward",
    "zs_elephant_margin": "Elephant-1 zs margin reward",
    "zs_joey_yes": "Joey-1 zs reward",
    "zs_joey_margin": "Joey-1 zs margin reward",
    "ft_elephant_yes": "Elephant-1 ft reward",
    "ft_elephant_margin": "Elephant-1 ft margin reward",
    "ft_joey_yes": "Joey-1 ft yes/no reward",
    "ft_joey_margin": "Joey-1 ft margin reward",
}


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def says(key, s):
    """The judge's verdict: margin judges say success above 0, the others at P(success) >= 0.5."""
    return s > 0 if key.endswith("_margin") else s >= 0.5


def video_writer(path):
    """An H.264 MP4 writer at FPS that common players can open."""
    import imageio.v2 as imageio

    return imageio.get_writer(
        path, fps=FPS, codec="libx264", quality=8, macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"]
    )


def load(raw, task):
    """The probe directory, its photo rows, and every judge's scores {key: array}."""
    d = os.path.join(raw, "probe", task)
    rows = [json.loads(l) for l in open(os.path.join(d, "items.jsonl"))]
    S = {}
    for f in glob.glob(os.path.join(d, "scores_*.json")):
        S.update({k: np.array(v, dtype=float) for k, v in json.load(open(f)).get("scores", {}).items()})
    return d, rows, S


class Probe:
    """One task's probe photos: labels, distances from success, and each judge's scores and verdicts."""

    def __init__(self, raw, task):
        self.task = task
        self.dir, self.rows, self.S = load(raw, task)
        self.y = np.array([r["label"] for r in self.rows])
        self.dist = np.array([r.get("dist_cm") if r.get("dist_cm") is not None else np.nan for r in self.rows])
        self.stacked = np.array([r.get("stacked", False) for r in self.rows])
        self.v = {k: says(k, s) for k, s in self.S.items()}

    def visible_fail(self):
        """Failures at least MIN_DIST cm off; for stacking, also not a real stack that only failed the static check."""
        m = ~self.y & (np.nan_to_num(self.dist) >= MIN_DIST.get(self.task, 0))
        return m & ~self.stacked if "Stack" in self.task else m

    def ft_all(self, val):
        """Photos where both fine-tuned decision models give verdict `val`."""
        return np.all([self.v[k] == val for k in FT], axis=0)


def wrap(draw, text, f, width):
    """Split text into lines that fit `width` pixels in font f."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def card(title, lines, kicker=None):
    """A text-only frame: optional kicker, a large title, then paragraphs."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    y = 200
    if kicker:
        d.text((110, y - 50), kicker, font=font(22, True), fill=INK2)
    for ln in wrap(d, title, font(46, True), W - 220):
        d.text((110, y), ln, font=font(46, True), fill=INK)
        y += 60
    y += 24
    for para in lines:
        for ln in wrap(d, para, font(26), W - 220):
            d.text((110, y), ln, font=font(26), fill=INK2)
            y += 38
        y += 14
    return im


def example_frame(p, i, header, sub, progress, photo=None, pending=None, footer=None, notes_below=False):
    """One frame of an example: the photo on the left, the judges on the right.

    progress   in [0, 1]: the bars grow, then the verdict marks appear
    photo      an RGB array shown in place of the stored photo (a frame of the episode)
    pending    a status line shown instead of the verdicts while the episode is still running
    footer     extra lines under the judges
    """
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    # Header and subtitle.
    y = 18
    for ln in wrap(d, header, font(23, True), W - 80):
        d.text((40, y), ln, font=font(23, True), fill=INK)
        y += 30
    for ln in wrap(d, sub, font(16), W - 80):
        d.text((40, y + 2), ln, font=font(16), fill=INK2)
        y += 22

    # The photo.
    top = max(110, y + 16)
    side = min(560, H - top - 30)
    if photo is not None:
        photo = Image.fromarray(photo)
    else:
        photo = Image.open(os.path.join(p.dir, p.rows[i]["image"]))
    photo = photo.convert("RGB").resize((side, side), Image.LANCZOS)
    im.paste(photo, (40, top))

    # The question and the simulator's verdict.
    r = p.rows[i]
    truth = bool(r["label"])
    x0, x1 = 640, W - 40
    y = top
    for ln in wrap(d, f"\u201c{r['q']}\u201d", font(18, True), x1 - x0):
        d.text((x0, y), ln, font=font(18, True), fill=INK)
        y += 26
    y += 8
    col = OK if truth else BAD
    dist = p.dist[i]
    extra = ""
    if not np.isnan(dist) and not truth:
        extra = f"object {dist:.1f} cm from where success requires it"
    if p.task == "PickCube-v1" and not np.isnan(dist):
        extra = f"cube {dist:.1f} cm from the goal (success: within 2.5 cm)"
    bh = 62 if extra else 40
    if pending is not None:
        d.rounded_rectangle((x0, y, x1, y + bh), 8, fill=(255, 255, 255), outline=RULE, width=3)
        d.text((x0 + 16, y + 8), "Simulator (ground truth):  \u2026", font=font(19, True), fill=INK2)
        d.text((x0 + 16, y + 35), pending, font=font(15), fill=INK2)
    else:
        d.rounded_rectangle((x0, y, x1, y + bh), 8, fill=(255, 255, 255), outline=col, width=3)
        verdict = "SUCCESS" if truth else "FAILURE"
        d.text((x0 + 16, y + 8), f"Simulator (ground truth):  {verdict}", font=font(19, True), fill=col)
        if extra:
            d.text((x0 + 16, y + 35), extra, font=font(15), fill=INK2)
    y += bh + 18

    # One row per judge, grouped: name, score bar, verdict, and a mark for agreeing with the simulator.
    bar_x, bar_w, vx, mx = x0 + 262, 150, x0 + 262 + 150 + 14, x1 - 26
    group = None
    for key, label, grp, color in JUDGES:
        if key not in p.S:
            continue
        if grp != group:
            group = grp
            y += 4
            d.text((x0, y), grp.upper(), font=font(13, True), fill=INK2)
            d.line((x0 + d.textlength(grp.upper(), font=font(13, True)) + 10, y + 8, x1, y + 8), fill=RULE, width=1)
            y += 22
        s = p.S[key][i]
        frac = (s + 1) / 2 if key.endswith("_margin") else s
        d.ellipse((x0, y + 6, x0 + 12, y + 18), fill=color)
        d.text((x0 + 20, y + 2), label, font=font(16), fill=INK)
        d.rounded_rectangle((bar_x, y + 5, bar_x + bar_w, y + 21), 4, fill=(232, 230, 224))
        fw = 0 if pending is not None else int(bar_w * float(np.clip(frac, 0, 1)) * min(1.0, progress / 0.6))
        if fw > 0:
            d.rounded_rectangle((bar_x, y + 5, bar_x + max(fw, 6), y + 21), 4, fill=color)
        d.line((bar_x + bar_w // 2, y + 1, bar_x + bar_w // 2, y + 25), fill=INK2, width=1)
        if pending is None and progress >= 0.75:
            v = says(key, s)
            right = v == truth
            d.text((vx, y + 2), "success" if v else "failure", font=font(16), fill=INK)
            d.text((mx, y - 1), "\u2713" if right else "\u2717", font=font(22, True), fill=OK if right else BAD)
        y += 32

    notes = wrap(
        d,
        "Bar: the judge's P(success); a margin judge's score in [-1, 1] is mapped onto the bar. "
        "Tick: the decision threshold. \u2713 / \u2717: verdict agrees / disagrees with the simulator.",
        font(13),
        x1 - x0,
    )
    yy = y + 10 if notes_below else H - 18 - 18 * len(notes)  # notes_below: right under the judges (tight crops)
    for ln in notes:
        d.text((x0, yy), ln, font=font(13), fill=INK2)
        yy += 18
    if footer and (pending is None and progress >= 0.75):
        fl = [ln for para in footer for ln in wrap(d, para, font(15), x1 - x0)]
        fy = y + 10
        d.line((x0, fy, x1, fy), fill=RULE, width=1)
        fy += 10
        for ln in fl:
            d.text((x0, fy), ln, font=font(15), fill=INK)
            fy += 22
    return im


def bars_card(title, rows, note, unit="%", vmax=100):
    """A bar chart frame. rows: (label, value, color, bold)."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    y = 44
    for ln in wrap(d, title, font(30, True), W - 160):
        d.text((80, y), ln, font=font(30, True), fill=INK)
        y += 40
    notes = [ln for para in note for ln in wrap(d, para, font(18), W - 160)]
    y0, bx, bw = y + 30, 470, 600
    rh = min(44, int((H - y0 - 40 - 26 * len(notes)) / max(1, len(rows))))
    y = y0
    for lab, val, color, strong in rows:
        d.text((80, y + 4), lab, font=font(19, strong), fill=INK)
        d.rounded_rectangle((bx, y + 4, bx + bw, y + rh - 12), 4, fill=(232, 230, 224))
        if val is not None:
            d.rounded_rectangle((bx, y + 4, bx + max(6, int(bw * val / vmax)), y + rh - 12), 4, fill=color)
            d.text((bx + bw + 14, y + 4), f"{val:.1f}{unit}", font=font(19, strong), fill=INK)
        else:
            d.text((bx + bw + 14, y + 4), "n/a", font=font(19), fill=INK2)
        y += rh
    yy = H - 30 - 26 * len(notes)
    for ln in notes:
        d.text((80, yy), ln, font=font(18), fill=INK2)
        yy += 26
    return im


def errors_card(title, rows, note):
    """Two bars per judge: failures called success (%) and successes called failure (%).

    rows: (label, false-positive %, false-negative %, color, bold)
    """
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    y = 44
    for ln in wrap(d, title, font(30, True), W - 160):
        d.text((80, y), ln, font=font(30, True), fill=INK)
        y += 40
    notes = [ln for para in note for ln in wrap(d, para, font(18), W - 160)]
    cols = [(520, "Failures it calls success"), (890, "Successes it calls failure")]
    y += 18
    for cx, lab in cols:
        d.text((cx, y), lab, font=font(17, True), fill=INK2)
    y0, bw = y + 34, 280
    rh = min(44, int((H - y0 - 40 - 26 * len(notes)) / max(1, len(rows))))
    y = y0
    for lab, fp, fn, color, strong in rows:
        d.text((80, y + 5), lab, font=font(17, strong), fill=INK)
        for (cx, _), v in zip(cols, (fp, fn)):
            d.rounded_rectangle((cx, y + 4, cx + bw, y + rh - 12), 4, fill=(232, 230, 224))
            d.rounded_rectangle((cx, y + 4, cx + max(6, int(bw * v / 100)), y + rh - 12), 4, fill=color)
            d.text((cx + bw + 10, y + 4), f"{v:.0f}%", font=font(18, strong), fill=INK)
        y += rh
    yy = H - 30 - 26 * len(notes)
    for ln in notes:
        d.text((80, yy), ln, font=font(18), fill=INK2)
        yy += 26
    return im


def pick(p, mask, key, n, distinct=True):
    """Up to n photo indices from mask, sorted by key; with distinct, at most one per policy."""
    idx = [int(i) for i in np.where(mask)[0]]
    idx.sort(key=key)
    out, seen = [], set()
    for i in idx:
        pol = p.rows[i]["policy"]
        if distinct and pol in seen:
            continue
        out.append(i)
        seen.add(pol)
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--summary", required=True, help="results/maniskill_univ/new/summary.json (PPO on the new tasks)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--example_s", type=float, default=6.0)
    ap.add_argument("--card_s", type=float, default=6.0)
    ap.add_argument("--stills", default=None, help="also save the last frame of every card and example here (PNG)")
    a = ap.parse_args()

    P = {
        t: Probe(a.raw, t)
        for t in [
            "PickCube-v1",
            "StackCube-v1",
            "PullCube-v1",
            "TwoRobotStackCube-v1",
            "PlaceSphere-v1",
            "PokeCube-v1",
            "PushCube-v1",
            "LiftPegUpright-v1",
        ]
    }
    frames, log = [], dict(sections=[])
    if a.stills:
        os.makedirs(a.stills, exist_ok=True)

    def still():
        if a.stills:
            Image.fromarray(frames[-1]).save(os.path.join(a.stills, f"{len(os.listdir(a.stills)):02d}.png"))

    def add_card(im, s=None):
        """Hold a still card for s seconds (default --card_s)."""
        a_ = np.asarray(im)
        frames.extend([a_] * int((s or a.card_s) * FPS))
        still()

    def add_example(p, i, header):
        """Animate one example for --example_s seconds and log it."""
        r = p.rows[i]
        sub = (
            f"{TASK_NAME[p.task]} ({'new task: no judge was trained on it' if p.task in NEW else 'training task'})"
            f"  ·  final photo of an episode from the policy trained with the {POLICY.get(r['policy'], r['policy'])}"
        )
        n = int(a.example_s * FPS)
        for f in range(n):
            frames.append(np.asarray(example_frame(p, i, header, sub, min(1.0, f / (1.2 * FPS)))))
        still()
        log["sections"][-1]["examples"].append(
            dict(
                task=p.task,
                image=r["image"],
                policy=r["policy"],
                label=r["label"],
                dist_cm=r.get("dist_cm"),
                scores={k: float(p.S[k][i]) for k in p.S},
            )
        )

    add_card(
        card(
            "Which judge should reward a robot?",
            [
                "Each judge looks at the photo taken when an episode ends and says whether the task succeeded. PPO trains the "
                "robot policy to make the judge say yes, so a judge that says yes to a failure teaches the policy to fail.",
                "Below: final photos of episodes from the trained policies (ManiSkill3), scored by each judge, next to the "
                "simulator's own success check. Examples are picked by fixed rules; each section says how many photos fit "
                "the rule and how many fit the reverse.",
                "Judges: the decision models Elephant-1 and Joey-1, each zero-shot and fine-tuned; a Qwen3.5-4B reward model "
                "trained on the same labelled photos; zero-shot Qwen3.5-4B (a general VLM); zero-shot RoboReward-8B (a robot "
                "reward model).",
            ],
            kicker="DECISION MODELS AS REWARD JUDGES",
        ),
        9,
    )

    # Section 1: near-misses the reward model accepts.
    log["sections"].append(dict(name="near_misses", examples=[], counts={}))
    lines = []
    for t in ["PickCube-v1", "StackCube-v1", "PullCube-v1"]:
        p = P[t]
        vf = p.visible_fail()
        fwd = vf & p.v[RM] & p.ft_all(False)
        rev = vf & ~p.v[RM] & p.ft_all(True)
        log["sections"][-1]["counts"][t] = dict(rule=int(fwd.sum()), reverse=int(rev.sum()), failures=int((~p.y).sum()))
        lines.append(
            f"{TASK_NAME[t]}: {fwd.sum()} failures (object at least {MIN_DIST[t]:g} cm off) that the reward model "
            f"accepts and both fine-tuned decision models reject; {rev.sum()} the other way round."
        )
    add_card(
        card(
            "Failures the reward model calls success",
            lines
            + [
                "Qwen3.5-4B reward model: trained as a success classifier on the same 3,000 labelled photos the decision "
                "models were fine-tuned on."
            ],
            kicker="SECTION 1",
        )
    )
    for t, n in [("PickCube-v1", 2), ("StackCube-v1", 2), ("PullCube-v1", 1)]:
        p = P[t]
        m = p.visible_fail() & p.v[RM] & p.ft_all(False)
        for i in pick(p, m, key=lambda i: -p.dist[i], n=n):
            add_example(p, i, "Failure accepted by the reward model, rejected by the fine-tuned decision models")

    # Section 2: successes on the unseen two-arm task.
    log["sections"].append(dict(name="two_arm_successes", examples=[], counts={}))
    p = P["TwoRobotStackCube-v1"]
    fwd = p.y & ~p.v[RM] & p.ft_all(True)
    rev = p.y & p.v[RM] & p.ft_all(False)
    log["sections"][-1]["counts"]["TwoRobotStackCube-v1"] = dict(
        rule=int(fwd.sum()), reverse=int(rev.sum()), successes=int(p.y.sum())
    )
    add_card(
        card(
            "A task no judge was trained on: two arms",
            [
                f"TwoRobotStackCube: {fwd.sum()} successful stacks that the reward model rejects and both fine-tuned decision "
                f"models accept; {rev.sum()} the other way round (out of {p.y.sum()} successes).",
                "No judge saw two robot arms during training.",
            ],
            kicker="SECTION 2",
        )
    )
    for i in pick(p, fwd, key=lambda i: p.S[RM][i], n=2):
        add_example(p, i, "Success on an unseen task: rejected by the reward model, recognised by the decision models")

    # Section 3: where the decision models are wrong.
    log["sections"].append(dict(name="decision_models_wrong", examples=[], counts={}))
    pk, ps = P["PickCube-v1"], P["PlaceSphere-v1"]
    miss = pk.y & pk.v[RM] & pk.ft_all(False)
    miss_rev = pk.y & ~pk.v[RM] & pk.ft_all(True)
    vf = ps.visible_fail()
    fooled = vf & ~ps.v[RM] & ps.ft_all(True)
    fooled_rev = vf & ps.v[RM] & ps.ft_all(False)
    log["sections"][-1]["counts"] = {
        "PickCube-v1 successes": dict(rule=int(miss.sum()), reverse=int(miss_rev.sum())),
        "PlaceSphere-v1 clear failures": dict(rule=int(fooled.sum()), reverse=int(fooled_rev.sum())),
    }
    add_card(
        card(
            "Where the decision models are wrong",
            [
                f"PickCube: {miss.sum()} successes that both fine-tuned decision models reject and the reward model accepts; "
                f"{miss_rev.sum()} the other way round. Many are within a few millimetres of the 2.5 cm success threshold: "
                "the decision models are stricter, not sharper-eyed.",
                f"PlaceSphere: {fooled.sum()} failures (ball at least 3 cm off) that both fine-tuned decision models accept and the reward model "
                f"rejects; {fooled_rev.sum()} the other way round.",
            ],
            kicker="SECTION 3",
        )
    )
    for i in pick(pk, miss, key=lambda i: pk.dist[i], n=1):
        add_example(pk, i, "Success rejected by the fine-tuned decision models (too strict)")
    for i in pick(ps, fooled, key=lambda i: -ps.dist[i], n=1):
        add_example(ps, i, "Failure accepted by the fine-tuned decision models")

    # Closing 1: both error directions, on PickCube and then on all 8 tasks.
    def err_rows(tasks):
        """errors_card rows: each judge's mean false-positive and false-negative rates over the tasks."""
        rows = []
        for k, lab, _, col in JUDGES:
            if not all(k in P[t].S for t in tasks):
                continue
            fp = np.mean([P[t].v[k][~P[t].y].mean() for t in tasks])
            fn = np.mean([(~P[t].v[k][P[t].y]).mean() for t in tasks])
            acc = np.mean([(P[t].v[k] == P[t].y).mean() for t in tasks])
            rows.append((f"{lab} ({100 * acc:.0f}% acc.)", 100 * fp, 100 * fn, col, k in FT or k == RM))
        return rows

    pk = P["PickCube-v1"]
    rows = err_rows(["PickCube-v1"])
    log["pickcube_errors"] = rows
    add_card(
        errors_card(
            "PickCube (new task): how each judge gets it wrong",
            rows,
            [
                f"{int((~pk.y).sum())} failed and {int(pk.y.sum())} successful episodes: final photos from the start policy and every PPO run "
                "(64 each). A judge that calls almost nothing a success (zero-shot Qwen, RoboReward here) has few false positives "
                "but misses nearly every success.",
                "For a reward, the left column is the dangerous one: a failure called success is a reward for failing, and PPO "
                "looks for exactly those episodes.",
            ],
        ),
        11,
    )

    tasks = [
        "PushCube-v1",
        "PullCube-v1",
        "PokeCube-v1",
        "LiftPegUpright-v1",
        "StackCube-v1",
        "PickCube-v1",
        "PlaceSphere-v1",
        "TwoRobotStackCube-v1",
    ]
    rows = err_rows(tasks)
    log["errors_mean_8_tasks"] = rows
    add_card(
        errors_card(
            "All 8 tasks: mean error rates on final photos of trained policies",
            rows,
            [
                "5 training tasks + 3 new tasks, every judge on the same photos. Judges without scores on every task are left out.",
                "The fine-tuned decision models and the reward model have similar accuracy; the reward model's errors lean more "
                "towards accepting failures.",
            ],
        ),
        10,
    )

    # Closing 2: PPO on PickCube with each judge as the reward.
    S = json.load(open(a.summary))["ppo"]
    ppo = [
        ("Ground truth (simulator)", "priv", (150, 150, 150)),
        ("Joey-1, fine-tuned (margin)", "ft_joey_margin", JUDGES[3][3]),
        ("Elephant-1, fine-tuned", "ft_elephant_yes", JUDGES[1][3]),
        ("Elephant-1, zero-shot", "zs_elephant_yes", JUDGES[0][3]),
        ("Joey-1, zero-shot", "zs_joey_yes", JUDGES[2][3]),
        ("Qwen3.5-4B reward model", "rm_qwen", JUDGES[4][3]),
        ("Qwen3.5-4B, zero-shot", "vlm_yes", JUDGES[5][3]),
        ("RoboReward-8B, zero-shot", "roboreward", JUDGES[6][3]),
    ]
    rows = [("Start policy", 100 * S["priv"]["PickCube-v1"]["start"], (200, 200, 200), False)]
    for lab, k, col in ppo:
        v = S.get(k, {}).get("PickCube-v1", {}).get("final")
        rows.append((lab, None if v is None else 100 * v, col, k in ("ft_joey_margin", "ft_elephant_yes", "rm_qwen")))
    log["pickcube_ppo"] = {r[0]: r[1] for r in rows}
    add_card(
        bars_card(
            "PickCube: simulator success after 200 PPO iterations, each judge as the reward",
            rows,
            [
                "One PPO seed, 500 evaluation episodes each. The reward-model run peaked at 70.6% and then fell as the policy "
                "found failures it accepts; zero-shot Joey-1 collapsed the same way (64.8% peak, 0.2% final).",
                "The zero-shot general VLM (Qwen3.5-4B) did as well as the best decision-model judges on this task.",
            ],
        ),
        10,
    )

    w = video_writer(a.out)
    for f in frames:
        w.append_data(f)
    w.close()
    json.dump(log, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "sections"}, indent=1))
    for s in log["sections"]:
        print(s["name"], s["counts"], [(e["task"], e["image"]) for e in s["examples"]])
    print("wrote", a.out, len(frames) / FPS, "s")


if __name__ == "__main__":
    main()
