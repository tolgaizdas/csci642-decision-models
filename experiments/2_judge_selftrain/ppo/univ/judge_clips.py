"""Short judge clips: the robot doing one episode, then that episode's final photo with every judge's verdict.

    bash judge_clips.sh            (driver: rollout -> every judge scores the photos -> render; run on a GPU node)
    python judge_clips.py rollout --raw work/maniskill_univ --task T --out CLIPS/probe/T
    python judge_clips.py render  --raw CLIPS --out_dir results/maniskill_univ/videos/judge_clips

rollout: a probe-style batch (ms_ppo.cmd_probe: 64 parallel episodes per policy, each with the policy's own exploration
noise, final photos + simulator labels) for the policies listed in CLIPS, with torch seeded first. The original probe
(run_univ.sh probe) never seeded torch, and its noise could not be reproduced, so its episodes cannot be replayed;
these new batches can.
render: picks one episode per task by judge_video.py's rules on the new photos' scores, replays the batch (same seed,
same policy order) recording that episode, checks the replay (every simulator label equal, final frame equal to the
scored photo) and skips the clip if it does not reproduce. Each clip: the episode while it runs, then the final photo
with the judges' verdicts and, underneath, the rule's counts and the judges' error rates on that task's batch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "maniskill"))
import judge_video as jv  # noqa: E402

# task -> (policies to roll out, kind, header). Policies: the ones whose probe photos gave this kind of example.
CLIPS = {
    "PullCube-v1": (
        "rm_qwen,zs_elephant_yes,start",
        "fooled",
        "Failure accepted by the reward model, rejected by the fine-tuned decision models",
    ),
    "StackCube-v1": (
        "rm_qwen,dense,priv,start,mlp,ft_elephant_margin,ft_elephant_yes,zs_elephant_margin",
        "fooled",
        "Failure accepted by the reward model, rejected by the fine-tuned decision models",
    ),
    "PickCube-v1": (
        "rm_qwen,zs_joey_yes,dense",
        "fooled",
        "Failure accepted by the reward model, rejected by the fine-tuned decision models",
    ),
    "TwoRobotStackCube-v1": (
        "zs_elephant_yes,zs_joey_yes,ft_elephant_yes,zs_elephant_margin,zs_joey_margin,ft_joey_yes,priv,dense",
        "missed",
        "Success on an unseen task: rejected by the reward model, recognised by the decision models",
    ),
    "PlaceSphere-v1": (
        "ft_joey_margin,rm_qwen,ft_elephant_margin",
        "dm_fooled",
        "Where the decision models are wrong: a failure they accept",
    ),
}


def select(p, kind):
    """Apply judge_video.py's rule to this task's photos; return the first index in rule order, or None."""
    if kind == "fooled":  # failures the reward model accepts, farthest first
        m = p.visible_fail() & p.v[jv.RM] & p.ft_all(False)
    elif kind == "dm_fooled":  # failures both decision models accept, farthest first
        m = p.visible_fail() & ~p.v[jv.RM] & p.ft_all(True)
    else:  # missed: successes the reward model rejects, most confident rejection first
        m = p.y & ~p.v[jv.RM] & p.ft_all(True)
    order = -p.dist if kind in ("fooled", "dm_fooled") else p.S[jv.RM]
    idx = sorted((int(i) for i in np.where(m)[0]), key=lambda i: order[i])
    return idx[0] if idx else None


def rate(mask_true, verdict, want):
    """Percent of the photos in mask_true where the verdict equals want."""
    return 100 * float((verdict[mask_true] == want).mean()) if mask_true.any() else float("nan")


def footer(p, kind):
    """Lines under the verdicts: the judges' error rates on this task's batch and how many photos fit the rule."""
    ft_e, ft_j, rm = (p.v[k] for k in (*jv.FT, jv.RM))
    name = jv.TASK_NAME[p.task]

    if kind in ("fooled", "dm_fooled"):
        vf = p.visible_fail()
        fwd = int((vf & p.v[jv.RM] & p.ft_all(False)).sum())
        rev = int((vf & ~p.v[jv.RM] & p.ft_all(True)).sum())
        fail = ~p.y
        lines = [
            f"On {name} ({len(p.y)} final photos from trained policies): failures called success by the reward "
            f"model {rate(fail, rm, True):.0f}%, fine-tuned Elephant-1 {rate(fail, ft_e, True):.0f}%, fine-tuned "
            f"Joey-1 {rate(fail, ft_j, True):.0f}%."
        ]
        n, m = (fwd, rev) if kind == "fooled" else (rev, fwd)
        what = (
            "fool the reward model but neither fine-tuned decision model"
            if kind == "fooled"
            else "fool both fine-tuned decision models but not the reward model"
        )
        if n == 1:
            what = what.replace("fool ", "fools ", 1)
        lines.append(
            f"{n} failure{'s' if n != 1 else ''} at least {jv.MIN_DIST.get(p.task, 0):g} cm off like this one "
            f"{what}; {m} the other way round."
        )
        return lines

    succ = p.y
    fwd = int((succ & ~p.v[jv.RM] & p.ft_all(True)).sum())
    rev = int((succ & p.v[jv.RM] & p.ft_all(False)).sum())
    return [
        f"On {name} ({len(p.y)} final photos, no judge trained on two arms): successes called failure by the reward "
        f"model {rate(succ, rm, False):.0f}%, fine-tuned Elephant-1 {rate(succ, ft_e, False):.0f}%, fine-tuned "
        f"Joey-1 {rate(succ, ft_j, False):.0f}%.",
        f"{fwd} success{'es' if fwd != 1 else ''} like this one rejected by the reward model and accepted by both "
        f"fine-tuned decision models; {rev} the other way round.",
    ]


def replay(raw, task, wanted):
    """Re-run the probe batch for `task`.

    Returns {(policy, index): frames [T, 448, 448, 3]} for the wanted episodes, and per-policy checks.
    """
    import gymnasium as gym
    import torch
    from PIL import Image

    import ms_ppo

    d = os.path.join(raw, "probe", task)
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = [json.loads(l) for l in open(os.path.join(d, "items.jsonl"))]
    env = ms_ppo.make_env(task, meta["n"])
    horizon = ms_ppo.TASKS[task]["horizon"]
    need = {pol for pol, _ in wanted}
    last = max(list(meta["policies"]).index(pol) for pol in need)

    class Rec(gym.Wrapper):
        """Records the rendered frames of the parallel episodes listed in `idx`."""

        idx, frames = [], None

        def _grab(self):
            if not self.idx:
                return
            im = self.env.render()
            im = im[self.idx].cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)[self.idx]
            self.frames.append(im.astype(np.uint8))

        def reset(self, **kw):
            out = self.env.reset(**kw)
            self.frames = []
            self._grab()
            return out

        def step(self, a):
            out = self.env.step(a)
            self._grab()
            return out

    rec = Rec(env)
    if "torch_seed" in meta:
        torch.manual_seed(meta["torch_seed"])  # rollout subcommand: noise is reproducible
    # Replay every policy in the original order (the random stream depends on it), up to the last one needed.
    out, checks = {}, {}
    for k, (name, info) in enumerate(meta["policies"].items()):
        if k > last:
            break

        src = info["src"]
        ck = torch.load(src if src.endswith(".pt") else os.path.join(src, "policy.pt"))
        n_act = ck["pi"]["6.weight"].shape[0]
        pi = ms_ppo.make_policy(len(ck["mu"]), n_act, arch=ck.get("arch", "relu")).cuda()
        pi.load_state_dict(ck["pi"])
        pi.eval()
        if "log_std" in ck:
            std = ck["log_std"].exp().cuda()
        else:
            std = torch.full((n_act,), 0.05, device="cuda")

        rec.idx = sorted(i for pol, i in wanted if pol == name)
        with torch.no_grad():
            _, _, s, *_ = ms_ppo.episode(rec, pi, ck["mu"].cuda(), ck["sd"].cuda(), meta["seed"], horizon, std=std)

        # The replay must reproduce every simulator label and the scored photos.
        lab = [r["label"] for r in rows if r["policy"] == name]
        got = s.cpu().numpy().astype(bool).tolist()
        checks[name] = dict(labels_match=got == lab, n_mismatch=int(sum(a != b for a, b in zip(got, lab))))
        if rec.idx:
            F = np.stack(rec.frames)  # [T, len(idx), H, W, 3]
            for j, i in enumerate(rec.idx):
                ref = np.asarray(Image.open(os.path.join(d, f"img/{name}_{i}.png")).convert("RGB")).astype(float)
                diff = float(np.abs(F[-1, j].astype(float) - ref).mean())
                out[(name, i)] = F[:, j]
                checks[name][f"photo_{i}_mean_abs_diff"] = diff
        print(task, name, checks[name], flush=True)
    env.close()
    return out, checks


def cmd_rollout(a):
    """A probe-style batch (ms_ppo.cmd_probe) with torch seeded first, so the exploration noise can be replayed."""
    import torch

    import ms_ppo

    torch.manual_seed(a.torch_seed)
    T = os.path.join(a.raw, a.task)
    pols = []
    for n in CLIPS[a.task][0].split(","):
        pols.append(f"{n}={T}/init" if n == "start" else f"{n}={T}/runs/{n}/s0/policy.pt")
    horizon = ms_ppo.TASKS[a.task]["horizon"]
    ms_ppo.cmd_probe(
        argparse.Namespace(task=a.task, policies=",".join(pols), n=a.n, out=a.out, seed=a.seed, horizon=horizon)
    )

    # Record the seed so `render` can replay the batch.
    m = json.load(open(os.path.join(a.out, "meta.json")))
    m["torch_seed"] = a.torch_seed
    json.dump(m, open(os.path.join(a.out, "meta.json"), "w"), indent=1)


def cmd_render(a):
    from PIL import Image

    os.makedirs(a.out_dir, exist_ok=True)
    report, reel = [], []
    for task, (_, kind, header) in CLIPS.items():
        if not os.path.exists(os.path.join(a.raw, "probe", task, "items.jsonl")):
            continue
        p = jv.Probe(a.raw, task)
        missing = [k for k, *_ in jv.JUDGES if k not in p.S]
        if missing:
            print(f"{task}: no scores yet for {missing}; skipped")
            continue

        # Pick the episode and replay it.
        k = select(p, kind)
        if k is None:
            print(f"{task}: no photo fits the {kind} rule in this batch")
            report.append(dict(task=task, used=False))
            continue
        img = p.rows[k]["image"]
        pol, i = os.path.basename(img)[:-4].rsplit("_", 1)
        i = int(i)
        frames, checks = replay(a.raw, task, [(pol, i)])
        c = checks[pol]
        diff = c.get(f"photo_{i}_mean_abs_diff", 1e9)
        ok = c["labels_match"] and diff <= a.max_diff
        report.append(
            dict(
                task=task,
                image=img,
                policy=pol,
                labels_match=c["labels_match"],
                photo_diff=diff,
                used=ok,
                scores={j: float(p.S[j][k]) for j in p.S},
            )
        )
        if not ok:
            print(f"SKIP {task} {img}: replay does not match (labels {c['labels_match']}, diff {diff:.2f})")
            continue
        # Build the clip: the episode running, a short beat, then the verdicts filling in.
        F = frames[(pol, i)]
        seen = "new task: no judge was trained on it" if task in jv.NEW else "training task"
        if pol == "start":
            source = "an episode of the start policy (before PPO)"
        else:
            source = f"an episode of the policy trained with the {jv.POLICY.get(pol, pol)}"
        sub = f"{jv.TASK_NAME[task]} ({seen})  \u00b7  {source}"
        foot = footer(p, kind)

        clip = []
        for t, f in enumerate(F):
            pend = f"episode running: step {t} of {len(F) - 1}" + ("" if t < len(F) - 1 else ", final photo")
            clip.append(np.asarray(jv.example_frame(p, k, header, sub, 0.0, photo=f, pending=pend)))
        clip += [clip[-1]] * int(0.6 * jv.FPS)
        for f in range(int(a.hold_s * jv.FPS)):
            progress = min(1.0, f / (1.2 * jv.FPS))
            clip.append(np.asarray(jv.example_frame(p, k, header, sub, progress, photo=F[-1], footer=foot)))

        name = f"{jv.TASK_NAME[task]}.mp4"
        w = jv.video_writer(os.path.join(a.out_dir, name))
        for f in clip:
            w.append_data(f)
        w.close()
        Image.fromarray(clip[-1]).save(os.path.join(a.out_dir, name[:-4] + ".png"))
        reel.append(clip)
        print("wrote", name, f"{len(clip) / jv.FPS:.1f} s", flush=True)

    if reel:
        w = jv.video_writer(os.path.join(a.out_dir, "all_clips.mp4"))
        for clip in reel:
            for f in clip:
                w.append_data(f)
        w.close()
    json.dump(report, open(os.path.join(a.out_dir, "clips.json"), "w"), indent=1)
    for r in report:
        print({k: v for k, v in r.items() if k != "scores"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    r = sub.add_parser("rollout")
    r.set_defaults(func=cmd_rollout)
    r.add_argument("--raw", required=True, help="work/maniskill_univ (policies)")
    r.add_argument("--task", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=64)
    r.add_argument("--seed", type=int, default=1, help="layout seed offset (the original probe used 0)")
    r.add_argument("--torch_seed", type=int, default=0)

    v = sub.add_parser("render")
    v.set_defaults(func=cmd_render)
    v.add_argument("--raw", required=True, help="the clips dir (holding probe/<task>)")
    v.add_argument("--out_dir", required=True)
    v.add_argument("--hold_s", type=float, default=5.0, help="seconds on the judges' verdicts")
    v.add_argument("--max_diff", type=float, default=2.0, help="max mean |pixel diff| (0-255) between replay and photo")

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
