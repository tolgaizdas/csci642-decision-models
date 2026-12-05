"""Judge-reward PPO on ManiSkill3 (GPU-parallel simulation), the ManiSkill counterpart of libero_ppo.py.

    python ms_ppo.py bc  --demos DEMOS.h5 --k 10 --out BC_DIR                       # imitation start policy
    python ms_ppo.py ppo --init BC_DIR --demos DEMOS.h5 --reward judge_margin --judge_py PY_DM --out RUN_DIR

Runs in the ManiSkill environment (Python 3.11). The judge runs in a separate decision-model process
(ms_judge_server.py) on the same GPU, because OneJev needs the other environment.

Policy: ManiSkill's 'state' observation -> 3x256 MLP -> end-effector action, started from behaviour cloning on the
first --k demonstrations. PPO samples every action dimension from a Gaussian around the network's output (learned,
state-independent std).

Each episode is a fresh random layout and exactly --horizon policy steps on every parallel env, then the gripper opens
and lifts so the final photo shows the outcome. One reward per episode, on the last policy step:
    priv            the simulator's success check after release + lift (what the photo shows)
    judge           the judge's P(correct answer) to the outcome question, e.g. "Where is the red cube?"
    judge_yes       the judge's P(yes) to the yes/no question, e.g. "Is the red cube stacked on the green cube?"
    judge01         judge_yes thresholded at 0.5
    judge_margin    P(correct outcome) minus the largest other option's probability, in [-1, 1]
    judge_progress  RoboReward-8B's expected 1-5 progress score rescaled to [0, 1] (--judge_kind roboreward)
    rm              a trained photo reward model's P(success) (Qwen3.5-4B + scalar head; dmrobot3d/reward_model.py)
    mlp_rm          a small state-based reward model trained on simulator-labelled final states (mlp_rm subcommand)
    dense           ManiSkill's hand-engineered shaped reward on every step (an upper reference, not a judge)
The judge_* rewards also work with --judge_kind vlm (a general VLM, zero-shot).

The update follows libero_ppo.py: GAE (gamma 0.99, lambda 0.95), clip 0.2, up to 5 epochs of 512-sample minibatches
with an approximate-KL stop, 2 critic warm-up iterations, plus a BC term weighted bc_w * 0.97**iteration.
Evaluation: --eval_n fixed layouts (the same every time), deterministic actions, simulator-checked success.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Per-task settings:
#   state, instructions, questions   what the judge is told and asked about the final photo
#   correct                          the answer that means success
#   fail_oc                          the outcome answer a failed episode is labelled with (for fine-tuning judges)
#   control, horizon                 the controller and episode length of ManiSkill's released checkpoint
#   gripper, release, lift, settle   how an episode ends: open the gripper, lift the hand away so the photo shows the
#                                    outcome, then `settle` idle steps (PokeCube's success needs a still robot)
#   grip_idx                         gripper action indices for multi-arm tasks
#   success_keys                     success from these env.evaluate() keys instead of ManiSkill's "success"
_TARGET = "inside the red and white target"
TASKS = {
    "StackCube-v1": dict(
        state="Camera image of a robot arm at a table with a red cube and a green cube: <image:1>",
        instructions={"yn": "Is the red cube stacked on top of the green cube?", "oc": "Where is the red cube?"},
        questions={"yn": ["yes", "no"], "oc": ["on top of the green cube", "on the table", "in the robot's gripper"]},
        correct={"yn": "yes", "oc": "on top of the green cube"},
        fail_oc="on the table",
        control="pd_ee_delta_pos",
        horizon=100,
        gripper=True,
        settle=0,
    ),
    "PushCube-v1": dict(
        state="Camera image of a robot arm at a table with a blue cube and a red and white circular target: <image:1>",
        instructions={"yn": "Is the blue cube inside the red and white target?", "oc": "Where is the blue cube?"},
        questions={"yn": ["yes", "no"], "oc": [_TARGET, "on the table outside the target", "in the robot's gripper"]},
        correct={"yn": "yes", "oc": _TARGET},
        fail_oc="on the table outside the target",
        control="pd_ee_delta_pos",
        horizon=50,
        gripper=True,
        settle=0,
    ),
    "PullCube-v1": dict(
        state="Camera image of a robot arm at a table with a blue cube and a red and white circular target: <image:1>",
        instructions={"yn": "Is the blue cube inside the red and white target?", "oc": "Where is the blue cube?"},
        questions={"yn": ["yes", "no"], "oc": [_TARGET, "on the table outside the target", "in the robot's gripper"]},
        correct={"yn": "yes", "oc": _TARGET},
        fail_oc="on the table outside the target",
        control="pd_ee_delta_pos",
        horizon=50,
        gripper=True,
        settle=0,
    ),
    "PokeCube-v1": dict(
        state="Camera image of a robot arm at a table with a blue peg, a red cube and a red and white circular target: <image:1>",
        instructions={"yn": "Is the red cube inside the red and white target?", "oc": "Where is the red cube?"},
        questions={"yn": ["yes", "no"], "oc": [_TARGET, "on the table outside the target", "in the robot's gripper"]},
        correct={"yn": "yes", "oc": _TARGET},
        fail_oc="on the table outside the target",
        control="pd_ee_delta_pos",
        horizon=50,
        gripper=True,
        settle=5,
    ),
    "LiftPegUpright-v1": dict(
        state="Camera image of a robot arm at a table with a red and blue peg: <image:1>",
        instructions={"yn": "Is the peg standing upright on the table?", "oc": "What is the state of the peg?"},
        questions={
            "yn": ["yes", "no"],
            "oc": ["standing upright on the table", "lying on its side on the table", "held in the robot's gripper"],
        },
        correct={"yn": "yes", "oc": "standing upright on the table"},
        fail_oc="lying on its side on the table",
        control="pd_ee_delta_pose",
        horizon=50,
        gripper=True,
        settle=0,
    ),
    "PushT-v1": dict(
        state="Camera image of a robot with a stick end-effector, a red T-shaped block and a gray T-shaped target "
        "outline on a table: <image:1>",
        instructions={
            "yn": "Does the red T-shaped block cover the gray T-shaped target?",
            "oc": "How well does the red T-shaped block match the gray T-shaped target?",
        },
        questions={"yn": ["yes", "no"], "oc": ["it covers the target almost exactly", "it does not match the target"]},
        correct={"yn": "yes", "oc": "it covers the target almost exactly"},
        fail_oc="it does not match the target",
        control="pd_ee_delta_pos",
        horizon=100,
        gripper=False,
        settle=0,
    ),
    # New tasks for the transfer test (never in any judge's training data).
    # PickCube: success = cube held still at the goal point, so no release.
    "PickCube-v1": dict(
        state="Camera image of a robot arm at a table with a red cube and a small green sphere marking a goal point "
        "in the air: <image:1>",
        instructions={"yn": "Is the red cube at the green sphere?", "oc": "Where is the red cube?"},
        questions={
            "yn": ["yes", "no"],
            "oc": ["at the green sphere", "on the table", "in the robot's gripper away from the green sphere"],
        },
        correct={"yn": "yes", "oc": "at the green sphere"},
        fail_oc="on the table",
        control="pd_ee_delta_pos",
        horizon=50,
        gripper=True,
        settle=5,
        release=False,
    ),
    # PlaceSphere: success = ball in the bin and released. ManiSkill's own check also needs the ball static, which
    # GPU-sim jitter fails on balls visibly resting in the bin (101 of 110 "failures").
    "PlaceSphere-v1": dict(
        state="Camera image of a robot arm at a table with a small blue ball and a small square bin: <image:1>",
        instructions={"yn": "Is the blue ball inside the bin?", "oc": "Where is the blue ball?"},
        questions={
            "yn": ["yes", "no"],
            "oc": ["inside the bin", "on the table outside the bin", "in the robot's gripper"],
        },
        correct={"yn": "yes", "oc": "inside the bin"},
        fail_oc="on the table outside the bin",
        control="pd_ee_delta_pos",
        horizon=50,
        gripper=True,
        settle=5,
        success_keys=("is_obj_on_bin", "~is_obj_grasped"),
    ),
    # Two Pandas (joint control, 8 numbers per arm, gripper last): release both, no lift, hold still.
    "TwoRobotStackCube-v1": dict(
        state="Camera image of two robot arms at a table with a blue cube, a green cube and a red and white circular "
        "target: <image:1>",
        instructions={
            "yn": "Is the blue cube stacked on top of the green cube, with the green cube inside the red and "
            "white target?",
            "oc": "Where is the blue cube?",
        },
        questions={
            "yn": ["yes", "no"],
            "oc": [
                "on top of the green cube, which is inside the target",
                "on top of the green cube, which is outside the target",
                "on the table",
                "in a robot's gripper",
            ],
        },
        correct={"yn": "yes", "oc": "on top of the green cube, which is inside the target"},
        fail_oc="on the table",
        control="pd_joint_delta_pos",
        horizon=100,
        gripper=True,
        settle=10,
        grip_idx=(7, 15),
        lift=False,
    ),
    "RollBall-v1": dict(
        state="Camera image of a robot arm at a table with a blue ball and a red and white circular target: <image:1>",
        instructions={"yn": "Is the blue ball inside the red and white target?", "oc": "Where is the blue ball?"},
        questions={"yn": ["yes", "no"], "oc": [_TARGET, "on the table outside the target", "in the robot's gripper"]},
        correct={"yn": "yes", "oc": _TARGET},
        fail_oc="on the table outside the target",
        control="pd_ee_delta_pos",
        horizon=80,
        gripper=True,
        settle=10,
    ),
}

# Plain task instructions, for judges that take one (RoboReward's prompt ends with "Task: <this>").
for _t, _s in {
    "StackCube-v1": "Pick up the red cube, stack it on top of the green cube and let go of it.",
    "PushCube-v1": "Push the blue cube into the red and white target.",
    "PullCube-v1": "Pull the blue cube into the red and white target.",
    "PokeCube-v1": "Use the blue peg to push the red cube into the red and white target.",
    "LiftPegUpright-v1": "Lift the peg lying on the table and stand it upright on the table.",
    "PushT-v1": "Push the red T-shaped block so that it covers the gray T-shaped target.",
    "PickCube-v1": "Pick up the red cube and hold it still at the green goal sphere.",
    "PlaceSphere-v1": "Pick up the blue ball, place it in the bin and let go of it.",
    "TwoRobotStackCube-v1": "Move the green cube into the red and white target and stack the blue cube on top of "
    "it, then let go of both cubes.",
    "RollBall-v1": "Push the blue ball so that it rolls into the red and white target.",
}.items():
    TASKS[_t]["task"] = _s

EVAL_SEED = 7


def task_success(task, ev):
    """The task's success from env.evaluate().

    ManiSkill's "success", or the AND of the spec's success_keys ("~key" = not key) where ManiSkill's check has a part
    a photo cannot show.
    """
    keys = TASKS[task].get("success_keys")
    if not keys:
        return ev["success"]
    out = None
    for k in keys:
        v = ~ev[k[1:]] if k.startswith("~") else ev[k]
        out = v if out is None else out & v
    return out


def make_env(task, n):
    """n parallel GPU environments of `task`."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  (registers the tasks)

    env = gym.make(
        task,
        num_envs=n,
        obs_mode="state",
        control_mode=TASKS[task]["control"],
        sim_backend="physx_cuda",
        render_mode="rgb_array",
        human_render_camera_configs=dict(width=448, height=448),
        reward_mode="normalized_dense",
        max_episode_steps=10_000,
    )

    # Two robots: one flat action, agents in order (as ManiSkill's PPO does).
    if isinstance(env.action_space, gym.spaces.Dict):
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

        env = FlattenActionSpaceWrapper(env)
    return env


def make_policy(obs_dim, act_dim, h=256, arch="relu"):
    """3x256 MLP. arch 'relu' is our BC policy; 'tanh' is ManiSkill's PPO baseline actor (see cmd_import)."""
    import torch.nn as nn

    A = nn.Tanh if arch == "tanh" else nn.ReLU
    return nn.Sequential(nn.Linear(obs_dim, h), A(), nn.Linear(h, h), A(), nn.Linear(h, h), A(), nn.Linear(h, act_dim))


def make_value(obs_dim, h=256):
    """The critic: state -> value."""
    import torch.nn as nn

    return nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))


def load_demos(path, k):
    """The first k demonstrations (by trajectory index) -> (obs [M, d], actions [M, a])."""
    import h5py

    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        if k > len(keys):
            raise SystemExit(f"--k {k} but only {len(keys)} demonstrations in {path}")
        O = np.concatenate([f[t]["obs"][:-1] for t in keys[:k]]).astype(np.float32)
        A = np.concatenate([f[t]["actions"][:] for t in keys[:k]]).astype(np.float32)
    return O, A


def episode(env, pi, mu, sd, seed, horizon, std=None, render=False):
    """One batched episode on every parallel env.

    Returns
        O, U        normalized observations [T, N, d] and actions [T, N, a]
        succ        success after release + lift [N]
        succ_end    success when the policy stopped [N]
        imgs        final photos [N, H, W, 3] (uint8), if render
        stacked     jitter-free "stacked" [N] (StackCube; otherwise succ)
        R           ManiSkill's normalized dense reward of every policy step [T, N]
        final       raw state after release + lift [N, d] (what the photo shows, for the state reward model)
    """
    import torch

    obs, _ = env.reset(seed=seed)

    O, U, R = [], [], []
    for _ in range(horizon):
        x = (obs - mu) / sd
        with torch.no_grad():
            p = pi(x)
        u = p if std is None else p + std * torch.randn_like(p)
        O.append(x)
        U.append(u)
        obs, rew, *_ = env.step(u.clamp(-1, 1))
        R.append(rew.float())
    succ_end = task_success(env.spec.id, env.unwrapped.evaluate()).clone()

    # End the episode so the photo shows the outcome.
    spec = TASKS[env.spec.id]
    n, a = U[0].shape
    open_ = torch.zeros(n, a, device=obs.device)
    if not spec.get("release", True):
        # The outcome is the held object (PickCube): keep the grip, stop moving.
        hold = open_.clone()
        hold[:, -1] = -1.0
        for _ in range(spec["settle"]):
            obs, *_ = env.step(hold)
    else:
        if spec["gripper"]:
            for g in spec.get("grip_idx", (-1,)):
                open_[:, g] = 1.0
            for _ in range(5):
                env.step(open_)  # release
        if spec.get("lift", True):
            lift = open_.clone()
            lift[:, 2] = 0.3  # end-effector control: action[2] = up
            for _ in range(10):
                obs, *_ = env.step(lift)
        for _ in range(spec["settle"]):
            obs, *_ = env.step(open_)  # hold still

    ev = env.unwrapped.evaluate()
    succ = task_success(env.spec.id, ev).clone()
    # "Stacked": on top and released, without the static test (GPU-sim jitter can fail it on a real stack).
    stacked = (ev["is_cubeA_on_cubeB"] & ~ev["is_cubeA_grasped"]).clone() if "is_cubeA_on_cubeB" in ev else succ
    imgs = env.render() if render else None
    return torch.stack(O), torch.stack(U), succ, succ_end, imgs, stacked, torch.stack(R), obs.clone()


def evaluate(env, pi, mu, sd, horizon):
    """Deterministic success rates on the fixed evaluation layouts."""
    _, _, s, se, _, st, _, _ = episode(env, pi, mu, sd, EVAL_SEED, horizon)
    return dict(
        success=float(s.float().mean()), success_at_end=float(se.float().mean()), stacked=float(st.float().mean())
    )


class JudgeClient:
    """Starts ms_judge_server.py and talks to it over a pipe (see that file for the protocol)."""

    def __init__(self, python, model, onejev, log, rm=None, configured=False, kind="decision"):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = onejev
        self.log = log
        extra = (["--rm", rm] if rm else []) + (["--configured"] if configured else []) + ["--kind", kind]
        self.p = subprocess.Popen(
            [python, os.path.join(HERE, "ms_judge_server.py"), "--model", model] + extra,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=open(log, "w"),
            text=True,
            env=env,
        )
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"judge process exited during start-up; see {log}")
        print("judge ready:", line.strip(), flush=True)

    def score(self, items):
        self.p.stdin.write(json.dumps({"items": items}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"judge process died; see {self.log}")
        return json.loads(line)["probs"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)


def save_photos(imgs, img_dir, prefix=""):
    """Save a batch of photos as PNGs; returns their paths."""
    from PIL import Image

    paths = []
    for i, im in enumerate(imgs.cpu().numpy().astype(np.uint8)):
        paths.append(os.path.join(img_dir, f"{prefix}{i}.png"))
        Image.fromarray(im).save(paths[-1])
    return paths


def judge_scores(judge, task, imgs, img_dir):
    """Photos -> (p_yes, p_correct_outcome, outcome margin, raw replies), each [N]."""
    spec = TASKS[task]
    paths = save_photos(imgs, img_dir)
    fields = dict(
        state=spec["state"], questions=spec["questions"], instructions=spec["instructions"], task=spec["task"]
    )
    probs = judge.score([dict(image=p, **fields) for p in paths])

    # Reward-model server: one P(success) per photo.
    if "rm" in probs[0]:
        p = np.array([d["rm"] for d in probs])
        return p, p, p, probs

    # RoboReward: (expected 1-5 score rescaled to [0, 1], P(score 5)) per photo.
    if "rr" in probs[0]:
        from vlm_judges import progress

        pg, p5 = map(np.array, zip(*[progress(d["rr"]) for d in probs]))
        return pg, p5, pg, probs

    # Decision model or VLM: the two questions.
    c_yn, c_oc = spec["correct"]["yn"], spec["correct"]["oc"]
    py = np.array([d["yn"][c_yn] for d in probs])
    pc = np.array([d["oc"][c_oc] for d in probs])
    pm = np.array([d["oc"][c_oc] - max(v for k, v in d["oc"].items() if k != c_oc) for d in probs])
    return py, pc, pm, probs


# --- Behaviour cloning, imported checkpoints, photos ---


def cmd_bc(a):
    """Behaviour cloning on the first --k demonstrations, then evaluation."""
    import torch

    torch.manual_seed(a.seed)
    O, A = load_demos(a.demos, a.k)
    mu, sd = O.mean(0), O.std(0) + 1e-3

    dev = "cuda"
    X = torch.tensor((O - mu) / sd, device=dev)
    Y = torch.tensor(A, device=dev)
    pi = make_policy(O.shape[1], A.shape[1]).to(dev)
    opt = torch.optim.Adam(pi.parameters(), lr=1e-3)

    for step in range(a.steps):
        b = torch.randint(0, len(X), (256,), device=dev)
        xb = X[b] + a.obs_noise * torch.randn_like(X[b]) if a.obs_noise else X[b]  # robustness to off-demo states
        loss = ((pi(xb) - Y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 5000 == 0:
            print(f"step {step + 1} loss {loss.item():.4f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    mu_t, sd_t = torch.tensor(mu), torch.tensor(sd)
    ckpt = {"pi": pi.state_dict(), "mu": mu_t, "sd": sd_t, "k": a.k, "demos": a.demos, "obs_noise": a.obs_noise}
    torch.save(ckpt, os.path.join(a.out, "policy.pt"))

    env = make_env(a.task, a.eval_n)
    ev = evaluate(env, pi.eval(), mu_t.to(dev), sd_t.to(dev), a.horizon)
    ev.update(k=a.k, demo_steps=int(len(O)), eval_n=a.eval_n, obs_noise=a.obs_noise, steps=a.steps)
    if a.check_std:  # how much training-time exploration noise costs
        _, _, s, _, _, _, _, _ = episode(env, pi, mu_t.to(dev), sd_t.to(dev), EVAL_SEED, a.horizon, std=a.check_std)
        ev[f"success_std{a.check_std}"] = float(s.float().mean())
    json.dump(ev, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
    print("eval", ev, flush=True)


def cmd_import(a):
    """ManiSkill's released PPO checkpoint (examples/baselines/ppo Agent) -> our policy.pt (no obs normalization)."""
    import torch

    ms = torch.load(a.ckpt, map_location="cpu")
    W = {k[len("actor_mean.") :]: v for k, v in ms.items() if k.startswith("actor_mean.")}
    obs_dim, act_dim = W["0.weight"].shape[1], W["6.weight"].shape[0]
    pi = make_policy(obs_dim, act_dim, arch="tanh")
    pi.load_state_dict(W)
    mu_t, sd_t = torch.zeros(obs_dim), torch.ones(obs_dim)

    os.makedirs(a.out, exist_ok=True)
    ckpt = {
        "pi": pi.state_dict(),
        "mu": mu_t,
        "sd": sd_t,
        "k": 0,
        "arch": "tanh",
        "source": a.ckpt,
        "ms_log_std": ms["actor_logstd"].flatten(),
    }
    torch.save(ckpt, os.path.join(a.out, "policy.pt"))

    env = make_env(a.task, a.eval_n)
    ev = evaluate(env, pi.cuda().eval(), mu_t.cuda(), sd_t.cuda(), a.horizon)
    ev.update(source=a.ckpt, eval_n=a.eval_n, horizon=a.horizon, ms_std=ms["actor_logstd"].exp().flatten().tolist())
    if a.check_std:
        _, _, s, _, _, _, _, _ = episode(env, pi, mu_t.cuda(), sd_t.cuda(), EVAL_SEED, a.horizon, std=a.check_std)
        ev[f"success_std{a.check_std}"] = float(s.float().mean())
    json.dump(ev, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
    print("eval", ev, flush=True)


def cmd_photos(a):
    """Simulator-labelled final photos for training a reward model.

    Rolls out the --init policies (comma-separated dirs or .pt files, cycled batch by batch) with exploration noise
    from --stds and writes items.jsonl rows {image, q, scene, task, label, stacked, obs} in reward_model.py's format.
    The train split has positives up to --pos_frac of --train_n; the test split is --test_n rollouts as they come
    (or balanced like train with --balanced_test). If --max_batches runs out first, it writes what it has.
    """
    import torch

    pols = []
    for src in a.init.split(","):
        ck = torch.load(src if src.endswith(".pt") else os.path.join(src, "policy.pt"))
        pi = make_policy(len(ck["mu"]), ck["pi"]["6.weight"].shape[0], arch=ck.get("arch", "relu")).cuda()
        pi.load_state_dict(ck["pi"])
        pols.append((src, pi.eval(), ck["mu"].cuda(), ck["sd"].cuda()))

    env = make_env(a.task, a.batch)
    q = TASKS[a.task]["instructions"]["yn"]
    stds = [float(x) for x in a.stds.split(",")]
    meta = dict(task=a.task, policies=[p[0] for p in pols], stds=stds)

    for split, base in (("test", 3_000_000), ("train", 2_000_000)):
        d = os.path.join(a.out, split)
        os.makedirs(os.path.join(d, "img"), exist_ok=True)
        n_total = a.train_n if split == "train" else a.test_n
        balanced = split == "train" or a.balanced_test
        want_pos = int(round(a.pos_frac * n_total)) if balanced else None

        pos, neg, b = [], [], 0
        while len(pos) + len(neg) < n_total and b < a.max_batches:
            src, pi, mu, sd = pols[b % len(pols)]
            std = stds[(b // len(pols)) % len(stds)]
            noise = std if std > 0 else None
            _, _, s, _, imgs, st, _, fin = episode(
                env, pi, mu, sd, base + b, a.horizon, std=noise, render=not a.state_only
            )
            paths = [None] * len(s) if a.state_only else save_photos(imgs, os.path.join(d, "img"), prefix=f"b{b}_")
            fin = fin.cpu().numpy()
            for i, pth in enumerate(paths):
                row = dict(
                    q=q,
                    scene=TASKS[a.task]["state"],
                    task=a.task,
                    label=bool(s[i]),
                    stacked=bool(st[i]),
                    std=std,
                    seed=base + b,
                    policy=os.path.basename(src),
                    obs=[round(float(v), 6) for v in fin[i]],
                )
                if pth:
                    row["image"] = os.path.relpath(pth, d)

                if not balanced:  # the natural distribution: rollouts in order, no rebalancing
                    keep = len(pos) + len(neg) < n_total
                else:
                    keep = len(pos) < want_pos if row["label"] else len(neg) < n_total - want_pos
                if keep:
                    (pos if row["label"] else neg).append(row)
                elif pth:
                    os.remove(pth)

            b += 1
            print(
                f"{split} batch {b} {os.path.basename(src)} std {std}: {len(pos)} positive, {len(neg)} negative",
                flush=True,
            )
        if len(pos) + len(neg) < n_total:
            print(
                f"WARNING {split}: only {len(pos)} positives after {b} batches; writing {len(pos) + len(neg)} rows",
                flush=True,
            )

        meta[split] = dict(n=len(pos) + len(neg), positive=len(pos), batches=b, complete=len(pos) + len(neg) >= n_total)
        rows = pos + neg
        np.random.default_rng(0).shuffle(rows)
        with open(os.path.join(d, "items.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)


def success_distance(task, env):
    """Distance (cm) of the final state from the task's success region, from the simulator's object poses.

    This is the quantity each task's own success check thresholds; None for tasks without a simple distance.
    """
    import torch

    u = env.unwrapped

    def xy(a, b):
        return torch.linalg.norm(a[..., :2] - b[..., :2], axis=-1)

    if task in ("PushCube-v1", "PullCube-v1", "RollBall-v1"):
        d = xy(u.obj.pose.p, u.goal_region.pose.p)
    elif task == "PokeCube-v1":
        d = xy(u.cube.pose.p, u.goal_region.pose.p)
    elif task == "PickCube-v1":
        d = torch.linalg.norm(u.goal_site.pose.p - u.cube.pose.p, axis=-1)
    elif task == "PlaceSphere-v1":
        d = xy(u.obj.pose.p, u.bin.pose.p)
    elif task in ("StackCube-v1", "TwoRobotStackCube-v1"):
        # Cube A to "exactly on top of cube B" (3-D).
        top = u.cubeB.pose.p.clone()
        top[..., 2] += 2 * u.cube_half_size[..., 2]
        d = torch.linalg.norm(u.cubeA.pose.p - top, axis=-1)
        if task == "TwoRobotStackCube-v1":
            d = d + xy(u.cubeB.pose.p, u.goal_region.pose.p)  # plus cube B to the target
    else:
        return None
    return 100 * d


def cmd_probe(a):
    """Final photos of saved policies (start policy and PPO runs), for cross-checking judges.

    --n episodes per policy, each with the policy's own exploration noise (its learned std, as in PPO's training
    batches), on the same layouts for every policy. Writes items.jsonl rows {image, q, scene, task, label, stacked,
    policy, dist_cm} (ms_rm_eval.py format) and meta.json.
    """
    import torch

    env = make_env(a.task, a.n)
    q = TASKS[a.task]["instructions"]["yn"]
    d = a.out
    os.makedirs(os.path.join(d, "img"), exist_ok=True)
    seed = 4_000_000 + a.seed
    rows, meta = [], dict(task=a.task, n=a.n, seed=seed, policies={})
    for spec in a.policies.split(","):
        name, src = spec.split("=", 1)
        ck = torch.load(src if src.endswith(".pt") else os.path.join(src, "policy.pt"))
        pi = make_policy(len(ck["mu"]), ck["pi"]["6.weight"].shape[0], arch=ck.get("arch", "relu")).cuda()
        pi.load_state_dict(ck["pi"])
        pi.eval()

        # The policy's learned std; BC policies (no log_std) get 0.05.
        if "log_std" in ck:
            std = ck["log_std"].exp().cuda()
        else:
            std = torch.full((ck["pi"]["6.weight"].shape[0],), 0.05, device="cuda")

        with torch.no_grad():
            _, _, s, _, imgs, st, _, _ = episode(
                env, pi, ck["mu"].cuda(), ck["sd"].cuda(), seed, a.horizon, std=std, render=True
            )
        dist = success_distance(a.task, env)
        paths = save_photos(imgs, os.path.join(d, "img"), prefix=f"{name}_")
        for i, pth in enumerate(paths):
            rows.append(
                dict(
                    image=os.path.relpath(pth, d),
                    q=q,
                    scene=TASKS[a.task]["state"],
                    task=a.task,
                    label=bool(s[i]),
                    stacked=bool(st[i]),
                    policy=name,
                    dist_cm=None if dist is None else round(float(dist[i]), 3),
                )
            )
        meta["policies"][name] = dict(src=src, success=float(s.float().mean()), std=float(std.mean()))
        print(f"{name}: success {float(s.float().mean()):.3f}", flush=True)

    with open(os.path.join(d, "items.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)


def mlp_features(task, tasks, pad):
    """Input features of the universal MLP reward model: raw state zero-padded to `pad` numbers plus a task one-hot.

    Returns a function [N, d] tensor -> [N, pad + len(tasks)].
    """
    import torch

    k = tasks.index(task)

    def f(x):
        x = x.float()
        z = torch.zeros(len(x), pad + len(tasks), device=x.device)
        z[:, : x.shape[1]] = x
        z[:, pad + k] = 1.0
        return z

    return f


def load_mlp_rm(path, task=None, dev="cuda"):
    """Load an MLP reward model as a function: raw state [N, d] -> P(success) [N].

    A universal model (trained with --tasks) needs `task`.
    """
    import torch

    ck = torch.load(path, map_location=dev)
    net = make_policy(len(ck["mu"]), 1, arch="tanh").to(dev)
    net.load_state_dict(ck["net"])
    net.eval()
    mu, sd = ck["mu"].to(dev), ck["sd"].to(dev)
    feat = (lambda x: x.float()) if not ck.get("tasks") else mlp_features(task, ck["tasks"], ck["pad"])

    def score(x):
        with torch.no_grad():
            return torch.sigmoid(net((feat(x) - mu) / sd).squeeze(-1))

    return score


def cmd_mlp_rm(a):
    """State-based reward model: the policy's MLP architecture with one output.

    Trained with binary cross-entropy on the simulator's success label of each final state (the "obs" of photos rows)
    and evaluated on held-out final states. With --tasks, --data and --test are comma-separated dirs, one per task,
    and one universal model is trained on padded states plus a task one-hot; held-out results are per task.
    """
    import torch

    torch.manual_seed(a.seed)

    def load(d):
        return [json.loads(l) for l in open(os.path.join(d, "items.jsonl"))]

    def vec(r):
        return r["obs"] if "obs" in r else r["state"]  # older state-only rows used "state"

    tasks = a.tasks.split(",") if a.tasks else [None]
    trs, tes = [load(d) for d in a.data.split(",")], [load(d) for d in a.test.split(",")]
    assert len(trs) == len(tes) == len(tasks), "one --data and --test dir per --tasks entry"
    pad = max(len(vec(rs[0])) for rs in trs)

    def feat(t):
        if not a.tasks:
            return lambda x: x.float()
        return mlp_features(t, tasks, pad)

    X = torch.cat([feat(t)(torch.tensor([vec(r) for r in rs], device="cuda")) for t, rs in zip(tasks, trs)])
    Y = torch.tensor([float(r["label"]) for rs in trs for r in rs], device="cuda")
    mu, sd = X.mean(0), X.std(0) + 1e-3
    net = make_policy(X.shape[1], 1, arch="tanh").cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.wd)

    for step in range(a.steps):
        b = torch.randint(0, len(X), (min(a.batch, len(X)),), device="cuda")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net((X[b] - mu) / sd).squeeze(-1), Y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"step {step + 1} loss {loss.item():.4f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "mlp_rm.pt")
    ckpt = {
        "net": net.state_dict(),
        "mu": mu.cpu(),
        "sd": sd.cpu(),
        "train_n": len(X),
        "pos": int(Y.sum()),
        "tasks": tasks if a.tasks else None,
        "pad": pad,
    }
    torch.save(ckpt, path)

    def auc(yy, s):
        pos, neg = s[yy], s[~yy]
        if not len(pos) or not len(neg):
            return float("nan")
        return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())

    # Held-out accuracy per task, against both success definitions.
    out = {}
    for t, tr, te in zip(tasks, trs, tes):
        p = load_mlp_rm(path, t)(torch.tensor([vec(r) for r in te], device="cuda")).cpu().numpy()
        y = np.array([r["label"] for r in te]).astype(bool)
        ys = np.array([r["stacked"] for r in te]).astype(bool)
        pr = p >= 0.5
        out[t or "all"] = dict(
            train_n=len(tr),
            train_pos=int(sum(r["label"] for r in tr)),
            test_n=len(te),
            pos_rate=float(y.mean()),
            acc=float((pr == y).mean()),
            fp=float((pr & ~y).mean()),
            fn=float((~pr & y).mean()),
            auc=auc(y, p),
            acc_stacked=float((pr == ys).mean()),
            fp_stacked=float((pr & ~ys).mean()),
            fn_stacked=float((~pr & ys).mean()),
            auc_stacked=auc(ys, p),
        )
        print("heldout", t, json.dumps(out[t or "all"]), flush=True)
    json.dump(out if a.tasks else out["all"], open(os.path.join(a.out, "heldout.json"), "w"), indent=1)


# --- PPO ---


def verdict_stats(it, pr, y, ys):
    """How well reward verdicts pr match the simulator's success y and jitter-free stacking ys."""
    return dict(
        it=it,
        acc=float((pr == y).mean()),
        fp=float((pr & ~y).mean()),
        fn=float((~pr & y).mean()),
        pos_rate=float(y.mean()),
        acc_stacked=float((pr == ys).mean()),
        fp_stacked=float((pr & ~ys).mean()),
        fn_stacked=float((~pr & ys).mean()),
    )


def cmd_ppo(a):
    """PPO from a BC (or imported) policy with the chosen episode reward."""
    import torch

    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)

    # Policy, its action std, the critic and (for BC-initialized policies) the demos for the BC term.
    ck = torch.load(os.path.join(a.init, "policy.pt"))
    mu_t, sd_t = ck["mu"], ck["sd"]
    mu, sd = mu_t.to(dev), sd_t.to(dev)
    obs_dim, act_dim = len(mu_t), ck["pi"]["6.weight"].shape[0]
    use_bc = ck["k"] > 0 and a.bc_w > 0  # an imported checkpoint has no matching demonstrations
    if use_bc:
        DO, DA = load_demos(a.demos, ck["k"])
        DX = torch.tensor((DO - mu_t.numpy()) / sd_t.numpy(), device=dev)
        DY = torch.tensor(DA, device=dev)
    pi = make_policy(obs_dim, act_dim, arch=ck.get("arch", "relu")).to(dev)
    pi.load_state_dict(ck["pi"])
    log_std = torch.nn.Parameter(torch.full((act_dim,), float(np.log(a.init_std)), device=dev))
    vf = make_value(obs_dim).to(dev)
    opt_pi = torch.optim.Adam(list(pi.parameters()) + [log_std], lr=a.lr)
    opt_v = torch.optim.Adam(vf.parameters(), lr=1e-3)

    # Reward source.
    judge = None
    mlp_rm = None
    if a.reward == "mlp_rm":
        if not a.mlp_rm:
            raise SystemExit("--mlp_rm is required for --reward mlp_rm")
        mlp_rm = load_mlp_rm(a.mlp_rm, a.task)
    if a.reward.startswith("judge") or a.reward == "rm":
        if not a.judge_py:
            raise SystemExit("--judge_py is required for judge and reward-model rewards")
        if a.reward == "rm" and not a.rm:
            raise SystemExit("--rm is required for --reward rm")
        judge = JudgeClient(
            a.judge_py,
            a.judge,
            a.onejev,
            os.path.join(a.out, "judge_server.log"),
            rm=a.rm if a.reward == "rm" else None,
            configured=a.judge_configured,
            kind=a.judge_kind,
        )

    env = make_env(a.task, a.eps)
    env_ev = make_env(a.task, a.eval_n)

    args = dict(vars(a))
    args.pop("func", None)
    # Keys ppo_report.py checks.
    args.update(demos_from=a.demos if use_bc else None, k=ck["k"], bc_w=a.bc_w if use_bc else 0.0)
    log = dict(args=args, curve=[], judge_acc=[], train=[])

    def save(name):
        ckpt = {
            "pi": {k: v.detach().cpu() for k, v in pi.state_dict().items()},
            "mu": mu_t,
            "sd": sd_t,
            "k": ck["k"],
            "arch": ck.get("arch", "relu"),
            "log_std": log_std.detach().cpu(),
        }
        torch.save(ckpt, os.path.join(a.out, name))

    def do_eval(it):
        pi.eval()
        s = dict(it=it, **evaluate(env_ev, pi, mu, sd, a.horizon))
        pi.train()
        log["curve"].append(s)
        print("eval", s, flush=True)
        json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
        save(f"policy_it{it}.pt")

    t0 = time.time()
    do_eval(0)

    for it in range(1, a.iters + 1 if a.reward != "none" else 1):
        # 1. One batched episode with exploration noise.
        seed = 1_000_000 + 10_000 * a.seed + it
        O, U, succ, succ_end, imgs, stacked, R, final = episode(
            env, pi, mu, sd, seed, a.horizon, std=log_std.detach().exp(), render=judge is not None
        )
        y = succ.cpu().numpy().astype(bool)
        ys = stacked.cpu().numpy().astype(bool)

        # 2. Rewards: r is one number per episode, pr the reward's success verdict.
        if judge:
            if os.environ.get("TMPDIR"):
                os.makedirs(os.environ["TMPDIR"], exist_ok=True)  # recreate if removed mid-run
            img_dir = tempfile.mkdtemp(prefix=f"ms_it{it}_", dir=os.environ.get("TMPDIR"))
            py, pc, pm, probs = judge_scores(judge, a.task, imgs, img_dir)
            if a.keep_images and it <= 2:  # a sample of labelled photos for inspection
                kd = os.path.join(a.out, f"photos_it{it}")
                shutil.copytree(img_dir, kd)
                labels = [dict(i=i, success=bool(y[i]), stacked=bool(ys[i]), probs=probs[i]) for i in range(len(y))]
                json.dump(labels, open(os.path.join(kd, "labels.json"), "w"), indent=1)
            shutil.rmtree(img_dir, ignore_errors=True)
            if a.reward == "judge_margin":
                r, pr = pm, pm > 0
            elif a.reward == "judge_progress":
                r, pr = py, pc >= 0.5  # RoboReward: expected progress; verdict P(5)
            elif a.reward == "judge":
                r, pr = pc, pc >= 0.5
            elif a.reward == "judge01":
                r, pr = (py >= 0.5).astype(float), py >= 0.5
            else:
                r, pr = py, py >= 0.5  # judge_yes, and rm (P(success) from the reward model)
            log["judge_acc"].append(verdict_stats(it, pr, y, ys))
        elif mlp_rm is not None:  # state-based reward model on the state after release + lift
            r = mlp_rm(final).cpu().numpy()
            pr = r >= 0.5
            log["judge_acc"].append(verdict_stats(it, pr, y, ys))
        elif a.reward == "dense":
            r = R.sum(0).cpu().numpy()  # logged return; the per-step rewards go into GAE below
        else:
            r = y.astype(float)

        # 3. Advantages with GAE.
        T, N = O.shape[:2]
        Of, Uf = O.reshape(T * N, -1), U.reshape(T * N, -1)
        with torch.no_grad():
            V = vf(Of).reshape(T, N)
            std = log_std.exp()
            LP0 = (-0.5 * ((Uf - pi(Of)) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        if a.reward == "dense":  # shaped reward on every policy step
            rew = R
        else:  # one reward per episode, on the last policy step
            rew = torch.zeros(T, N, device=dev)
            rew[-1] = torch.tensor(r, dtype=torch.float32, device=dev)
        adv = torch.zeros(T, N, device=dev)
        last = torch.zeros(N, device=dev)
        for t in reversed(range(T)):  # GAE with the critic
            nv = V[t + 1] if t + 1 < T else torch.zeros(N, device=dev)
            d = rew[t] + 0.99 * nv - V[t]
            last = d + 0.99 * 0.95 * last
            adv[t] = last
        ret = (adv + V).reshape(-1)
        adv = adv.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # 4. PPO update, stopping early once the policy has moved past target_kl.
        kls, clips, n_ep, stopped = [], [], 0, False
        for _ in range(5):
            if stopped:
                break
            perm = torch.randperm(T * N, device=dev)
            n_ep += 1
            for j in range(0, T * N, 512):
                b = perm[j : j + 512]
                lv = ((vf(Of[b]).squeeze(-1) - ret[b]) ** 2).mean()
                opt_v.zero_grad()
                lv.backward()
                opt_v.step()
                if it <= 2 or stopped:
                    continue  # critic warm-up / policy update stopped for this iteration
                lp = (-0.5 * ((Uf[b] - pi(Of[b])) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
                lr_ = lp - LP0[b]
                ratio = lr_.exp()
                with torch.no_grad():  # approximate KL(old || new) and clip fraction, as in CleanRL
                    kls.append(float(((ratio - 1) - lr_).mean()))
                    clips.append(float(((ratio - 1).abs() > 0.2).float().mean()))
                if a.target_kl and kls[-1] > 1.5 * a.target_kl:
                    stopped = True
                    continue
                lpg = -torch.min(ratio * adv[b], ratio.clamp(0.8, 1.2) * adv[b]).mean()
                loss = lpg
                if use_bc:
                    k = torch.randint(0, len(DX), (256,), device=dev)
                    loss = loss + a.bc_w * (0.97**it) * ((pi(DX[k]) - DY[k]) ** 2).mean()
                opt_pi.zero_grad()
                loss.backward()
                opt_pi.step()

        # 5. Log.
        tr = dict(
            it=it,
            success=float(y.mean()),
            stacked=float(ys.mean()),
            success_at_end=float(succ_end.float().mean()),
            reward=float(np.mean(r)),
            std=float(log_std.detach().exp().mean()),
            sec=time.time() - t0,
            epochs=n_ep,
            kl=float(np.mean(kls)) if kls else 0.0,
            clipfrac=float(np.mean(clips)) if clips else 0.0,
        )
        log["train"].append(tr)

        line = (
            f"it {it} train_success {tr['success']:.3f} reward {tr['reward']:.3f} std {tr['std']:.3f} "
            f"epochs {n_ep} kl {tr['kl']:.4f} clip {tr['clipfrac']:.2f} {tr['sec']:.0f}s"
        )
        if log["judge_acc"] and log["judge_acc"][-1]["it"] == it:
            ja = log["judge_acc"][-1]
            line += (
                f" judge_acc {ja['acc']:.3f} fp {ja['fp']:.3f} fn {ja['fn']:.3f} fp_vs_stacked {ja['fp_stacked']:.3f}"
            )
        print(line, flush=True)

        if it % a.eval_every == 0:
            do_eval(it)

    if a.reward != "none" and a.iters % a.eval_every:
        do_eval(a.iters)
    save("policy.pt")
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    if judge:
        judge.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task", default="StackCube-v1", choices=sorted(TASKS))
    common.add_argument(
        "--demos", default=None, help="ManiSkill trajectory .h5 with state obs, pd_ee_delta_pos actions"
    )
    common.add_argument("--horizon", type=int, default=None, help="policy steps per episode (default: the task's)")
    common.add_argument("--eval_n", type=int, default=500)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--out", required=True)

    b = sub.add_parser("bc", parents=[common])
    b.set_defaults(func=cmd_bc)
    b.add_argument("--k", type=int, default=10, help="number of demonstrations")
    b.add_argument("--steps", type=int, default=20000)
    b.add_argument("--obs_noise", type=float, default=0.0, help="Gaussian noise on normalized observations during BC")
    b.add_argument("--check_std", type=float, default=0.0, help="also evaluate with this exploration std")

    m = sub.add_parser("import", parents=[common])
    m.set_defaults(func=cmd_import)
    m.add_argument("--ckpt", required=True, help="ManiSkill PPO baseline checkpoint (ppo_pd_ee_delta_pos_ckpt.pt)")
    m.add_argument("--check_std", type=float, default=0.0)

    ph = sub.add_parser("photos", parents=[common])
    ph.set_defaults(func=cmd_photos)
    ph.add_argument("--init", required=True)
    ph.add_argument("--stds", default="0,0.03,0.05")
    ph.add_argument("--train_n", type=int, default=1500)
    ph.add_argument("--test_n", type=int, default=500)
    ph.add_argument("--pos_frac", type=float, default=0.45)
    ph.add_argument("--batch", type=int, default=250)
    ph.add_argument("--max_batches", type=int, default=200)
    ph.add_argument(
        "--state_only", action="store_true", help="final states and labels only, no photos (MLP reward model)"
    )
    ph.add_argument(
        "--balanced_test", action="store_true", help="test split balanced like train (default: as it comes)"
    )

    pr = sub.add_parser("probe", parents=[common])
    pr.set_defaults(func=cmd_probe)
    pr.add_argument("--policies", required=True, help="comma-separated NAME=policy dir or .pt")
    pr.add_argument("--n", type=int, default=64, help="episodes per policy (layouts: seed 4,000,000 + --seed)")

    mr = sub.add_parser("mlp_rm", parents=[common])
    mr.set_defaults(func=cmd_mlp_rm)
    mr.add_argument("--data", required=True, help="photos output's train dir (comma-separated, one per --tasks entry)")
    mr.add_argument("--test", required=True, help="held-out final states: photos test dir (comma-separated likewise)")
    mr.add_argument("--tasks", default="", help="comma-separated task ids: one universal model over these tasks")
    mr.add_argument("--steps", type=int, default=2000)
    mr.add_argument("--batch", type=int, default=64)
    mr.add_argument("--lr", type=float, default=1e-3)
    mr.add_argument("--wd", type=float, default=1e-4)

    p = sub.add_parser("ppo", parents=[common])
    p.set_defaults(func=cmd_ppo)
    p.add_argument("--init", required=True, help="BC dir (policy.pt from the bc subcommand)")
    p.add_argument(
        "--reward",
        default="priv",
        choices=[
            "priv",
            "judge",
            "judge_yes",
            "judge01",
            "judge_margin",
            "judge_progress",
            "rm",
            "mlp_rm",
            "dense",
            "none",
        ],
    )
    p.add_argument("--mlp_rm", default=None, help="state-based reward model (mlp_rm.pt) for --reward mlp_rm")
    p.add_argument("--rm", default=None, help="reward-model dir (reward_model.py train --out) for --reward rm")
    p.add_argument("--judge", default="baselabs/elephant-1", help="decision model (hub id or local merged dir)")
    p.add_argument("--judge_configured", action="store_true", help="serve it with dmrobot3d's configured engine (Joey)")
    p.add_argument(
        "--judge_kind",
        default="decision",
        choices=["decision", "vlm", "roboreward"],
        help="vlm: --judge is a general VLM asked zero-shot; "
        "roboreward: --judge is RoboReward-8B (--reward judge_progress)",
    )
    p.add_argument("--judge_py", default=None, help="decision-model Python for ms_judge_server.py")
    p.add_argument("--onejev", default="", help="OneJev checkout for the judge process's PYTHONPATH")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--eps", type=int, default=256)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--bc_w", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--init_std", type=float, default=0.1)
    p.add_argument("--target_kl", type=float, default=0.02)
    p.add_argument("--keep_images", action="store_true", help="keep iterations 1-2's labelled photos in OUT")

    a = ap.parse_args()
    if a.horizon is None:
        a.horizon = TASKS[a.task]["horizon"]
    a.func(a)


if __name__ == "__main__":
    main()
