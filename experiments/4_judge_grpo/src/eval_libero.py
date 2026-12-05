"""Success rate of a MiniVLA checkpoint on LIBERO, with several worker processes sharing one GPU (MiniVLA env).

    python eval_libero.py --repo OPENVLA_MINI_DIR --ckpt RUN/checkpoints/step-*.pt --suite libero_object \
        --unnorm-key libero_object_no_noops --layouts 10 --workers 6 --out OUT_DIR

Each worker loads its own copy of the model (about 3 GB) and runs whole episodes; episodes follow openvla-mini's
run_libero_eval.py (LIBERO's fixed start layouts 0..L-1 per task, 10 wait steps, the suite's step limit, 224 px
image rotated 180 degrees, gripper binarized and flipped). Greedy decoding unless --sample.

Writes OUT/episodes.jsonl and OUT/summary.json (overall and per-task success, seconds per episode, policy-call ms).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
NUM_STEPS_WAIT = 10
G = {}   # per-worker state: model, args, cached env


def init(args):
    a = argparse.Namespace(**args)
    sys.path.insert(0, a.repo)
    import torch
    from prismatic.models.load import load_vla
    torch.manual_seed(a.seed + os.getpid())
    vla = load_vla(a.ckpt, hf_token=None, load_for_training=False)
    vla.vision_backbone.to(dtype=vla.vision_backbone.half_precision_dtype)
    vla.llm_backbone.to(dtype=vla.llm_backbone.half_precision_dtype)
    vla.to(dtype=vla.llm_backbone.half_precision_dtype).to("cuda:0").eval()
    assert a.unnorm_key in vla.norm_stats, f"{a.unnorm_key} not in {list(vla.norm_stats)}"
    G.update(a=a, vla=vla, env=None, env_task=None)


def episode(job):
    task_id, layout = job
    import torch
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image
    from experiments.robot.openvla_utils import get_prismatic_vla_action
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    a, vla = G["a"], G["vla"]
    suite = benchmark.get_benchmark_dict()[a.suite]()
    if G["env_task"] != task_id:
        if G["env"] is not None: G["env"].close()
        G["env"], G["desc"] = get_libero_env(suite.get_task(task_id), "prismatic", resolution=224)
        G["env_task"] = task_id
    env, desc = G["env"], G["desc"]
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(task_id)[layout])
    gen = dict(do_sample=True, temperature=a.temperature) if a.sample else dict(do_sample=False)
    t, success, calls, te = 0, False, [], time.time()
    while t < MAX_STEPS[a.suite] + NUM_STEPS_WAIT:
        if t < NUM_STEPS_WAIT:
            obs, _, _, _ = env.step(get_libero_dummy_action("prismatic")); t += 1; continue
        img = get_libero_image(obs, 224)
        tc = time.time()
        with torch.inference_mode():
            action = get_prismatic_vla_action(vla, None, a.ckpt, {"full_image": img}, desc, a.unnorm_key,
                                              center_crop=False, **gen)
        calls.append(time.time() - tc)
        obs, _, done, _ = env.step(invert_gripper_action(normalize_gripper_action(action, binarize=True)).tolist())
        if done: success = True; break
        t += 1
    return dict(task=task_id, layout=layout, desc=desc, success=success, steps=t - NUM_STEPS_WAIT,
                seconds=round(time.time() - te, 1), call_ms=round(1000 * float(np.median(calls)), 1) if calls else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--unnorm-key", default="libero_object_no_noops")
    ap.add_argument("--tasks", type=int, nargs="*", default=None, help="default: every task in the suite")
    ap.add_argument("--layouts", type=int, default=50, help="start layouts 0..L-1 per task (LIBERO has 50)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from libero.libero import benchmark
    n_tasks = benchmark.get_benchmark_dict()[a.suite]().n_tasks
    tasks = a.tasks if a.tasks else list(range(n_tasks))
    jobs = [(t, l) for t in tasks for l in range(a.layouts)]   # grouped by task, so workers reuse their env
    os.makedirs(a.out, exist_ok=True)
    import multiprocessing as mp
    t0, res = time.time(), []
    pool = mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(vars(a),))
    workers = list(pool._pool)
    with open(os.path.join(a.out, "episodes.jsonl"), "w") as f:
        for r in pool.imap_unordered(episode, jobs, chunksize=max(1, a.layouts // 2)):
            res.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            if len(res) % 10 == 0:
                print(f"{len(res)}/{len(jobs)} episodes, success so far {np.mean([x['success'] for x in res]):.3f}, "
                      f"{time.time() - t0:.0f}s", flush=True)
    # Workers hold EGL contexts and can outlive a normal pool shutdown, which kept a SLURM job alive ~30 min after
    # the work was done. Kill only this pool's own worker processes.
    pool.terminate()
    for p in workers:
        if p.is_alive(): p.kill()
    per_task = {str(t): float(np.mean([r["success"] for r in res if r["task"] == t])) for t in tasks}
    S = dict(ckpt=a.ckpt, suite=a.suite, layouts=a.layouts, sample=a.sample, temperature=a.temperature if a.sample else None,
             n=len(res), success_rate=float(np.mean([r["success"] for r in res])), per_task=per_task,
             wall_seconds=round(time.time() - t0), workers=a.workers,
             episode_seconds_mean=round(float(np.mean([r["seconds"] for r in res])), 1),
             call_ms_median=float(np.median([r["call_ms"] for r in res if r["call_ms"]])))
    with open(os.path.join(a.out, "summary.json"), "w") as f: json.dump(S, f, indent=1)
    print(json.dumps(S), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)   # skip interpreter teardown (multiprocessing/EGL finalizers), everything is written
