"""Smoke test: load a MiniVLA (Prismatic-format) checkpoint and run a few LIBERO episodes (MiniVLA environment, GPU).

    python minivla_smoke.py --repo OPENVLA_MINI_DIR --ckpt RUN_DIR/checkpoints/step-*.pt --suite libero_90 \
        --tasks 0 1 2 --trials 3 [--sample --temperature 1.0] --out OUT_DIR

Follows openvla-mini's experiments/robot/libero/run_libero_eval.py (same start layouts, step limits, wait steps,
image preprocessing and gripper conventions), but runs only the chosen tasks and records timing. Actions are
un-normalized with --unnorm-key (the LIBERO-90 checkpoint only has `libero_90` statistics; the robot and action space
are the same in every LIBERO suite). With --sample, action tokens are sampled instead of decoded greedily, which is
what GRPO rollouts will do.

Writes OUT/results.json (success per episode, seconds per policy call, episode lengths) and, with --videos, one mp4
per episode.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
NUM_STEPS_WAIT = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="openvla-mini checkout")
    ap.add_argument("--ckpt", required=True, help=".../<run>/checkpoints/step-*.pt (config.json next to checkpoints/)")
    ap.add_argument("--suite", default="libero_90")
    ap.add_argument("--tasks", type=int, nargs="+", default=[0])
    ap.add_argument("--trials", type=int, default=3, help="start layouts per task (LIBERO's fixed ones, in order)")
    ap.add_argument("--unnorm-key", default="libero_90")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--videos", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, a.repo)
    import torch
    from libero.libero import benchmark
    from prismatic.models.load import load_vla
    from experiments.robot.libero.libero_utils import (get_libero_dummy_action, get_libero_env, get_libero_image,
                                                       save_rollout_video)
    from experiments.robot.openvla_utils import get_prismatic_vla_action
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action, set_seed_everywhere

    set_seed_everywhere(a.seed)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    vla = load_vla(a.ckpt, hf_token=None, load_for_training=False)
    vla.vision_backbone.to(dtype=vla.vision_backbone.half_precision_dtype)
    vla.llm_backbone.to(dtype=vla.llm_backbone.half_precision_dtype)
    vla.to(dtype=vla.llm_backbone.half_precision_dtype).to("cuda:0").eval()
    load_s = time.time() - t0
    assert a.unnorm_key in vla.norm_stats, f"{a.unnorm_key} not in {list(vla.norm_stats)}"
    gen = dict(do_sample=True, temperature=a.temperature) if a.sample else dict(do_sample=False)
    print(f"loaded in {load_s:.0f}s; {sum(p.numel() for p in vla.parameters()) / 1e9:.2f}B params; generation {gen}",
          flush=True)

    suite = benchmark.get_benchmark_dict()[a.suite]()
    max_steps = MAX_STEPS[a.suite]
    episodes, call_s = [], []
    for task_id in a.tasks:
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        env, desc = get_libero_env(task, "prismatic", resolution=224)
        for ep in range(a.trials):
            env.reset()
            obs = env.set_init_state(init_states[ep])
            frames, success, t, te = [], False, 0, time.time()
            while t < max_steps + NUM_STEPS_WAIT:
                if t < NUM_STEPS_WAIT:
                    obs, _, _, _ = env.step(get_libero_dummy_action("prismatic")); t += 1; continue
                img = get_libero_image(obs, 224)
                frames.append(img)
                tc = time.time()
                with torch.inference_mode():
                    action = get_prismatic_vla_action(vla, None, a.ckpt, {"full_image": img}, desc, a.unnorm_key,
                                                      center_crop=False, **gen)
                call_s.append(time.time() - tc)
                action = invert_gripper_action(normalize_gripper_action(action, binarize=True))
                obs, _, done, _ = env.step(action.tolist())
                if done: success = True; break
                t += 1
            r = dict(task=task_id, desc=desc, trial=ep, success=success, steps=t - NUM_STEPS_WAIT,
                     seconds=round(time.time() - te, 1))
            episodes.append(r)
            print(json.dumps(r), flush=True)
            if a.videos:
                save_rollout_video(frames, f"{task_id}_{ep}", success=success, task_description=desc, log_file=None)
        env.close()

    res = dict(ckpt=a.ckpt, suite=a.suite, tasks=a.tasks, trials=a.trials, generation=gen, unnorm_key=a.unnorm_key,
               load_seconds=round(load_s, 1), success_rate=float(np.mean([e["success"] for e in episodes])),
               policy_call_ms_median=round(1000 * float(np.median(call_s)), 1),
               policy_call_ms_p90=round(1000 * float(np.percentile(call_s, 90)), 1),
               gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), episodes=episodes)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}))


if __name__ == "__main__":
    main()
