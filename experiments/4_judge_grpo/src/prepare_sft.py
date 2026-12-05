"""Step 1: the first K LIBERO-Object demos per task, as MiniVLA training frames (MiniVLA environment, CPU).

    python prepare_sft.py --repo OPENVLA_MINI_DIR --data-root RLDS_ROOT --k 2 5 10 --out OUT_DIR

Reads `libero_object_no_noops` (openvla/modified_libero_rlds) through openvla-mini's own RLDS reader, so actions get
the same LIBERO standardization (gripper clipped and flipped) and BOUNDS_Q99 normalization to [-1, 1] as in MiniVLA's
training, and images the same decode + 224 px Lanczos resize, then mirrored left-right: the RLDS frames are the camera
image rotated 180 degrees, while the LIBERO-90 MiniVLA and openvla-mini's evaluation use it flipped upside down only.
Only the training split (the first 95% of episodes) is read. Per task, the first K episodes in file order are kept.

The normalization bounds (q01/q99) are those openvla-mini computes over the whole dataset; only the bounds, not the
demos themselves, come from episodes outside the K kept.

Writes per K: OUT/k{K}.npz  images uint8 [N,224,224,3], actions float32 [N,7] (normalized), task int [N],
episode int [N] (index in file order); plus OUT/dataset_statistics.json (key `libero_object_no_noops`, the format
OpenVLA's `norm_stats` expects) and OUT/episodes.json (which episodes each K kept, with lengths).
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data-root", required=True, help="dir containing libero_object_no_noops/")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 5, 10])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import dlimp as dl
    from prismatic.vla.datasets.rlds.dataset import make_dataset_from_rlds
    from prismatic.vla.datasets.rlds.oxe import get_oxe_dataset_kwargs_and_weights
    from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType

    name = "libero_object_no_noops"
    kw, _ = get_oxe_dataset_kwargs_and_weights(a.data_root, [(name, 1.0)], load_camera_views=("primary",),
                                               load_depth=False, load_proprio=False, load_language=True,
                                               action_proprio_normalization_type=NormalizationType.BOUNDS_Q99)
    ds, stats = make_dataset_from_rlds(**kw[0], train=True, shuffle=False, num_parallel_reads=1, num_parallel_calls=1)

    # pass 1: every training episode's instruction and length (images stay encoded)
    eps = []
    for i, tr in enumerate(ds.iterator()):
        lang = tr["task"]["language_instruction"][0].decode().lower()
        eps.append(dict(episode=i, lang=lang, steps=int(len(tr["action"])), action=tr["action"].astype(np.float32),
                        img=tr["observation"]["image_primary"]))
    tasks = sorted({e["lang"] for e in eps})
    print(f"{len(eps)} training episodes, {len(tasks)} tasks", flush=True)
    os.makedirs(a.out, exist_ok=True)

    def decode(b):
        im = tf.io.decode_image(b, expand_animations=False, dtype=tf.uint8)
        # modified_libero_rlds stores the camera image rotated 180 degrees; openvla-mini's LIBERO-90 MiniVLA and its
        # evaluation (get_libero_image) use it flipped upside down only. Mirror left-right so training matches both
        # (checked against the simulator from the original demos' start states: rot180 matches the RLDS frames).
        return np.ascontiguousarray(dl.transforms.resize_image(im, size=(224, 224)).numpy()[:, ::-1])

    kept = {}
    for K in sorted(a.k):
        sel = [e for t in tasks for e in [x for x in eps if x["lang"] == t][:K]]
        short = [t for t in tasks if sum(e["lang"] == t for e in sel) < K]
        assert not short, f"fewer than {K} episodes for {short}"
        I, A, T, E = [], [], [], []
        for e in sel:
            for t in range(e["steps"]):
                I.append(decode(e["img"][t])); A.append(e["action"][t])
                T.append(tasks.index(e["lang"])); E.append(e["episode"])
        np.savez(os.path.join(a.out, f"k{K}.npz"), images=np.stack(I), actions=np.stack(A),
                 task=np.array(T, np.int16), episode=np.array(E, np.int32))
        kept[K] = [dict(episode=e["episode"], task=tasks.index(e["lang"]), steps=e["steps"]) for e in sel]
        print(f"K={K}: {len(sel)} episodes, {len(I)} frames", flush=True)

    tolist = lambda d: {k: tolist(v) if isinstance(v, dict) else (v.tolist() if hasattr(v, "tolist") else v)
                        for k, v in d.items()}
    json.dump({name: tolist(stats)}, open(os.path.join(a.out, "dataset_statistics.json"), "w"), indent=1)
    json.dump(dict(tasks=tasks, n_train_episodes=len(eps), kept=kept), open(os.path.join(a.out, "episodes.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
