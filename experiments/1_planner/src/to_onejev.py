"""Decision records (make_dataset.py) -> OneJev fine-tuning rows (image observations).

The target spreads probability evenly over every correct option, so the model learns "any of these is right".

    python to_onejev.py DATA/train.jsonl DATA/train_onejev.jsonl
"""

import json
import sys

src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(dst, "w") as f:
    for line in open(src):
        r = json.loads(line)
        opts = r["options_image"]
        valid = [o["desc"] for o in opts if o["key"] in r["valid"]]
        if not valid:
            continue
        row = {
            "id": r["id"],
            "task": "skilltable3d_" + r["family"],
            "source": "skilltable3d",
            "split": "train",
            "state": r["state_image"],
            "question": {
                "type": "choice",
                "instructions": r["instructions_image"],
                "criteria": {o["desc"]: None for o in opts},
            },
            "target": {d: 1.0 / len(valid) for d in valid},
            "media": [{"type": "image", "path": r["image"], "h": 384, "w": 512}],
        }
        f.write(json.dumps(row) + "\n")
        n += 1
print("rows", n)
