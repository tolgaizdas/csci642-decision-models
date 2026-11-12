"""Convert SkillTable decision items into Kev's labelled-request JSONL (soft target = uniform over the oracle-valid actions)."""
import json, random, sys

src, dst = sys.argv[1], sys.argv[2]
n_max = int(sys.argv[3]) if len(sys.argv) > 3 else None
items = [json.loads(l) for l in open(src)]
random.Random(0).shuffle(items)
if n_max: items = items[:n_max]
with open(dst, "w") as f:
    for it in items:
        descs = {o["key"]: o["desc"] for o in it["options"]}
        valid = [descs[k] for k in it["valid"] if k in descs]
        if not valid: continue
        q = {"type": "choice", "instructions": it["instructions"], "criteria": {d: None for d in descs.values()},
             "label": valid[0], "target": {d: 1.0 / len(valid) for d in valid}}
        f.write(json.dumps({"state": it["state"], "questions": {"next": q}}) + "\n")
print("wrote", len(items), "records to", dst)
