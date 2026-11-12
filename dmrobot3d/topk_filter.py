import json, sys, collections
# usage: topk_filter.py scores.jsonl key k out.json   -> 1.0 for the top-k images per task by `key`, else 0.0
src, key, k, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rows = [json.loads(l) for l in open(src)]
by = collections.defaultdict(list)
for r in rows: by[r["task"]].append(r)
keep = {r["image"] for t in by for r in sorted(by[t], key=lambda r: -r[key])[:k]}
json.dump({r["image"]: (1.0 if r["image"] in keep else 0.0) for r in rows}, open(out, "w"))
g = sum(r["success"] for r in rows if r["image"] in keep)
print(out.split("/")[-1], "kept", len(keep), "good", g, "tasks", len({r["task"] for r in rows if r["image"] in keep and r["success"]}))
