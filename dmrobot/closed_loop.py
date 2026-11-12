"""Closed-loop, latency-aware evaluation of decision policies in SkillTable.

Many episodes are stepped in lockstep so the GPU can batch their decisions, but each episode keeps its own simulated
clock: the latency charged to a decision is the *batch-size-1* latency of that model on this GPU, predicted from the
sequential measurements of the offline benchmark (latency = a + b * output_tokens). In --realtime mode the world keeps
moving (Poisson disturbances) while the policy thinks, and the robot acts on the observation it decided from.

backends:  oracle | random | kev (HTTP to a running kev.serve) | vllm:<mode> | cascade (kev, escalate to vllm:think if
           max-prob < --tau)
"""
import argparse, concurrent.futures as cf, json, math, os, random, time, urllib.request
import numpy as np

from env import FAMILIES, current_question, dest_phrase, make_task, valid_answers
from rollout import Cfg, advance
from common import LETTERS, kev_request, messages, parse_letter


class Episode:
    def __init__(self, task, cfg, rng):
        self.task, self.w, self.cfg, self.rng = task, task.w, cfg, rng
        self.history, self.log = [], []
        self.max_steps = int(cfg.max_steps_mult * task.optimal_steps()) + 4
        self.steps = self.n_correct = self.n_escalated = 0
        self.think = 0.0
        self.result = None

    def item(self):
        q = current_question(self.w, self.task)
        self.seen = {oid: (o.x, o.y) for oid, o in self.w.objs.items()}
        self.cur = {"state": self.w.describe(self.task.instruction, self.history), "kind": q["kind"], "instructions": q["instructions"],
                    "options": [{"key": k, "desc": d} for k, d in q["options"]], "valid": valid_answers(self.w, self.task),
                    "family": self.task.family}
        return self.cur

    def finish(self, ended):
        w = self.w
        self.result = dict(family=self.task.family, success=ended == "done" and self.task.satisfied(), ended=ended, steps=self.steps,
                           acc=self.n_correct / max(self.steps, 1), sim_time=w.t, think_time=self.think,
                           escalated=self.n_escalated, disturbances=sum(1 for l in self.log if l[0] == "disturb"))

    def apply(self, choice, latency, escalated=False):
        it, w, cfg = self.cur, self.w, self.cfg
        self.steps += 1; self.n_correct += choice in it["valid"]; self.n_escalated += escalated
        lat = latency * cfg.latency_scale
        self.think += lat
        if cfg.realtime: advance(w, self.task, lat, cfg, self.rng, self.log)
        keys = [o["key"] for o in it["options"]]
        if choice not in keys: choice = "table" if it["kind"] == "place" else "done"
        if it["kind"] == "pick":
            if choice == "done": return self.finish("done")
            if not w.held:
                _, dt = w.do_pick(choice, seen_xy=self.seen[choice], slip_p=cfg.slip_p)
                self.history.append(f"pick the {w.objs[choice].label()}")
                advance(w, self.task, dt, cfg, self.rng, self.log)
        else:
            if w.held:
                _, dt = w.do_place(choice)
                self.history.append(f"place it {dest_phrase(w, choice)}")
                advance(w, self.task, dt, cfg, self.rng, self.log)
        if w.t >= cfg.time_limit: return self.finish("timeout")
        if self.steps >= self.max_steps: return self.finish("step_limit")


# ----------------------------------------------------------------------------------------------- backends
class Oracle:
    def __init__(self, seed): self.rng = random.Random(seed)
    def decide(self, items):
        return [(self.rng.choice(it["valid"]) if it["valid"] else it["options"][-1]["key"], 0.0, None, 0) for it in items]


class Random_:
    def __init__(self, seed): self.rng = random.Random(seed)
    def decide(self, items):
        return [(self.rng.choice(it["options"])["key"], 0.0, None, 0) for it in items]


class KevHTTP:
    def __init__(self, url, lat):
        self.url, self.lat = url, lat
        self.pool = cf.ThreadPoolExecutor(32)

    def _one(self, it):
        req = urllib.request.Request(self.url + "/v1/systemone", data=json.dumps(kev_request(it)).encode(),
                                     headers={"content-type": "application/json"})
        body = json.loads(urllib.request.urlopen(req, timeout=120).read())
        a = body["answers"]["next"]
        p = np.array([a["probabilities"][o["desc"]] for o in it["options"]])
        return it["options"][int(p.argmax())]["key"], self.lat["a"], p, 0

    def decide(self, items):
        return list(self.pool.map(self._one, items))


class VLLM:
    def __init__(self, model, mode, lat, max_think=4096, gpu_util=0.6, max_model_len=8192, quantization=None, max_num_seqs=128):
        from vllm import LLM, SamplingParams
        self.mode, self.lat = mode, lat
        self.llm = LLM(model, gpu_memory_utilization=gpu_util, max_model_len=max_model_len, seed=0, quantization=quantization, max_num_seqs=max_num_seqs)
        tok = self.llm.get_tokenizer()
        self.letter_ids = {}
        for i, L in enumerate(LETTERS):
            for s in (L, " " + L):
                ids = tok.encode(s, add_special_tokens=False)
                if len(ids) == 1: self.letter_ids.setdefault(ids[0], i)
        if mode == "letter": self.sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        elif mode == "gen": self.sp = SamplingParams(max_tokens=12, temperature=0.0)
        else: self.sp = SamplingParams(max_tokens=max_think, temperature=0.6, top_p=0.95, top_k=20, seed=0)

    def decide(self, items):
        think = self.mode == "think"
        outs = self.llm.chat([messages(it, think) for it in items], self.sp, chat_template_kwargs={"enable_thinking": think}, use_tqdm=False)
        res = []
        for it, out in zip(items, outs):
            o, k = out.outputs[0], len(it["options"])
            if self.mode == "letter":
                lp = np.full(k, -1e9)
                for tid, l in o.logprobs[0].items():
                    j = self.letter_ids.get(tid)
                    if j is not None and j < k: lp[j] = max(lp[j], l.logprob)
                p = np.exp(lp - lp.max()); p /= p.sum(); j = int(p.argmax()); n = 1
            else:
                j, p, n = parse_letter(o.text, k), None, len(o.token_ids)
            key = it["options"][j]["key"] if j is not None else None
            res.append([key, self.lat["a"] + self.lat.get("b", 0.0) * n, p, n])
        # budget forcing: a thinking trace that ran out of tokens is closed and the answer letter is read in one more pass
        miss = [i for i, r in enumerate(res) if r[0] is None]
        if miss and think:
            from vllm import SamplingParams
            tok = self.llm.get_tokenizer()
            prompts = [tok.apply_chat_template(messages(items[i], True), tokenize=False, add_generation_prompt=True, enable_thinking=True)
                       + outs[i].outputs[0].text + "\n</think>\n\nAnswer: " for i in miss]
            forced = self.llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
            for i, fo in zip(miss, forced):
                k = len(items[i]["options"]); lp = np.full(k, -1e9)
                for tid, l in fo.outputs[0].logprobs[0].items():
                    j = self.letter_ids.get(tid)
                    if j is not None and j < k: lp[j] = max(lp[j], l.logprob)
                res[i][0] = items[i]["options"][int(lp.argmax())]["key"]
                res[i][1] += self.lat["a"]
        return [tuple(r) for r in res]


class Cascade:
    """System 1 (fast decision model) answers; low-confidence decisions escalate to System 2 (thinking LLM)."""
    def __init__(self, s1, s2, tau):
        self.s1, self.s2, self.tau = s1, s2, tau

    def decide(self, items):
        r1 = self.s1.decide(items)
        esc = [i for i, r in enumerate(r1) if r[2] is None or float(np.max(r[2])) < self.tau]
        out = [(c, l, p, n, False) for c, l, p, n in r1]
        if esc:
            r2 = self.s2.decide([items[i] for i in esc])
            for i, (c, l, p, n) in zip(esc, r2):
                out[i] = (c, r1[i][1] + l, p, n, True)   # pay for both models
        return out


# ----------------------------------------------------------------------------------------------- main
def run(backend, n_eps, seed, cfg, families):
    rng = random.Random(seed)
    eps = []
    for e in range(n_eps):
        r = random.Random(rng.randrange(1 << 30))
        task, _ = make_task(families[e % len(families)], r, "all")
        eps.append(Episode(task, cfg, r))
    t0 = time.time()
    while True:
        active = [e for e in eps if e.result is None]
        if not active: break
        items = [e.item() for e in active]
        outs = backend.decide(items)
        for e, o in zip(active, outs):
            e.apply(o[0], o[1], o[4] if len(o) > 4 else False)
    return [e.result for e in eps], time.time() - t0


def summarize(res, deadlines=(60, 120, 240)):
    s = {"n": len(res), "success": float(np.mean([r["success"] for r in res])),
         "decision_acc": float(np.mean([r["acc"] for r in res])),
         "mean_sim_time_success": float(np.mean([r["sim_time"] for r in res if r["success"]] or [float("nan")])),
         "mean_think_time": float(np.mean([r["think_time"] for r in res])),
         "mean_steps": float(np.mean([r["steps"] for r in res])),
         "escalation_rate": float(np.sum([r["escalated"] for r in res]) / max(1, np.sum([r["steps"] for r in res]))),
         "disturbances": float(np.mean([r["disturbances"] for r in res]))}
    for d in deadlines:
        s[f"success@{d}s"] = float(np.mean([r["success"] and r["sim_time"] <= d for r in res]))
    fam = {}
    for r in res: fam.setdefault(r["family"], []).append(r["success"])
    s["by_family"] = {f: float(np.mean(v)) for f, v in sorted(fam.items())}
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--s2_model", default=None)
    ap.add_argument("--kev_url", default="http://127.0.0.1:8009")
    ap.add_argument("--lat", default="{}", help='JSON: {"s1": {"a":..}, "s2": {"a":..,"b":..}}')
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--n", type=int, default=90)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--realtime", type=int, default=1)
    ap.add_argument("--disturb", type=float, default=0.05)
    ap.add_argument("--slip", type=float, default=0.1)
    ap.add_argument("--time_limit", type=float, default=600)
    ap.add_argument("--gpu_util", type=float, default=0.6)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lat = json.loads(a.lat)
    cfg = Cfg(slip_p=a.slip, disturb_rate=a.disturb, realtime=bool(a.realtime), time_limit=a.time_limit, max_steps_mult=3.0)
    if a.backend == "oracle": be = Oracle(a.seed)
    elif a.backend == "random": be = Random_(a.seed)
    elif a.backend == "kev": be = KevHTTP(a.kev_url, lat["s1"])
    elif a.backend.startswith("vllm:"): be = VLLM(a.model, a.backend.split(":")[1], lat["s1"], gpu_util=a.gpu_util, quantization=a.quantization)
    elif a.backend.startswith("cascade"):
        s2 = VLLM(a.s2_model, "think", lat["s2"], gpu_util=a.gpu_util, quantization=a.quantization)
        be = Cascade(KevHTTP(a.kev_url, lat["s1"]), s2, a.tau)
    else: raise ValueError(a.backend)
    res, wall = run(be, a.n, a.seed, cfg, FAMILIES)
    s = {"backend": a.backend, "model": a.model, "s2_model": a.s2_model, "tau": a.tau, "realtime": a.realtime, "disturb": a.disturb,
         "wall_s": wall, **summarize(res)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(s) + "\n")
        for r in res: f.write(json.dumps(r) + "\n")
    print(json.dumps(s, indent=1))
