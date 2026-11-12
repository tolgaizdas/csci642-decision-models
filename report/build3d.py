"""Build report/skilltable3d/index.html from the template, the collected results JSON and a few derived numbers.

    python build3d.py <data3d.json> <outdir>
"""
import json
import os
import sys

D = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
E1, E2, PV = D["e1"], D["e2"], D["pivot"]


def a(k): return E1.get(k, {}).get("acc")
def l(k): return E1.get(k, {}).get("lat_ms")
def s(k): return E2.get(k, {}).get("success")
def p(k): return PV.get(k, {}).get("success")
def P(x): return "–" if x is None else f"{x * 100:.0f}%"
def P1(x): return "–" if x is None else f"{x * 100:.1f}%"
def L(ms): return "–" if ms is None else (f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.0f} s")


ft, zs, th4, th9 = "onejev4bft_img", "onejev4b_img", "q4_think_img", "q9_think_img"
ez, ef = "elephant_img", "elephantft_img"
speed = l(th4) / l(ft) if l(th4) and l(ft) else None
best_ft = max([k for k in ("onejev4bft_img", "elephantft_img") if k in E1], key=lambda k: E1[k]["acc"])
best_ft_name = {"onejev4bft_img": "OneJev-4B", "elephantft_img": "Elephant-1"}[best_ft]

# per-family dumbbell: OneJev-4B zero-shot -> fine-tuned
fams = ["color_match", "shape_sort", "attribute", "stack_order", "region", "count", "negation", "proximity"]
held = {"negation", "proximity"}
dumb = [["all decisions", a(ez), a(ef), False]] + [[f.replace("_", " "), E1[ez]["by_family"].get(f), E1[ef]["by_family"].get(f), f in held]
                                                   for f in fams if f in E1[ez]["by_family"] and f in E1[ef]["by_family"]]

ft_dyn = E2.get("onejev4bft_dynamic", {})
th_dyn = E2.get("q4_think_dynamic", {})
th_st = E2.get("q4_think_static", {})
dc = E2.get("onejev4bft_dc_dynamic", {})
el_ft = E2.get("elephantft_dynamic", {})
el_st = E2.get("elephantft_static", {})

T = {
 "verdict": (
  f"<p><b>Recommended direction.</b> Use an open-weight multimodal decision model as the robot's high-level policy and adapt it with "
  f"decisions the simulator labels for free. After about 15 minutes of LoRA fine-tuning, Elephant-1 picks the right next action from camera "
  f"images {P(a('elephantft_img'))} of the time in {L(l('elephantft_img'))}; Qwen3.5 thinking models reach {P(a(th4))}–{P(a(th9))} and need "
  f"{L(l(th4))}–{L(l(th9))} per decision.</p>"
  f"<p>On the simulated arm it completes {P(el_st.get('success'))} of tasks when the world waits and {P(el_ft.get('success'))} when objects are "
  f"moved while it works. Qwen3.5-4B with thinking completes {P(th_st.get('success'))} and {P1(th_dyn.get('success'))}. The same models also answer "
  f"yes/no checks and can pick among generated actions drawn on the image, but the zero-shot candidate-selection results are far from the upper bound.</p>"),
 "keys": [
  [P(a("elephantft_img")), f"decisions correct from pixels after LoRA fine-tuning on free simulator labels (Elephant-1, was {P(a('elephant_img'))})"],
  [L(l("elephantft_img")), f"per decision on one A100, about {l(th4) / l('elephantft_img'):.0f}× faster than Qwen3.5-4B thinking"],
  [P(el_ft.get("success")), f"of tasks completed while a person moves objects, against {P1(th_dyn.get('success'))} for the thinking model"],
  [P(el_st.get("success")), f"of tasks completed when the world waits, against {P(th_st.get('success'))} for the thinking model"],
 ],
 "vidcap": ("<b>Left:</b> fine-tuned Elephant-1. <b>Right:</b> Qwen3.5-4B with thinking. Same task and seed in the dynamic world: a person moves "
            "objects at random times (red label), the clock runs while the policy thinks, and the robot acts on the image it decided from. "
            "Elephant-1 finishes at 32 s; the thinking model times out at 608 s, so the clip shows the first 120 s at 2× speed. "
            "Re-rendered on a laptop from the decisions logged on Colab."),
 "gridcap": ("<b>Six more Elephant-1 episodes in the dynamic world,</b> played together at 2× speed. Top: attribute, negation, count. Bottom: region, "
             "stack order, shape sort. Four succeed, including negation after six disturbances; stack order and shape sort fail (the two weakest "
             "families). Replaying all 96 logged Elephant-1 episodes reproduces 95 outcomes exactly; the other still fails, ending one step earlier."),
 "f1text": (
  f"Every model answers the same {E1[zs]['n']} decisions from the 3D simulator: which object to pick next, or where to put the held one. "
  f"The observation is the camera image with number labels; the text names no colors, shapes or positions. Off the shelf, the decision "
  f"models range from {P(a('onejev08b_img'))} (0.8B) to {P(a('elephant_img'))} (Elephant-1) at 30–100 ms. Qwen3.5 answering with a "
  f"single letter is no better ({P(a('q4_letter_img'))} and {P(a('q9_letter_img'))}). Thinking helps ({P(a(th4))} and {P(a(th9))} on "
  f"300 decisions) but takes {L(l(th4))} and {L(l(th9))}, and {P(E1.get(th9, {}).get('forced'))} of the 9B thoughts hit the "
  f"4,096-token budget and had to be cut off. Mammoth-1 (27B) needs about 54 GB in bf16 and did not fit the 40 GB A100; its FP8 path needs a newer GPU."),
 "f2text": (
  f"The simulator's oracle labels every state it visits, so adapting a model costs no annotation. We fine-tuned OneJev1.6-4B with its own "
  f"trainer: LoRA rank 32 with the vision tower frozen, 250 steps over 5,663 image decisions from six task families, about 10 minutes on the "
  f"A100. Image accuracy rose from {P1(a(zs))} to {P1(a(ft))} and latency stayed at {L(l(ft))}. On the two held-out families it rose from "
  f"{P1(E1[zs]['heldout_fam'])} to {P1(E1[ft]['heldout_fam'])}. The same text decision model fine-tuned in the 2D phase, Kev-4B, transfers "
  f"to the 3D scenes when given the text state: {P1(a('kev4b_txt'))} off the shelf, {P1(a('kev4bft_txt'))} fine-tuned, with no 3D data."
  + (f" Elephant-1, the strongest model off the shelf, fine-tuned the same way (LoRA, 250 steps, about 13 minutes) rises from {P1(a('elephant_img'))} to "
     f"{P1(a('elephantft_img'))}, and from {P1(E1['elephant_img']['heldout_fam'])} to {P1(E1['elephantft_img']['heldout_fam'])} on held-out families." if a("elephantft_img") else "")),
 "dumbcap": f"<b>Elephant-1, image observations, {E1['elephant_img']['n']} decisions.</b> Families marked ✕ were held out of fine-tuning.",
 "f3text": (
  "Each episode runs a whole task on the simulated Panda: the policy chooses pick and place actions from the camera image until it declares "
  "the task done, and the arm executes them with inverse kinematics and a physical gripper (10% of grasps slip). Objects that bounce out of a "
  "tray or towers that topple are what the policy sees next. In the <b>dynamic</b> world a person moves an object about once every 20 "
  "simulated seconds, the clock keeps running while the policy thinks, and each decision is charged that model's measured batch-1 latency. "
  f"The thinking model spends {th_dyn.get('think_s', 0):.0f} s thinking per dynamic episode against {ft_dyn.get('think_s', 0):.1f} s for the "
  f"decision model, and sees {th_dyn.get('disturbances', 0):.1f} disturbances against {ft_dyn.get('disturbances', 0):.1f}."
  + (f" A yes/no \"is the task done?\" check by the same model before stopping overruled {dc.get('overrides')} stops but did not raise success ({P(dc.get('success'))} vs {P(ft_dyn.get('success'))})." if dc else "")),
 "barscap": "<b>Task success rate</b>, 48 episodes per policy (16 for the thinking model), equal numbers per task family. Whiskers are 95% Wilson intervals.",
 "f4text": (
  "Some actions are continuous: \"put the block to the left of the red can\" has no fixed list of answers. Here a proposal step samples 10 "
  "free spots on the table, draws them as lettered markers on the camera image, and the model picks one letter. With refinement, two more "
  "rounds resample candidates around the previous picks, weighted by the model's probabilities (as in PIVOT, Nasiriany et al. 2024). The "
  "decision models are the natural fit because one forward pass gives a probability for every candidate. "
  f"After one round they place correctly {P(min(p('onejev4b_r1') or 1, p('elephant_r1') or 1))}–{P(max(p('onejev9b_r1') or 0, p('elephant_r1') or 0))} "
  f"of the time against {P(p('random_r1'))} at random and {P(p('oracle_r1'))} for a perfect picker; refinement lifts OneJev-4B to "
  f"{P(p('onejev4b_r3'))} and Elephant-1 to {P(p('elephant_r3'))}. Qwen3.5 reading a single letter does as well ({P(p('q4_letter_r3'))}), so "
  f"zero-shot spatial judgment is the bottleneck, not the readout. The pick-and-place fine-tune did not transfer to placement "
  f"({P(p('onejev4bft_r3'))}); like those decisions, this one needs its own simulator-labelled data, which the same oracle can provide."),
 "pivotcap": f"<b>Placement success</b> over 200 scenes (30 for thinking, one round only, {PV.get('q4_think_r1', {}).get('lat_s', 0):.0f} s per scene). Relations: left of, right of, in front of, behind, between.",
 "f5text": ("In the 2D study, sending only the decision model's unsure decisions to a thinking LLM matched the big model's accuracy. Here it does not "
            "pay off: the fine-tuned OneJev-4B is right more often than Qwen3.5-9B thinking even on the decisions it is unsure about, so every "
            "escalation threshold lowers accuracy and adds seconds. The cascade does help a zero-shot model (Elephant-1 rises from 66% to 71% when "
            "half its decisions are escalated), but ten minutes of fine-tuning beats it. The table escalates the fine-tuned model to the 9B thinking model "
            "on the 300 decisions both answered."),
 "rq1": f"Yes, from pixels, after adaptation: Elephant-1 fine-tuned gets {P(a('elephantft_img'))} of single decisions right at {L(l('elephantft_img'))}, completes more tasks than a thinking VLM in a static world, and keeps its task success when the world moves.",
 "rq2": "A 4B thinking VLM completes 69% of static tasks (11 of 16) but 12.5% (2 of 16) when the world moves. Escalating unsure decisions to Qwen3.5-9B thinking helps a zero-shot decision model; after fine-tuning, System 1 alone is better and faster.",
 "rq3": f"LoRA on the open weights with free simulator labels: OneJev-4B {P(a(zs))} → {P(a(ft))}, Elephant-1 {P(a('elephant_img'))} → {P(a('elephantft_img'))}, 10–15 minutes each. A text decision model fine-tuned in 2D transfers to the 3D scenes.",
 "rq4": "The same model answers yes/no checks (is the task done?) and picks among generated candidate actions drawn on the image, so it can serve as a verifier or selector, not only a policy.",
 "method": [
  "<b>Simulator.</b> MuJoCo 4 with the Franka Panda from MuJoCo Menagerie; blocks, balls and cans in three sizes and six colors; 1–3 trays. The task logic and oracle are the 2D SkillTable's, re-synced from physics after every primitive.",
  "<b>Tasks.</b> Eight families: color match, shape sort, attribute, negation, stack order, region, proximity, count. Negation and proximity were held out of fine-tuning.",
  "<b>Observation.</b> 512×384 top-down camera image with set-of-mark labels. Decision models get the image plus the instruction and the gripper state; the privileged text state is reported separately.",
  "<b>Models.</b> OneJev1.6 0.8B/4B/9B and Elephant-1 through the OneJev engine (Elephant with its pinned build); Qwen3.5-4B/9B through vLLM 0.33 in three modes; Kev-4B on text. Batch-size-1 latency on an A100 40 GB.",
  "<b>Thinking.</b> 4,096-token budget; a thought that runs out is closed and the answer letter is read in one more pass (budget forcing).",
  "<b>Caveats.</b> One fine-tuning seed. The arm's skills are scripted, so this measures decisions, not motor control. Thinking-model closed loops have 16 episodes. Videos are replays of logged decisions; 95 of 96 Elephant-1 replays on a laptop match the Colab outcome exactly.",
  "<b>Compute.</b> About 6 A100 hours on Colab for all of phase 2 (roughly 40 compute units); much of it went to the slow thinking-model closed loops and to software video rendering.",
 ],
 "e2order": [["oracle", "always correct", "ref"], ["random", "random", "neutral"], ["onejev4b", "OneJev-4B\nzero-shot", "dm"],
             ["onejev4bft", "OneJev-4B\nfine-tuned", "ft"], ["elephantft", "Elephant-1\nfine-tuned", "ft"],
             ["q4_letter", "Qwen3.5-4B\nsingle letter", "gen"], ["q4_think", "Qwen3.5-4B\nthinking", "gen"]],
 "pivotorder": [["random", "random", "neutral"], ["oracle", "perfect\npicker", "ref"], ["onejev4b", "OneJev-4B", "dm"], ["onejev9b", "OneJev-9B", "dm"],
                ["onejev4bft", "OneJev-4B\nfine-tuned", "ft"], ["elephant", "Elephant-1", "dm"], ["q4_letter", "Qwen-4B\nletter", "gen"],
                ["q9_letter", "Qwen-9B\nletter", "gen"], ["q4_think", "Qwen-4B\nthinking", "gen"]],
 "scatterLabels": {"onejev08b_img": [10, 4, "start"], "onejev4b_img": [-10, -6, "end"], "onejev9b_img": [-10, -8, "end"],
                   "elephant_img": [10, -6, "start"], "onejev4bft_img": [10, 4, "start"], "elephantft_img": [10, 4, "start"],
                   "q4_letter_img": [10, -4, "start"], "q4_gen_img": [-10, 16, "end"], "q4_think_img": [-10, 4, "end"],
                   "q9_letter_img": [10, -6, "start"], "q9_think_img": [-10, -6, "end"]},
 "dumbbell": dumb,
 "cascadeHl": 0.0,
}
D["text"] = T
html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "skilltable3d_template.html")).read()
html = html.replace("/*__DATA__*/null", json.dumps(D))
open(os.path.join(OUT, "index.html"), "w").write(html)
print("wrote", os.path.join(OUT, "index.html"), len(html) // 1024, "KB")
