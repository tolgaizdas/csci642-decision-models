"""Decision models (Elephant-1, Joey-1) scored in batches, like the general-VLM baseline (vlm_judges.ZeroShotVLM):
`batch` photos per forward pass, one pass per question.

OneJev's decide() takes one photo at a time. This builds the same prompts, right-pads a batch of them (as OneJev's
training code does), runs one forward pass and reads the option logits with the engine's own readout and calibration.
The attention mask matches the engine passed in, so batched scores are comparable with its decide():
  MMDecisionEngine            causal (how judge.py has always served Elephant-1)
  ConfiguredMMDecisionEngine  the checkpoint's readout.json (block-bidirectional for Elephant-1 and Joey-1)
bench_judges.py checks the two agree.
"""

import os
import sys
from contextlib import nullcontext

HERE = os.path.dirname(os.path.abspath(__file__))
DMROBOT3D = os.path.join(HERE, "..", "..", "..", "dmrobot3d")


def load_engine(model, configured=False, device="cuda:0"):
    """A OneJev engine for `model`; configured=True honours the checkpoint's readout.json."""
    from qev.mm_engine import MMDecisionEngine, local_model_dir

    if configured:
        sys.path.insert(0, DMROBOT3D)
        from configured_mm_engine import ConfiguredMMDecisionEngine

        return ConfiguredMMDecisionEngine(local_model_dir(model), device=device, gpu_preprocess=True)
    return MMDecisionEngine(local_model_dir(model), device=device, cuda_graphs=True, gpu_preprocess=True)


def build_batch(processor, template_kwargs, style, states, suffix_texts, imgs):
    """Tokenize a batch of prompts.

    Returns (right-padded processor tensors, prefix length of every row, real length of every row). The prefix is the
    system turn plus the state block (with the image), split exactly as MMDecisionEngine._prepare splits it.
    """
    from qev import media as mmedia
    from qev.mm_engine import MARK
    from qev.prompt import build_messages

    def render(state, suffix):
        messages = build_messages(state, suffix, style)
        return mmedia.render_prompt(processor, template_kwargs, messages, [{"type": "image"}])

    def encode(text):
        return processor.tokenizer.encode(text, add_special_tokens=False)

    prompts = [render(s, x) for s, x in zip(states, suffix_texts)]
    processor.tokenizer.padding_side = "right"
    out = processor(text=prompts, images=list(imgs), padding=True, return_tensors="pt")
    lengths = out["attention_mask"].sum(1).tolist()

    # The prefix ends where the full prompt stops matching the prompt rendered up to the question marker.
    prefix = []
    for row, (state, prompt, length) in enumerate(zip(states, prompts, lengths)):
        full, marked = encode(prompt), render(state, MARK)
        before = encode(marked[: marked.index(MARK)])
        n = len(before)
        while n > 0 and full[:n] != before[:n]:
            n -= 1
        suffix = full[n:]
        if not suffix or out["input_ids"][row, length - len(suffix) : length].tolist() != suffix:
            raise RuntimeError("expanded prompt does not end with the question suffix")
        prefix.append(length - len(suffix))
    return out, prefix, lengths


def check_attention(engine, img):
    """Behavioural check of the attention mask on one photo.

    Change the last token of the question suffix and see which earlier hidden states move. With causal attention none
    can; with block-bidirectional attention earlier suffix tokens must move and the prefix (system turn, photo, state)
    must not. Raises if the model does not behave as its engine's readout.json says.
    """
    import torch
    from qev import readout as ro
    from qev.prompt import render_question
    from qev.schema import SystemOneRequest

    req = SystemOneRequest.model_validate(
        {
            "state": "A photo: <image:1>",
            "questions": {
                "q": {"type": "choice", "instructions": "Is there a basket?", "criteria": {"yes": None, "no": None}}
            },
        }
    )
    q = render_question("q", req.questions["q"], style=engine.style)
    out, prefix, lengths = build_batch(
        engine.processor, engine.template_kwargs, engine.style, [req.state], [q.suffix], [img]
    )
    inputs = {k: v.to(engine.device) for k, v in out.items()}
    P, L, width = prefix[0], lengths[0], inputs["input_ids"].shape[1]
    readout = getattr(engine, "readout", None)
    expected = readout is not None and readout.config.noncausal

    def hidden(ids):
        context = ro.blocks(ro.block_ids(prefix, lengths, width, engine.device)) if expected else nullcontext()
        with torch.inference_mode(), context:
            out = engine.model.model(**{**inputs, "input_ids": ids}, use_cache=False, return_dict=True)
            return out.last_hidden_state.float()

    # Swap the last token for a different one.
    changed = inputs["input_ids"].clone()
    changed[0, L - 1] = engine.tokenizer.encode(" basket", add_special_tokens=False)[0]
    if torch.equal(changed, inputs["input_ids"]):
        raise RuntimeError("attention check: the test token did not change")

    a, b = hidden(inputs["input_ids"]), hidden(changed)
    res = dict(
        attention="block_bidirectional" if expected else "causal",
        prefix_tokens=P,
        suffix_tokens=L - P,
        prefix_change=float((a - b)[0, :P].abs().max()),
        earlier_suffix_change=float((a - b)[0, P : L - 1].abs().max()),
        changed_token_change=float((a - b)[0, L - 1].abs().max()),
    )

    ok = (
        res["changed_token_change"] > 1e-3
        and res["prefix_change"] < 1e-4
        and (res["earlier_suffix_change"] > 1e-3 if expected else res["earlier_suffix_change"] < 1e-4)
    )
    if not ok:
        raise RuntimeError(f"attention check failed: {res}")
    return res


class BatchedDecisionJudge:
    """Batched scoring with the same request and reply format as ZeroShotVLM.score.

    items: dicts with state, questions {name: [options]}, instructions {name: text} -> [{name: {option: P}}]
    """

    def __init__(self, engine, batch=16):
        self.eng, self.batch = engine, batch
        self.readout = getattr(engine, "readout", None)  # only the configured engine has one
        if self.readout is not None and self.readout.head is not None:
            raise NotImplementedError("checkpoints with a trained readout head are not supported in batches yet")

    def _score_batch(self, imgs, items, q):
        """Probabilities for question q over one batch of photos."""
        import torch
        from qev import readout as ro
        from qev.calibrate import softmax
        from qev.prompt import render_question
        from qev.schema import SystemOneRequest

        eng = self.eng
        reqs = [
            SystemOneRequest.model_validate(
                {
                    "state": it["state"],
                    "questions": {
                        q: {
                            "type": "choice",
                            "instructions": it["instructions"][q],
                            "criteria": {o: None for o in it["questions"][q]},
                        }
                    },
                }
            )
            for it in items
        ]
        rendered = [render_question(q, r.questions[q], style=eng.style) for r in reqs]
        states, suffixes = [r.state for r in reqs], [r.suffix for r in rendered]
        out, prefix, lengths = build_batch(eng.processor, eng.template_kwargs, eng.style, states, suffixes, imgs)

        inputs = {k: v.to(eng.device) for k, v in out.items()}
        width = inputs["input_ids"].shape[1]
        noncausal = self.readout is not None and self.readout.config.noncausal
        context = ro.blocks(ro.block_ids(prefix, lengths, width, eng.device)) if noncausal else nullcontext()
        with torch.inference_mode(), context:
            hidden = eng.model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
            rows = torch.arange(len(items), device=eng.device)
            last = hidden[rows, torch.tensor(lengths, device=eng.device) - 1]
            logits = eng._readout_rows(last, [r.n_slots for r in rendered])

        res = []
        for r, (lg, _) in zip(rendered, logits):
            p = softmax(lg, eng.calibration.temperature(r.kind, len(r.labels)))
            res.append({label: float(v) for label, v in zip(r.labels, p)})
        return res

    def score(self, imgs, items):
        """[{question: {option: P}}] for every item, one batched pass per question."""
        res = [dict() for _ in items]
        for q in items[0]["questions"]:
            for i in range(0, len(items), self.batch):
                probs = self._score_batch(imgs[i : i + self.batch], items[i : i + self.batch], q)
                for r, p in zip(res[i : i + self.batch], probs):
                    r[q] = p
        return res
