"""Multimodal decision inference honoring the checkpoint's readout/attention/calibration files.

The pinned OneJev MM engine predates serve.patch's readout support. PPO asks one question per image, so use a
whole-prompt forward with the same two attention blocks as training. Keep the historical qev: backend unchanged.
"""
from contextlib import nullcontext
from pathlib import Path

import torch
from qev import readout as ro
from qev.calibrate import Calibration
from qev.engine import BranchResult
from qev.mm_engine import MMDecisionEngine, local_model_dir


class ConfiguredMMDecisionEngine(MMDecisionEngine):
    def __init__(self, model_path, **kwargs):
        model_path = local_model_dir(model_path)
        cfg = ro.ReadoutConfig.load(model_path)
        # Graph captures and shared-prefix forks in the pinned MM engine assume causal attention.
        kwargs.update(fork_mode="sequential", cuda_graphs=False)
        kwargs.setdefault("max_branch_tokens", 16384)
        super().__init__(model_path, **kwargs)
        self.readout = ro.Readout.attach(self.model, cfg, slot_ids=self.slot_ids,
                                        head_path=Path(model_path) / ro.HEAD_FILE if cfg.head else None,
                                        device=self.device)
        if cfg.head:
            self.readout.head.eval()
            self.max_slots = min(self.max_slots, cfg.n_slots)
        calibration = Path(model_path) / "calibration.json"
        if calibration.exists():
            self.calibration = Calibration.load(calibration)
        self.info.extra.update(attention=cfg.attention, readout=cfg.readout, calibration=self.calibration.source,
                               runtime="configured_mm_full_prompt")

    def _run_single(self, prep, rendered):
        r, suffix = rendered[0], prep.suffixes[0]
        prefix = len(prep.prefix_ids)
        inputs = dict(prep.inputs)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], torch.tensor([suffix], device=self.device)], 1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        if "mm_token_type_ids" in inputs:
            types = inputs["mm_token_type_ids"]
            inputs["mm_token_type_ids"] = torch.cat(
                [types, torch.zeros((1, len(suffix)), dtype=types.dtype, device=self.device)], 1)
        positions = torch.cat([prep.positions, self._suffix_positions(prefix, len(suffix), 1, prep.delta)], -1)
        width = inputs["input_ids"].shape[1]
        context = ro.blocks(ro.block_ids([prefix], [width], width, self.device)) if self.readout.config.noncausal else nullcontext()
        with context:
            hidden = self.model.model(**inputs, position_ids=positions, use_cache=False, return_dict=True).last_hidden_state
        if self.readout.head is None:
            (logits, mass), = self._readout_rows(hidden[:, -1], [r.n_slots])
        else:
            # Head option spans are token positions in the expanded multimodal prompt.
            prompt = self._render_prompt(self._current_state, r.suffix)
            start = prompt.rindex(r.suffix)
            ids, _, spans = ro.token_layout(self.tokenizer, prompt, start,
                                           [(start + a, start + b) for a, b in r.option_spans])
            if ids[-len(suffix):] != suffix:
                raise ValueError("Readout token layout differs from the prepared question suffix")
            shift = width - len(ids)   # image expansion is entirely in the prefix
            spans = [(a + shift, b + shift) for a, b in spans]
            if any(a < prefix or b > width or b <= a for a, b in spans):
                raise ValueError("Readout option spans must stay inside the question suffix")
            self.readout.capture.pop()   # release the hook's reference to this forward
            logits = self.readout.head(hidden[:, -1], ro.pool_options(hidden, [spans], r.n_slots))[0].tolist()
            mass = 1.0
        return [BranchResult(r.qid, r.kind, r.labels, r.descriptions, logits, mass, len(suffix))]

    def _run_sequential(self, state, rendered):
        self._current_state = state
        result = []
        with torch.inference_mode():
            for question in rendered:
                result.extend(self._run_single(self._prepare(state, [question]), [question]))
        return result

    _run_batched = _run_sequential

    def _full_logits(self, state, rendered):
        return [branch.logits for branch in self._run_sequential(state, rendered)]
