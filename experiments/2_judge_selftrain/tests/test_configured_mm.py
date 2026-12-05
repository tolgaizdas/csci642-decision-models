"""Attention-block and image-expansion invariants for the Joey serving path (requires the decision-model env)."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "dmrobot3d"))
try:
    import torch
    from qev import readout as ro
    from configured_mm_engine import ConfiguredMMDecisionEngine
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires the decision-model environment with OneJev")
class ConfiguredMMTests(unittest.TestCase):
    def make_engine(self, prefix=2, noncausal=True):
        engine = ConfiguredMMDecisionEngine.__new__(ConfiguredMMDecisionEngine)
        engine.device = torch.device("cpu")
        engine.readout = SimpleNamespace(
            config=ro.ReadoutConfig(attention="noncausal" if noncausal else "causal"), head=None
        )
        calls = []

        def forward(**kwargs):
            calls.append((kwargs, ro._BLOCKS.get()))
            width = kwargs["input_ids"].shape[1]
            return SimpleNamespace(last_hidden_state=torch.arange(width * 3).float().reshape(1, width, 3))

        engine.model = SimpleNamespace(model=forward)
        engine._readout_rows = lambda h, n: [(h[0, :2].tolist(), 1.0)]
        prep = SimpleNamespace(
            prefix_ids=list(range(prefix)),
            suffixes=[[8, 9]],
            delta=0,
            inputs={
                "input_ids": torch.arange(prefix)[None],
                "mm_token_type_ids": torch.ones(1, prefix, dtype=torch.long),
            },
            positions=torch.arange(prefix).view(1, 1, -1).repeat(3, 1, 1),
        )
        question = SimpleNamespace(
            qid="q",
            kind="choice",
            labels=["yes", "no"],
            descriptions=[None, None],
            n_slots=2,
            suffix="QUESTION",
            option_spans=[(0, 1), (1, 2)],
        )
        return engine, prep, question, calls

    def test_image_prefix_and_question_are_separate_attention_blocks(self):
        engine, prep, question, calls = self.make_engine()
        result = engine._run_single(prep, [question])
        self.assertEqual(calls[0][1].tolist(), [[0, 0, 1, 1]])
        self.assertEqual(calls[0][0]["mm_token_type_ids"].tolist(), [[1, 1, 0, 0]])
        self.assertFalse(calls[0][0]["use_cache"])
        self.assertEqual(result[0].logits, [9.0, 10.0])
        self.assertIsNone(ro._BLOCKS.get())

    def test_causal_checkpoint_keeps_causal_context(self):
        engine, prep, question, calls = self.make_engine(noncausal=False)
        engine._run_single(prep, [question])
        self.assertIsNone(calls[0][1])

    def test_head_option_spans_shift_past_expanded_image_tokens(self):
        engine, prep, question, _ = self.make_engine(prefix=4)
        engine._current_state = "state"
        engine.tokenizer = None
        engine._render_prompt = lambda state, suffix: "STATE" + suffix
        engine.readout.head = lambda answer, options: options[:, :, 0]
        engine.readout.capture = SimpleNamespace(pop=Mock())
        with patch.object(ro, "token_layout", return_value=([1, 2, 8, 9], 2, [(2, 3), (3, 4)])):
            result = engine._run_single(prep, [question])
        self.assertEqual(result[0].logits, [12.0, 15.0])
        engine.readout.capture.pop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
