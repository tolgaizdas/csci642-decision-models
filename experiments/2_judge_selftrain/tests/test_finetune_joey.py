"""Fine-tuning budget, attention preservation, and safe reuse of a completed Joey checkpoint."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[1] / "ppo/shared/finetune_joey.py"
spec = importlib.util.spec_from_file_location("finetune_joey", path)
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)


class JoeyFineTuneTests(unittest.TestCase):
    def test_training_preserves_attention_and_matches_budget(self):
        cmd = ft.training_command("python", "joey", "rows.jsonl", "images", "output", 150, 0, "noncausal")
        for flag, value in [
            ("--attention", "noncausal"),
            ("--readout", "slot_lm"),
            ("--max-steps", "150"),
            ("--accum-rows", "16"),
            ("--max-rows", "16"),
            ("--lr", "1e-4"),
            ("--lora-r", "32"),
            ("--lora-alpha", "64"),
            ("--seed", "0"),
        ]:
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIn("--multimodal", cmd)
        self.assertIn("--merge", cmd)
        self.assertNotIn("--eval", cmd)

    def test_incomplete_checkpoint_is_not_reused(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertFalse(ft.completed(root, {}))
            (Path(root) / "finetune_config.json").write_text(json.dumps({"settings": {}}))
            with self.assertRaisesRegex(ValueError, "merged model files are missing"):
                ft.completed(root, {})

    def test_data_changes_invalidate_completed_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = root / "rows.jsonl"
            rows.write_text('{"label":true}\n')
            expected = ft.settings("joey", rows, root, 150, 0)
            (root / "finetune_config.json").write_text(json.dumps({"settings": expected}))
            (root / "merged").mkdir()
            (root / "merged/config.json").write_text("{}")
            (root / "merged/model.safetensors").touch()
            self.assertTrue(ft.completed(root, expected))
            rows.write_text('{"label":false}\n')
            changed = ft.settings("joey", rows, root, 150, 0)
            with self.assertRaisesRegex(ValueError, "settings/data changed"):
                ft.completed(root, changed)


if __name__ == "__main__":
    unittest.main()
