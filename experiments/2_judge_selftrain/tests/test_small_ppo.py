"""Check matched small-model settings and Slurm dependencies without submitting real jobs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

PPO = Path(__file__).resolve().parents[1] / "ppo"


class SmallPPOTests(unittest.TestCase):
    def test_defaults_match_existing_4b_budget(self):
        code = 'source "$1/small_config.sh"; printf "%s\\n" "$JOEY" "$QWEN_SMALL" "$PPO_ITERS" "$PPO_EPS" "$PPO_EVAL_N" "$PPO_SEEDS" "$PPO_RESULTS"'
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PPO_", "SMALL_", "JOEY", "QWEN_"))}
        lines = subprocess.check_output(["bash", "-c", code, "test", str(PPO)], env=env, text=True).splitlines()
        self.assertEqual(lines[:6], ["baselabs/joey-1", "Qwen/Qwen3.5-2B", "50", "128", "200", "0 1 2"])
        self.assertTrue(lines[6].endswith("results/ppo_small"))

    def test_submission_passes_budget_and_joins_both_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("bc40/policy.pt", "bc40/demos.npz", "train/items.jsonl", "test/items.jsonl"):
                p = root / name; p.parent.mkdir(exist_ok=True); p.write_text("test")
            fake = root / "sbatch"
            fake.write_text("#!/usr/bin/env python3\n"
                            "import json, os, pathlib, sys\n"
                            "p=pathlib.Path(os.environ['TEST_CAPTURE'])\n"
                            "rows=p.read_text().splitlines() if p.exists() else []\n"
                            "with p.open('a') as f: f.write(json.dumps({'args':sys.argv[1:], 'env':dict(os.environ)})+'\\n')\n"
                            "print(1000+len(rows))\n")
            fake.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("PPO_", "SMALL_", "JOEY", "QWEN_"))}
            env.update(PATH=str(root) + os.pathsep + env["PATH"], WORK=str(root / "work"),
                       SMALL_INIT=str(root / "bc40"), JUDGE_TRAIN=str(root / "train"), JUDGE_TEST=str(root / "test"),
                       TEST_CAPTURE=str(root / "capture.jsonl"), PPO_SEEDS="3 4")
            subprocess.run(["bash", str(PPO / "submit_small.sh")], env=env, check=True, capture_output=True, text=True)
            calls = [json.loads(x) for x in (root / "capture.jsonl").read_text().splitlines()]
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0]["args"][-1], "joey")
            self.assertEqual(calls[1]["args"][-1], "qwen")
            self.assertIn("--dependency=afterok:1000:1001", calls[2]["args"])
            for call in calls:
                self.assertEqual(call["env"]["PPO_SEEDS"], "3 4")
                self.assertEqual(call["env"]["PPO_ITERS"], "50")
                self.assertEqual(call["env"]["SMALL_INIT"], str(root / "bc40"))

    def test_missing_checkpoint_fails_before_scheduler(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, SMALL_INIT=tmp)
            result = subprocess.run(["bash", str(PPO / "submit_small.sh"), "--dry-run"], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing prerequisite", result.stderr)
            self.assertNotIn("sbatch", result.stdout)


if __name__ == "__main__":
    unittest.main()
