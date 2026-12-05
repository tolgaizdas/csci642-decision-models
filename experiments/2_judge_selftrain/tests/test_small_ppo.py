"""Check matched small-model settings and Slurm dependencies without submitting real jobs."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

PPO = Path(__file__).resolve().parents[1] / "ppo"


class SmallPPOTests(unittest.TestCase):
    def test_mammoth_uses_signed_margin_and_matched_budget(self):
        code = 'source "$1/mammoth_config.sh"; printf "%s\\n" "$PPO_JUDGE" "$PPO_REWARDS" "$PPO_ITERS" "$PPO_EPS" "$PPO_EVAL_N" "$PPO_SEEDS"'
        env = {k: v for k, v in os.environ.items() if not k.startswith("PPO_")}
        lines = subprocess.check_output(
            ["bash", "-c", code, "test", str(PPO / "mammoth")], env=env, text=True
        ).splitlines()
        self.assertEqual(lines, ["qev_cfg:baselabs/mammoth-1", "cor_margin", "50", "128", "200", "0 1 2"])

    def test_mammoth_matches_existing_a100_request_and_separate_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "policy.pt").write_text("test")
            (root / "demos.npz").write_text("test")
            env = {k: v for k, v in os.environ.items() if not k.startswith("PPO_") and k != "PARTITION"}
            env.update(PPO_INIT=tmp, WORK=str(root / "work"))
            out = subprocess.check_output(
                ["bash", str(PPO / "mammoth/submit_mammoth.sh"), "--dry-run"], env=env, text=True
            )
            self.assertIn("--gres=gpu:a100:1", out)
            self.assertNotIn("--constraint", out)
            self.assertNotIn("--constraint", (PPO.parents[1] / "slurm/p2_ppo_mammoth.sbatch").read_text())
            self.assertIn("--partition=nlp_hiprio", out)
            self.assertIn("--mem=128G", out)
            self.assertIn("--cpus-per-task=16", out)
            self.assertIn("p2_ppo_mammoth.sbatch", out)
            self.assertTrue((root / "work/selftrain_ppo_mammoth/logs").is_dir())
            self.assertFalse((root / "work/selftrain_ppo_mammoth/logs/submissions.txt").exists())

    def test_job_environment_keeps_experiments_directory(self):
        # Slurm starts in --chdir=experiments even when sbatch was invoked elsewhere.
        code = """
set -euo pipefail
module() { :; }
mkdir() { :; }
rm() { :; }
nvidia-smi() { :; }
source slurm/_job_env.sh
test -f 2_judge_selftrain/ppo/small_judges/run_small.sh
printf 'JOB_CWD=%s\\n' "$PWD"
"""
        experiments = PPO.parents[1]
        with tempfile.TemporaryDirectory() as unrelated:
            for submit_dir in (str(experiments.parent), unrelated):
                with self.subTest(submit_dir=submit_dir):
                    env = dict(
                        os.environ,
                        SLURM_SUBMIT_DIR=submit_dir,
                        SLURM_JOB_ID="12345",
                        SLURM_JOB_NAME="test_ppo",
                        USER="test",
                        SLURM_JOB_GPUS="0",
                    )
                    result = subprocess.check_output(["bash", "-c", code], cwd=experiments, env=env, text=True)
                    self.assertIn(f"JOB_CWD={experiments}", result)

    def test_defaults_match_existing_4b_budget(self):
        code = 'source "$1/small_config.sh"; printf "%s\\n" "$JOEY" "$QWEN_SMALL" "$PPO_ITERS" "$PPO_EPS" "$PPO_EVAL_N" "$PPO_SEEDS" "$PPO_RESULTS"'
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PPO_", "SMALL_", "JOEY", "QWEN_"))}
        lines = subprocess.check_output(
            ["bash", "-c", code, "test", str(PPO / "small_judges")], env=env, text=True
        ).splitlines()
        self.assertEqual(lines[:6], ["baselabs/joey-1", "Qwen/Qwen3.5-2B", "50", "128", "200", "0 1 2"])
        self.assertTrue(lines[6].endswith("results/ppo_small"))

    def test_submission_passes_budget_and_joins_both_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("bc40/policy.pt", "bc40/demos.npz", "train/items.jsonl", "test/items.jsonl"):
                p = root / name
                p.parent.mkdir(exist_ok=True)
                p.write_text("test")
            fake = root / "sbatch"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, pathlib, sys\n"
                "p=pathlib.Path(os.environ['TEST_CAPTURE'])\n"
                "rows=p.read_text().splitlines() if p.exists() else []\n"
                "with p.open('a') as f: f.write(json.dumps({'args':sys.argv[1:], 'env':dict(os.environ)})+'\\n')\n"
                "print(1000+len(rows))\n"
            )
            fake.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("PPO_", "SMALL_", "JOEY", "QWEN_"))}
            env.update(
                PATH=str(root) + os.pathsep + env["PATH"],
                WORK=str(root / "work"),
                SMALL_INIT=str(root / "bc40"),
                JUDGE_TRAIN=str(root / "train"),
                JUDGE_TEST=str(root / "test"),
                TEST_CAPTURE=str(root / "capture.jsonl"),
                PPO_SEEDS="3 4",
            )
            subprocess.run(
                ["bash", str(PPO / "small_judges/submit_small.sh")], env=env, check=True, capture_output=True, text=True
            )
            calls = [json.loads(x) for x in (root / "capture.jsonl").read_text().splitlines()]
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0]["args"][-1], "joey")
            self.assertEqual(calls[1]["args"][-1], "qwen")
            self.assertIn("--dependency=afterok:1000:1001", calls[2]["args"])
            for call in calls:
                self.assertEqual(call["env"]["PPO_SEEDS"], "3 4")
                self.assertEqual(call["env"]["PPO_ITERS"], "50")
                self.assertEqual(call["env"]["SMALL_INIT"], str(root / "bc40"))
            # A Joey-only fine-tuning launch creates one model job plus one report, retaining its training budget.
            env.update(SMALL_MODELS="joey_ft", TEST_CAPTURE=str(root / "joey_ft_capture.jsonl"))
            subprocess.run(
                ["bash", str(PPO / "small_judges/submit_small.sh")], env=env, check=True, capture_output=True, text=True
            )
            ft_calls = [json.loads(x) for x in (root / "joey_ft_capture.jsonl").read_text().splitlines()]
            self.assertEqual(len(ft_calls), 2)
            self.assertEqual(ft_calls[0]["args"][-1], "joey_ft")
            self.assertEqual(ft_calls[0]["env"]["JOEY_FT_STEPS"], "150")
            self.assertEqual(ft_calls[0]["env"]["JOEY_FT_SEED"], "0")
            self.assertIn("--dependency=afterok:1000", ft_calls[1]["args"])

    def test_missing_checkpoint_fails_before_scheduler(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, SMALL_INIT=tmp)
            result = subprocess.run(
                ["bash", str(PPO / "small_judges/submit_small.sh"), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing prerequisite", result.stderr)
            self.assertNotIn("sbatch", result.stdout)


if __name__ == "__main__":
    unittest.main()
