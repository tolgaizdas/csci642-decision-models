"""Guard against reporting incomplete PPO runs or combining incompatible experiments."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("ppo_report", Path(__file__).parents[1] / "ppo/shared/ppo_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class ReportTests(unittest.TestCase):
    def make_run(self, root, seed=0, final_it=3, completed=True):
        path = Path(root) / "priv" / f"s{seed}"
        path.mkdir(parents=True)
        log = {
            "args": {"reward": "priv", "seed": seed, "iters": 3, "eps": 4},
            "curve": [{"it": 0, "success": 0.5}, {"it": final_it, "success": 0.75}],
        }
        (path / "log.json").write_text(json.dumps(log))
        if completed:
            (path / "policy.pt").touch()

    def test_seed_summary_and_gain(self):
        with tempfile.TemporaryDirectory() as root:
            self.make_run(root, seed=0)
            self.make_run(root, seed=1)
            result = report.summarize(report.collect(root))["priv"]
            self.assertEqual(result["n"], 2)
            self.assertEqual(result["gain"], {"mean": 0.25, "sd": 0.0})

    def test_interrupted_run_excluded(self):
        with tempfile.TemporaryDirectory() as root:
            self.make_run(root, completed=False)
            self.assertEqual(report.collect(root), [])

    def test_final_policy_requires_final_evaluation(self):
        with tempfile.TemporaryDirectory() as root:
            self.make_run(root, final_it=2)
            with self.assertRaisesRegex(ValueError, "no evaluation at iteration 3"):
                report.collect(root)

    def test_different_budgets_not_pooled(self):
        with tempfile.TemporaryDirectory() as root:
            self.make_run(root, seed=0)
            self.make_run(root, seed=1)
            rows = report.collect(root)
            rows[1]["args"]["eps"] = 128
            with self.assertRaisesRegex(ValueError, "mixed eps"):
                report.summarize(rows)

    def test_one_seed_has_no_estimated_spread(self):
        with tempfile.TemporaryDirectory() as root:
            self.make_run(root)
            result = report.summarize(report.collect(root))["priv"]
            self.assertIsNone(result["final"]["sd"])


if __name__ == "__main__":
    unittest.main()
