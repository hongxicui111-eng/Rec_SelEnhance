"""Exercise CLI completion without a model service or training process."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_evolve


class EntrypointTests(unittest.TestCase):
    def test_v1_success_writes_readable_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_finetune_full.py").write_text("pass\n")
            log_dir = root / "logs"
            result = {
                "best_metrics": {"NDCG@5": 0.25},
                "best_iteration": 1,
                "total_iterations": 2,
                "termination_reason": "max_iterations_reached",
            }
            argv = ["run_evolve.py", "--project", str(root), "--log-dir", str(log_dir)]
            with patch.object(sys, "argv", argv), \
                    patch.object(run_evolve, "RecSelfEvolveAgent") as agent, \
                    contextlib.redirect_stdout(io.StringIO()):
                agent.return_value.evolve.return_value = result
                run_evolve.main()
            summary = json.loads((log_dir / "evolution_summary.json").read_text())
            self.assertEqual(summary["best_metrics"], result["best_metrics"])
            self.assertEqual(summary["best_iteration"], 1)
            self.assertEqual(summary["total_iterations"], 2)


if __name__ == "__main__":
    unittest.main()
