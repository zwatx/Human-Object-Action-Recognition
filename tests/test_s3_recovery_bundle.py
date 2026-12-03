import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class S3RecoveryBundleTests(unittest.TestCase):
    def test_runner_binds_one_explicit_python_and_collects_only_after_validation(self):
        runner = (ROOT / "hpc/run_s3_recovery.sh").read_text()
        self.assertIn(': "${HAR_HPC_PYTHON:', runner)
        self.assertIn('python_bin="$HAR_HPC_PYTHON"', runner)
        self.assertNotIn("\npython ", runner)
        self.assertNotIn("\n  python ", runner)
        self.assertIn("from har.evaluate import batched_forward, load_model", runner)
        self.assertIn("validate-fusion-result", runner)
        self.assertLess(
            runner.index("validate-fusion-result"),
            runner.index('"$python_bin" "$recovery_root/collect_s3_results.py"'),
        )

    def test_notebook_passes_its_kernel_interpreter_to_the_runner(self):
        notebook = json.loads((ROOT / "hpc/S3_RECOVERY.ipynb").read_text())
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )
        self.assertIn("'HAR_HPC_PYTHON': sys.executable", source)
        self.assertIn("torch.cuda.is_available()", source)
        self.assertIn("run_s3_recovery.sh", source)
        self.assertNotIn("run_campaign.sh", source)
        self.assertIn("s3_results.zip", source)


if __name__ == "__main__":
    unittest.main()
