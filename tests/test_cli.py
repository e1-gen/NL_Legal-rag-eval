"""Tests for CLI subcommands in rag-eval."""

import json
import tempfile
import unittest
from pathlib import Path
from rag_eval.cli import main
from rag_eval.synthetic import FIXTURES_PATH


class TestCLI(unittest.TestCase):
    def test_cli_help(self):
        self.assertEqual(main([]), 0)
        with self.assertRaises(SystemExit) as ctx:
            main(["--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_cli_validate(self):
        self.assertEqual(main(["validate", str(FIXTURES_PATH)]), 0)

    def test_cli_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_file = str(Path(tmp) / "results.json")
            code = main(["demo", "--top-k", "3", "--output", out_file])
            self.assertEqual(code, 0)
            self.assertTrue(Path(out_file).exists())

    def test_cli_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "base.json"
            p2 = Path(tmp) / "cand.json"
            p1.write_text(json.dumps({"recall_at_5": 0.70, "mrr": 0.60}), encoding="utf-8")
            p2.write_text(json.dumps({"recall_at_5": 0.85, "mrr": 0.75}), encoding="utf-8")

            code = main(["compare", "-b", str(p1), "-c", str(p2)])
            self.assertEqual(code, 0)

    def test_cli_check_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            res_file = Path(tmp) / "run.json"
            res_file.write_text(json.dumps({"recall_at_5": 0.85, "mrr": 0.75}), encoding="utf-8")

            # Passing threshold
            self.assertEqual(main(["check-gate", "-r", str(res_file), "-t", "recall@5>=0.80,mrr>=0.70"]), 0)
            # Failing threshold (returns exit 2)
            self.assertEqual(main(["check-gate", "-r", str(res_file), "-t", "recall@5>=0.95"]), 2)

    def test_cli_demo_rejects_non_positive_top_k(self):
        with self.assertRaises(SystemExit) as ctx:
            main(["demo", "--top-k", "0"])
        self.assertEqual(ctx.exception.code, 2)
        with self.assertRaises(SystemExit) as ctx:
            main(["demo", "--top-k", "-1"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
