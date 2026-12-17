"""Tests for CI regression gate and threshold checking."""

import unittest
from rag_eval.runner.gate import RegressionGate, parse_thresholds


class TestRegressionGate(unittest.TestCase):
    def test_parse_thresholds(self):
        rules = parse_thresholds("recall@5>=0.80,mrr>=0.70,mean_latency_ms<=150.0")
        self.assertEqual(len(rules), 3)
        self.assertEqual(rules[0], ("recall@5", ">=", 0.80))
        self.assertEqual(rules[1], ("mrr", ">=", 0.70))
        self.assertEqual(rules[2], ("mean_latency_ms", "<=", 150.0))

    def test_check_thresholds_pass_and_fail(self):
        gate = RegressionGate()
        metrics = {"recall_at_5": 0.85, "mrr": 0.72}

        # Test all comparison operators
        self.assertTrue(gate.check_thresholds(metrics, [("recall@5", ">=", 0.80)]).passed)
        self.assertTrue(gate.check_thresholds(metrics, [("recall@5", ">", 0.80)]).passed)
        self.assertTrue(gate.check_thresholds(metrics, [("recall@5", "<=", 0.90)]).passed)
        self.assertTrue(gate.check_thresholds(metrics, [("recall@5", "<", 0.90)]).passed)
        self.assertTrue(gate.check_thresholds(metrics, [("recall@5", "==", 0.85)]).passed)

        # Failing rules
        self.assertFalse(gate.check_thresholds(metrics, [("recall@5", ">=", 0.90)]).passed)
        self.assertFalse(gate.check_thresholds(metrics, [("recall@5", ">", 0.85)]).passed)
        self.assertFalse(gate.check_thresholds(metrics, [("recall@5", "<=", 0.80)]).passed)
        self.assertFalse(gate.check_thresholds(metrics, [("recall@5", "<", 0.85)]).passed)
        self.assertFalse(gate.check_thresholds(metrics, [("recall@5", "==", 0.80)]).passed)

    def test_check_regression(self):
        gate = RegressionGate()
        baseline = {"recall_at_5": 0.90, "mrr": 0.80}
        candidate_ok = {"recall_at_5": 0.88, "mrr": 0.79}  # minor drop < 5%
        candidate_bad = {"recall_at_5": 0.70, "mrr": 0.60} # large drop > 5%

        res_ok = gate.check_regression(candidate_ok, baseline, max_regression_pct=5.0)
        self.assertTrue(res_ok.passed)

        res_bad = gate.check_regression(candidate_bad, baseline, max_regression_pct=5.0)
        self.assertFalse(res_bad.passed)
        self.assertGreaterEqual(len(res_bad.failures), 1)


if __name__ == "__main__":
    unittest.main()
