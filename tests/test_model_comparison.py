"""Проверки сравнения при ограниченном бюджете и изоляции периода обучения."""

import unittest

import pandas as pd

from src.models.comparison import matched_threshold, paired_interval
from src.models.train_rules import fit_rules


class ModelComparisonTest(unittest.TestCase):
    def test_matched_budget_does_not_break_score_ties(self) -> None:
        scores = pd.Series([0.9, 0.8, 0.8, 0.4, None])
        is_risk = pd.Series([True, False, False, False, False])

        self.assertEqual(matched_threshold(scores, is_risk, 0.25), float("inf"))
        self.assertEqual(matched_threshold(scores, is_risk, 0.5), 0.8)
        self.assertEqual(matched_threshold(scores, is_risk, 1.0), 0.4)

    def test_identical_model_and_rule_have_zero_paired_gain(self) -> None:
        cases = pd.DataFrame(
            {
                "risk_inn": ["a", "a", "a", "b", "b", "b"],
                "is_risk": [1, 0, 0, 1, 0, 0],
                "score": [0.8, 0.6, 0.3, 0.3, 0.6, 0.2],
            }
        )
        reference = cases["score"].ge(0.6)

        self.assertEqual(paired_interval(cases, "score", reference, 50), (0.0, 0.0))

    def test_rule_calibration_rejects_test_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "только на обучении"):
            fit_rules(pd.DataFrame({"split": ["train", "test"]}))
