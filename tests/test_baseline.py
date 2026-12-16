"""Проверки правил и единицы агрегации на синтетических данных."""

import unittest

import pandas as pd

from src.models.baseline import score_rows, summarize


class BaselineTest(unittest.TestCase):
    def test_requires_fresh_report_and_revenue_on_same_slice(self) -> None:
        rows = pd.DataFrame(
            {
                "criteria_count": [5, 3, 5, 4, 5, 5],
                "revenue_group": [
                    "10m_50m",
                    "10m_50m",
                    "under_10m",
                    "from_2b",
                    "no_base_year",
                    "50m_120m",
                ],
                "fin_not_filed_years_last": [1, 0, 0, 0, None, None],
            }
        )
        scores = score_rows(rows)

        self.assertEqual(scores["count"].ge(4).tolist(), [True, False, True, True, False, True])
        self.assertEqual(
            scores["count_with_conditions"].ge(4).tolist(),
            [False, False, False, True, False, False],
        )

    def test_groups_by_company_and_its_risk_anchor(self) -> None:
        rows = pd.DataFrame(
            {
                "risk_inn": ["a", "a", "a", "a", "b", "b"],
                "inn": ["a", "a", "c", "c", "b", "c"],
                "is_risk": [1, 1, 0, 0, 1, 0],
                "count": [5, 3, 5, 3, None, 1],
                "count_with_conditions": [None, 3, 5, 3, None, None],
            }
        )

        count, conditional = summarize(rows, "any_slice", (4,))

        self.assertEqual((count["risk_n"], count["risk_found"]), (2, 1))
        self.assertEqual((count["bg_n"], count["bg_selected"]), (2, 1))
        self.assertEqual((conditional["risk_n"], conditional["risk_found"]), (2, 0))
