"""Сравнение моделей и правил при одинаковой доле отбираемого фона."""

import numpy as np
import pandas as pd

from src.models.baseline import COMPANY_KEY, RANDOM_SEED

CASE_KEY = [*COMPANY_KEY, "is_risk"]


def company_scores(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Возвращает максимумы заданных баллов по компаниям и их группам сравнения."""
    return rows.groupby(CASE_KEY, as_index=False)[columns].max()


def closest_count(cumulative: np.ndarray, target: float) -> int:
    """Возвращает индекс ближайшего накопленного счётчика с приоритетом меньшего отбора."""
    left = max(0, np.searchsorted(cumulative, target, side="left") - 1)
    right = min(left + 1, len(cumulative) - 1)
    chosen = right if abs(cumulative[right] - target) < abs(cumulative[left] - target) else left
    return int(np.searchsorted(cumulative, cumulative[chosen], side="left"))


class BudgetCurve:
    """Считает порог по сгруппированным баллам фона, учитывая совпадающие баллы."""

    def __init__(self, scores: np.ndarray, is_risk: np.ndarray, groups: np.ndarray) -> None:
        """Принимает баллы компаний, маску риска и номера групп пересэмплирования."""
        self.risk_scores = scores[is_risk]
        self.risk_groups = groups[is_risk]
        self.background_groups = groups[~is_risk]
        eligible = ~is_risk & np.isfinite(scores)
        order = np.argsort(-scores[eligible], kind="stable")
        sorted_scores = scores[eligible][order]
        self.sorted_groups = groups[eligible][order]
        self.blocks = np.flatnonzero(
            np.r_[True, sorted_scores[1:] != sorted_scores[:-1]][: len(sorted_scores)]
        )
        self.thresholds = np.r_[np.inf, sorted_scores[self.blocks]]

    def threshold(self, share: float, weights: np.ndarray) -> float:
        """Возвращает порог, ближайший к целевой доле взвешенного фона."""
        counts = np.add.reduceat(weights[self.sorted_groups], self.blocks)
        cumulative = np.r_[0, counts.cumsum()]
        target = share * weights[self.background_groups].sum()
        return float(self.thresholds[closest_count(cumulative, target)])

    def found(self, threshold: float, weights: np.ndarray) -> int:
        """Возвращает взвешенное число найденных рисковых компаний."""
        return int(weights[self.risk_groups[self.risk_scores >= threshold]].sum())


def matched_threshold(scores: pd.Series, risk: pd.Series, share: float) -> float:
    """Возвращает порог балла для заданной доли фона без разрыва групп равных баллов."""
    groups = np.zeros(len(scores), dtype=int)
    curve = BudgetCurve(scores.to_numpy(dtype=float), risk.to_numpy(), groups)
    return curve.threshold(share, np.ones(1, dtype=int))


def paired_interval(
    cases: pd.DataFrame, score: str, reference: pd.Series, repeats: int
) -> tuple[float, float]:
    """Возвращает 95% интервал разницы с правилом, пересчитывая порог в каждой выборке."""
    risk = cases["is_risk"].eq(1).to_numpy()
    groups, keys = pd.factorize(cases["risk_inn"])
    size = len(keys)
    ref = reference.to_numpy()
    risk_totals = np.bincount(groups[risk], minlength=size)
    bg_totals = np.bincount(groups[~risk], minlength=size)
    ref_risk = np.bincount(groups[risk & ref], minlength=size)
    ref_bg = np.bincount(groups[~risk & ref], minlength=size)
    curve = BudgetCurve(cases[score].to_numpy(dtype=float), risk, groups)
    rng = np.random.default_rng(RANDOM_SEED)
    differences = []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(size, size=size), minlength=size)
        share = (weights @ ref_bg) / (weights @ bg_totals)
        threshold = curve.threshold(share, weights)
        difference = (curve.found(threshold, weights) - weights @ ref_risk) / (
            weights @ risk_totals
        )
        differences.append(difference)
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return float(lower), float(upper)


def selection_metrics(cases: pd.DataFrame, selected: pd.Series) -> dict[str, int | float]:
    """Возвращает числители, знаменатели и доли отбора по двум группам."""
    risk = cases["is_risk"].eq(1)
    risk_n, bg_n = int(risk.sum()), int((~risk).sum())
    risk_found = int(selected[risk].sum())
    bg_selected = int(selected[~risk].sum())
    return {
        "risk_n": risk_n,
        "risk_found": risk_found,
        "risk_share": risk_found / risk_n if risk_n else np.nan,
        "bg_n": bg_n,
        "bg_selected": bg_selected,
        "bg_share": bg_selected / bg_n if bg_n else np.nan,
    }
