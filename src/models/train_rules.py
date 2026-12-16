"""Контрольный набор финансовых правил с порогами, рассчитанными на обучении."""

import pandas as pd

from src.models.comparison import company_scores

RULE_DIRECTIONS = {
    "fin_equity_share": "low",
    "fin_fixed_assets_inventory_to_revenue": "low",
    "fin_cash_to_revenue": "low",
    "fin_sales_margin": "low",
    "fin_revenue_to_assets": "high",
    "fin_revenue_growth": "high",
}
TRAIN_BACKGROUND_BUDGET = 0.10


def score_rules(rows: pd.DataFrame, rules: list[dict]) -> pd.Series:
    """Возвращает число выполненных финансовых правил на каждом доступном срезе."""
    fired = pd.DataFrame(index=rows.index)
    for rule in rules:
        feature = rows[rule["feature"]]
        cutoff = rule["cutoff"]
        fired[rule["feature"]] = (
            feature.lt(cutoff) if rule["direction"] == "low" else feature.gt(cutoff)
        )
    return fired.sum(axis=1).where(rows["revenue_group"].ne("no_base_year"))


def fit_rules(train: pd.DataFrame) -> tuple[list[dict], int]:
    """По фону обучения выбирает границы правил и порог суммы при бюджете 10%."""
    if not train["split"].eq("train").all():
        raise ValueError("Границы контрольных правил можно считать только на обучении.")
    reference = train.loc[
        train["is_risk"].eq(0)
        & train["years_before_risk_date"].eq(0)
        & train["revenue_group"].ne("no_base_year")
    ]
    rules = []
    for feature, direction in RULE_DIRECTIONS.items():
        values = reference[feature].dropna()
        if values.empty:
            raise ValueError(f"В обучающем фоне отсутствуют значения признака {feature}.")
        quantile = 0.2 if direction == "low" else 0.8
        rules.append(
            {"feature": feature, "direction": direction, "cutoff": float(values.quantile(quantile))}
        )
    background = train.loc[train["is_risk"].eq(0)]
    scores = company_scores(
        background.assign(train_rules=score_rules(background, rules)), ["train_rules"]
    )
    threshold = next(
        count
        for count in range(1, len(rules) + 2)
        if scores["train_rules"].ge(count).mean() <= TRAIN_BACKGROUND_BUDGET
    )
    return rules, threshold
