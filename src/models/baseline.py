"""Правила по счёту финансовых критериев и их проверка на отложенной выборке."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COMPANY_KEY = ["risk_inn", "inn"]
MODEL_COLUMNS = ["criteria_count", "revenue_group", "fin_not_filed_years_last"]
DATASET_COLUMNS = [
    *COMPANY_KEY,
    "as_of",
    "is_risk",
    "split",
    "years_before_risk_date",
    "age_group",
    *MODEL_COLUMNS,
]
REVENUE_FROM_10M = {"10m_50m", "50m_120m", "120m_800m", "800m_2b", "from_2b"}
REVENUE_GROUPS = REVENUE_FROM_10M | {"under_10m", "no_revenue", "no_base_year"}
TEST_PERIOD_BOUNDARY = pd.Timestamp("2025-10-01")
BOOTSTRAP_REPEATS = 2_000
RANDOM_SEED = 42


def score_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """По счёту, группе выручки и свежести отчёта возвращает два балла на строку.

    Пропуск балла означает, что правило на этом срезе не применяется.
    """
    count = rows["criteria_count"]
    if count.isna().any() or not (count.ge(0) & count.mod(1).eq(0)).all():
        raise ValueError("Счёт критериев должен быть целым неотрицательным числом.")
    revenue = rows["revenue_group"]
    if not revenue.isin(REVENUE_GROUPS).all():
        raise ValueError("Обнаружена неизвестная группа по выручке.")
    has_report = revenue.ne("no_base_year")
    fresh_and_large = (
        rows["fin_not_filed_years_last"].eq(0) & revenue.isin(REVENUE_FROM_10M)
    ).fillna(False)
    return pd.DataFrame(
        {"count": count.where(has_report), "count_with_conditions": count.where(fresh_and_large)}
    )


def prepare_test(dataset: pd.DataFrame) -> pd.DataFrame:
    """Проверяет разбиение и ключи, возвращает строки проверки с баллами и датой риска."""
    split = dataset["split"]
    label = dataset["is_risk"]
    horizon = dataset["years_before_risk_date"]
    if not split.isin(["train", "test"]).all() or split.nunique() != 2:
        raise ValueError("В разбиении должны присутствовать train и test.")
    if not label.isin([0, 1]).all() or not horizon.isin([0, 1, 2]).all():
        raise ValueError("Недопустимая метка или горизонт среза.")
    key = [*COMPANY_KEY, "as_of"]
    if dataset[key].isna().any(axis=None) or dataset.duplicated(key).any():
        raise ValueError("Ключ среза должен быть заполнен и уникален.")
    if not dataset["risk_inn"].eq(dataset["inn"]).eq(label.eq(1)).all():
        raise ValueError("Метка не согласуется с ключом рисковой компании.")

    anchors = dataset.loc[label.eq(1) & horizon.eq(0), ["risk_inn", "as_of", "split"]]
    if anchors["risk_inn"].duplicated().any():
        raise ValueError("Для рисковой компании ожидается один срез на дату риска.")
    anchors = anchors.set_index("risk_inn")
    if not dataset["risk_inn"].map(anchors["split"]).eq(split).all():
        raise ValueError("Строки группы должны относиться к периоду её рисковой компании.")
    if dataset.groupby([*COMPANY_KEY, "years_before_risk_date"]).size().gt(1).any():
        raise ValueError("У компании повторяется горизонт внутри группы сравнения.")

    test = dataset.loc[split.eq("test")].copy()
    test["risk_date"] = pd.to_datetime(test["risk_inn"].map(anchors["as_of"]))
    training_background = dataset.loc[split.eq("train") & label.eq(0), "inn"]
    test["repeated_background"] = test["is_risk"].eq(0) & test["inn"].isin(training_background)
    return test.join(score_rows(test))


def coverage_intervals(cases: pd.DataFrame, selected: pd.Series) -> np.ndarray:
    """Возвращает 95% интервалы долей матрицей 2 × 2, строки — границы, столбцы — классы.

    Случайная выборка с возвращением берётся по ИНН рисковой компании вместе с её фоном.
    """
    counts = (
        cases.assign(selected=selected)
        .groupby(["risk_inn", "is_risk"])["selected"]
        .agg(["sum", "size"])
        .unstack(fill_value=0)
        .reindex(columns=pd.MultiIndex.from_product([["sum", "size"], [1, 0]]), fill_value=0)
        .to_numpy()
    )
    rng = np.random.default_rng(RANDOM_SEED)
    samples = rng.integers(len(counts), size=(BOOTSTRAP_REPEATS, len(counts)))
    totals = counts[samples].sum(axis=1)
    shares = np.divide(
        totals[:, :2],
        totals[:, 2:],
        out=np.full((BOOTSTRAP_REPEATS, 2), np.nan),
        where=totals[:, 2:] > 0,
    )
    return np.nanquantile(shares, [0.025, 0.975], axis=0)


def summarize(rows: pd.DataFrame, section: str, thresholds: tuple[int, ...]) -> list[dict]:
    """Сводит срезы по ключу компании и возвращает метрики обоих правил по порогам."""
    cases = rows.groupby([*COMPANY_KEY, "is_risk"], as_index=False)[
        ["count", "count_with_conditions"]
    ].max()
    risk = cases["is_risk"].eq(1)
    risk_n, bg_n = int(risk.sum()), int((~risk).sum())
    if not risk_n or not bg_n:
        return []

    results = []
    for rule in ("count", "count_with_conditions"):
        for threshold in thresholds:
            selected = cases[rule].ge(threshold).fillna(False)
            risk_found = int(selected[risk].sum())
            bg_selected = int(selected[~risk].sum())
            risk_share = risk_found / risk_n
            bg_share = bg_selected / bg_n
            lower, upper = coverage_intervals(cases, selected)
            results.append(
                {
                    "section": section,
                    "rule": rule,
                    "k": threshold,
                    "risk_n": risk_n,
                    "risk_found": risk_found,
                    "risk_share": risk_share,
                    "risk_ci_low": lower[0],
                    "risk_ci_high": upper[0],
                    "bg_n": bg_n,
                    "bg_selected": bg_selected,
                    "bg_share": bg_share,
                    "bg_ci_low": lower[1],
                    "bg_ci_high": upper[1],
                }
            )
    return results


def evaluate(dataset: pd.DataFrame) -> pd.DataFrame:
    """Возвращает агрегированные метрики проверки по компаниям, периодам и горизонтам."""
    test = prepare_test(dataset)
    later_period = test["risk_date"].ge(TEST_PERIOD_BOUNDARY)
    thresholds = (4, 5)
    results = summarize(test, "any_slice", thresholds)
    results.extend(summarize(test.loc[~later_period], "before_oct_2025", thresholds))
    results.extend(summarize(test.loc[later_period], "from_oct_2025", thresholds))
    results.extend(
        summarize(test.loc[~test["repeated_background"]], "any_slice_unseen_background", thresholds)
    )
    for horizon in (0, 1, 2):
        on_horizon = test.loc[test["years_before_risk_date"].eq(horizon)]
        cuts = tuple(range(1, 9)) if horizon == 0 else thresholds
        results.extend(summarize(on_horizon, f"horizon_{horizon}", cuts))
        established = on_horizon.loc[on_horizon["age_group"].eq("from_2_years")]
        results.extend(summarize(established, f"horizon_{horizon}_age_2plus", thresholds))
    if not results:
        raise ValueError("Для проверки нужны и рисковые, и фоновые наблюдения.")
    return pd.DataFrame(results)


def main() -> None:
    """Читает Parquet по заданному пути и записывает агрегированные метрики в CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Путь к набору в формате Parquet.")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Путь к итоговому CSV.")
    args = parser.parse_args()
    if args.dataset.resolve() == args.output.resolve():
        parser.error("Входной набор и итоговый CSV должны иметь разные пути.")
    try:
        dataset = pd.read_parquet(args.dataset, columns=DATASET_COLUMNS)
        metrics = evaluate(dataset)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Ошибка расчёта: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output, index=False, float_format="%.8f", lineterminator="\n")


if __name__ == "__main__":
    main()
