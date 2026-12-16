"""Обучает модели на раннем периоде и сохраняет результаты отложенной проверки."""

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from threadpoolctl import threadpool_limits

from src.models.baseline import (
    DATASET_COLUMNS,
    RANDOM_SEED,
    TEST_PERIOD_BOUNDARY,
    prepare_test,
    score_rows,
)
from src.models.comparison import (
    CASE_KEY,
    company_scores,
    matched_threshold,
    paired_interval,
    selection_metrics,
)
from src.models.train_rules import fit_rules, score_rules

LATE_CRITERIA = Path(__file__).with_name("criteria_after_results.txt")
BOOST_CATEGORIES = ["revenue_group", "fin_pl_filled_sides", "fin_cf_filled_sides"]
REFERENCE_POINTS = (
    ("count", 4),
    ("count", 5),
    ("count_with_conditions", 4),
    ("count_with_conditions", 5),
)


def build_model(name: str, features: list[str], setting: float | int) -> Pipeline:
    """Создаёт конвейер предобработки и классификатор с указанным параметром сложности."""
    if name == "boosting":
        categorical = BOOST_CATEGORIES
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        learner = HistGradientBoostingClassifier(
            max_leaf_nodes=int(setting),
            max_iter=100,
            learning_rate=0.08,
            min_samples_leaf=100,
            early_stopping=False,
            categorical_features=list(range(len(categorical))),
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
    else:
        categorical = ["revenue_group"]
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        learner = LogisticRegression(C=float(setting), max_iter=700, class_weight="balanced")
    numeric = [feature for feature in features if feature not in categorical]
    transform = ColumnTransformer(
        [("categories", encoder, categorical), ("numeric", "passthrough", numeric)]
    )
    return Pipeline([("features", transform), ("model", learner)])


def predict_rows(model: Pipeline, rows: pd.DataFrame) -> pd.Series:
    """Возвращает баллы срезов в порядке входных строк и пропуски без базового отчёта."""
    scores = pd.Series(np.nan, index=rows.index)
    available = rows["revenue_group"].ne("no_base_year")
    if available.any():
        scores.loc[available] = model.predict_proba(rows.loc[available, model.feature_names_in_])[
            :, 1
        ]
    return scores


def fit_model(model: Pipeline, train: pd.DataFrame, features: list[str]) -> Pipeline:
    """Обучает переданный конвейер по финансовым срезам с доступным отчётом."""
    available = train["revenue_group"].ne("no_base_year")
    return model.fit(train.loc[available, features], train.loc[available, "is_risk"])


def choose_model(
    name: str, features: list[str], settings: tuple, train: pd.DataFrame, folds: list
) -> tuple[Pipeline, list[dict]]:
    """Сравнивает настройки на групповых разбиениях train и обучает лучшую на всём train."""
    summary = []
    for setting in settings:
        coverages = []
        for fold, (fit_index, validation_index) in enumerate(folds, start=1):
            validation = train.iloc[validation_index]
            model = fit_model(build_model(name, features, setting), train.iloc[fit_index], features)
            cases = company_scores(
                validation.assign(score=predict_rows(model, validation)), ["score", "count"]
            )
            risk = cases["is_risk"].eq(1)
            budget = cases.loc[~risk, "count"].ge(4).mean()
            threshold = matched_threshold(cases["score"], risk, budget)
            metrics = selection_metrics(cases, cases["score"].ge(threshold))
            summary.append({"model": name, "setting": setting, "fold": fold, **metrics})
            coverages.append(metrics["risk_share"])
        print(f"{name}, {setting}: {np.mean(coverages):.4f}", flush=True)
    averages = pd.DataFrame(summary).groupby("setting", sort=True)["risk_share"].mean()
    best = averages.idxmax()
    return fit_model(build_model(name, features, best), train, features), summary


def compare_at_budgets(
    test: pd.DataFrame, model_names: list[str], rules_threshold: int, repeats: int
) -> list[dict]:
    """Сравнивает покрытия на четырёх фоновых бюджетах и по временны́м подгруппам."""
    names = [*model_names, "train_rules"]
    cases = company_scores(test, [*names, "count", "count_with_conditions"])
    annotation = test.groupby(CASE_KEY, as_index=False).agg(
        risk_date=("risk_date", "first"), repeated_background=("repeated_background", "first")
    )
    cases = cases.merge(annotation, on=CASE_KEY, validate="one_to_one")
    risk = cases["is_risk"].eq(1)
    later = cases["risk_date"].ge(TEST_PERIOD_BOUNDARY)
    subsets = {
        "all": cases.index,
        "before_oct_2025": cases.index[~later],
        "from_oct_2025": cases.index[later],
        "unseen_background": cases.index[~cases["repeated_background"]],
    }

    def report(name: str, selected: pd.Series, point: str, threshold: float, interval=None) -> None:
        """Добавляет метрики с общим порогом для каждой подгруппы проверки."""
        for section, index in subsets.items():
            lower, upper = interval if section == "all" and interval else (None, None)
            output.append(
                {
                    "point": point,
                    "model": name,
                    "section": section,
                    "threshold": threshold,
                    **selection_metrics(cases.loc[index], selected.loc[index]),
                    "delta_ci_low": lower,
                    "delta_ci_high": upper,
                }
            )

    output = []
    for rule, k in REFERENCE_POINTS:
        point = f"{rule}_{k}"
        reference = cases[rule].ge(k)
        budget = reference[~risk].mean()
        report(rule, reference, point, k)
        for name in names:
            threshold = matched_threshold(cases[name], risk, budget)
            interval = (
                paired_interval(cases, name, reference, repeats)
                if point == "count_4" and name != "train_rules"
                else None
            )
            report(name, cases[name].ge(threshold), point, threshold, interval)
    report("train_rules", cases["train_rules"].ge(rules_threshold), "train_fixed", rules_threshold)
    return output


def horizon_metrics(test: pd.DataFrame) -> list[dict]:
    """Проверяет логистическую модель по горизонтам и бустинг по видам отчётности."""
    output = []
    aged = test["age_group"].eq("from_2_years")
    for horizon in (0, 1, 2):
        on_horizon = test["years_before_risk_date"].eq(horizon)
        scopes = {"age_2plus": test.loc[on_horizon & aged]}
        if horizon == 0:
            scopes["all"] = test.loc[on_horizon]
        for scope, rows in scopes.items():
            risk = rows["is_risk"].eq(1)
            names = ("logistic", "boosting") if scope == "all" else ("logistic",)
            for name in names:
                threshold = matched_threshold(rows[name], risk, 0.01)
                groups = {"all": rows}
                if scope == "all":
                    breakdown = "revenue_group" if name == "logistic" else "base_simplified"
                    groups.update(
                        (f"{breakdown}={value}", group) for value, group in rows.groupby(breakdown)
                    )
                for group_name, group in groups.items():
                    metrics = selection_metrics(group, group[name].ge(threshold))
                    output.append(
                        {
                            "model": name,
                            "horizon": horizon,
                            "scope": scope,
                            "group": group_name,
                            **metrics,
                        }
                    )
    return output


def run(dataset: Path, output: Path, repeats: int) -> None:
    """Читает признаки, обучает варианты моделей и сохраняет модели и агрегированные метрики."""
    schema = pq.read_schema(dataset)
    criteria = [name for name in schema.names if re.fullmatch(r"C[^:]+:[^:]+", name)]
    financial = [name for name in schema.names if name.startswith("fin_")]
    late = set(LATE_CRITERIA.read_text(encoding="utf-8").split())
    if not criteria or not financial or not late.issubset(criteria):
        raise ValueError("Набор не соответствует перечню финансовых признаков и критериев проекта.")
    columns = list(dict.fromkeys([*DATASET_COLUMNS, "base_simplified", *criteria, *financial]))
    data = pd.read_parquet(dataset, columns=columns)
    if data[criteria].isna().any(axis=None):
        raise ValueError("В колонках критериев обнаружены пропуски.")
    variants = [
        ("logistic", ["revenue_group", *criteria], (0.03, 0.3, 3.0)),
        (
            "logistic_without_late",
            ["revenue_group", *(c for c in criteria if c not in late)],
            (0.03, 0.3, 3.0),
        ),
        ("boosting", ["revenue_group", *financial], (7, 15)),
    ]
    test = prepare_test(data[DATASET_COLUMNS])
    test["base_simplified"] = data.loc[test.index, "base_simplified"]
    train = data.loc[data["split"].eq("train")].copy()
    train["count"] = score_rows(train)["count"]
    rules, rules_threshold = fit_rules(train)
    test["train_rules"] = score_rules(data.loc[test.index], rules)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    folds = list(splitter.split(train, train["is_risk"], groups=train["inn"]))
    output.mkdir(parents=True, exist_ok=True)
    cv = []
    models = {}
    for name, features, settings in variants:
        model, summary = choose_model(name, features, settings, train, folds)
        test[name] = predict_rows(model, data.loc[test.index, features])
        models[name] = model
        cv.extend(summary)
    logistic = models["logistic"]
    weights = pd.DataFrame(
        {
            "feature": logistic["features"].get_feature_names_out(),
            "coefficient": logistic["model"].coef_[0],
        }
    )
    tables = {
        "cross_validation": cv,
        "comparison": compare_at_budgets(test, list(models), rules_threshold, repeats),
        "horizons": horizon_metrics(test),
        "train_rules": [dict(rule, k=rules_threshold) for rule in rules],
        "logistic_weights": weights,
    }
    for name, model in models.items():
        joblib.dump(model, output / f"{name}.joblib", compress=3)
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False, float_format="%.8f")


def main() -> None:
    """Разбирает пути входа и выхода и запускает обучение из командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Число повторных выборок должно быть положительным.")
    with threadpool_limits(limits=4):
        run(args.dataset, args.output, args.bootstrap)


if __name__ == "__main__":
    main()
