"""HTTP-интерфейс бейзлайна по счёту финансовых критериев."""

from datetime import date
from typing import Annotated, Literal, Self

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.models.baseline import score_rows

RevenueGroup = Literal[
    "no_base_year",
    "no_revenue",
    "under_10m",
    "10m_50m",
    "50m_120m",
    "120m_800m",
    "800m_2b",
    "from_2b",
]
NonNegativeInteger = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]


class FinancialSlice(BaseModel):
    """Готовые финансовые признаки одного среза компании."""

    model_config = ConfigDict(extra="forbid")

    as_of: date
    criteria_count: NonNegativeInteger
    revenue_group: RevenueGroup
    fin_not_filed_years_last: NonNegativeInteger | None


class PredictionRequest(BaseModel):
    """Срезы одной компании и порог отбора."""

    model_config = ConfigDict(extra="forbid")

    slices: Annotated[list[FinancialSlice], Field(min_length=1, max_length=3)]
    threshold: Literal[4, 5] = 4

    @model_validator(mode="after")
    def check_slice_dates(self) -> Self:
        """Проверяет уникальность дат и возвращает запрос для расчёта."""
        dates = {financial_slice.as_of for financial_slice in self.slices}
        if len(dates) != len(self.slices):
            raise ValueError("Даты срезов должны быть уникальны.")
        return self


class RuleResult(BaseModel):
    """Максимальный счёт и результат отбора по одному правилу."""

    score: int | None
    selected: bool


class PredictionResponse(BaseModel):
    """Результаты двух правил для компании."""

    threshold: int
    count: RuleResult
    count_with_conditions: RuleResult


app = FastAPI(title="Бейзлайн оценки риска", version="1.0.0")


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", status_code=204, include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """По готовым срезам одной компании возвращает баллы и решения по двум правилам."""
    rows = pd.DataFrame([financial_slice.model_dump() for financial_slice in request.slices])
    # Целочисленный тип с пропусками сохраняет входные счётчики без округления.
    rows["criteria_count"] = rows["criteria_count"].astype("Int64")
    scores = score_rows(rows).max()
    return PredictionResponse(
        threshold=request.threshold,
        count=rule_result(scores["count"], request.threshold),
        count_with_conditions=rule_result(scores["count_with_conditions"], request.threshold),
    )


def rule_result(score: object, threshold: int) -> RuleResult:
    """Переводит максимальный балл или пропуск в результат правила."""
    value = None if pd.isna(score) else int(score)
    return RuleResult(score=value, selected=value is not None and value >= threshold)
