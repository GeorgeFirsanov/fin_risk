"""HTTP-интерфейс обученных моделей оценки риска."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Generic, Literal, Self, TypeVar, get_args

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictStr,
    model_validator,
)
from sklearn.pipeline import Pipeline

from src.models.train import predict_rows

MODEL_DIR = Path(__file__).resolve().parents[2] / "analysis" / "models"
ModelName = Literal["boosting", "logistic", "logistic_without_late"]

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


class CompanySlice(BaseModel):
    """Дата среза и группа выручки компании."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    as_of: date
    revenue_group: RevenueGroup


class FinancialSlice(CompanySlice):
    """Срез с готовыми финансовыми признаками для бустинга."""

    features: dict[str, StrictFloat | StrictStr | None]


class CriteriaSlice(CompanySlice):
    """Срез со значениями критериев для логистической модели."""

    features: dict[str, StrictBool]


SliceType = TypeVar("SliceType", bound=CompanySlice)


class PredictionRequest(BaseModel, Generic[SliceType]):
    """Запрос на оценку по одному, двум или трём срезам одной компании."""

    model_config = ConfigDict(extra="forbid")

    slices: Annotated[list[SliceType], Field(min_length=1, max_length=3)]

    @model_validator(mode="after")
    def check_slice_dates(self) -> Self:
        """Проверяет уникальность дат и возвращает запрос для расчёта."""
        dates = {financial_slice.as_of for financial_slice in self.slices}
        if len(dates) != len(self.slices):
            raise ValueError("Даты срезов должны быть уникальны.")
        return self


class SliceScore(BaseModel):
    """Балл модели на указанную дату."""

    as_of: date
    score: float | None


class PredictionResponse(BaseModel):
    """Балл компании и баллы её срезов."""

    model: ModelName
    score: float | None
    slices: list[SliceScore]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Загружает три сохранённых конвейера и извлекает их схемы признаков."""
    models = {name: joblib.load(MODEL_DIR / f"{name}.joblib") for name in get_args(ModelName)}
    _, encoder, columns = models["boosting"]["features"].transformers_[0]
    app.state.categories = {
        column: set(values) - {None}
        for column, values in zip(columns, encoder.categories_, strict=True)
    }
    app.state.models = models
    app.state.feature_names = {
        name: set(model.feature_names_in_) - {"revenue_group"} for name, model in models.items()
    }
    yield


app = FastAPI(title="Оценка риска по финансовым срезам", version="2.0.0", lifespan=lifespan)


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
def predict(payload: PredictionRequest[FinancialSlice], request: Request) -> PredictionResponse:
    """Проверяет признаки по схеме модели и возвращает баллы срезов и компании."""
    state = request.app.state
    records = []
    for financial_slice in payload.slices:
        for feature, value in financial_slice.features.items():
            if feature not in state.feature_names["boosting"]:
                raise HTTPException(422, f"Неизвестный признак {feature}.")
            if value is None:
                continue
            if feature in state.categories:
                if value not in state.categories[feature]:
                    raise HTTPException(422, f"Недопустимая категория признака {feature}.")
            elif not isinstance(value, float):
                raise HTTPException(422, f"Для признака {feature} требуется число.")
        # Отсутствующие категории передаём так же, как при чтении обучающих данных.
        record = dict.fromkeys(state.categories)
        record.update(financial_slice.features)
        record["revenue_group"] = financial_slice.revenue_group
        records.append(record)

    return score_company("boosting", state.models["boosting"], records, payload.slices)


@app.post("/v1/predict/logistic", response_model=PredictionResponse)
def predict_logistic(
    payload: PredictionRequest[CriteriaSlice], request: Request
) -> PredictionResponse:
    return score_criteria("logistic", payload, request)


@app.post("/v1/predict/logistic-without-late", response_model=PredictionResponse)
def predict_logistic_without_late(
    payload: PredictionRequest[CriteriaSlice], request: Request
) -> PredictionResponse:
    return score_criteria("logistic_without_late", payload, request)


def score_criteria(
    name: ModelName, payload: PredictionRequest[CriteriaSlice], request: Request
) -> PredictionResponse:
    """Готовит логические критерии для выбранной модели и возвращает оценку компании."""
    state = request.app.state
    allowed = state.feature_names[name]
    records = []
    for financial_slice in payload.slices:
        unknown = financial_slice.features.keys() - allowed
        if unknown:
            criteria = ", ".join(sorted(unknown))
            raise HTTPException(422, f"Модель {name} не принимает критерии {criteria}.")
        # В запросе можно перечислить только сработавшие критерии.
        record = dict.fromkeys(allowed, False)
        record.update(financial_slice.features)
        record["revenue_group"] = financial_slice.revenue_group
        records.append(record)
    return score_company(name, state.models[name], records, payload.slices)


def score_company(
    name: ModelName, model: Pipeline, records: list[dict], company_slices: list[SliceType]
) -> PredictionResponse:
    """Возвращает баллы срезов и максимальный доступный балл по компании."""
    rows = pd.DataFrame.from_records(records, columns=model.feature_names_in_)
    scores = predict_rows(model, rows)
    slices = [
        SliceScore(as_of=financial_slice.as_of, score=float(score) if pd.notna(score) else None)
        for financial_slice, score in zip(company_slices, scores, strict=True)
    ]
    return PredictionResponse(
        model=name,
        score=float(scores.max()) if scores.notna().any() else None,
        slices=slices,
    )
