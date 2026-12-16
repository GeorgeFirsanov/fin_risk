"""Проверки контракта HTTP и агрегации нескольких срезов."""

import json
import unittest
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from src.models.train import predict_rows
from src.service.api import MODEL_DIR, app

REQUEST_PATH = Path(__file__).resolve().parents[1] / "analysis" / "service" / "request.json"
LOGISTIC_REQUEST_PATH = REQUEST_PATH.with_name("request_logistic.json")


class ServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = self.enterContext(TestClient(app))
        self.request = json.loads(REQUEST_PATH.read_text(encoding="utf-8"))

    def test_predict_matches_saved_boosting_pipeline(self) -> None:
        """Сверяет ответ HTTP с пакетным расчётом сохранённого конвейера."""
        response = self.client.post("/v1/predict", json=self.request)
        self.assertEqual(response.status_code, 200)
        actual = response.json()
        model = joblib.load(MODEL_DIR / "boosting.joblib")
        rows = pd.DataFrame.from_records(
            [
                {
                    "revenue_group": item["revenue_group"],
                    "fin_pl_filled_sides": None,
                    "fin_cf_filled_sides": None,
                    **item["features"],
                }
                for item in self.request["slices"]
            ],
            columns=model.feature_names_in_,
        )
        expected = predict_rows(model, rows)

        self.assertEqual(actual["model"], "boosting")
        self.assertAlmostEqual(actual["score"], expected.max())
        self.assertAlmostEqual(actual["slices"][0]["score"], expected.iloc[0])
        self.assertAlmostEqual(actual["slices"][1]["score"], expected.iloc[1])
        self.assertIsNone(actual["slices"][2]["score"])

    def test_logistic_routes_match_their_saved_pipelines(self) -> None:
        """Сверяет две ручки с соответствующими конвейерами и проверяет пропущенные критерии."""
        request = json.loads(LOGISTIC_REQUEST_PATH.read_text(encoding="utf-8"))
        for route, name in (
            ("/v1/predict/logistic", "logistic"),
            ("/v1/predict/logistic-without-late", "logistic_without_late"),
        ):
            with self.subTest(model=name):
                response = self.client.post(route, json=request)
                self.assertEqual(response.status_code, 200)
                actual = response.json()
                model = joblib.load(MODEL_DIR / f"{name}.joblib")
                rows = pd.DataFrame(
                    False, index=range(len(request["slices"])), columns=model.feature_names_in_
                )
                rows["revenue_group"] = [item["revenue_group"] for item in request["slices"]]
                for index, item in enumerate(request["slices"]):
                    for feature, value in item["features"].items():
                        rows.loc[index, feature] = value
                expected = predict_rows(model, rows)

                self.assertEqual(actual["model"], name)
                self.assertAlmostEqual(actual["score"], expected.max())
                self.assertAlmostEqual(actual["slices"][0]["score"], expected.iloc[0])
                self.assertAlmostEqual(actual["slices"][1]["score"], expected.iloc[1])
                self.assertIsNone(actual["slices"][2]["score"])

    def test_reduced_logistic_rejects_excluded_criterion(self) -> None:
        request = json.loads(LOGISTIC_REQUEST_PATH.read_text(encoding="utf-8"))
        request["slices"][0]["features"]["C1.1:q10"] = True
        self.assertEqual(self.client.post("/v1/predict/logistic", json=request).status_code, 200)
        response = self.client.post("/v1/predict/logistic-without-late", json=request)
        self.assertEqual(response.status_code, 422)

    def test_logistic_rejects_non_boolean_criterion(self) -> None:
        request = json.loads(LOGISTIC_REQUEST_PATH.read_text(encoding="utf-8"))
        request["slices"][0]["features"]["C1.2a:q10"] = "true"
        response = self.client.post("/v1/predict/logistic", json=request)
        self.assertEqual(response.status_code, 422)

    def test_predict_without_available_reports(self) -> None:
        self.request["slices"] = self.request["slices"][-1:]
        response = self.client.post("/v1/predict", json=self.request)
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["score"])

    def test_predict_rejects_features_outside_model_schema(self) -> None:
        self.request["slices"][0]["features"]["criteria_count"] = 4
        response = self.client.post("/v1/predict", json=self.request)
        self.assertEqual(response.status_code, 422)

    def test_predict_rejects_text_in_numeric_feature(self) -> None:
        self.request["slices"][0]["features"]["fin_revenue_growth"] = "2"
        response = self.client.post("/v1/predict", json=self.request)
        self.assertEqual(response.status_code, 422)

    def test_predict_rejects_repeated_dates(self) -> None:
        self.request["slices"][1]["as_of"] = self.request["slices"][0]["as_of"]
        response = self.client.post("/v1/predict", json=self.request)
        self.assertEqual(response.status_code, 422)

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_home_redirects_to_documentation(self) -> None:
        response = self.client.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/docs")
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_favicon_request_returns_no_content(self) -> None:
        response = self.client.get("/favicon.ico")
        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.content, b"")
