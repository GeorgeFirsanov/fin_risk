"""Проверки контракта HTTP и агрегации нескольких срезов."""

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.service.api import app

REQUEST_PATH = Path(__file__).resolve().parents[1] / "analysis" / "service" / "request.json"


class ServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.request = json.loads(REQUEST_PATH.read_text(encoding="utf-8"))

    def test_predict_applies_both_rules_on_each_slice(self) -> None:
        response = self.client.post("/v1/predict", json=self.request)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "threshold": 4,
                "count": {"score": 5, "selected": True},
                "count_with_conditions": {"score": 3, "selected": False},
            },
        )

    def test_predict_without_available_reports(self) -> None:
        self.request["slices"] = self.request["slices"][-1:]
        response = self.client.post("/v1/predict", json=self.request)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], {"score": None, "selected": False})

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
