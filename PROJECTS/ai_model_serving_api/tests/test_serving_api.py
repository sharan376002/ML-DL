"""Unit and API integration tests for the AI Model Serving API."""

import json
import tempfile
import unittest
from pathlib import Path

from serving.config import MAX_BATCH_SIZE
from serving.registry import ModelRegistry
from serving.schemas import FeatureSpec, ValidationError
from serving.server import APIDispatcher, create_dispatcher
from serving.validation import validate_and_vectorize_records
from train import train_all_models


def _call(dispatcher: APIDispatcher, method: str, path: str, payload=None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    status, ctype, resp_bytes, _ = dispatcher.dispatch(method, path, body=body)
    if "application/json" in ctype:
        return status, json.loads(resp_bytes.decode("utf-8"))
    return status, resp_bytes.decode("utf-8")


class TestAIModelServingAPI(unittest.TestCase):
    """Covers training, validation, registry, telemetry, and REST routing."""

    def test_feature_validation_rejects_bad_inputs(self) -> None:
        specs = [FeatureSpec("age", 18.0, 100.0, "Age")]
        with self.assertRaises(ValidationError):
            validate_and_vectorize_records([{}], specs)
        with self.assertRaises(ValidationError):
            validate_and_vectorize_records([{"age": True}], specs)
        with self.assertRaises(ValidationError):
            validate_and_vectorize_records([{"age": 150.0}], specs)
        with self.assertRaises(ValidationError):
            validate_and_vectorize_records([{"age": float("nan")}], specs)

        arr = validate_and_vectorize_records([{"age": 30}], specs)
        self.assertEqual(arr.shape, (1, 1))
        self.assertEqual(arr[0, 0], 30.0)

    def test_training_registry_and_api_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            artifacts_dir = tmp_dir / "artifacts"
            db_path = tmp_dir / "serving_logs.db"

            exported = train_all_models(artifacts_dir=artifacts_dir)
            self.assertEqual(len(exported), 2)

            registry = ModelRegistry(artifacts_dir=artifacts_dir)
            self.assertEqual(registry.model_count(), 2)
            for item in registry.list_models():
                self.assertGreater(item["metrics"]["accuracy"], 0.75)

            dispatcher = create_dispatcher(artifacts_dir=artifacts_dir, db_path=db_path)

            status, health = _call(dispatcher, "GET", "/health")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "healthy")
            self.assertEqual(health["models_loaded"], 2)

            status, docs_html = _call(dispatcher, "GET", "/docs")
            self.assertEqual(status, 200)
            self.assertIn("AI Model Serving API", docs_html)

            status, models_res = _call(dispatcher, "GET", "/models")
            self.assertEqual(status, 200)
            self.assertEqual(models_res["count"], 2)

            # Classical ML prediction (high risk applicant)
            status, ml_res = _call(
                dispatcher,
                "POST",
                "/predict",
                payload={
                    "model_name": "credit_risk_logreg",
                    "features": {
                        "age": 24,
                        "annual_income": 28000,
                        "credit_score": 490,
                        "debt_to_income": 0.65,
                        "loan_amount": 45000,
                        "employment_years": 1,
                    },
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(ml_res["framework"], "numpy_ml")
            self.assertEqual(ml_res["prediction"]["predicted_class"], 1)
            self.assertEqual(len(ml_res["prediction"]["top_factors"]), 3)

            # PyTorch DL batch prediction
            status, dl_res = _call(
                dispatcher,
                "POST",
                "/predict/batch",
                payload={
                    "model_name": "customer_churn_mlp",
                    "records": [
                        {
                            "tenure_months": 52,
                            "monthly_spend": 65,
                            "support_tickets": 0,
                            "login_frequency": 25,
                            "contract_months": 24,
                            "satisfaction_score": 4.9,
                        },
                        {
                            "tenure_months": 2,
                            "monthly_spend": 190,
                            "support_tickets": 8,
                            "login_frequency": 1,
                            "contract_months": 1,
                            "satisfaction_score": 1.3,
                        },
                    ],
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(dl_res["framework"], "pytorch_dl")
            self.assertEqual(dl_res["batch_size"], 2)
            self.assertEqual(dl_res["predictions"][0]["predicted_class"], 0)
            self.assertEqual(dl_res["predictions"][1]["predicted_class"], 1)

            # 404 for unknown model
            status, err_404 = _call(
                dispatcher,
                "POST",
                "/predict",
                payload={"model_name": "missing_model", "features": {"x": 1}},
            )
            self.assertEqual(status, 404)
            self.assertEqual(err_404["error"], "MODEL_NOT_FOUND")

            # 400 for batch size overflow (rejected before engine execution)
            status, err_400 = _call(
                dispatcher,
                "POST",
                "/predict/batch",
                payload={
                    "model_name": "credit_risk_logreg",
                    "records": [{} for _ in range(MAX_BATCH_SIZE + 1)],
                },
            )
            self.assertEqual(status, 400)
            self.assertEqual(err_400["error"], "VALIDATION_ERROR")

            # 400 for missing feature (caught inside engine & logged to telemetry)
            status, feat_400 = _call(
                dispatcher,
                "POST",
                "/predict",
                payload={"model_name": "credit_risk_logreg", "features": {"age": 30}},
            )
            self.assertEqual(status, 400)
            self.assertEqual(feat_400["error"], "VALIDATION_ERROR")

            # Hot reload
            status, reload_res = _call(dispatcher, "POST", "/models/reload", payload={})
            self.assertEqual(status, 200)
            self.assertEqual(reload_res["models_loaded"], 2)

            # Telemetry metrics
            status, metrics_res = _call(dispatcher, "GET", "/metrics")
            self.assertEqual(status, 200)
            self.assertEqual(metrics_res["total_requests"], 4)
            self.assertEqual(metrics_res["success_requests"], 2)
            self.assertEqual(metrics_res["error_requests"], 2)


if __name__ == "__main__":
    unittest.main()
