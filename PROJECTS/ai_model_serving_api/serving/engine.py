"""Inference orchestration engine connecting validation, models, and telemetry."""

import time
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from serving.registry import ModelRegistry
from serving.schemas import PredictionItem, ServingError
from serving.telemetry import TelemetryStore
from serving.validation import (
    validate_and_vectorize_records,
    validate_batch_payload,
    validate_predict_payload,
)


def _classify_tier(probability: float) -> str:
    if probability >= 0.70:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"


class InferenceEngine:
    """Executes validated single/batch predictions and records observability metrics."""

    def __init__(self, registry: ModelRegistry, telemetry: TelemetryStore) -> None:
        self.registry = registry
        self.telemetry = telemetry

    def predict_single(self, payload: Any, request_id: Optional[str] = None) -> Dict[str, Any]:
        req_id = request_id or str(uuid.uuid4())
        model_name, version, features = validate_predict_payload(payload)
        result = self._execute(model_name, version, [features], req_id)
        return {
            "request_id": result["request_id"],
            "model_name": result["model_name"],
            "model_version": result["model_version"],
            "framework": result["framework"],
            "inference_ms": result["inference_ms"],
            "prediction": result["predictions"][0],
        }

    def predict_batch(self, payload: Any, request_id: Optional[str] = None) -> Dict[str, Any]:
        req_id = request_id or str(uuid.uuid4())
        model_name, version, records = validate_batch_payload(payload)
        return self._execute(model_name, version, records, req_id)

    def _execute(
        self,
        model_name: str,
        version: Optional[str],
        records: List[Dict[str, Any]],
        request_id: str,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        resolved_version = version or "default"
        try:
            adapter = self.registry.get(model_name, version)
            resolved_version = adapter.metadata.version
            matrix = validate_and_vectorize_records(records, adapter.metadata.feature_specs)
            probs, explanations = adapter.predict_proba_and_explain(matrix)

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            labels = adapter.metadata.labels
            items: List[Dict[str, Any]] = []
            for prob, factors in zip(probs, explanations):
                p_val = float(prob)
                pred_cls = 1 if p_val >= 0.5 else 0
                label = labels.get(str(pred_cls), str(pred_cls))
                items.append(
                    PredictionItem(
                        probability=p_val,
                        predicted_class=pred_cls,
                        label=label,
                        risk_or_priority=_classify_tier(p_val),
                        top_factors=factors,
                    ).to_dict()
                )

            self.telemetry.record_event(
                request_id=request_id,
                model_name=adapter.metadata.model_name,
                model_version=resolved_version,
                batch_size=len(records),
                latency_ms=elapsed_ms,
                status="ok",
                avg_probability=float(np.mean(probs)),
            )

            return {
                "request_id": request_id,
                "model_name": adapter.metadata.model_name,
                "model_version": resolved_version,
                "framework": adapter.metadata.framework,
                "batch_size": len(records),
                "inference_ms": round(elapsed_ms, 3),
                "predictions": items,
            }
        except ServingError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.telemetry.record_event(
                request_id=request_id,
                model_name=model_name,
                model_version=resolved_version,
                batch_size=len(records),
                latency_ms=elapsed_ms,
                status="error",
                error_code=exc.error_code,
            )
            raise
