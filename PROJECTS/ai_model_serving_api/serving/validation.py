"""Request schema validation and feature vectorization."""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from serving.config import MAX_BATCH_SIZE
from serving.schemas import FeatureSpec, ValidationError


def validate_predict_payload(payload: Any) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """Validate a single-prediction JSON body."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    model_name = payload.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValidationError("'model_name' must be a non-empty string.")

    version = payload.get("model_version")
    if version is not None and (not isinstance(version, str) or not version.strip()):
        raise ValidationError("'model_version' must be a non-empty string when provided.")

    features = payload.get("features")
    if not isinstance(features, dict) or not features:
        raise ValidationError("'features' must be a non-empty JSON object.")

    return model_name.strip(), version.strip() if version else None, features


def validate_batch_payload(payload: Any) -> Tuple[str, Optional[str], List[Dict[str, Any]]]:
    """Validate a batch-prediction JSON body."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    model_name = payload.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValidationError("'model_name' must be a non-empty string.")

    version = payload.get("model_version")
    if version is not None and (not isinstance(version, str) or not version.strip()):
        raise ValidationError("'model_version' must be a non-empty string when provided.")

    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValidationError("'records' must be a non-empty list of feature objects.")
    if len(records) > MAX_BATCH_SIZE:
        raise ValidationError(
            f"Batch size {len(records)} exceeds maximum allowed ({MAX_BATCH_SIZE})."
        )

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValidationError(f"Record at index {idx} must be a JSON object.")

    return model_name.strip(), version.strip() if version else None, records


def validate_and_vectorize_records(
    records: List[Dict[str, Any]],
    feature_specs: List[FeatureSpec],
) -> np.ndarray:
    """Check feature presence, numeric types, finiteness, and bounds; return float64 matrix."""
    errors: List[Dict[str, Any]] = []
    matrix = np.zeros((len(records), len(feature_specs)), dtype=np.float64)

    for row_idx, record in enumerate(records):
        for col_idx, spec in enumerate(feature_specs):
            if spec.name not in record:
                errors.append(
                    {"record_index": row_idx, "field": spec.name, "error": "Missing required feature"}
                )
                continue

            raw_val = record[spec.name]
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                errors.append(
                    {
                        "record_index": row_idx,
                        "field": spec.name,
                        "error": f"Expected numeric value, got {type(raw_val).__name__}",
                    }
                )
                continue

            val = float(raw_val)
            if not math.isfinite(val):
                errors.append(
                    {"record_index": row_idx, "field": spec.name, "error": "Value must be finite"}
                )
                continue

            if val < spec.min_value or val > spec.max_value:
                errors.append(
                    {
                        "record_index": row_idx,
                        "field": spec.name,
                        "error": f"Value {val} outside allowed range [{spec.min_value}, {spec.max_value}]",
                    }
                )
                continue

            matrix[row_idx, col_idx] = val

    if errors:
        raise ValidationError("Feature validation failed.", details=errors)

    return matrix
