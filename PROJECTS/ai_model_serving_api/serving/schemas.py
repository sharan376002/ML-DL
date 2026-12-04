"""Typed schemas, exceptions, and domain definitions for the Model Serving API."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ServingError(Exception):
    """Base exception carrying an HTTP status code and structured error code."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_code: str = "BAD_REQUEST",
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class ValidationError(ServingError):
    """Raised when request JSON or feature values fail schema checks."""

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(
            message=message,
            status_code=400,
            error_code="VALIDATION_ERROR",
            details=details,
        )


class ModelNotFoundError(ServingError):
    """Raised when a requested model or version is not in the registry."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=404,
            error_code="MODEL_NOT_FOUND",
        )


@dataclass(frozen=True)
class FeatureSpec:
    """Validation and ordering metadata for one numeric input feature."""

    name: str
    min_value: float
    max_value: float
    description: str


@dataclass(frozen=True)
class ModelMetadata:
    """Versioned model descriptor loaded from artifact metadata.json."""

    model_name: str
    version: str
    framework: str  # "numpy_ml" or "pytorch_dl"
    task: str
    artifact_format: str
    feature_specs: List[FeatureSpec]
    metrics: Dict[str, float]
    labels: Dict[str, str]
    created_at: str
    is_default: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "version": self.version,
            "framework": self.framework,
            "task": self.task,
            "artifact_format": self.artifact_format,
            "is_default": self.is_default,
            "created_at": self.created_at,
            "metrics": self.metrics,
            "labels": self.labels,
            "features": [
                {
                    "name": f.name,
                    "min_value": f.min_value,
                    "max_value": f.max_value,
                    "description": f.description,
                }
                for f in self.feature_specs
            ],
        }


@dataclass
class PredictionItem:
    """Single prediction result returned inside single or batch responses."""

    probability: float
    predicted_class: int
    label: str
    risk_or_priority: str
    top_factors: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probability": round(self.probability, 4),
            "predicted_class": self.predicted_class,
            "label": self.label,
            "tier": self.risk_or_priority,
            "top_factors": self.top_factors,
        }
