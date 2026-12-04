"""Model registry, artifact loading, warm-up, and unified ML/DL adapters."""

import json
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from serving.config import ARTIFACTS_DIR
from serving.schemas import FeatureSpec, ModelMetadata, ModelNotFoundError
from train import ChurnMLP


class BaseModelAdapter(ABC):
    """Unified inference interface implemented by both ML and DL model adapters."""

    def __init__(self, metadata: ModelMetadata, model_dir: Path) -> None:
        self.metadata = metadata
        self.model_dir = model_dir

    @abstractmethod
    def predict_proba_and_explain(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, List[List[Dict[str, object]]]]:
        """Return class-1 probabilities and top contributing factors per sample."""

    def warmup(self) -> None:
        """Run a dummy forward pass so first-request latency stays low."""
        midpoints = np.array(
            [[(f.min_value + f.max_value) * 0.25 for f in self.metadata.feature_specs]],
            dtype=np.float64,
        )
        self.predict_proba_and_explain(midpoints)


class NumpyLogisticAdapter(BaseModelAdapter):
    """Loads a saved NumPy Logistic Regression model and computes feature attributions."""

    def __init__(self, metadata: ModelMetadata, model_dir: Path) -> None:
        super().__init__(metadata, model_dir)
        data = np.load(model_dir / metadata.artifact_format)
        self.weights = data["weights"].astype(np.float64)
        self.bias = float(data["bias"][0])
        self.mean = data["mean"].astype(np.float64)
        self.std = data["std"].astype(np.float64)

    def predict_proba_and_explain(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, List[List[Dict[str, object]]]]:
        X_scaled = (X - self.mean) / self.std
        logits = np.clip(X_scaled @ self.weights + self.bias, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))

        contributions = X_scaled * self.weights
        explanations: List[List[Dict[str, object]]] = []
        feature_names = [f.name for f in self.metadata.feature_specs]

        for row_contrib in contributions:
            top_idx = np.argsort(np.abs(row_contrib))[::-1][:3]
            explanations.append(
                [
                    {
                        "feature": feature_names[i],
                        "impact": round(float(row_contrib[i]), 4),
                        "direction": "increases_risk" if row_contrib[i] >= 0 else "decreases_risk",
                    }
                    for i in top_idx
                ]
            )
        return probs, explanations


class PyTorchMLPAdapter(BaseModelAdapter):
    """Loads a saved PyTorch MLP neural network and computes input-gradient saliency."""

    def __init__(self, metadata: ModelMetadata, model_dir: Path) -> None:
        super().__init__(metadata, model_dir)
        checkpoint = torch.load(
            model_dir / metadata.artifact_format,
            map_location="cpu",
            weights_only=True,
        )
        hidden_dims = tuple(checkpoint["hidden_dims"])
        self.model = ChurnMLP(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dims=(int(hidden_dims[0]), int(hidden_dims[1])),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.mean = checkpoint["mean"].numpy().astype(np.float64)
        self.std = checkpoint["std"].numpy().astype(np.float64)

    def predict_proba_and_explain(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, List[List[Dict[str, object]]]]:
        X_scaled = ((X - self.mean) / self.std).astype(np.float32)
        tensor_x = torch.tensor(X_scaled, dtype=torch.float32, requires_grad=True)

        logits = self.model(tensor_x)
        probs = torch.sigmoid(logits).detach().numpy().astype(np.float64)

        # Compute gradient * input attribution for local explainability
        logits.sum().backward()
        grads = tensor_x.grad.detach().numpy() if tensor_x.grad is not None else np.zeros_like(X_scaled)
        saliency = X_scaled * grads

        explanations: List[List[Dict[str, object]]] = []
        feature_names = [f.name for f in self.metadata.feature_specs]
        for row_sal in saliency:
            top_idx = np.argsort(np.abs(row_sal))[::-1][:3]
            explanations.append(
                [
                    {
                        "feature": feature_names[i],
                        "impact": round(float(row_sal[i]), 4),
                        "direction": "increases_risk" if row_sal[i] >= 0 else "decreases_risk",
                    }
                    for i in top_idx
                ]
            )
        return probs, explanations


class ModelRegistry:
    """Thread-safe registry managing versioned ML and DL model adapters."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self._lock = threading.RLock()
        self._models: Dict[str, Dict[str, BaseModelAdapter]] = {}
        self._defaults: Dict[str, str] = {}
        self.reload()

    def reload(self) -> int:
        """Scan artifacts_dir, load all valid model versions, and warm them up."""
        loaded_models: Dict[str, Dict[str, BaseModelAdapter]] = {}
        defaults: Dict[str, str] = {}

        if self.artifacts_dir.exists():
            for meta_path in sorted(self.artifacts_dir.glob("*/*/metadata.json")):
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                specs = [
                    FeatureSpec(
                        name=f["name"],
                        min_value=float(f["min_value"]),
                        max_value=float(f["max_value"]),
                        description=f["description"],
                    )
                    for f in raw["features"]
                ]
                metadata = ModelMetadata(
                    model_name=raw["model_name"],
                    version=raw["version"],
                    framework=raw["framework"],
                    task=raw["task"],
                    artifact_format=raw["artifact_format"],
                    feature_specs=specs,
                    metrics={k: float(v) for k, v in raw.get("metrics", {}).items()},
                    labels={str(k): str(v) for k, v in raw.get("labels", {}).items()},
                    created_at=raw["created_at"],
                    is_default=bool(raw.get("is_default", True)),
                )

                adapter = self._build_adapter(metadata, meta_path.parent)
                adapter.warmup()

                loaded_models.setdefault(metadata.model_name, {})[metadata.version] = adapter
                if metadata.is_default or metadata.model_name not in defaults:
                    defaults[metadata.model_name] = metadata.version

        with self._lock:
            self._models = loaded_models
            self._defaults = defaults
            return sum(len(versions) for versions in self._models.values())

    @staticmethod
    def _build_adapter(metadata: ModelMetadata, model_dir: Path) -> BaseModelAdapter:
        if metadata.framework == "numpy_ml":
            return NumpyLogisticAdapter(metadata, model_dir)
        if metadata.framework == "pytorch_dl":
            return PyTorchMLPAdapter(metadata, model_dir)
        raise ValueError(f"Unsupported model framework: {metadata.framework}")

    def get(self, model_name: str, version: Optional[str] = None) -> BaseModelAdapter:
        """Retrieve a specific model version or its configured default version."""
        with self._lock:
            versions = self._models.get(model_name)
            if not versions:
                raise ModelNotFoundError(
                    f"Model '{model_name}' not found. Available: {sorted(self._models.keys())}"
                )
            resolved_version = version or self._defaults[model_name]
            adapter = versions.get(resolved_version)
            if adapter is None:
                raise ModelNotFoundError(
                    f"Version '{resolved_version}' not found for '{model_name}'. "
                    f"Available: {sorted(versions.keys())}"
                )
            return adapter

    def list_models(self) -> List[Dict]:
        """Return metadata dictionaries for all loaded model versions."""
        with self._lock:
            items: List[Dict] = []
            for model_name in sorted(self._models):
                for version in sorted(self._models[model_name]):
                    items.append(self._models[model_name][version].metadata.to_dict())
            return items

    def model_count(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._models.values())
