"""Multi-threaded REST HTTP server, in-process dispatcher, and interactive API playground."""

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from serving.config import (
    ARTIFACTS_DIR,
    DEFAULT_HOST,
    DEFAULT_LOG_DB,
    DEFAULT_PORT,
    MAX_BODY_BYTES,
)
from serving.engine import InferenceEngine
from serving.registry import ModelRegistry
from serving.schemas import ModelNotFoundError, ServingError, ValidationError
from serving.telemetry import TelemetryStore


def _build_docs_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Model Serving API - Interactive Docs</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .wrap { max-width: 960px; margin: 0 auto; }
    h1 { margin-bottom: 6px; color: #38bdf8; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 18px; }
    label { display: block; font-size: 13px; color: #94a3b8; margin-bottom: 6px; }
    select, textarea, button { font-family: monospace; font-size: 13px; border-radius: 6px; }
    select, textarea { width: 100%; background: #0f172a; color: #f8fafc; border: 1px solid #475569; padding: 10px; box-sizing: border-box; }
    button { background: #0284c7; color: #fff; border: none; padding: 10px 18px; cursor: pointer; font-weight: 600; margin-top: 10px; }
    button:hover { background: #0369a1; }
    pre { background: #020617; padding: 14px; border-radius: 8px; overflow-x: auto; border: 1px solid #334155; color: #a7f3d0; }
    code { color: #7dd3fc; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>AI Model Serving API (ML &amp; PyTorch DL)</h1>
    <p>Endpoints: <code>GET /health</code> &bull; <code>GET /models</code> &bull; <code>POST /predict</code> &bull; <code>POST /predict/batch</code> &bull; <code>POST /models/reload</code> &bull; <code>GET /metrics</code></p>

    <div class="card">
      <label for="preset">Choose Sample Model Payload</label>
      <select id="preset" onchange="loadPreset()">
        <option value="ml">credit_risk_logreg (NumPy ML)</option>
        <option value="dl">customer_churn_mlp (PyTorch DL)</option>
      </select>
      <label for="payload" style="margin-top:12px;">POST /predict Request JSON</label>
      <textarea id="payload" rows="11"></textarea>
      <button onclick="sendPrediction()">Send Prediction Request</button>
    </div>

    <div class="card">
      <label>Live API Response</label>
      <pre id="output">Click "Send Prediction Request" to test live inference...</pre>
    </div>
  </div>
  <script>
    const presets = {
      ml: {
        model_name: "credit_risk_logreg",
        features: { age: 34, annual_income: 85000, credit_score: 710, debt_to_income: 0.24, loan_amount: 18000, employment_years: 6 }
      },
      dl: {
        model_name: "customer_churn_mlp",
        features: { tenure_months: 4, monthly_spend: 165, support_tickets: 6, login_frequency: 3, contract_months: 1, satisfaction_score: 1.8 }
      }
    };
    function loadPreset() {
      const k = document.getElementById("preset").value;
      document.getElementById("payload").value = JSON.stringify(presets[k], null, 2);
    }
    async function sendPrediction() {
      const out = document.getElementById("output");
      out.textContent = "Calling POST /predict ...";
      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: document.getElementById("payload").value
        });
        const data = await res.json();
        out.textContent = "HTTP " + res.status + "\\n" + JSON.stringify(data, null, 2);
      } catch (err) {
        out.textContent = "Request failed: " + err;
      }
    }
    loadPreset();
  </script>
</body>
</html>"""


class APIDispatcher:
    """Framework-agnostic request router usable over HTTP or directly in tests."""

    def __init__(
        self,
        registry: ModelRegistry,
        telemetry: TelemetryStore,
        engine: InferenceEngine,
    ) -> None:
        self.registry = registry
        self.telemetry = telemetry
        self.engine = engine
        self.started_at = time.time()

    @staticmethod
    def _json_response(
        status_code: int, payload: Dict[str, Any], request_id: str
    ) -> Tuple[int, str, bytes, str]:
        return (
            status_code,
            "application/json; charset=utf-8",
            json.dumps(payload, indent=2).encode("utf-8"),
            request_id,
        )

    @staticmethod
    def _parse_json(raw_bytes: bytes) -> Any:
        if not raw_bytes:
            raise ValidationError("Request body cannot be empty.")
        if len(raw_bytes) > MAX_BODY_BYTES:
            raise ServingError(
                f"Payload too large ({len(raw_bytes)} bytes > {MAX_BODY_BYTES}).",
                status_code=413,
                error_code="PAYLOAD_TOO_LARGE",
            )
        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(f"Invalid JSON payload: {exc}") from exc

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
        request_id: Optional[str] = None,
    ) -> Tuple[int, str, bytes, str]:
        """Route a REST request and return (status_code, content_type, body_bytes, request_id)."""
        req_id = request_id or str(uuid.uuid4())
        path = urlparse(raw_path).path.rstrip("/") or "/"
        method_upper = method.upper()

        try:
            if method_upper == "GET":
                if path == "/":
                    return self._json_response(
                        200,
                        {
                            "service": "AI Model Serving API",
                            "description": "ML & PyTorch DL prediction service",
                            "endpoints": [
                                "GET /docs",
                                "GET /health",
                                "GET /models",
                                "GET /models/<model_name>",
                                "POST /predict",
                                "POST /predict/batch",
                                "POST /models/reload",
                                "GET /metrics",
                            ],
                        },
                        req_id,
                    )
                if path == "/docs":
                    return (
                        200,
                        "text/html; charset=utf-8",
                        _build_docs_html().encode("utf-8"),
                        req_id,
                    )
                if path == "/health":
                    count = self.registry.model_count()
                    return self._json_response(
                        200,
                        {
                            "status": "healthy" if count > 0 else "degraded",
                            "models_loaded": count,
                            "uptime_seconds": round(time.time() - self.started_at, 2),
                        },
                        req_id,
                    )
                if path == "/models":
                    models = self.registry.list_models()
                    return self._json_response(
                        200, {"count": len(models), "models": models}, req_id
                    )
                if path.startswith("/models/"):
                    model_name = path.split("/models/", 1)[1]
                    adapter = self.registry.get(model_name)
                    return self._json_response(200, adapter.metadata.to_dict(), req_id)
                if path == "/metrics":
                    return self._json_response(200, self.telemetry.get_metrics(), req_id)

            elif method_upper == "POST":
                if path == "/predict":
                    payload = self._parse_json(body)
                    result = self.engine.predict_single(payload, request_id=req_id)
                    return self._json_response(200, result, req_id)
                if path == "/predict/batch":
                    payload = self._parse_json(body)
                    result = self.engine.predict_batch(payload, request_id=req_id)
                    return self._json_response(200, result, req_id)
                if path == "/models/reload":
                    count = self.registry.reload()
                    return self._json_response(
                        200,
                        {"request_id": req_id, "status": "reloaded", "models_loaded": count},
                        req_id,
                    )
            else:
                return self._json_response(
                    405,
                    {
                        "request_id": req_id,
                        "error": "METHOD_NOT_ALLOWED",
                        "message": f"Method {method_upper} is not allowed.",
                    },
                    req_id,
                )

            return self._json_response(
                404,
                {"request_id": req_id, "error": "NOT_FOUND", "message": f"Unknown route: {path}"},
                req_id,
            )
        except ModelNotFoundError as exc:
            return self._json_response(
                exc.status_code,
                {"request_id": req_id, "error": exc.error_code, "message": exc.message},
                req_id,
            )
        except ServingError as exc:
            err_payload: Dict[str, Any] = {
                "request_id": req_id,
                "error": exc.error_code,
                "message": exc.message,
            }
            if exc.details is not None:
                err_payload["details"] = exc.details
            return self._json_response(exc.status_code, err_payload, req_id)
        except Exception as exc:
            return self._json_response(
                500,
                {
                    "request_id": req_id,
                    "error": "INTERNAL_SERVER_ERROR",
                    "message": str(exc),
                },
                req_id,
            )


class ModelServingHTTPServer(ThreadingHTTPServer):
    """HTTP server delegating all routes to a thread-safe APIDispatcher."""

    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        dispatcher: APIDispatcher,
    ) -> None:
        self.dispatcher = dispatcher
        super().__init__(server_address, ModelServingRequestHandler)


class ModelServingRequestHandler(BaseHTTPRequestHandler):
    """Translates raw HTTP requests/responses for APIDispatcher."""

    server: ModelServingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _write_response(
        self, status: int, content_type: str, body: bytes, request_id: str
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-ID", request_id)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Request-ID")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        req_id = self.headers.get("X-Request-ID") or str(uuid.uuid4())
        self.send_response(204)
        self.send_header("X-Request-ID", req_id)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Request-ID")
        self.end_headers()

    def do_GET(self) -> None:
        req_id = self.headers.get("X-Request-ID") or str(uuid.uuid4())
        status, ctype, body, rid = self.server.dispatcher.dispatch(
            "GET", self.path, request_id=req_id
        )
        self._write_response(status, ctype, body, rid)

    def do_POST(self) -> None:
        req_id = self.headers.get("X-Request-ID") or str(uuid.uuid4())
        raw_len = self.headers.get("Content-Length") or "0"
        try:
            length = max(0, int(raw_len))
        except ValueError:
            length = 0
        body_bytes = self.rfile.read(min(length, MAX_BODY_BYTES + 1)) if length > 0 else b""
        status, ctype, body, rid = self.server.dispatcher.dispatch(
            "POST", self.path, body=body_bytes, request_id=req_id
        )
        self._write_response(status, ctype, body, rid)


def create_dispatcher(
    artifacts_dir: Path = ARTIFACTS_DIR,
    db_path: Path = DEFAULT_LOG_DB,
) -> APIDispatcher:
    """Build the registry, telemetry store, inference engine, and router."""
    registry = ModelRegistry(artifacts_dir=artifacts_dir)
    telemetry = TelemetryStore(db_path=db_path)
    engine = InferenceEngine(registry=registry, telemetry=telemetry)
    return APIDispatcher(registry=registry, telemetry=telemetry, engine=engine)


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    artifacts_dir: Path = ARTIFACTS_DIR,
    db_path: Path = DEFAULT_LOG_DB,
) -> ModelServingHTTPServer:
    """Wire together APIDispatcher and the multi-threaded HTTP server."""
    dispatcher = create_dispatcher(artifacts_dir=artifacts_dir, db_path=db_path)
    return ModelServingHTTPServer((host, port), dispatcher)
