"""CLI entry point for training models, starting the API server, and running an end-to-end demo."""

import argparse
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from serving.config import ARTIFACTS_DIR, DEFAULT_HOST, DEFAULT_LOG_DB, DEFAULT_PORT
from serving.server import create_server
from train import train_all_models


def _http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def run_demo(
    artifacts_dir: Path = ARTIFACTS_DIR,
    db_path: Path = DEFAULT_LOG_DB,
) -> None:
    """Train ML & DL models, launch a live HTTP server, run client requests, and print telemetry."""
    print("1. Training ML (NumPy Logistic Regression) and DL (PyTorch MLP) models...")
    artifact_paths = train_all_models(artifacts_dir=artifacts_dir)
    for p in artifact_paths:
        print(f"   Saved artifact: {p}")

    server = create_server(host="127.0.0.1", port=0, artifacts_dir=artifacts_dir, db_path=db_path)
    actual_port = server.server_address[1]
    base_url = f"http://127.0.0.1:{actual_port}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"\n2. Model Serving API started on {base_url}")

    try:
        status, health = _http_json(f"{base_url}/health")
        print(f"\n[GET /health] HTTP {status} -> {json.dumps(health)}")

        status, models = _http_json(f"{base_url}/models")
        print(f"\n[GET /models] HTTP {status} -> {models['count']} models loaded:")
        for m in models["models"]:
            print(f"   - {m['model_name']} v{m['version']} ({m['framework']}) metrics={m['metrics']}")

        # Single prediction: Classical ML
        ml_req = {
            "model_name": "credit_risk_logreg",
            "features": {
                "age": 27,
                "annual_income": 38000,
                "credit_score": 560,
                "debt_to_income": 0.58,
                "loan_amount": 32000,
                "employment_years": 1.5,
            },
        }
        status, ml_res = _http_json(f"{base_url}/predict", method="POST", payload=ml_req)
        print(f"\n[POST /predict - ML] HTTP {status}\n{json.dumps(ml_res, indent=2)}")

        # Single prediction: Deep Learning (PyTorch MLP)
        dl_req = {
            "model_name": "customer_churn_mlp",
            "features": {
                "tenure_months": 3,
                "monthly_spend": 175,
                "support_tickets": 7,
                "login_frequency": 2,
                "contract_months": 1,
                "satisfaction_score": 1.6,
            },
        }
        status, dl_res = _http_json(f"{base_url}/predict", method="POST", payload=dl_req)
        print(f"\n[POST /predict - PyTorch DL] HTTP {status}\n{json.dumps(dl_res, indent=2)}")

        # Batch prediction
        batch_req = {
            "model_name": "customer_churn_mlp",
            "records": [
                {
                    "tenure_months": 48,
                    "monthly_spend": 70,
                    "support_tickets": 0,
                    "login_frequency": 22,
                    "contract_months": 24,
                    "satisfaction_score": 4.8,
                },
                {
                    "tenure_months": 5,
                    "monthly_spend": 185,
                    "support_tickets": 6,
                    "login_frequency": 3,
                    "contract_months": 1,
                    "satisfaction_score": 1.9,
                },
            ],
        }
        status, batch_res = _http_json(f"{base_url}/predict/batch", method="POST", payload=batch_req)
        print(f"\n[POST /predict/batch - PyTorch DL] HTTP {status}\n{json.dumps(batch_res, indent=2)}")

        # Invalid payload check (missing fields / out of range)
        bad_req = {"model_name": "credit_risk_logreg", "features": {"age": 12}}
        status, bad_res = _http_json(f"{base_url}/predict", method="POST", payload=bad_req)
        print(f"\n[POST /predict - Validation Error Demo] HTTP {status}\n{json.dumps(bad_res, indent=2)}")

        # Live telemetry metrics
        status, metrics = _http_json(f"{base_url}/metrics")
        print(f"\n[GET /metrics] HTTP {status}\n{json.dumps(metrics, indent=2)}")
    finally:
        server.shutdown()
        server.server_close()
        print("\n3. Server shut down cleanly.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Model Serving API (ML/DL Prediction Service)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("train", help="Train and export ML & PyTorch DL model artifacts")

    serve_cmd = sub.add_parser("serve", help="Start the REST prediction server")
    serve_cmd.add_argument("--host", default=DEFAULT_HOST)
    serve_cmd.add_argument("--port", type=int, default=DEFAULT_PORT)

    sub.add_parser("demo", help="Train models and run a live HTTP client-server demo")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        for path in train_all_models():
            print(f"Exported: {path}")
    elif args.command == "serve":
        if not list(ARTIFACTS_DIR.glob("*/*/metadata.json")):
            print("No artifacts found; training default ML & DL models first...")
            train_all_models()
        server = create_server(host=args.host, port=args.port)
        print(f"Serving AI Model API at http://{args.host}:{args.port} (docs at /docs)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")
            server.shutdown()
            server.server_close()
    else:
        run_demo()


if __name__ == "__main__":
    main()
