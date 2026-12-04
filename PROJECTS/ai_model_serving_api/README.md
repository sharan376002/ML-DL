# AI Model Serving API – ML/DL Prediction Service

A lightweight, production-styled Python REST API that trains, versions, validates, explains, and serves both **Classical Machine Learning** (NumPy L2-regularized Logistic Regression) and **Deep Learning** (PyTorch Multi-Layer Perceptron) models with SQLite prediction telemetry and an interactive web playground (`/docs`).

## Project Structure

```
ai_model_serving_api/
├── main.py                      # CLI: train, serve, demo
├── train.py                     # ML (NumPy) & DL (PyTorch) training + artifact export
├── requirements.txt
├── serving/
│   ├── __init__.py
│   ├── config.py                # Paths, server limits, batch size limits
│   ├── schemas.py               # Typed dataclasses & structured HTTP exceptions
│   ├── validation.py            # JSON & feature range/finiteness validation
│   ├── registry.py              # Versioned model loader, warm-up, unified ML/DL adapters
│   ├── telemetry.py             # SQLite audit log & p50/p95 latency metrics
│   ├── engine.py                # Inference orchestration & local explainability
│   └── server.py                # Multi-threaded REST server + /docs interactive UI
└── tests/
    └── test_serving_api.py      # Unit & live HTTP integration tests
```

## Quick Start

```powershell
# 1. Run end-to-end demo (trains models, starts server, runs HTTP requests, prints metrics)
python main.py demo

# 2. Train & export artifacts only
python main.py train

# 3. Start persistent HTTP prediction server (interactive UI at http://127.0.0.1:8000/docs)
python main.py serve --port 8000

# 4. Run automated tests
python -m unittest discover -s tests -v
```
