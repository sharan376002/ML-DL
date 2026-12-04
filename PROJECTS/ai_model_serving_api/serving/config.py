"""Central configuration for model artifacts, server settings, and telemetry."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_LOG_DB = DATA_DIR / "serving_logs.db"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_BATCH_SIZE = 128
MAX_BODY_BYTES = 1_048_576  # 1 MB request payload limit
