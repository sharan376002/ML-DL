"""SQLite-backed prediction audit log and latency telemetry store."""

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from serving.config import DEFAULT_LOG_DB


class TelemetryStore:
    """Thread-safe observability store recording prediction calls and latencies."""

    def __init__(self, db_path: Path = DEFAULT_LOG_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    batch_size INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    avg_probability REAL,
                    status TEXT NOT NULL,
                    error_code TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_model ON prediction_logs(model_name)"
            )

    def record_event(
        self,
        request_id: str,
        model_name: str,
        model_version: str,
        batch_size: int,
        latency_ms: float,
        status: str,
        avg_probability: Optional[float] = None,
        error_code: Optional[str] = None,
    ) -> None:
        """Persist one inference telemetry record."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs
                    (request_id, timestamp, model_name, model_version, batch_size,
                     latency_ms, avg_probability, status, error_code)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    ts,
                    model_name,
                    model_version,
                    batch_size,
                    round(latency_ms, 3),
                    round(avg_probability, 4) if avg_probability is not None else None,
                    status,
                    error_code,
                ),
            )

    def get_metrics(self, recent_limit: int = 10) -> Dict[str, Any]:
        """Compute aggregate serving KPIs, per-model p50/p95 latencies, and recent logs."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT request_id, timestamp, model_name, model_version, batch_size, "
                "latency_ms, avg_probability, status, error_code "
                "FROM prediction_logs ORDER BY id DESC"
            ).fetchall()

        if not rows:
            return {
                "total_requests": 0,
                "success_requests": 0,
                "error_requests": 0,
                "per_model": {},
                "recent_logs": [],
            }

        total = len(rows)
        errors = sum(1 for r in rows if r["status"] != "ok")
        by_model: Dict[str, List[sqlite3.Row]] = {}
        for r in rows:
            by_model.setdefault(r["model_name"], []).append(r)

        per_model_stats: Dict[str, Dict[str, Any]] = {}
        for model_name, m_rows in sorted(by_model.items()):
            latencies = np.array([float(r["latency_ms"]) for r in m_rows], dtype=float)
            total_records = sum(int(r["batch_size"]) for r in m_rows)
            m_errors = sum(1 for r in m_rows if r["status"] != "ok")
            per_model_stats[model_name] = {
                "requests": len(m_rows),
                "records_scored": total_records,
                "errors": m_errors,
                "avg_latency_ms": round(float(np.mean(latencies)), 3),
                "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
            }

        recent = [dict(r) for r in rows[:recent_limit]]
        return {
            "total_requests": total,
            "success_requests": total - errors,
            "error_requests": errors,
            "per_model": per_model_stats,
            "recent_logs": recent,
        }
