"""Local SQLite persistence for traces and tagged evaluation runs (``.veridiff/traces.db``)."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from urllib.parse import quote

from veridiff.schemas import Verdict, VerificationReport

DEFAULT_DB_PATH = Path(".veridiff") / "traces.db"
_SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
    func_name TEXT NOT NULL,
    run_tag TEXT,
    case_id TEXT,
    input_query TEXT,
    answer TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    report_json TEXT,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_tag TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    dataset_name TEXT,
    total_cases INTEGER NOT NULL,
    mean_faithfulness REAL NOT NULL,
    mean_contradiction_rate REAL NOT NULL,
    mean_unsupported_rate REAL NOT NULL,
    p50_latency_ms REAL NOT NULL,
    p95_latency_ms REAL NOT NULL,
    total_cost_usd REAL NOT NULL,
    peak_ram_mb REAL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_cases (
    run_tag TEXT NOT NULL,
    case_id TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    expected_verdict TEXT,
    actual_verdict TEXT NOT NULL,
    faithfulness REAL NOT NULL,
    contradiction_rate REAL NOT NULL,
    unsupported_rate REAL NOT NULL,
    latency_ms REAL NOT NULL,
    cost_usd REAL NOT NULL,
    report_json TEXT NOT NULL,
    PRIMARY KEY (run_tag, case_id),
    FOREIGN KEY (run_tag) REFERENCES eval_runs(run_tag) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_traces_run_tag ON traces(run_tag);
CREATE INDEX IF NOT EXISTS idx_eval_cases_run_tag ON eval_cases(run_tag);
"""


def default_db_path() -> Path:
    """Return the local SQLite database path, honoring ``VERIDIFF_DB_PATH``."""
    env_override = os.environ.get("VERIDIFF_DB_PATH")
    if env_override:
        return Path(env_override).expanduser()
    return DEFAULT_DB_PATH


@dataclass(frozen=True, slots=True)
class TraceRecord:
    """Single captured invocation stored in ``traces``."""

    func_name: str
    answer: str
    sources: tuple[str, ...] = ()
    run_tag: str | None = None
    case_id: str | None = None
    input_query: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    report: VerificationReport | None = None
    latency_ms: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    trace_id: int | None = None


@dataclass(frozen=True, slots=True)
class StoredEvalCase:
    """Per-case verification output belonging to a tagged evaluation run."""

    case_id: str
    answer: str
    sources: tuple[str, ...]
    actual_verdict: Verdict
    faithfulness: float
    contradiction_rate: float
    unsupported_rate: float
    latency_ms: float
    cost_usd: float
    report: VerificationReport
    expected_verdict: Verdict | None = None


@dataclass(frozen=True, slots=True)
class StoredEvalRunSummary:
    """Lightweight summary of a tagged evaluation run without deserializing cases."""

    run_tag: str
    total_cases: int
    mean_faithfulness: float
    mean_contradiction_rate: float
    mean_unsupported_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    peak_ram_mb: float | None = None
    dataset_name: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True, slots=True)
class StoredEvalRun:
    """Aggregate tagged evaluation run persisted in SQLite."""

    run_tag: str
    cases: tuple[StoredEvalCase, ...]
    mean_faithfulness: float
    mean_contradiction_rate: float
    mean_unsupported_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    peak_ram_mb: float | None = None
    dataset_name: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class TraceStore:
    """Thin WAL-mode SQLite store for VeriDiff traces and tagged evaluation runs."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        timeout_s: float = 5.0,
        read_only: bool = False,
    ) -> None:
        self._path = Path(db_path) if db_path is not None else default_db_path()
        self._read_only = read_only

        if read_only:
            if not self._path.is_file():
                raise FileNotFoundError(f"SQLite database not found: '{self._path}'.")
            uri = f"file:{quote(str(self._path.resolve()))}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, timeout=timeout_s)
            try:
                self._conn.row_factory = sqlite3.Row
                self._conn.execute(f"PRAGMA busy_timeout = {int(timeout_s * 1000)}")
            except sqlite3.Error:
                self._conn.close()
                raise
            return

        self._path.parent.mkdir(parents=True, exist_ok=True)
        existed = self._path.exists()
        if not existed and os.name == "posix":
            # Pre-create the DB file with owner-only permissions before SQLite opens it.
            fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)

        self._conn = sqlite3.connect(str(self._path), timeout=timeout_s)
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(f"PRAGMA busy_timeout = {int(timeout_s * 1000)}")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            self._conn.commit()
        except sqlite3.Error:
            self._conn.close()
            raise

        if os.name == "posix":
            if not existed and self._path.exists():
                self._path.chmod(0o600)
            for sidecar in (Path(f"{self._path}-wal"), Path(f"{self._path}-shm")):
                if sidecar.exists():
                    sidecar.chmod(0o600)

    @property
    def path(self) -> Path:
        """Return the filesystem path of the SQLite database."""
        return self._path

    def save_trace(self, record: TraceRecord) -> int:
        """Insert a trace record and return its autoincrement row ID."""
        report_json = record.report.model_dump_json() if record.report is not None else None
        cursor = self._conn.execute(
            """
            INSERT INTO traces (
                func_name, run_tag, case_id, input_query, answer,
                sources_json, metadata_json, report_json, latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.func_name,
                record.run_tag,
                record.case_id,
                record.input_query,
                record.answer,
                json.dumps(list(record.sources), ensure_ascii=False),
                json.dumps(dict(record.metadata), ensure_ascii=False, default=str),
                report_json,
                float(record.latency_ms),
                record.created_at,
            ),
        )
        self._conn.commit()
        last_id = cursor.lastrowid
        return int(last_id) if last_id is not None else 0

    def _row_to_trace(self, row: sqlite3.Row) -> TraceRecord:
        raw_sources = json.loads(row["sources_json"])
        raw_meta = json.loads(row["metadata_json"])
        raw_report = row["report_json"]
        report = (
            VerificationReport.model_validate_json(raw_report)
            if isinstance(raw_report, str)
            else None
        )
        return TraceRecord(
            trace_id=int(row["trace_id"]),
            func_name=str(row["func_name"]),
            run_tag=str(row["run_tag"]) if row["run_tag"] is not None else None,
            case_id=str(row["case_id"]) if row["case_id"] is not None else None,
            input_query=str(row["input_query"]) if row["input_query"] is not None else None,
            answer=str(row["answer"]),
            sources=tuple(str(item) for item in raw_sources),
            metadata=raw_meta if isinstance(raw_meta, dict) else {},
            report=report,
            latency_ms=float(row["latency_ms"]),
            created_at=str(row["created_at"]),
        )

    def get_trace(self, trace_id: int) -> TraceRecord:
        """Load a single stored trace by its primary key."""
        row = self._conn.execute(
            "SELECT * FROM traces WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Trace '{trace_id}' not found in '{self._path}'.")
        return self._row_to_trace(row)

    def list_traces(
        self,
        *,
        run_tag: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[TraceRecord, ...]:
        """List stored traces ordered newest first."""
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}.")
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}.")
        if run_tag is not None:
            rows = self._conn.execute(
                "SELECT * FROM traces WHERE run_tag = ? ORDER BY trace_id DESC LIMIT ? OFFSET ?",
                (run_tag, limit, offset),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM traces ORDER BY trace_id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()

        return tuple(self._row_to_trace(row) for row in rows)

    def save_eval_run(self, run: StoredEvalRun, *, overwrite: bool = False) -> None:
        """Persist a tagged evaluation run and all its cases atomically."""
        if not run.run_tag or not run.run_tag.strip():
            raise ValueError("run_tag must be a non-empty string.")

        existing = self._conn.execute(
            "SELECT 1 FROM eval_runs WHERE run_tag = ?",
            (run.run_tag,),
        ).fetchone()
        if existing is not None and not overwrite:
            raise ValueError(
                f"Eval run tag '{run.run_tag}' already exists. "
                "Use overwrite=True (or --overwrite) to replace it."
            )

        with self._conn:
            if existing is not None:
                self._conn.execute("DELETE FROM eval_runs WHERE run_tag = ?", (run.run_tag,))

            self._conn.execute(
                """
                INSERT INTO eval_runs (
                    run_tag, created_at, dataset_name, total_cases,
                    mean_faithfulness, mean_contradiction_rate, mean_unsupported_rate,
                    p50_latency_ms, p95_latency_ms, total_cost_usd, peak_ram_mb, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_tag,
                    run.created_at,
                    run.dataset_name,
                    len(run.cases),
                    float(run.mean_faithfulness),
                    float(run.mean_contradiction_rate),
                    float(run.mean_unsupported_rate),
                    float(run.p50_latency_ms),
                    float(run.p95_latency_ms),
                    float(run.total_cost_usd),
                    float(run.peak_ram_mb) if run.peak_ram_mb is not None else None,
                    json.dumps(dict(run.metadata), ensure_ascii=False, default=str),
                ),
            )
            self._conn.executemany(
                """
                INSERT INTO eval_cases (
                    run_tag, case_id, answer, sources_json, expected_verdict,
                    actual_verdict, faithfulness, contradiction_rate, unsupported_rate,
                    latency_ms, cost_usd, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run.run_tag,
                        case.case_id,
                        case.answer,
                        json.dumps(list(case.sources), ensure_ascii=False),
                        case.expected_verdict.value if case.expected_verdict is not None else None,
                        case.actual_verdict.value,
                        float(case.faithfulness),
                        float(case.contradiction_rate),
                        float(case.unsupported_rate),
                        float(case.latency_ms),
                        float(case.cost_usd),
                        case.report.model_dump_json(),
                    )
                    for case in run.cases
                ],
            )

    def get_eval_run(self, run_tag: str) -> StoredEvalRun:
        """Load a tagged evaluation run with all of its cases."""
        run_row = self._conn.execute(
            "SELECT * FROM eval_runs WHERE run_tag = ?",
            (run_tag,),
        ).fetchone()
        if run_row is None:
            raise KeyError(f"Eval run tag '{run_tag}' not found in '{self._path}'.")

        case_rows = self._conn.execute(
            "SELECT * FROM eval_cases WHERE run_tag = ? ORDER BY case_id ASC",
            (run_tag,),
        ).fetchall()

        cases = tuple(
            StoredEvalCase(
                case_id=str(row["case_id"]),
                answer=str(row["answer"]),
                sources=tuple(str(item) for item in json.loads(row["sources_json"])),
                expected_verdict=(
                    Verdict(str(row["expected_verdict"]))
                    if row["expected_verdict"] is not None
                    else None
                ),
                actual_verdict=Verdict(str(row["actual_verdict"])),
                faithfulness=float(row["faithfulness"]),
                contradiction_rate=float(row["contradiction_rate"]),
                unsupported_rate=float(row["unsupported_rate"]),
                latency_ms=float(row["latency_ms"]),
                cost_usd=float(row["cost_usd"]),
                report=VerificationReport.model_validate_json(str(row["report_json"])),
            )
            for row in case_rows
        )
        raw_meta = json.loads(run_row["metadata_json"])
        return StoredEvalRun(
            run_tag=str(run_row["run_tag"]),
            created_at=str(run_row["created_at"]),
            dataset_name=(
                str(run_row["dataset_name"]) if run_row["dataset_name"] is not None else None
            ),
            cases=cases,
            mean_faithfulness=float(run_row["mean_faithfulness"]),
            mean_contradiction_rate=float(run_row["mean_contradiction_rate"]),
            mean_unsupported_rate=float(run_row["mean_unsupported_rate"]),
            p50_latency_ms=float(run_row["p50_latency_ms"]),
            p95_latency_ms=float(run_row["p95_latency_ms"]),
            total_cost_usd=float(run_row["total_cost_usd"]),
            peak_ram_mb=(
                float(run_row["peak_ram_mb"]) if run_row["peak_ram_mb"] is not None else None
            ),
            metadata=raw_meta if isinstance(raw_meta, dict) else {},
        )

    def list_eval_run_summaries(self) -> tuple[StoredEvalRunSummary, ...]:
        """List lightweight eval run summaries ordered newest first without loading cases."""
        rows: Sequence[sqlite3.Row] = self._conn.execute(
            """
            SELECT run_tag, created_at, dataset_name, total_cases,
                   mean_faithfulness, mean_contradiction_rate, mean_unsupported_rate,
                   p50_latency_ms, p95_latency_ms, total_cost_usd, peak_ram_mb, metadata_json
            FROM eval_runs
            ORDER BY created_at DESC, run_tag ASC
            """
        ).fetchall()
        summaries: list[StoredEvalRunSummary] = []
        for row in rows:
            raw_meta = json.loads(row["metadata_json"])
            summaries.append(
                StoredEvalRunSummary(
                    run_tag=str(row["run_tag"]),
                    created_at=str(row["created_at"]),
                    dataset_name=(
                        str(row["dataset_name"]) if row["dataset_name"] is not None else None
                    ),
                    total_cases=int(row["total_cases"]),
                    mean_faithfulness=float(row["mean_faithfulness"]),
                    mean_contradiction_rate=float(row["mean_contradiction_rate"]),
                    mean_unsupported_rate=float(row["mean_unsupported_rate"]),
                    p50_latency_ms=float(row["p50_latency_ms"]),
                    p95_latency_ms=float(row["p95_latency_ms"]),
                    total_cost_usd=float(row["total_cost_usd"]),
                    peak_ram_mb=(
                        float(row["peak_ram_mb"]) if row["peak_ram_mb"] is not None else None
                    ),
                    metadata=raw_meta if isinstance(raw_meta, dict) else {},
                )
            )
        return tuple(summaries)

    def list_eval_runs(self) -> tuple[StoredEvalRun, ...]:
        """List all stored evaluation runs ordered newest first."""
        rows: Sequence[sqlite3.Row] = self._conn.execute(
            "SELECT run_tag FROM eval_runs ORDER BY created_at DESC, run_tag ASC"
        ).fetchall()
        return tuple(self.get_eval_run(str(row["run_tag"])) for row in rows)

    def delete_eval_run(self, run_tag: str) -> bool:
        """Delete a tagged evaluation run and cascade-delete its cases."""
        with self._conn:
            cursor = self._conn.execute("DELETE FROM eval_runs WHERE run_tag = ?", (run_tag,))
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()

    def __enter__(self) -> TraceStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
