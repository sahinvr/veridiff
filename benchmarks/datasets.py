"""Leakage-guarded dataset loaders for RAGTruth, HaluEval, and Turkish field eval."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from benchmarks.metrics import parse_ragtruth_spans
from veridiff.constants import assert_not_reserved_seed
from veridiff.schemas import Verdict

DEFAULT_BENCHMARK_CACHE = Path.home() / ".cache" / "veridiff" / "benchmarks"
TR_FIELD_DATASET_PATH = Path(__file__).resolve().parent / "data" / "tr_field_28.jsonl"

DEV_SEED = 101
RAGTRUTH_TEST_SEED = 42
HALUEVAL_TEST_SEED = 43


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Normalized evaluation item shared across all benchmark datasets."""

    case_id: str
    dataset: str
    task_type: str
    source: str
    answer: str
    hallucinated: bool
    hallucination_spans: tuple[tuple[int, int, str], ...] = ()
    expected_verdict: Verdict | None = None
    category: str | None = None


def _parquet_path(repo_id: str, filename: str, cache_dir: Path) -> Path:
    local_dir = cache_dir / repo_id.replace("/", "__")
    candidate = local_dir / filename
    if candidate.is_file():
        return candidate

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    return Path(downloaded)


def _stratified_sample(
    items: list[BenchmarkCase],
    limit: int,
    seed: int,
) -> tuple[BenchmarkCase, ...]:
    if limit <= 0 or limit >= len(items):
        return tuple(items)

    rng = random.Random(seed)
    strata: dict[tuple[str, bool], list[BenchmarkCase]] = defaultdict(list)
    for item in items:
        strata[(item.task_type, item.hallucinated)].append(item)

    total = len(items)
    selected: list[BenchmarkCase] = []
    remainders: list[tuple[float, tuple[str, bool], list[BenchmarkCase]]] = []

    for key in sorted(strata.keys()):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        exact = (len(bucket) / total) * limit
        take = int(exact)
        if take > 0:
            selected.extend(bucket[:take])
        remainders.append((exact - take, key, bucket[take:]))

    # Distribute remaining slots deterministically by largest fractional remainder.
    remainders.sort(key=lambda r: (-r[0], r[1]))
    deficit = limit - len(selected)
    for _, _, leftover in remainders:
        if deficit <= 0:
            break
        if leftover:
            selected.append(leftover[0])
            deficit -= 1

    # Top up if any stratum had only 1 item left and deficit remains.
    if deficit > 0:
        chosen_ids = {item.case_id for item in selected}
        pool = [item for item in items if item.case_id not in chosen_ids]
        rng.shuffle(pool)
        selected.extend(pool[:deficit])

    selected.sort(key=lambda item: item.case_id)
    return tuple(selected[:limit])


def _load_ragtruth_split(
    split_file: str,
    *,
    dataset_label: str,
    limit: int,
    seed: int,
    cache_dir: Path,
) -> tuple[BenchmarkCase, ...]:
    import pyarrow.parquet as pq

    path = _parquet_path("wandb/RAGTruth-processed", split_file, cache_dir)
    table = pq.read_table(
        path,
        columns=["id", "context", "output", "task_type", "hallucination_labels"],
    )
    rows = table.to_pylist()
    cases: list[BenchmarkCase] = []
    for row in rows:
        context = str(row.get("context") or "").strip()
        output = str(row.get("output") or "")
        if not context or not output.strip():
            continue
        spans = parse_ragtruth_spans(row.get("hallucination_labels"))
        task_type = str(row.get("task_type") or "unknown")
        cases.append(
            BenchmarkCase(
                case_id=f"ragtruth-{row['id']}",
                dataset=dataset_label,
                task_type=task_type,
                source=context,
                answer=output,
                hallucinated=len(spans) > 0,
                hallucination_spans=spans,
            )
        )
    cases.sort(key=lambda item: item.case_id)
    return _stratified_sample(cases, limit, seed)


def load_ragtruth_dev(
    *,
    limit: int = 120,
    seed: int = DEV_SEED,
    cache_dir: Path = DEFAULT_BENCHMARK_CACHE,
) -> tuple[BenchmarkCase, ...]:
    """Load stratified RAGTruth dev split from official ``train`` parquet with seed guard."""
    assert_not_reserved_seed(seed)
    return _load_ragtruth_split(
        "data/train-00000-of-00001.parquet",
        dataset_label="ragtruth_dev",
        limit=limit,
        seed=seed,
        cache_dir=cache_dir,
    )


def load_ragtruth_test(
    *,
    limit: int = 150,
    seed: int = RAGTRUTH_TEST_SEED,
    cache_dir: Path = DEFAULT_BENCHMARK_CACHE,
) -> tuple[BenchmarkCase, ...]:
    """Load locked held-out RAGTruth test split from official ``test`` parquet."""
    return _load_ragtruth_split(
        "data/test-00000-of-00001.parquet",
        dataset_label="ragtruth_test",
        limit=limit,
        seed=seed,
        cache_dir=cache_dir,
    )


def load_halueval_test(
    *,
    limit: int = 150,
    seed: int = HALUEVAL_TEST_SEED,
    cache_dir: Path = DEFAULT_BENCHMARK_CACHE,
) -> tuple[BenchmarkCase, ...]:
    """Load stratified held-out HaluEval sample (never used for calibration)."""
    import pyarrow.parquet as pq

    path = _parquet_path("flowaicom/HaluEval", "data/test-00000-of-00001.parquet", cache_dir)
    table = pq.read_table(path, columns=["id", "passage", "answer", "label", "source_ds"])
    rows = table.to_pylist()
    cases: list[BenchmarkCase] = []
    for row in rows:
        passage = str(row.get("passage") or "").strip()
        answer = str(row.get("answer") or "").strip()
        label = str(row.get("label") or "").strip().upper()
        if not passage or not answer or label not in {"PASS", "FAIL"}:
            continue
        cases.append(
            BenchmarkCase(
                case_id=str(row.get("id")),
                dataset="halueval_test",
                task_type=str(row.get("source_ds") or "halueval"),
                source=passage,
                answer=answer,
                hallucinated=(label == "FAIL"),
            )
        )
    cases.sort(key=lambda item: item.case_id)
    return _stratified_sample(cases, limit, seed)


def load_tr_field_dataset(path: Path = TR_FIELD_DATASET_PATH) -> tuple[BenchmarkCase, ...]:
    """Load curated Turkish field evaluation cases from JSONL."""
    cases: list[BenchmarkCase] = []
    for line_num, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        expected = Verdict(str(obj["expected_verdict"]).upper())
        sources = obj["sources"]
        source_text = "\n\n".join(str(s) for s in sources)
        cases.append(
            BenchmarkCase(
                case_id=str(obj["case_id"]),
                dataset="tr_field_28",
                task_type=str(obj.get("category") or "tr_field"),
                source=source_text,
                answer=str(obj["answer"]),
                hallucinated=bool(obj["expected_hallucinated"]),
                expected_verdict=expected,
                category=str(obj.get("category") or f"line-{line_num}"),
            )
        )
    return tuple(cases)
