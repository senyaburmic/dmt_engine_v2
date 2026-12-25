import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_series(path: Path) -> Tuple[List[str], List[Optional[float]], List[List[float]]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _load_csv(path)
    if suffix == ".jsonl":
        return _load_jsonl(path)
    raise ValueError(f"Unsupported format: {path}")


def _to_float(val: object) -> float:
    try:
        num = float(val)  # type: ignore[arg-type]
        return num if math.isfinite(num) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _load_csv(path: Path) -> Tuple[List[str], List[Optional[float]], List[List[float]]]:
    timestamps: List[Optional[float]] = []
    rows: List[List[float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("Empty CSV header")
        cols = [c for c in reader.fieldnames if c != "ts"]
        for idx, row in enumerate(reader):
            ts_raw = row.get("ts")
            timestamps.append(_to_float(ts_raw) if ts_raw is not None else float(idx))
            rows.append([_to_float(row.get(c)) for c in cols])
    return cols, timestamps, _validate_matrix(rows, len(cols))


def _load_jsonl(path: Path) -> Tuple[List[str], List[Optional[float]], List[List[float]]]:
    records: List[Dict[str, float]] = []
    timestamps: List[Optional[float]] = []
    cols_set = set()
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            timestamps.append(_to_float(obj.get("ts", idx)))
            metrics = {k: _to_float(v) for k, v in obj.items() if k != "ts"}
            records.append(metrics)
            cols_set.update(metrics.keys())
    cols = sorted(cols_set)
    rows = [[rec.get(c, 0.0) for c in cols] for rec in records]
    return cols, timestamps, _validate_matrix(rows, len(cols))


def _validate_matrix(rows: List[List[float]], width: int) -> List[List[float]]:
    if width < 2 or len(rows) < 6:
        raise ValueError("Need at least 2 metrics and 6 rows")
    for r in rows:
        if len(r) != width:
            raise ValueError("Inconsistent row width")
    return rows
