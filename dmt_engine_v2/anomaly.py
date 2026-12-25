from dataclasses import dataclass
from typing import Dict, List


@dataclass
class WindowFinding:
    start_idx: int
    end_idx: int
    max_z: float
    mahalanobis: float
    raw_drift: float
    ewma_drift: float
    dominant_ratio: float
    top_metric: str
    regime: str
    severity: float


def evaluate_window(
    start_idx: int,
    end_idx: int,
    cols: List[str],
    z_window: List[List[float]],
    eigvals: List[float],
    mahal: float,
    raw_drift: float,
    ewma_drift: float,
    z_threshold: float,
    mahal_threshold: float,
    drift_threshold: float,
) -> WindowFinding:
    max_z = 0.0
    top_metric = cols[0]
    for row in z_window:
        for idx, val in enumerate(row):
            av = abs(val)
            if av > max_z:
                max_z = av
                top_metric = cols[idx]

    total_e = sum(max(x, 0.0) for x in eigvals) or 1.0
    dominant_ratio = max(eigvals[0], 0.0) / total_e if eigvals else 0.0

    is_z = max_z >= z_threshold
    is_m = mahal >= mahal_threshold
    is_d = ewma_drift >= drift_threshold

    if is_m and is_d:
        regime = "coupled_cascade"
    elif is_m and not is_d:
        regime = "multivariate_outlier"
    elif is_z and is_d:
        regime = "propagating_spike"
    elif is_z:
        regime = "isolated_spike"
    elif is_d:
        regime = "topology_shift"
    else:
        regime = "nominal"

    severity = (
        0.35 * min(max_z / max(z_threshold, 1e-6), 2.5)
        + 0.40 * min(mahal / max(mahal_threshold, 1e-6), 2.5)
        + 0.25 * min(ewma_drift / max(drift_threshold, 1e-6), 2.5)
    )

    return WindowFinding(
        start_idx=start_idx,
        end_idx=end_idx,
        max_z=round(max_z, 4),
        mahalanobis=round(mahal, 4),
        raw_drift=round(raw_drift, 4),
        ewma_drift=round(ewma_drift, 4),
        dominant_ratio=round(dominant_ratio, 4),
        top_metric=top_metric,
        regime=regime,
        severity=round(severity, 4),
    )


def summarize_regimes(findings: List[WindowFinding]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for f in findings:
        counts[f.regime] = counts.get(f.regime, 0) + 1
    return counts
