import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from anomaly import WindowFinding, summarize_regimes
from graph_drift import Edge, export_graphviz_dot


def write_outputs(
    out_dir: Path,
    cols: List[str],
    findings: List[WindowFinding],
    top_edges: List[Edge],
    centrality: Dict[str, float],
    eigenvalues: List[float],
    evr: List[float],
    export_dot: bool = False,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "dmt_report.json"
    md_path = out_dir / "dmt_report.md"

    anomalies = [asdict(f) for f in findings if f.regime != "nominal"]
    regime_counts = summarize_regimes(findings)

    payload: Dict[str, Any] = {
        "metrics": cols,
        "eigenvalues": [round(x, 4) for x in eigenvalues],
        "explained_variance_ratio": evr,
        "centrality": centrality,
        "regime_counts": regime_counts,
        "top_edges": [{"a": a, "b": b, "r": r} for a, b, r in top_edges[:25]],
        "anomalies": anomalies,
        "windows_total": len(findings),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# DMT v2 Report",
        "",
        f"- Metrics: `{', '.join(cols)}`",
        f"- Windows analyzed: `{len(findings)}`",
        f"- Anomalous windows: `{len(anomalies)}`",
        f"- Eigenvalues: `{[round(x, 3) for x in eigenvalues]}`",
        f"- Explained variance ratio: `{evr}`",
        f"- Regimes: `{regime_counts}`",
        "",
        "## Node Centrality",
    ]
    for k, v in centrality.items():
        lines.append(f"- `{k}`: `{v}`")

    lines.extend(["", "## Anomalies"])
    if not anomalies:
        lines.append("- None")
    else:
        for item in anomalies:
            lines.append(
                f"- `[{item['start_idx']}..{item['end_idx']}]` **{item['regime']}** "
                f"(sev={item['severity']}, mahal={item['mahalanobis']}, max_z={item['max_z']}, "
                f"ewma_drift={item['ewma_drift']}, top={item['top_metric']})"
            )
    md_path.write_text("
".join(lines) + "
", encoding="utf-8")

    result: Dict[str, Path] = {"json": json_path, "md": md_path}
    if export_dot:
        dot_path = out_dir / "dmt_topology.dot"
        dot_path.write_text(export_graphviz_dot(cols, top_edges), encoding="utf-8")
        result["dot"] = dot_path
    return result
