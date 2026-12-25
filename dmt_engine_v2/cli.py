import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

from anomaly import WindowFinding, evaluate_window
from config import DMTConfig
from graph_drift import build_edges, drift_score, node_centrality
from ingest import load_series
from manifold import (
    covariance_matrix,
    explained_variance_ratio,
    max_mahalanobis,
    standardize,
    top_eigenpairs,
)
from report import write_outputs
from sample_gen import generate_csv


def run_pipeline(input_path: Path, cfg: DMTConfig) -> Tuple[List[WindowFinding], Dict[str, Path]]:
    cols, _ts, matrix = load_series(input_path)
    z_all = standardize(matrix)
    cov_all = covariance_matrix(z_all, ridge=cfg.ridge_eps)
    trace_all = sum(cov_all[i][i] for i in range(len(cov_all)))
    eig_all = [val for val, _ in top_eigenpairs(cov_all, cfg.top_components)]
    evr_all = explained_variance_ratio(eig_all, trace_all)

    global_edges = build_edges(cols, z_all, cfg.corr_threshold)
    centrality = node_centrality(cols, global_edges)

    findings: List[WindowFinding] = []
    prev_edges = global_edges
    ewma = 0.0

    for start in range(0, len(matrix) - cfg.window_size + 1, max(1, cfg.step_size)):
        end = start + cfg.window_size
        z_win = standardize(matrix[start:end])
        cov_win = covariance_matrix(z_win, ridge=cfg.ridge_eps)
        eig_win = [val for val, _ in top_eigenpairs(cov_win, cfg.top_components)]
        mahal = max_mahalanobis(z_win, cov_win)
        edges_win = build_edges(cols, z_win, cfg.corr_threshold)

        raw_d = drift_score(prev_edges, edges_win)
        ewma = cfg.ewma_alpha * raw_d + (1.0 - cfg.ewma_alpha) * ewma

        finding = evaluate_window(
            start_idx=start,
            end_idx=end,
            cols=cols,
            z_window=z_win,
            eigvals=eig_win,
            mahal=mahal,
            raw_drift=raw_d,
            ewma_drift=ewma,
            z_threshold=cfg.z_threshold,
            mahal_threshold=cfg.mahal_threshold,
            drift_threshold=cfg.drift_threshold,
        )
        findings.append(finding)
        prev_edges = edges_win

    paths = write_outputs(
        out_dir=cfg.output_dir,
        cols=cols,
        findings=findings,
        top_edges=global_edges,
        centrality=centrality,
        eigenvalues=eig_all,
        evr=evr_all,
        export_dot=cfg.export_dot,
    )
    return findings, paths


def tail_mode(target: Path, cfg: DMTConfig, interval: float) -> None:
    print(f"[DMT v2] tailing {target} every {interval}s (Ctrl+C to stop)")
    last_mtime = 0.0
    try:
        while True:
            if target.exists():
                mtime = target.stat().st_mtime
                if mtime != last_mtime:
                    last_mtime = mtime
                    findings, _ = run_pipeline(target, cfg)
                    if findings:
                        last = findings[-1]
                        print(
                            f"  win=[{last.start_idx}..{last.end_idx}] regime={last.regime} "
                            f"sev={last.severity} mahal={last.mahalanobis} ewma_drift={last.ewma_drift}"
                        )
            time.sleep(interval)
    except KeyboardInterrupt:
        print("[DMT v2] stopped")


def main() -> None:
    parser = argparse.ArgumentParser(description="DMT v2 — Dynamic Manifold Telemetry")
    parser.add_argument("--input", type=Path, help="Path to CSV or JSONL metrics file")
    parser.add_argument("--gen-sample", type=Path, help="Generate sample CSV and run")
    parser.add_argument("--tail", type=Path, help="Continuously watch file and analyze latest window")
    parser.add_argument("--interval", type=float, default=1.0, help="Polling interval for --tail")
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--corr-threshold", type=float, default=0.62)
    parser.add_argument("--z-threshold", type=float, default=2.75)
    parser.add_argument("--mahal-threshold", type=float, default=3.2)
    parser.add_argument("--export-dot", action="store_true")
    args = parser.parse_args()

    cfg = DMTConfig(
        window_size=args.window,
        step_size=args.step,
        corr_threshold=args.corr_threshold,
        z_threshold=args.z_threshold,
        mahal_threshold=args.mahal_threshold,
        export_dot=args.export_dot,
    )

    if args.tail:
        tail_mode(args.tail, cfg, args.interval)
        return

    target = args.input
    if args.gen_sample:
        generate_csv(args.gen_sample)
        target = args.gen_sample
    if not target:
        raise SystemExit("Pass --input <file.csv|jsonl>, --gen-sample <out.csv>, or --tail <file>")

    findings, paths = run_pipeline(target, cfg)
    anomalies = [f for f in findings if f.regime != "nominal"]
    print(f"windows={len(findings)} anomalies={len(anomalies)} outputs={ {k: str(v) for k, v in paths.items()} }")
    for f in anomalies:
        print(
            f"  [{f.start_idx}..{f.end_idx}] {f.regime} sev={f.severity} "
            f"mahal={f.mahalanobis} max_z={f.max_z} ewma_drift={f.ewma_drift} top={f.top_metric}"
        )


if __name__ == "__main__":
    main()
