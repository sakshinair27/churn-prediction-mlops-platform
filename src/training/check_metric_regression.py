"""
Metric regression gate for CI.

train.py already trains, logs to MLflow, and writes
reports/training_metrics.json on every push -- but nothing previously
failed the build if the newly trained model's F1 or recall quietly
regressed below the registered production baseline. This closes that gap:
a retrain that silently gets worse (bad data, a bad hyperparameter change,
a library upgrade that shifts behavior) now fails CI instead of shipping.

Usage:
    python src/training/check_metric_regression.py \
        --metrics-path reports/training_metrics.json \
        --baseline-path models/metrics_baseline.json \
        --tolerance 0.02
"""
import argparse
import json
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Fail CI if metrics regress below baseline")
    p.add_argument("--metrics-path", default="reports/training_metrics.json")
    p.add_argument("--baseline-path", default="models/metrics_baseline.json")
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Absolute amount a metric is allowed to drop below baseline "
        "before the gate fails (0.02 = 2 percentage points), to avoid "
        "failing the build on ordinary run-to-run noise.",
    )
    p.add_argument(
        "--gated-metrics",
        nargs="+",
        default=["f1_score", "recall"],
        help="Which metrics in training_metrics.json / metrics_baseline.json "
        "are actually gated (others are reported but non-blocking).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.metrics_path) as f:
        current = json.load(f)["best_metrics"]

    with open(args.baseline_path) as f:
        baseline = json.load(f)

    print("=== Metric regression gate ===")
    print(f"Tolerance: {args.tolerance}")

    failures = []
    for metric in args.gated_metrics:
        base_val = baseline[metric]
        cur_val = current[metric]
        floor = base_val - args.tolerance
        status = "OK" if cur_val >= floor else "REGRESSION"
        print(
            f"  {metric}: current={cur_val:.4f} baseline={base_val:.4f} "
            f"floor={floor:.4f}  [{status}]"
        )
        if cur_val < floor:
            failures.append(
                f"{metric} regressed: {cur_val:.4f} < floor {floor:.4f} "
                f"(baseline {base_val:.4f} - tolerance {args.tolerance})"
            )

    # Report-only metrics (e.g. roc_auc), for visibility without gating.
    for metric, base_val in baseline.items():
        if metric.startswith("_") or metric in args.gated_metrics:
            continue
        if metric in current:
            print(f"  {metric}: current={current[metric]:.4f} baseline={base_val:.4f}  [reported only]")

    if failures:
        print("\nFAILED — the newly trained model regressed below baseline:")
        for f_ in failures:
            print(f"  - {f_}")
        sys.exit(1)

    print("\nPASSED — no gated metric regressed beyond tolerance.")


if __name__ == "__main__":
    main()
