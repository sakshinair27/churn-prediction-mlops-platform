"""
Threshold economics for the churn classifier.

The training sweep in train.py selects the production model on F1 rather
than raw ROC-AUC, justified qualitatively: "a missed churner usually costs
more than an unnecessary retention offer." This script turns that into an
actual number.

It reproduces the exact train/test split used in train.py (same
random_state, test_size, stratify column), scores the held-out test set
with the already-trained production pipeline (models/model.pkl), and then
sweeps the decision threshold to find the one that maximizes expected
retention savings under an explicit, documented cost model -- instead of
just using the default 0.5 cutoff.

Usage:
    python src/analysis/threshold_economics.py \
        --data-path data/customer_churn_real.csv \
        --retention-offer-cost 50 \
        --retention-success-rate 0.35
"""
import argparse
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix
from sklearn.model_selection import train_test_split

# NOTE: duplicated from train.py (not imported) so this script doesn't
# need to import mlflow just to read two constants.
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "num_additional_services",
    "avg_monthly_usage_gb",
]
BINARY_FEATURES = [
    "has_tech_support",
    "has_online_security",
    "paperless_billing",
    "senior_citizen",
    "partner",
    "dependents",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "payment_method"]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
TARGET = "churn"


def parse_args():
    p = argparse.ArgumentParser(description="Threshold economics for the churn model")
    p.add_argument("--data-path", default="data/customer_churn_real.csv")
    p.add_argument("--model-path", default="models/model.pkl")
    p.add_argument(
        "--retention-offer-cost",
        type=float,
        default=50.0,
        help="Cost ($) of the retention incentive offered to a customer "
        "flagged as high-risk (discount, credit, outreach call time, etc.). "
        "Default is a placeholder -- replace with your own unit economics.",
    )
    p.add_argument(
        "--retention-success-rate",
        type=float,
        default=0.35,
        help="Probability that a retention offer actually saves a customer "
        "who was genuinely about to churn (industry-reported retention-"
        "campaign success rates are commonly cited in the 20-40%% range; "
        "0.35 is a mid-range, documented assumption, not a measured one).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.data_path)
    X = df[ALL_FEATURES]
    y = df[TARGET]

    # Identical split to train.py -- same held-out rows the registered
    # model was evaluated on, so this analysis is scored on genuinely
    # unseen data, not data the pipeline was fit on.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = joblib.load(args.model_path)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_test = y_test.values

    # Customer value: real average monthly_charges from the held-out set,
    # annualized. This is a simplification (no discounting, no tenure
    # modeling of "how many more months would this customer have stayed"),
    # called out explicitly below rather than presented as a true LTV model.
    avg_monthly_charges = float(X_test["monthly_charges"].mean())
    customer_annual_value = avg_monthly_charges * 12

    c = args.retention_offer_cost
    r = args.retention_success_rate

    thresholds = np.linspace(0.05, 0.95, 181)
    results = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

        # Net benefit of using the model at this threshold, relative to a
        # "do nothing" baseline:
        #   - True positive: offer a real churner. Expected gain = (chance
        #     the offer saves them * the value saved) - cost of the offer.
        #   - False positive: offer a loyal customer who wasn't leaving.
        #     Pure cost, no benefit -- the offer was wasted.
        #   - False negative / true negative: no action taken, no cost or
        #     benefit attributed to the model at this threshold.
        tp_value = tp * (r * customer_annual_value - c)
        fp_cost = fp * c
        net_benefit = tp_value - fp_cost

        results.append(
            {
                "threshold": round(float(t), 3),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) else 0.0,
                "net_benefit": round(float(net_benefit), 2),
            }
        )

    results_df = pd.DataFrame(results)
    best_row = results_df.loc[results_df["net_benefit"].idxmax()]
    default_row = results_df.iloc[(results_df["threshold"] - 0.5).abs().idxmin()]

    n_test = len(y_test)
    scale = 1000.0 / n_test
    savings_per_1000_optimal = best_row["net_benefit"] * scale
    savings_per_1000_default = default_row["net_benefit"] * scale
    uplift_per_1000 = savings_per_1000_optimal - savings_per_1000_default

    # --- Calibration check -----------------------------------------
    # A threshold-economics argument only means something if predicted
    # probabilities roughly track real-world frequencies -- a model that's
    # badly calibrated could have the "right" threshold by coincidence.
    prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_test, y_proba)

    os.makedirs("reports", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(results_df["threshold"], results_df["net_benefit"], color="#2563eb")
    axes[0].axvline(best_row["threshold"], color="#16a34a", linestyle="--", label=f"optimal = {best_row['threshold']:.2f}")
    axes[0].axvline(0.5, color="#9ca3af", linestyle=":", label="default = 0.50")
    axes[0].set_xlabel("Decision threshold")
    axes[0].set_ylabel(f"Net benefit on {n_test} held-out customers ($)")
    axes[0].set_title("Threshold economics")
    axes[0].legend()

    axes[1].plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", label="perfectly calibrated")
    axes[1].plot(prob_pred, prob_true, marker="o", color="#2563eb", label="model")
    axes[1].set_xlabel("Mean predicted probability (bin)")
    axes[1].set_ylabel("Observed churn rate (bin)")
    axes[1].set_title(f"Calibration (Brier score = {brier:.4f})")
    axes[1].legend()

    fig.tight_layout()
    fig_path = "reports/threshold_economics.png"
    fig.savefig(fig_path, bbox_inches="tight", dpi=140)
    plt.close(fig)

    summary = {
        "assumptions": {
            "retention_offer_cost_usd": c,
            "retention_success_rate": r,
            "customer_annual_value_usd": round(customer_annual_value, 2),
            "customer_annual_value_basis": "mean monthly_charges in the held-out test set, annualized (x12); no discounting or tenure modeling",
            "test_set_size": n_test,
        },
        "default_threshold_0_5": {
            "threshold": round(float(default_row["threshold"]), 2),
            "precision": round(float(default_row["precision"]), 4),
            "recall": round(float(default_row["recall"]), 4),
            "net_benefit_on_test_set_usd": round(float(default_row["net_benefit"]), 2),
            "expected_savings_per_1000_customers_usd": round(float(savings_per_1000_default), 2),
        },
        "optimal_threshold": {
            "threshold": round(float(best_row["threshold"]), 2),
            "precision": round(float(best_row["precision"]), 4),
            "recall": round(float(best_row["recall"]), 4),
            "net_benefit_on_test_set_usd": round(float(best_row["net_benefit"]), 2),
            "expected_savings_per_1000_customers_usd": round(float(savings_per_1000_optimal), 2),
        },
        "uplift_from_switching_to_optimal_threshold": {
            "expected_savings_per_1000_customers_usd": round(float(uplift_per_1000), 2),
        },
        "calibration": {
            "brier_score": round(float(brier), 4),
            "bins": [
                {"mean_predicted": round(float(p), 4), "observed_rate": round(float(a), 4)}
                for p, a in zip(prob_pred, prob_true)
            ],
        },
        "figure": fig_path,
    }

    with open("reports/threshold_economics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved figure -> {fig_path}")
    print("Saved summary -> reports/threshold_economics.json")


if __name__ == "__main__":
    main()
