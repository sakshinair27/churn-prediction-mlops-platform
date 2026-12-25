"""
Generates demo/demo_data.json for the static demo page (demo/index.html).

Computes real predictions + real SHAP drivers for three example customer
profiles using the actual production pipeline (models/model.pkl) -- the
demo page has no backend, so this script bakes real numbers into a static
JSON file ahead of time. The page labels these as precomputed, not live.

Usage:
    python src/analysis/generate_demo_data.py
"""
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
from explain import get_top_drivers  # noqa: E402

HIGH_RISK_TICKET_CUSTOMER_ID = "CUST-000123"

PROFILES = [
    {
        "id": HIGH_RISK_TICKET_CUSTOMER_ID,
        "label": "High-risk: new customer, flexible contract, heavy support use",
        "features": {
            "tenure_months": 2,
            "contract_type": "Month-to-month",
            "monthly_charges": 95.5,
            "total_charges": 191.0,
            "num_support_tickets": 6,
            "has_tech_support": 0,
            "has_online_security": 0,
            "internet_service": "Fiber optic",
            "payment_method": "Electronic check",
            "paperless_billing": 1,
            "senior_citizen": 0,
            "partner": 0,
            "dependents": 0,
            "num_additional_services": 0,
            "avg_monthly_usage_gb": 210.5,
        },
    },
    {
        "id": "CUST-000789",
        "label": "Medium-risk: month-to-month, but mitigated by tech support + a partner",
        "features": {
            "tenure_months": 8,
            "contract_type": "Month-to-month",
            "monthly_charges": 70.0,
            "total_charges": 560.0,
            "num_support_tickets": 2,
            "has_tech_support": 1,
            "has_online_security": 0,
            "internet_service": "DSL",
            "payment_method": "Mailed check",
            "paperless_billing": 0,
            "senior_citizen": 0,
            "partner": 1,
            "dependents": 0,
            "num_additional_services": 2,
            "avg_monthly_usage_gb": 100.0,
        },
    },
    {
        "id": "CUST-000456",
        "label": "Low-risk: long-tenured, two-year contract, fully supported",
        "features": {
            "tenure_months": 60,
            "contract_type": "Two year",
            "monthly_charges": 45.0,
            "total_charges": 2700.0,
            "num_support_tickets": 0,
            "has_tech_support": 1,
            "has_online_security": 1,
            "internet_service": "DSL",
            "payment_method": "Credit card (automatic)",
            "paperless_billing": 0,
            "senior_citizen": 0,
            "partner": 1,
            "dependents": 1,
            "num_additional_services": 4,
            "avg_monthly_usage_gb": 80.0,
        },
    },
]


def risk_tier(prob: float) -> str:
    if prob >= 0.6:
        return "high"
    if prob >= 0.3:
        return "medium"
    return "low"


def main():
    pipeline = joblib.load("models/model.pkl")

    results = []
    for profile in PROFILES:
        df = pd.DataFrame([profile["features"]])
        proba = float(pipeline.predict_proba(df)[:, 1][0])
        drivers = get_top_drivers(pipeline, df, top_k=3)
        results.append(
            {
                "customer_id": profile["id"],
                "label": profile["label"],
                "features": profile["features"],
                "churn_probability": round(proba, 4),
                "risk_tier": risk_tier(proba),
                "top_drivers": drivers,
            }
        )
        print(f"{profile['id']}: {proba:.4f} ({risk_tier(proba)})")

    with open("reports/drift_summary.json") as f:
        drift = json.load(f)

    output = {
        "profiles": results,
        "drift": {
            "dataset_drift_detected": drift["dataset_drift_detected"],
            "severity": drift["severity"],
            "share_of_drifted_features": drift["share_of_drifted_features"],
            "number_of_drifted_features": drift["number_of_drifted_features"],
            "total_features_monitored": drift["total_features_monitored"],
            "recommended_action": drift["recommended_action"],
        },
        "load_test": {
            "peak_concurrent_users": 148,
            "throughput_rps": 230,
            "failure_rate_pct": 0,
            "p95_latency_ms": 710,
            "hpa_scaling": "3 -> 10 pods",
            "note": "From a real Locust load test against a live AWS EKS (Fargate) deployment; the cluster was torn down after testing and is not currently running. See README 'Cloud deployment' section.",
        },
    }

    os.makedirs("demo", exist_ok=True)
    with open("demo/demo_data.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\nSaved -> demo/demo_data.json")


if __name__ == "__main__":
    main()
