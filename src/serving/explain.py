"""
LLM explanation layer for the churn model.

/predict already returns a probability. This module adds the "why": SHAP
attributes the prediction to specific features, and an LLM turns those
into a plain-language retention brief for a human agent — constrained to
only cite drivers that actually drove the score, then checked for exactly
that with a faithfulness eval, so the explanation can't hallucinate a
reason the model didn't actually use.
"""
import os
import re

import numpy as np
import shap
from anthropic import Anthropic

_EXPLAINER_CACHE = {}


def _humanize_feature_name(raw_name: str) -> str:
    """Turn a ColumnTransformer output name like 'cat__contract_type_Month-to-month'
    into a human-readable label like 'contract_type = Month-to-month'."""
    name = raw_name.split("__", 1)[-1]
    for prefix, cols in _CATEGORICAL_PREFIXES.items():
        if name.startswith(prefix + "_"):
            value = name[len(prefix) + 1:]
            return f"{prefix} = {value}"
    return name


def _get_explainer(classifier):
    key = id(classifier)
    if key not in _EXPLAINER_CACHE:
        _EXPLAINER_CACHE[key] = shap.TreeExplainer(classifier)
    return _EXPLAINER_CACHE[key]


_CATEGORICAL_PREFIXES = {
    "contract_type": None,
    "internet_service": None,
    "payment_method": None,
}


def get_top_drivers(pipeline, df_row, top_k: int = 3):
    """Returns the top_k features (by |SHAP value|) driving this single
    prediction, each as {"feature": str, "raw_value": value or None,
    "shap_value": float, "direction": "increases"|"decreases"}.

    "raw_value" carries this customer's ACTUAL value for numeric/binary
    features (e.g. tenure_months=2) so the LLM describes what's true for
    this customer rather than guessing a generic "longer/shorter" or
    "higher/lower" direction -- SHAP's sign only says this value pushed
    risk up or down, not which direction of the feature is risky in
    general, and conflating the two produces a plausible-sounding but
    wrong explanation (caught during manual testing of this feature)."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(df_row)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()
    explainer = _get_explainer(classifier)
    shap_values = explainer.shap_values(X_transformed)
    if isinstance(shap_values, list):  # some SHAP versions return [class0, class1]
        shap_values = shap_values[1]

    row_shap = shap_values[0]
    order = np.argsort(-np.abs(row_shap))[:top_k]

    drivers = []
    for idx in order:
        raw_name = feature_names[idx]
        val = float(row_shap[idx])
        humanized = _humanize_feature_name(raw_name)

        # For numeric/binary features (not already a "feature = value"
        # categorical label), look up this customer's actual raw value
        # from the untransformed input row.
        raw_value = None
        if " = " not in humanized:
            base_col = raw_name.split("__", 1)[-1]
            if base_col in df_row.columns:
                raw_value = df_row.iloc[0][base_col]
                if hasattr(raw_value, "item"):
                    raw_value = raw_value.item()

        drivers.append(
            {
                "feature": humanized,
                "raw_value": raw_value,
                "shap_value": round(val, 4),
                "direction": "increases" if val > 0 else "decreases",
            }
        )
    return drivers


RETENTION_BRIEF_PROMPT = """You are writing a 2-3 sentence retention brief for a customer support agent about to call a customer flagged as churn risk.

Customer ID: {customer_id}
Predicted churn probability: {probability:.0%}

The model's actual top drivers for THIS SPECIFIC CUSTOMER (do not mention any other reason — only these, and only describe this customer's actual values, never generalize about what a higher or lower value "would" do):
{drivers_block}

Write a short, plain-language brief for the agent explaining why THIS customer is flagged, using ONLY the facts listed above, stated as facts about this customer (e.g. "their short 2-month tenure" not "longer tenure correlates with risk"). Do not invent, assume, or add any other factor. Do not mention SHAP, the model, or technical terms — write as if briefing a human agent."""


def generate_retention_brief(customer_id: str, probability: float, drivers: list) -> str:
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    lines = []
    for d in drivers:
        if d["raw_value"] is not None:
            lines.append(
                f"- {d['feature']} = {d['raw_value']} (this specific value {d['direction']} this customer's churn risk)"
            )
        else:
            lines.append(f"- {d['feature']} (this {d['direction']} this customer's churn risk)")
    drivers_block = "\n".join(lines)
    prompt = RETENTION_BRIEF_PROMPT.format(
        customer_id=customer_id or "unknown",
        probability=probability,
        drivers_block=drivers_block,
    )
    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


# Keywords for every feature NOT already named in the drivers list are
# checked against the generated text; a hit means the LLM cited a reason
# the model didn't actually use for this prediction.
_ALL_FEATURE_KEYWORDS = {
    "tenure_months": ["tenure", "months as a customer", "how long"],
    "monthly_charges": ["monthly charge", "monthly bill", "monthly cost"],
    "total_charges": ["total charge", "lifetime spend"],
    "num_support_tickets": ["support ticket"],
    "has_tech_support": ["tech support"],
    "has_online_security": ["online security"],
    "internet_service": ["internet service", "fiber", "dsl"],
    "payment_method": ["payment method", "electronic check", "mailed check", "bank transfer"],
    "paperless_billing": ["paperless"],
    "senior_citizen": ["senior citizen", "senior"],
    "partner": ["has a partner", "partner status"],
    "dependents": ["dependents"],
    "num_additional_services": ["additional service"],
    "avg_monthly_usage_gb": ["usage", "gb", "data usage"],
    "contract_type": ["contract", "month-to-month", "one year", "two year"],
}


def check_faithfulness(brief_text: str, drivers: list) -> dict:
    """Heuristic, keyword-based faithfulness check: flags the brief if it
    appears to cite a feature that wasn't in the model's actual top drivers
    for this prediction. Not NLP-perfect, but catches the obvious failure
    mode (the LLM inventing a plausible-sounding but unused reason)."""
    cited_base_features = set()
    for d in drivers:
        base = d["feature"].split(" = ")[0]
        cited_base_features.add(base)

    text_lower = brief_text.lower()
    flagged = []
    for feature, keywords in _ALL_FEATURE_KEYWORDS.items():
        if feature in cited_base_features:
            continue
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", text_lower):
                flagged.append({"feature": feature, "matched_keyword": kw})
                break

    return {"faithful": len(flagged) == 0, "flagged": flagged}