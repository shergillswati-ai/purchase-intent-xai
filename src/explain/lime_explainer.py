"""LIME explanations (PRD 4.6): a second opinion next to SHAP.

LIME explains ONE prediction by creating many small variations of that session, asking the
model about each, and fitting a simple linear model around it. Its weights say "locally, this
feature raised or lowered the buy probability". It is slower and a little random, so we also
measure how stable it is and how much it agrees with SHAP.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.explain.shap_explainer import Bundle, group_shap  # noqa: F401  (re-exported for users)

CLASS_NAMES = ["no purchase", "purchase"]


def make_lime_explainer(bundle: Bundle, background: pd.DataFrame, seed: int = 42):
    """LIME explainer on the model's own numeric matrix (one-hot columns are categorical)."""
    from lime.lime_tabular import LimeTabularExplainer

    binary = [
        i
        for i, name in enumerate(bundle.feature_names)
        if set(np.unique(background[name])) <= {0.0, 1.0}
    ]
    return LimeTabularExplainer(
        training_data=background.to_numpy(),
        feature_names=bundle.feature_names,
        class_names=CLASS_NAMES,
        categorical_features=binary,
        categorical_names={i: ["no", "yes"] for i in binary},
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )


def lime_weights(
    explainer,
    bundle: Bundle,
    x_row: np.ndarray,
    num_features: int = 12,
    num_samples: int = 2000,
    seed: int | None = None,
) -> pd.DataFrame:
    """LIME weights for one transformed row, grouped to the original features.

    Positive weight = pushed the buy probability up, negative = pushed it down.
    """
    if seed is not None:
        np.random.seed(seed)
    explanation = explainer.explain_instance(
        x_row,
        bundle.model.predict_proba,
        labels=(1,),
        num_features=num_features,
        num_samples=num_samples,
    )
    pairs = explanation.as_map()[1]
    frame = pd.DataFrame(
        {
            "feature": [bundle.group_of[bundle.feature_names[i]] for i, _ in pairs],
            "weight": [w for _, w in pairs],
        }
    )
    return (
        frame.groupby("feature", as_index=False)["weight"]
        .sum()
        .sort_values("weight", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )


def top_overlap(a: pd.Series, b: pd.Series, k: int = 3) -> float:
    """Share of a's top-k features (by absolute size) that are also in b's top-k."""
    top_a = set(a.abs().sort_values(ascending=False).index[:k])
    top_b = set(b.abs().sort_values(ascending=False).index[:k])
    return len(top_a & top_b) / k


def agreement_with_shap(
    explainer,
    bundle: Bundle,
    X_t: pd.DataFrame,
    shap_grouped: pd.DataFrame,
    rows: list[int],
    k: int = 3,
    num_samples: int = 2000,
) -> dict[str, float]:
    """How often LIME's top-k features match SHAP's top-k, and how stable LIME is itself."""
    with_shap, with_lime = [], []
    for row in rows:
        x = X_t.iloc[row].to_numpy()
        first = lime_weights(explainer, bundle, x, num_samples=num_samples, seed=1)
        second = lime_weights(explainer, bundle, x, num_samples=num_samples, seed=2)
        s = shap_grouped.iloc[row]
        with_shap.append(top_overlap(s, first.set_index("feature")["weight"], k))
        with_lime.append(
            top_overlap(
                first.set_index("feature")["weight"], second.set_index("feature")["weight"], k
            )
        )
    return {
        "k": float(k),
        "sessions": float(len(rows)),
        "shap_lime_top_k_overlap": float(np.mean(with_shap)),
        "lime_repeat_top_k_overlap": float(np.mean(with_lime)),
    }
