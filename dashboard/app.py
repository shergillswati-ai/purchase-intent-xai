"""Streamlit dashboard for the purchase-intent project (PRD 4.8).

Run it with:  streamlit run dashboard/app.py

Six tabs: overview, live scoring, funnel and cohorts, model comparison, explainability,
metrics. The dashboard never trains anything: it loads the saved model once (cached) and
reads the files in `models/` and `docs/`.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` puts only dashboard/ on the path
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from dashboard import charts, data
from src.api.service import Scorer
from src.config.settings import get_settings
from src.data.loader import load_sessions

settings = get_settings()
MODELS = settings.models_dir
IMAGES = ROOT / "docs" / "images"
BUSINESS = settings.business.model_dump()

st.set_page_config(page_title="Purchase Intent", page_icon="🛒", layout="wide")


# ---- cached loaders (nothing is recomputed on every click) ---------------------------------
def show_chart(fig, **kwargs) -> None:
    """Draw a Plotly chart with its own colours (theme=None) so it looks the same in any mode."""
    st.plotly_chart(fig, theme=None, **kwargs)


@st.cache_data(show_spinner=False)
def get_sessions():
    return load_sessions()


@st.cache_resource(show_spinner="Loading the deployed model ...")
def get_scorer() -> Scorer:
    return Scorer.load()


def try_scorer() -> tuple[Scorer | None, str]:
    """The scorer, or (None, reason) when the model file cannot be used on this machine."""
    try:
        return get_scorer(), ""
    except (FileNotFoundError, ImportError) as exc:
        return None, str(exc)


df = get_sessions()
scorer, scorer_problem = try_scorer()
info = scorer.info() if scorer else {}
deployed_variant = settings.deployment.variant

# ---- sidebar -------------------------------------------------------------------------------
with st.sidebar:
    st.header("Purchase intent")
    st.caption("Predicts which shopping sessions end in a purchase, and explains why.")
    if scorer:
        st.metric("Deployed model", info["model"])
        st.write(f"Variant: `{info['variant']}`")
        st.write(f"Decision threshold: `{info['threshold']:.2f}`")
        if info["cv_pr_auc"] is not None:
            st.write(f"Cross-validated PR-AUC: `{info['cv_pr_auc']:.3f}`")
    else:
        st.warning("The deployed model cannot be loaded here.")
        st.caption(scorer_problem)
    st.divider()
    st.caption("Data: 12,000 sessions. Everything shown is read from saved files, never retrained.")

st.title("E-commerce purchase intent")

tab_overview, tab_live, tab_funnel, tab_models, tab_xai, tab_metrics = st.tabs(
    [
        "Overview",
        "Live scoring",
        "Funnel and cohorts",
        "Model comparison",
        "Explainability",
        "Metrics",
    ]
)

# ============================================================================================
# 1. Overview
# ============================================================================================
with tab_overview:
    stats = data.overview_stats(df, settings.target)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions", f"{stats['sessions']:,}")
    c2.metric("Buyers", f"{stats['buyers']:,}")
    c3.metric("Conversion rate", f"{stats['conversion_rate']:.1%}")
    c4.metric("Returning visitors", f"{stats['returning_share']:.0%}")

    left, right = st.columns([3, 2])
    with left:
        months = data.cohort_table(df, settings.target, "Month", min_sessions=1)
        show_chart(charts.monthly_chart(months))
    with right:
        st.subheader("Why accuracy is a trap")
        st.write(
            "Predicting 'no purchase' for every session is "
            f"**{stats['no_purchase_accuracy']:.1%}** accurate and finds **no** buyers. "
            "So the models are judged by PR-AUC and recall."
        )
        fact = data.pagevalues_fact(df, settings.target)
        st.subheader("The PageValues finding")
        st.write(
            f"{fact['zero_sessions']:,} sessions ({fact['share_of_all']:.0%}) have "
            f"`PageValues = 0`, and **{fact['zero_buyers']}** of them bought. PageValues is only "
            "known late in a visit, so the deployed model does not use it (see Model comparison)."
        )

# ============================================================================================
# 2. Live scoring
# ============================================================================================
MONTHS = data.MONTH_ORDER
VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]


def apply_preset(name: str) -> None:
    for key, value in data.PRESETS[name].items():
        st.session_state[f"f_{key}"] = value


for _key, _value in data.PRESETS["Window shopper"].items():
    st.session_state.setdefault(f"f_{_key}", _value)

with tab_live:
    st.subheader("Score one session")
    if scorer is None:
        st.error(f"The deployed model cannot be loaded on this machine: {scorer_problem}")
    else:
        st.write("Start from an example, change anything, then press **Score this session**.")
        cols = st.columns(len(data.PRESETS))
        for col, name in zip(cols, data.PRESETS, strict=True):
            col.button(name, on_click=apply_preset, args=(name,), key=f"preset_{name}")

        with st.form("score_form"):
            a, b, c = st.columns(3)
            with a:
                st.number_input("Product pages viewed", 0, 1000, step=1, key="f_ProductRelated")
                st.number_input(
                    "Seconds on product pages",
                    0.0,
                    100000.0,
                    step=10.0,
                    key="f_ProductRelated_Duration",
                )
                st.number_input("Admin pages viewed", 0, 1000, step=1, key="f_Administrative")
                st.number_input(
                    "Seconds on admin pages",
                    0.0,
                    100000.0,
                    step=10.0,
                    key="f_Administrative_Duration",
                )
                st.number_input("Info pages viewed", 0, 1000, step=1, key="f_Informational")
                st.number_input(
                    "Seconds on info pages",
                    0.0,
                    100000.0,
                    step=10.0,
                    key="f_Informational_Duration",
                )
            with b:
                st.slider(
                    "Bounce rate (typical 0 to 0.2)", 0.0, 0.2, step=0.001, key="f_BounceRates"
                )
                st.slider("Exit rate (typical 0 to 0.2)", 0.0, 0.2, step=0.001, key="f_ExitRates")
                st.slider("Closeness to a special day", 0.0, 1.0, step=0.2, key="f_SpecialDay")
                st.selectbox("Month", MONTHS, key="f_Month")
                st.selectbox("Visitor type", VISITORS, key="f_VisitorType")
                st.checkbox("Weekend", key="f_Weekend")
            with c:
                st.selectbox("Operating system ID", list(range(1, 9)), key="f_OperatingSystems")
                st.selectbox("Browser ID", list(range(1, 14)), key="f_Browser")
                st.selectbox("Region ID", list(range(1, 10)), key="f_Region")
                st.selectbox("Traffic type ID", list(range(1, 21)), key="f_TrafficType")
                top_k = st.slider("How many reasons to show", 3, 12, 8)
            submitted = st.form_submit_button("Score this session")

        if submitted:
            record = {name: st.session_state[f"f_{name}"] for name in data.FIELD_NAMES}
            try:
                st.session_state["last_result"] = data.score_form(scorer, record, top_k)
            except ValueError as exc:
                st.session_state.pop("last_result", None)
                st.error(f"Please check the values: {exc}")

        result = st.session_state.get("last_result")
        if result:
            g, t = st.columns([2, 3])
            with g:
                show_chart(charts.gauge_chart(result["purchase_probability"], result["threshold"]))
            with t:
                st.metric("Purchase probability", f"{result['purchase_probability']:.2%}")
                st.write(f"Threshold: **{result['threshold']:.2f}** (chosen from business profit)")
                if result["flagged"]:
                    st.success(result["decision"])
                else:
                    st.info(result["decision"])
            reasons = data.reasons_frame(result["reasons"])
            show_chart(charts.reasons_chart(reasons, scorer.explanation_unit))
            st.dataframe(reasons, hide_index=True)
            st.caption(
                f"Push on the score is in {scorer.explanation_unit}. For a probability, 0.05 means "
                "5 percentage points. Reasons are SHAP values of the deployed model."
            )

# ============================================================================================
# 3. Funnel and cohorts
# ============================================================================================
with tab_funnel:
    stages = data.funnel_stages(df, settings.target)
    left, right = st.columns(2)
    with left:
        show_chart(charts.funnel_chart(stages))
        hidden = data.buyers_without_product_pages(df, settings.target)
        if hidden:
            st.caption(f"{hidden} buyers never viewed a product page and are not in the last bar.")
    with right:
        show_chart(charts.depth_chart(data.depth_bands(df, settings.target)))

    st.subheader("Cohorts")
    label = st.selectbox("Split the sessions by", list(data.COHORTS))
    column = data.COHORTS[label]
    min_sessions = st.slider("Hide groups with fewer sessions than", 1, 500, 30)
    cohort = data.cohort_table(df, settings.target, column, min_sessions)
    if cohort.empty:
        st.info("No group has that many sessions. Lower the limit.")
    else:
        show_chart(charts.cohort_chart(cohort, column, label))
        shown = cohort.rename(columns={column: label}).assign(
            conversion_rate=lambda t: (t["conversion_rate"] * 100).round(1)
        )
        st.dataframe(shown.rename(columns={"conversion_rate": "conversion %"}), hide_index=True)

# ============================================================================================
# 4. Model comparison
# ============================================================================================
with tab_models:
    table, skipped = data.comparison_table(MODELS)
    if table.empty:
        st.warning("No comparison table yet. Run `python -m src.models.train`.")
    else:
        show_chart(charts.comparison_chart(table))
        st.dataframe(table.round(3), hide_index=True)
        if skipped:
            st.caption(
                f"Not trained on this machine: {', '.join(skipped)} (a Windows security policy "
                "blocked the library). The code skips a blocked model and carries on."
            )
        best = table.iloc[0]
        st.write(
            f"**Reading it:** without PageValues the best model scores "
            f"{best['Without PageValues']:.3f}; the top models are within one fold-to-fold spread "
            f"(about {best['Spread (without)']:.3f}) of each other, so the choice is about speed "
            "and explainability. Allowing PageValues lifts every model a lot, but that column is "
            "only known late in a visit, so the honest early-session model is the default."
        )

# ============================================================================================
# 5. Explainability
# ============================================================================================
with tab_xai:
    importance = data.load_importance(MODELS)
    summary = data.read_json(MODELS / "xai_summary.json")
    if importance is None or summary is None:
        st.warning("No explanations yet. Run `python -m src.explain.run`.")
    else:
        left, right = st.columns([3, 2])
        with left:
            show_chart(charts.importance_chart(importance))
        with right:
            st.subheader("What the top features do")
            directions = pd.DataFrame(summary["top_features"])[["feature", "direction"]]
            top = importance.head(6).merge(directions, on="feature", how="left")
            top["share %"] = (top["share"] * 100).round(1)
            st.dataframe(
                top[["feature", "share %", "direction"]],
                hide_index=True,
                column_config={"direction": st.column_config.TextColumn(width="large")},
            )
            lime = summary.get("lime", {})
            if lime:
                st.write(
                    f"LIME and SHAP agree on the top {int(lime['k'])} features "
                    f"**{lime['shap_lime_top_k_overlap']:.0%}** of the time. LIME repeated with "
                    "another random seed agrees with itself "
                    f"{lime['lime_repeat_top_k_overlap']:.0%}. "
                    "Two explainers rarely agree perfectly, which is why both are shown."
                )
        st.subheader("Example sessions")
        pictures = [
            ("24_shap_local_buyer.png", "A buyer"),
            ("25_shap_local_nonbuyer.png", "A non-buyer"),
            ("26_shap_local_borderline.png", "A borderline session"),
        ]
        cols = st.columns(3)
        for col, (file, caption) in zip(cols, pictures, strict=True):
            if (IMAGES / file).exists():
                col.image(str(IMAGES / file), caption=caption)
    card = ROOT / "docs" / "model_card.md"
    if card.exists():
        with st.expander("Model card"):
            st.markdown(card.read_text(encoding="utf-8"))

# ============================================================================================
# 6. Metrics
# ============================================================================================
with tab_metrics:
    variants = data.available_variants(MODELS)
    if not variants:
        st.warning("No reports yet. Run `python -m src.models.train`.")
    else:
        default = variants.index(deployed_variant) if deployed_variant in variants else 0
        variant = st.selectbox("Model variant", variants, index=default)
        report = data.load_report(MODELS, variant)
        held = report["holdout_at_threshold"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PR-AUC (test)", f"{held['pr_auc']:.3f}")
        m2.metric("Recall (test)", f"{held['recall']:.1%}")
        m3.metric("Precision (test)", f"{held['precision']:.1%}")
        m4.metric("Profit per 1,000 sessions", f"{report['holdout_profit_per_1000']:.0f}")
        st.caption(
            f"{report['model']} at threshold {report['threshold']:.2f}. Cross-validated PR-AUC "
            f"{report['cv']['pr_auc_mean']:.3f} +/- {report['cv']['pr_auc_std']:.3f}. "
            f"Accuracy ({held['accuracy']:.1%}) is shown on purpose last: it was never used to "
            "choose anything."
        )
        left, right = st.columns(2)
        with left:
            show_chart(charts.confusion_chart(held["confusion_matrix"]))
        with right:
            curve = data.profit_table(MODELS, variant, report["business"])
            if not curve.empty:
                show_chart(charts.profit_chart(curve, report["threshold"]))
        biz = report["business"]
        st.write(
            f"Profit = buyers reached x {biz['value_per_buyer']:.0f} - sessions flagged x "
            f"{biz['cost_per_contact']:.0f}. Change these in `src/config/config.yaml` and retrain."
        )
