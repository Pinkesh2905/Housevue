"""
HouseVue Streamlit application.

Run locally with:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

st.set_page_config(
    page_title="HouseVue | Property Estimator",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f0f2f5;
}

section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e4e7ec;
}

section[data-testid="stSidebar"] .stExpander {
    border: 1px solid #e4e7ec !important;
    border-radius: 10px !important;
    box-shadow: none !important;
    margin-bottom: 10px !important;
    background: #f8fafc !important;
    overflow: hidden;
}

section[data-testid="stSidebar"] .stExpander summary,
section[data-testid="stSidebar"] .stExpander summary:hover,
section[data-testid="stSidebar"] .stExpander summary:focus {
    background: #f1f5f9 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: #1e293b !important;
    padding: 10px 14px !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] .stExpander summary span,
section[data-testid="stSidebar"] .stExpander summary p,
section[data-testid="stSidebar"] .stExpander summary:hover span,
section[data-testid="stSidebar"] .stExpander summary:hover p {
    color: #1e293b !important;
}

section[data-testid="stSidebar"] .stExpander summary svg {
    color: #64748b !important;
    fill: #64748b !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
    color: #111827 !important;
}

section[data-testid="stSidebar"] [data-testid="stNumberInput"] input,
section[data-testid="stSidebar"] [data-testid="stNumberInput"] > div {
    background: #ffffff !important;
    border-color: #d1d5db !important;
    color: #111827 !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stNumberInput"] button {
    background: #f3f4f6 !important;
    border-color: #d1d5db !important;
    color: #374151 !important;
    border-radius: 6px !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] > div > div > div {
    background: #dbeafe !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background: #1d4ed8 !important;
    border: 2px solid #ffffff !important;
    box-shadow: 0 0 0 2px #1d4ed8 !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] p {
    color: #1d4ed8 !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
}

section[data-testid="stSidebar"] label p {
    color: #374151 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

section[data-testid="stSidebar"] h2 {
    font-size: 1rem !important;
    color: #111827 !important;
    padding: 4px 0 12px 0;
    border-bottom: 1px solid #e4e7ec;
    margin-bottom: 14px !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] {
    background: transparent !important;
}

.card {
    background: #ffffff;
    padding: 22px 24px;
    border-radius: 14px;
    border: 1px solid #e4e7ec;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    margin-bottom: 16px;
    transition: box-shadow 0.2s ease;
}

.card:hover {
    box-shadow: 0 4px 16px rgba(0,0,0,0.08);
}

.card-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
}

.card-value {
    font-size: 2rem;
    font-weight: 700;
    color: #111827;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}

.card-sub {
    font-size: 0.8rem;
    color: #9ca3af;
    margin-top: 4px;
    font-family: 'DM Mono', monospace;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 2px solid #e4e7ec;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    height: 46px;
    background: transparent !important;
    border-radius: 0 !important;
    color: #6b7280;
    font-weight: 500;
    font-size: 0.9rem;
    padding: 0 20px;
}

.stTabs [aria-selected="true"] {
    color: #1d4ed8 !important;
    border-bottom: 2px solid #1d4ed8 !important;
    font-weight: 600;
}

.stButton > button {
    background: #1d4ed8;
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.9rem;
    height: 46px;
    transition: background 0.15s ease, box-shadow 0.15s ease;
}

.stButton > button:hover {
    background: #1e40af !important;
    box-shadow: 0 4px 14px rgba(29,78,216,0.25);
}

h1 {
    font-weight: 800 !important;
    color: #0f172a !important;
    letter-spacing: -0.03em !important;
}

h2, h3 {
    font-weight: 700 !important;
    color: #1e293b !important;
}

h4 {
    font-weight: 600 !important;
    color: #374151 !important;
}

hr {
    margin: 1.75rem 0 !important;
    border-color: #e4e7ec !important;
}

.conf-bar-bg {
    background: #e5e7eb;
    border-radius: 999px;
    height: 8px;
    width: 100%;
    margin-top: 8px;
}

.conf-bar-fill {
    height: 8px;
    border-radius: 999px;
    transition: width 0.4s ease;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model...")
def load_model_package(path: Path = MODEL_PATH):
    return joblib.load(path)


CURRENCIES = {
    "INR (Rs)": {"rate": 83.20, "sym": "Rs "},
    "USD ($)": {"rate": 1.00, "sym": "$"},
    "EUR (EUR)": {"rate": 0.92, "sym": "EUR "},
    "GBP (GBP)": {"rate": 0.79, "sym": "GBP "},
    "AED (AED)": {"rate": 3.67, "sym": "AED "},
}

INDIA_LOCATIONS = [
    "Ahmedabad", "Bangalore", "Bhopal", "Chandigarh", "Chennai",
    "Coimbatore", "Delhi", "Faridabad", "Ghaziabad", "Gurugram",
    "Hyderabad", "Indore", "Jaipur", "Kanpur", "Kochi",
    "Kolkata", "Lucknow", "Ludhiana", "Mumbai", "Mysuru",
    "Nagpur", "Nashik", "Navi Mumbai", "Noida", "Patna",
    "Pune", "Rajkot", "Surat", "Thane", "Vadodara",
    "Varanasi", "Visakhapatnam",
]


def fmt(value: float, sym: str) -> str:
    return f"{sym}{value:,.0f}"


def confidence_color(conf: float) -> str:
    if conf >= 80:
        return "#16a34a"
    if conf >= 60:
        return "#d97706"
    return "#dc2626"


def compute_sensitivity(model, base_df: pd.DataFrame, sym: str, fx: float) -> list[dict]:
    base_usd = float(model.predict(base_df)[0])
    scenarios = [
        ("+ 500 sq ft", "area", 500),
        ("+ 1 bedroom", "bedrooms", 1),
        ("+ 1 bathroom", "bathrooms", 1),
        ("+ 1 floor", "floors", 1),
        ("Condition +1", "condition", 1),
        ("Age -10 yrs", "yr_built", 10),
    ]
    rows = []
    for label, column, delta in scenarios:
        tmp = base_df.copy()
        if column in tmp.columns:
            tmp[column] = tmp[column].astype(float) + delta
            diff = (float(model.predict(tmp)[0]) - base_usd) * fx
            rows.append(
                {
                    "Change": label,
                    "Impact": fmt(abs(diff), sym),
                    "Direction": "Up" if diff >= 0 else "Down",
                    "_diff": diff,
                }
            )
    return rows


def analyze_residuals(actuals: np.ndarray, preds: np.ndarray) -> tuple[str, str]:
    residuals = actuals - preds
    high_value_mask = actuals > np.percentile(actuals, 80)
    high_value_error = float(np.mean(actuals[high_value_mask] - preds[high_value_mask]))
    bias = "Systematically Underpricing" if high_value_error > 0 else "Systematically Overpricing"
    heteroscedastic = (
        "Variance increases at higher price tiers. Luxury-property estimates carry larger uncertainty."
        if np.std(residuals) > np.mean(actuals) * 0.2
        else "Error variance is relatively stable across price tiers."
    )
    return bias, heteroscedastic


def render_sidebar(locations: list[str]):
    st.sidebar.markdown("## Configuration")

    all_locations = sorted(set(locations) | set(INDIA_LOCATIONS))
    currency_keys = list(CURRENCIES.keys())
    default_loc_idx = all_locations.index("Ahmedabad") if "Ahmedabad" in all_locations else 0

    with st.sidebar.expander("Location and Currency", expanded=True):
        location = st.selectbox(
            "Property Location",
            all_locations,
            index=default_loc_idx,
            help="Neighbourhood or city of the property.",
        )
        fx_choice = st.selectbox(
            "Display Currency",
            currency_keys,
            index=0,
            help="All values will be converted to this currency.",
        )

    with st.sidebar.expander("Property Details", expanded=True):
        sqft = st.slider("Total Area (sq ft)", 300, 12_000, 2_000, 50, help="Total finished living area.")
        bedrooms = st.number_input("Bedrooms", 1, 15, 3, step=1)
        bathrooms = st.number_input("Bathrooms", 1, 10, 2, step=1)
        floors = st.number_input("Floors", 1.0, 5.0, 1.0, step=0.5)

    with st.sidebar.expander("Condition and Year", expanded=True):
        condition = st.select_slider(
            "Overall Condition",
            options=[1, 2, 3, 4, 5],
            value=3,
            format_func=lambda value: {1: "Poor", 2: "Fair", 3: "Average", 4: "Good", 5: "Excellent"}[value],
        )
        year_built = st.number_input("Year Built", 1800, 2024, 2000, step=1)

    st.sidebar.markdown("---")
    calculate = st.sidebar.button("Calculate Valuation", use_container_width=True, type="primary")

    if calculate:
        inputs_df = pd.DataFrame(
            {
                "area": [float(sqft)],
                "bedrooms": [float(bedrooms)],
                "bathrooms": [float(bathrooms)],
                "floors": [float(floors)],
                "condition": [float(condition)],
                "yr_built": [float(year_built)],
                "location": [location],
            }
        )
        return inputs_df, fx_choice

    return None, fx_choice


def tab_valuation(model, inputs_df, fx_choice: str, mae: float, importances: dict):
    fx = CURRENCIES[fx_choice]["rate"]
    sym = CURRENCIES[fx_choice]["sym"]

    if inputs_df is not None:
        with st.spinner("Analysing market data..."):
            st.session_state["pred_inputs"] = inputs_df.copy()
            st.session_state["pred_usd"] = float(model.predict(inputs_df)[0])
        st.toast("Valuation updated", icon=":material/home:")

    if "pred_usd" not in st.session_state:
        st.markdown(
            """
        <div style="background:#fff;padding:48px 32px;border-radius:16px;
                    border:1.5px dashed #cbd5e1;text-align:center;color:#94a3b8;margin-top:24px;">
            <div style="font-size:2.5rem;margin-bottom:12px;">H</div>
            <h3 style="color:#64748b !important;font-weight:600 !important;">
                Ready to estimate?</h3>
            <p style="margin:0;font-size:0.95rem;">
                Fill in the property details on the left and click
                <strong>Calculate Valuation</strong>.</p>
        </div>
        """,
            unsafe_allow_html=True,
        )
        return

    pred_usd = st.session_state["pred_usd"]
    df_target = st.session_state["pred_inputs"]

    final_val = pred_usd * fx
    mae_conv = mae * fx
    confidence = max(0.0, min(100.0, 100 - (mae / pred_usd) * 100))
    conf_color = confidence_color(confidence)

    st.markdown("### Valuation Summary")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">Estimated Market Value</div>
            <div class="card-value">{fmt(final_val, sym)}</div>
            <div class="card-sub">Point estimate</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">Model Confidence</div>
            <div class="card-value" style="color:{conf_color}">{confidence:.1f}%</div>
            <div class="conf-bar-bg">
              <div class="conf-bar-fill"
                   style="width:{confidence:.0f}%;background:{conf_color};"></div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with c3:
        low, high = final_val - mae_conv, final_val + mae_conv
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">+/-1 MAE Range</div>
            <div class="card-value" style="font-size:1.35rem;">{fmt(low, sym)} to {fmt(high, sym)}</div>
            <div class="card-sub">Expected error band</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    col_chart, col_sens = st.columns([1.5, 1])

    with col_chart:
        st.markdown("#### What drives the price?")
        if importances:
            imp_df = (
                pd.DataFrame({"Feature": list(importances.keys()), "Importance": list(importances.values())})
                .sort_values("Importance")
            )
            fig, ax = plt.subplots(figsize=(6, 3.5))
            colors = ["#bfdbfe" if value < 0.6 else "#2563eb" for value in imp_df["Importance"]]
            ax.barh(imp_df["Feature"], imp_df["Importance"], color=colors, height=0.6)
            ax.set_xlim(0, 1.05)
            ax.set_xlabel("Relative Importance", fontsize=9, color="#6b7280")
            ax.tick_params(axis="both", labelsize=9, colors="#374151")
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.spines["left"].set_color("#e5e7eb")
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
            fig.patch.set_facecolor("none")
            ax.set_facecolor("none")
            st.pyplot(fig, use_container_width=True)
            st.caption("Relative feature weights from the trained model.")
        else:
            st.info("Feature importances are not available for this model type.")

    with col_sens:
        st.markdown("#### Price Sensitivity")
        for row in compute_sensitivity(model, df_target, sym, fx):
            direction_color = "#16a34a" if row["_diff"] >= 0 else "#dc2626"
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:6px 0;border-bottom:1px solid #f1f5f9;font-size:0.85rem;'>"
                f"<span style='color:#374151'>{row['Change']}</span>"
                f"<span style='color:{direction_color};font-weight:600;font-family:DM Mono,monospace'>"
                f"{row['Direction']} {row['Impact']}</span></div>",
                unsafe_allow_html=True,
            )

    with st.expander("Input Summary", expanded=False):
        st.dataframe(df_target, use_container_width=True, hide_index=True)


def tab_insights(model_name: str, r2: float, mae: float, comparisons: dict, actuals: np.ndarray, preds: np.ndarray):
    st.markdown("### Model Performance")

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">Active Model</div>
            <div style="font-size:1rem;font-weight:700;color:#1e293b;margin-top:6px">{model_name}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">Test R2</div>
            <div class="card-value">{r2:.4f}</div>
            <div class="card-sub">Explained variance (1.0 = perfect)</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">Mean Absolute Error</div>
            <div class="card-value">${mae:,.0f}</div>
            <div class="card-sub">Average prediction error (USD)</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### Model Comparison")
    if comparisons:
        comp_df = pd.DataFrame(comparisons).T.reset_index().rename(columns={"index": "Model"})
        comp_df = comp_df.rename(columns={"CV RÂ²": "CV R2", "Test RÂ²": "Test R2"})
        for column in ["CV R2", "Test R2"]:
            if column in comp_df.columns:
                comp_df[column] = comp_df[column].apply(lambda value: f"{float(value):.4f}")
        if "MAE" in comp_df.columns:
            comp_df["MAE"] = comp_df["MAE"].apply(lambda value: f"${float(value):,.0f}")
        st.dataframe(comp_df.set_index("Model"), use_container_width=True)
    else:
        st.info("Comparison data is not available.")

    st.markdown("---")
    st.markdown("#### Error Analysis")

    rc1, rc2 = st.columns(2)
    with rc1:
        fig1, ax1 = plt.subplots(figsize=(5.5, 4))
        ax1.scatter(actuals, preds, alpha=0.25, color="#3b82f6", s=12, linewidths=0)
        limits = [min(actuals.min(), preds.min()), max(actuals.max(), preds.max())]
        ax1.plot(limits, limits, "r--", linewidth=1.5, label="Perfect fit")
        ax1.set_xlabel("Actual Price ($)", fontsize=9, color="#6b7280")
        ax1.set_ylabel("Predicted Price ($)", fontsize=9, color="#6b7280")
        ax1.set_title("Predicted vs Actual", fontsize=10, fontweight="bold")
        ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x / 1e3:.0f}k"))
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x / 1e3:.0f}k"))
        ax1.tick_params(labelsize=8, colors="#6b7280")
        ax1.spines[["top", "right"]].set_visible(False)
        fig1.patch.set_facecolor("none")
        ax1.set_facecolor("none")
        st.pyplot(fig1, use_container_width=True)

    with rc2:
        residuals = actuals - preds
        fig2, ax2 = plt.subplots(figsize=(5.5, 4))
        ax2.hist(residuals, bins=60, color="#6366f1", edgecolor="none", alpha=0.85)
        ax2.axvline(0, color="#ef4444", linestyle="--", linewidth=1.5)
        ax2.set_xlabel("Residual ($)", fontsize=9, color="#6b7280")
        ax2.set_ylabel("Count", fontsize=9, color="#6b7280")
        ax2.set_title("Residual Distribution", fontsize=10, fontweight="bold")
        ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x / 1e3:.0f}k"))
        ax2.tick_params(labelsize=8, colors="#6b7280")
        ax2.spines[["top", "right"]].set_visible(False)
        fig2.patch.set_facecolor("none")
        ax2.set_facecolor("none")
        st.pyplot(fig2, use_container_width=True)

    bias, variance_note = analyze_residuals(actuals, preds)
    variance_is_stable = variance_note.startswith("Error variance is relatively stable")

    bias_color = "#92400e"
    bias_bg = "#fffbeb"
    bias_border = "#f59e0b"
    variance_color = "#166534" if variance_is_stable else "#9a3412"
    variance_bg = "#f0fdf4" if variance_is_stable else "#fff7ed"
    variance_border = "#22c55e" if variance_is_stable else "#f97316"
    variance_icon = "OK" if variance_is_stable else "!"

    st.markdown("#### Diagnostics")
    st.markdown(
        f"""
    <div style="display:flex;flex-direction:column;gap:10px;margin-top:8px">
        <div style="display:flex;align-items:flex-start;gap:14px;padding:16px 20px;
                    background:{bias_bg};border-radius:10px;border-left:3px solid {bias_border};">
            <span style="font-size:1.1rem;margin-top:1px">!</span>
            <div>
                <div style="font-size:0.75rem;font-weight:700;color:{bias_color};
                            text-transform:uppercase;letter-spacing:0.07em;margin-bottom:3px">
                    Bias at Tail
                </div>
                <div style="font-size:0.88rem;color:#374151;line-height:1.5">
                    Model is <strong>{bias}</strong> for high-value properties (top 20th percentile).
                </div>
            </div>
        </div>
        <div style="display:flex;align-items:flex-start;gap:14px;padding:16px 20px;
                    background:{variance_bg};border-radius:10px;border-left:3px solid {variance_border};">
            <span style="font-size:1.1rem;margin-top:1px">{variance_icon}</span>
            <div>
                <div style="font-size:0.75rem;font-weight:700;color:{variance_color};
                            text-transform:uppercase;letter-spacing:0.07em;margin-bottom:3px">
                    Variance
                </div>
                <div style="font-size:0.88rem;color:#374151;line-height:1.5">{variance_note}</div>
            </div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def tab_market(pkg: dict):
    st.markdown("### Market Data Overview")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">Dataset Source</div>
            <div style="font-size:1rem;font-weight:600;color:#1e293b;margin-top:6px">
                {pkg.get('dataset_source', '-')}
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with col_b:
        locations = pkg.get("locations", [])
        st.markdown(
            f"""
        <div class="card">
            <div class="card-label">Unique Locations</div>
            <div class="card-value">{len(locations)}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### Pipeline Architecture")

    pipeline_steps = [
        ("1", "Imputation", "#eff6ff", "#1d4ed8", "Median strategy for numeric features; most-frequent for categorical."),
        ("2", "Scaling", "#f0fdf4", "#15803d", "StandardScaler normalises numeric inputs to zero-mean unit variance."),
        ("3", "Encoding", "#fdf4ff", "#7e22ce", "OneHotEncoder expands categoricals; unknown values handled gracefully."),
        ("4", "Model Selection", "#fff7ed", "#c2410c", "Benchmarks Ridge, Random Forest, Gradient Boosting, and HistGB by test R2."),
        ("5", "Tuning", "#fefce8", "#a16207", "RandomizedSearchCV (12 iterations, 3-fold CV) on the winning architecture."),
        ("6", "Leakage Guard", "#f0f9ff", "#0369a1", "All transforms are fitted exclusively on the training split."),
    ]

    steps_html = ""
    for icon, title, bg, accent, detail in pipeline_steps:
        steps_html += f"""
        <div style="display:flex;align-items:flex-start;gap:14px;padding:14px 18px;
                    background:{bg};border-radius:10px;margin-bottom:8px;
                    border-left:3px solid {accent};">
            <span style="font-size:1.2rem;line-height:1.4">{icon}</span>
            <div>
                <div style="font-size:0.78rem;font-weight:700;color:{accent};
                            text-transform:uppercase;letter-spacing:0.07em;margin-bottom:2px">
                    {title}
                </div>
                <div style="font-size:0.88rem;color:#374151;line-height:1.5">{detail}</div>
            </div>
        </div>"""

    st.markdown(f'<div style="margin-top:8px">{steps_html}</div>', unsafe_allow_html=True)

    sample = pkg.get("sample_data")
    if sample is not None and not sample.empty:
        st.markdown("---")
        st.markdown("#### Sample Property Records (first 100)")
        st.dataframe(sample, height=280, use_container_width=True)


def main():
    if not MODEL_PATH.exists():
        st.info("First-run setup: training the model on startup. This can take a couple of minutes.")
        progress = st.progress(0, text="Training models...")
        try:
            import train_model as training_module

            training_module.build_models()
            progress.progress(100, text="Done")
            progress.empty()
            st.cache_resource.clear()
            st.rerun()
        except Exception as exc:
            st.error(f"Auto-training failed: {exc}")
            st.stop()

    try:
        pkg = load_model_package(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    inputs_df, fx_choice = render_sidebar(pkg.get("locations", []))

    st.markdown(
        "<h1 style='margin-bottom:2px'>HouseVue</h1>"
        "<p style='color:#64748b;font-size:1rem;margin-top:0'>"
        "ML-powered property valuation for real estate professionals.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    tab_valuation_ui, tab_insights_ui, tab_market_ui = st.tabs(
        ["Valuation Estimate", "Model Insights", "Market Overview"]
    )

    with tab_valuation_ui:
        tab_valuation(
            pkg["model_pipeline"],
            inputs_df,
            fx_choice,
            pkg["mae_score"],
            pkg["feature_importances"],
        )
    with tab_insights_ui:
        tab_insights(
            pkg["model_name"],
            pkg["r2_score"],
            pkg["mae_score"],
            pkg["model_comparisons"],
            pkg["test_actuals"],
            pkg["test_predictions"],
        )
    with tab_market_ui:
        tab_market(pkg)

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center;color:#94a3b8;font-size:0.8rem;padding:12px 0'>"
        "HouseVue</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
