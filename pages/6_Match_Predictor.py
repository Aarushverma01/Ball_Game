"""
Match Outcome Predictor Page
Uses Logistic Regression trained on pre-match rolling form, home/away points per match,
and goal-scoring rates to estimate Home Win / Draw / Away Win probabilities.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.db import DEFAULT_DB_PATH, get_connection
from src.models import predict_match, train_predictor

st.set_page_config(page_title="Match Predictor | PL Analytics", page_icon="🔮", layout="wide")

# ── Shared CSS ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .prob-card {
        border-radius: 10px; padding: 18px 10px; text-align: center; margin: 4px 0;
    }
    .disclaimer-box {
        background: #fff3cd; border: 1px solid #ffc107; border-radius: 8px;
        padding: 12px 16px; font-size: 13px; color: #664d03;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔮 Premier League Match Outcome Predictor")
st.markdown(
    "Machine-learning predictions based on **pre-match** data only — rolling form, home/away records, "
    "and scoring rates. No future information is used."
)

if not DEFAULT_DB_PATH.exists():
    st.error("Database not found! Please initialize the database on the Home page first.")
    st.stop()

# ── Load teams ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_teams():
    conn = get_connection()
    try:
        return pd.read_sql_query(
            "SELECT team_id, name, short_name FROM teams ORDER BY name", conn
        )
    finally:
        conn.close()

teams_df = load_teams()
if teams_df.empty:
    st.warning("No teams found in database.")
    st.stop()

team_map = dict(zip(teams_df["name"], teams_df["team_id"]))
team_names = list(team_map.keys())

# ── Team Selection ────────────────────────────────────────────────────────────
st.subheader("Select Fixture")
c1, c_vs, c2 = st.columns([5, 1, 5])
with c1:
    home_name = st.selectbox("🏠 Home Team", team_names, index=0)
with c_vs:
    st.markdown("<div style='text-align:center; font-size:24px; padding-top:28px;'>vs</div>", unsafe_allow_html=True)
with c2:
    away_opts = [t for t in team_names if t != home_name]
    away_name = st.selectbox("✈️ Away Team", away_opts, index=min(13, len(away_opts) - 1))

home_id = team_map[home_name]
away_id = team_map[away_name]

# ── Retrain button ────────────────────────────────────────────────────────────
col_btn, col_meta = st.columns([2, 5])
with col_btn:
    if st.button("🔁 Retrain Predictor", use_container_width=True):
        with st.spinner("Training model on current match data..."):
            train_res = train_predictor()
            if "error" in train_res:
                st.error(train_res["error"])
            else:
                st.success(
                    f"Model retrained! Accuracy: **{train_res['accuracy']:.1%}** vs "
                    f"baseline: **{train_res['baseline_accuracy']:.1%}** "
                    f"(train={train_res['n_train']}, test={train_res['n_test']})"
                )
                if train_res.get("small_data_note"):
                    st.warning(train_res["small_data_note"])

# ── Run Prediction ────────────────────────────────────────────────────────────
st.divider()

with st.spinner(f"Predicting {home_name} vs {away_name}..."):
    result = predict_match(home_id, away_id)

if "error" in result:
    st.warning(f"⚠️ {result['error']}")
    st.info("Click **Retrain Predictor** above to train the model on existing match data first.")
    st.stop()

p_home = result["prob_home_win"]
p_draw = result["prob_draw"]
p_away = result["prob_away_win"]
outcome = result["predicted_outcome"]

# ── Probability Display ───────────────────────────────────────────────────────
st.subheader(f"📊 {home_name}  vs  {away_name} — Predicted Outcome")

out1, out2, out3 = st.columns(3)
with out1:
    color = "#198754" if outcome == "Home Win" else "#6c757d"
    st.markdown(
        f"<div class='prob-card' style='background:{color}22; border:2px solid {color};'>"
        f"<h2 style='color:{color}; margin:0;'>{p_home:.1%}</h2>"
        f"<p style='margin:4px 0 0 0; font-weight:600;'>🏠 {home_name} Win</p></div>",
        unsafe_allow_html=True,
    )
with out2:
    color = "#198754" if outcome == "Draw" else "#6c757d"
    st.markdown(
        f"<div class='prob-card' style='background:{color}22; border:2px solid {color};'>"
        f"<h2 style='color:{color}; margin:0;'>{p_draw:.1%}</h2>"
        f"<p style='margin:4px 0 0 0; font-weight:600;'>🤝 Draw</p></div>",
        unsafe_allow_html=True,
    )
with out3:
    color = "#198754" if outcome == "Away Win" else "#6c757d"
    st.markdown(
        f"<div class='prob-card' style='background:{color}22; border:2px solid {color};'>"
        f"<h2 style='color:{color}; margin:0;'>{p_away:.1%}</h2>"
        f"<p style='margin:4px 0 0 0; font-weight:600;'>✈️ {away_name} Win</p></div>",
        unsafe_allow_html=True,
    )

# ── Plotly Probability Bar Chart ──────────────────────────────────────────────
st.write("")
fig = go.Figure(go.Bar(
    x=[f"🏠 {home_name} Win", "🤝 Draw", f"✈️ {away_name} Win"],
    y=[p_home * 100, p_draw * 100, p_away * 100],
    marker_color=["#1f77b4", "#aec7e8", "#ff7f0e"],
    text=[f"{p_home:.1%}", f"{p_draw:.1%}", f"{p_away:.1%}"],
    textposition="outside",
))
fig.update_layout(
    title=f"Outcome Probability — {home_name} vs {away_name}",
    yaxis=dict(title="Probability (%)", range=[0, 100]),
    xaxis_title="",
    template="plotly_white",
    height=380,
    margin=dict(l=20, r=20, t=50, b=20),
)
st.plotly_chart(fig, width="stretch")

st.divider()

# ── Key Factors ───────────────────────────────────────────────────────────────
st.subheader("🔍 Key Prediction Factors")
for factor in result.get("key_factors", []):
    st.markdown(f"- {factor}")

# ── Model Accuracy Disclosure ─────────────────────────────────────────────────
st.divider()
ma = result.get("model_accuracy", "N/A")
ba = result.get("baseline_accuracy", "N/A")
n_total = result.get("n_matches_trained", "N/A")
n_test = result.get("n_test_matches", "N/A")

meta_c1, meta_c2, meta_c3, meta_c4 = st.columns(4)
with meta_c1:
    st.metric("Model Accuracy", f"{float(ma):.1%}" if ma != "N/A" else "N/A")
with meta_c2:
    st.metric("Baseline (Always Home Win)", f"{float(ba):.1%}" if ba != "N/A" else "N/A")
with meta_c3:
    st.metric("Matches Used for Training", n_total)
with meta_c4:
    st.metric("Test Set Matches", n_test)

if result.get("small_data_note"):
    st.warning(result["small_data_note"])

st.markdown(
    "<div class='disclaimer-box'>"
    "<b>⚠️ Important — Predictions Are Estimates, Not Certainties</b><br>"
    "These probabilities are generated by a statistical model trained on a limited number of "
    "Premier League matches. Football is inherently unpredictable: injuries, weather, tactical changes, "
    "and individual brilliance are not captured here. The model accuracy is reported honestly above, "
    "and in some cases the simple 'always predict Home Win' baseline performs similarly. "
    "Use these figures as one input among many — not as betting advice."
    "</div>",
    unsafe_allow_html=True,
)
