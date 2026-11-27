"""
Playing Style Archetypes & Clustering Explorer Page
Provides visual cluster maps of Premier League playing styles by position group,
detailed archetype definitions, and interactive player scatter plots.
"""

import sys
from pathlib import Path

# Add project root to sys.path so src imports work seamlessly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.db import DEFAULT_DB_PATH, get_connection

# Page configuration
st.set_page_config(page_title="Playing Styles | PL Analytics", page_icon="🎨", layout="wide")

st.title("🎨 Premier League Playing Style Archetypes")
st.markdown("Unsupervised machine learning (K-Means) clustering player profiles into distinct tactical archetypes by position.")

if not DEFAULT_DB_PATH.exists():
    st.error("Database not found! Please initialize the database on the Home page first.")
    st.stop()

conn = get_connection()

try:
    query = """
        SELECT
            p.player_id,
            p.name,
            t.name AS team,
            t.short_name AS team_short,
            p.position,
            p.price,
            p.total_minutes AS minutes,
            p.goals,
            p.assists,
            ROUND(p.xG, 2) AS xG,
            ROUND(p.xA, 2) AS xA,
            p.clean_sheets,
            p.goals_conceded,
            p.saves,
            psf.rating,
            psf.is_qualified,
            ROUND(psf.goals_p90, 2) AS goals_p90,
            ROUND(psf.assists_p90, 2) AS assists_p90,
            ROUND(psf.xG_p90, 2) AS xG_p90,
            ROUND(psf.xA_p90, 2) AS xA_p90,
            ROUND(psf.shots_p90, 2) AS shots_p90,
            ROUND(psf.key_passes_p90, 2) AS key_passes_p90,
            ROUND(psf.bps_p90, 2) AS bps_p90,
            ROUND(psf.clean_sheets_p90, 2) AS clean_sheets_p90,
            ROUND(psf.goals_conceded_p90, 2) AS goals_conceded_p90,
            ROUND(psf.saves_p90, 2) AS saves_p90,
            COALESCE(ps.style_name, 'Unassigned') AS style_name,
            COALESCE(ps.cluster_id, -1) AS cluster_id
        FROM players p
        JOIN teams t ON p.team_id = t.team_id
        JOIN player_season_features psf ON p.player_id = psf.player_id
        LEFT JOIN player_styles ps ON p.player_id = ps.player_id
    """
    df = pd.read_sql_query(query, conn)
finally:
    conn.close()

if df.empty:
    st.warning("No player feature data available.")
    st.stop()

# Sidebar Filters
st.sidebar.header("Filter & Customize Chart")

pos_filter = st.sidebar.selectbox("Filter Position Group:", ["All Positions", "FWD", "MID", "DEF", "GKP"], index=0)

min_mins = st.sidebar.slider("Minimum Minutes Played:", min_value=0, max_value=900, value=180, step=45)

# Filter pool
plot_df = df[df["minutes"] >= min_mins].copy()
if pos_filter != "All Positions":
    plot_df = plot_df[plot_df["position"] == pos_filter]

if plot_df.empty:
    st.warning("No players match the chosen minutes filter.")
    st.stop()

# Metric selection for scatter axes
available_metrics = {
    "Goals / 90": "goals_p90",
    "Assists / 90": "assists_p90",
    "Expected Goals (xG) / 90": "xG_p90",
    "Expected Assists (xA) / 90": "xA_p90",
    "Shots / 90": "shots_p90",
    "Key Passes / 90": "key_passes_p90",
    "BPS (Bonus Points System) / 90": "bps_p90",
    "Clean Sheets / 90": "clean_sheets_p90",
    "Goals Conceded / 90": "goals_conceded_p90",
    "Overall Player Rating (0-10)": "rating",
    "Minutes Played": "minutes",
    "FPL Price (£m)": "price",
}

# Sensible defaults depending on position
if pos_filter == "FWD":
    default_x_idx, default_y_idx = 0, 2  # Goals/90 vs xG/90
elif pos_filter == "MID":
    default_x_idx, default_y_idx = 1, 5  # Assists/90 vs KeyPasses/90
elif pos_filter == "DEF":
    default_x_idx, default_y_idx = 7, 8  # CS/90 vs GoalsConceded/90
elif pos_filter == "GKP":
    default_x_idx, default_y_idx = 7, 9  # CS/90 vs Rating
else:
    default_x_idx, default_y_idx = 0, 1  # Goals/90 vs Assists/90

metric_labels = list(available_metrics.keys())
col_x, col_y = st.columns(2)
with col_x:
    x_label = st.selectbox("X-Axis Metric:", metric_labels, index=default_x_idx)
with col_y:
    y_label = st.selectbox("Y-Axis Metric:", metric_labels, index=default_y_idx)

x_col = available_metrics[x_label]
y_col = available_metrics[y_label]

# Interactive Scatter Plot
st.subheader(f"📊 Tactical Scatter: {x_label} vs {y_label} (Coloured by Style)")
st.caption("Hover over any dot to see player identity, team, rating, and tactical archetype.")

fig = px.scatter(
    plot_df,
    x=x_col,
    y=y_col,
    color="style_name",
    hover_name="name",
    hover_data={
        "team": True,
        "position": True,
        "style_name": True,
        "rating": ":.2f",
        "minutes": True,
        "price": ":.1f",
        "goals": True,
        "assists": True,
        x_col: ":.2f",
        y_col: ":.2f",
    },
    labels={
        x_col: x_label,
        y_col: y_label,
        "style_name": "Playing Style",
        "rating": "Rating",
        "minutes": "Minutes",
        "team": "Club",
    },
    template="plotly_white",
    height=550,
)

fig.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="DarkSlateGrey")))
fig.update_layout(
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=20, r=20, t=20, b=20),
)
st.plotly_chart(fig, width="stretch")

st.divider()

# Cluster Profiles Breakdown
st.subheader("🧩 Tactical Archetypes & Key Representatives")

unique_styles = sorted(plot_df["style_name"].unique())
style_cols = st.columns(min(len(unique_styles), 3) if unique_styles else 1)

for idx, style in enumerate(unique_styles):
    col = style_cols[idx % len(style_cols)]
    style_sub = plot_df[plot_df["style_name"] == style].sort_values(by="rating", ascending=False)
    top_reps = style_sub.head(4)

    with col:
        st.markdown(
            f"""
            <div style="background:#f8f9fa; border:1px solid #dee2e6; border-radius:8px; padding:14px; margin-bottom:12px;">
                <h4 style="margin:0 0 6px 0; color:#0d6efd;">{style}</h4>
                <p style="margin:0; font-size:13px; color:#555;"><b>{len(style_sub)}</b> players qualified &bull; Avg Rating: <b>{style_sub['rating'].mean():.2f}</b></p>
                <hr style="margin:8px 0; border:0; border-top:1px solid #e2e8f0;">
                <p style="margin:0 0 4px 0; font-size:12px; font-weight:700;">Top Representatives:</p>
                <ul style="margin:0; padding-left:18px; font-size:12px;">
                    {''.join(f"<li><b>{r['name']}</b> ({r['team_short']}) — Rating: {r['rating']:.2f} ({r['goals']}G, {r['assists']}A)</li>" for _, r in top_reps.iterrows())}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# Complete Player Archetype Roster Table
st.subheader("📋 Complete Playing Style Roster")
display_cols = [
    "name", "team", "position", "style_name", "rating", "minutes",
    "goals", "assists", "xG", "xA", "price"
]
table_df = (
    plot_df[display_cols]
    .rename(
        columns={
            "name": "Player",
            "team": "Club",
            "position": "Pos",
            "style_name": "Style Archetype",
            "rating": "Rating (0-10)",
            "minutes": "Mins",
            "goals": "Goals",
            "assists": "Assists",
            "xG": "xG",
            "xA": "xA",
            "price": "Price (£m)",
        }
    )
    .sort_values(by="Rating (0-10)", ascending=False)
)

st.dataframe(table_df, width="stretch", hide_index=True)
