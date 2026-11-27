"""
Player Analytics & Playing Style Profiler Page
Provides in-depth player scouting cards, playing style radar charts,
rolling form trajectories, similar player recommendations, and match-by-match logs.
"""

import sys
from pathlib import Path

# Add project root to sys.path so src imports work seamlessly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.db import DEFAULT_DB_PATH, get_connection
from src.models import find_similar_players

# Page configuration
st.set_page_config(page_title="Player Profile & Styles | PL Analytics", page_icon="👟", layout="wide")

# ── Shared style ───────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .style-badge {
        display:inline-block; background:#e7f3ff; color:#0d6efd;
        border:1px solid #b6d4fe; border-radius:6px;
        padding:3px 10px; font-weight:700; font-size:14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data(ttl=300)
def load_all_players():
    conn = get_connection()
    try:
        query = """
            SELECT
                p.player_id, p.name, t.name AS team, t.short_name AS team_short,
                p.position, p.price, p.total_minutes AS minutes, p.goals, p.assists,
                ROUND(p.xG, 2) AS xG, ROUND(p.xA, 2) AS xA, ROUND(p.xGI, 2) AS xGI,
                p.clean_sheets, p.goals_conceded, p.saves, p.bonus, p.bps, p.total_points,
                p.selected_by_percent,
                ROUND(psf.goals_p90, 2) AS goals_p90, ROUND(psf.assists_p90, 2) AS assists_p90,
                ROUND(psf.xG_p90, 2) AS xG_p90, ROUND(psf.xA_p90, 2) AS xA_p90,
                ROUND(psf.shots_p90, 2) AS shots_p90, ROUND(psf.key_passes_p90, 2) AS key_passes_p90,
                ROUND(psf.bps_p90, 2) AS bps_p90, psf.rating, psf.is_qualified,
                COALESCE(ps.style_name, 'Unassigned') AS style_name
            FROM players p
            JOIN teams t ON p.team_id = t.team_id
            JOIN player_season_features psf ON p.player_id = psf.player_id
            LEFT JOIN player_styles ps ON p.player_id = ps.player_id
        """
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()

@st.cache_data(ttl=300)
def load_player_form(player_id: int):
    conn = get_connection()
    try:
        return pd.read_sql_query(
            """
            SELECT pms.gameweek AS GW, pms.minutes AS Minutes, pms.goals AS Goals,
                   pms.assists AS Assists, pf.match_rating AS MatchRating,
                   pf.rolling_rating_5 AS Rolling5Rating
            FROM player_form pf
            JOIN player_match_stats pms ON pf.player_id = pms.player_id AND pf.fixture_id = pms.fixture_id
            WHERE pf.player_id = ?
            ORDER BY pms.gameweek ASC
            """,
            conn, params=(player_id,),
        )
    finally:
        conn.close()

@st.cache_data(ttl=300)
def load_match_log(player_id: int):
    conn = get_connection()
    try:
        return pd.read_sql_query(
            """
            SELECT pms.gameweek AS GW, t.short_name AS Opponent,
                   CASE WHEN pms.was_home = 1 THEN 'Home' ELSE 'Away' END AS Venue,
                   pms.minutes AS Minutes, pms.goals AS Goals, pms.assists AS Assists,
                   ROUND(pms.xG, 2) AS xG, ROUND(pms.xA, 2) AS xA,
                   pms.yellow_cards AS YC, pms.red_cards AS RC, pms.bonus AS Bonus,
                   pms.bps AS BPS, pms.total_points AS [FPL Pts],
                   pf.match_rating AS [Match Rating], pf.rolling_rating_5 AS [Rolling 5]
            FROM player_match_stats pms
            JOIN teams t ON pms.opponent_team_id = t.team_id
            LEFT JOIN player_form pf ON pms.player_id = pf.player_id AND pms.fixture_id = pf.fixture_id
            WHERE pms.player_id = ?
            ORDER BY pms.gameweek ASC
            """,
            conn, params=(player_id,),
        )
    finally:
        conn.close()

st.title("👟 Premier League Player Profile & Style Analysis")
st.markdown("Individual player profiles, playing style archetype identification, similar player twins, and form trends.")

if not DEFAULT_DB_PATH.exists():
    st.error("Database not found! Please initialize the database on the Home page first.")
    st.stop()

st.title("👟 Premier League Player Profile & Style Analysis")
st.markdown("Individual player profiles, playing style archetype identification, similar player twins, and form trends.")

if not DEFAULT_DB_PATH.exists():
    st.error("Database not found! Please initialize the database on the Home page first.")
    st.stop()

players_df = load_all_players()

if players_df.empty:
    st.warning("No player feature data available.")
    st.stop()

# Sidebar Filter Controls
st.sidebar.header("Filter Players")

team_options = ["All Teams"] + sorted(players_df["team"].unique().tolist())
selected_team_filter = st.sidebar.selectbox("Club:", team_options)

pos_options = ["All Positions", "FWD", "MID", "DEF", "GKP"]
selected_pos_filter = st.sidebar.selectbox("Position:", pos_options)

style_options = ["All Styles"] + sorted([s for s in players_df["style_name"].unique() if s != "Unassigned"])
selected_style_filter = st.sidebar.selectbox("Playing Style:", style_options)

min_mins_filter = st.sidebar.slider("Minimum Minutes Played:", min_value=0, max_value=900, value=90, step=45)

# Apply filters to selection pool
filtered_pool = players_df.copy()
if selected_team_filter != "All Teams":
    filtered_pool = filtered_pool[filtered_pool["team"] == selected_team_filter]
if selected_pos_filter != "All Positions":
    filtered_pool = filtered_pool[filtered_pool["position"] == selected_pos_filter]
if selected_style_filter != "All Styles":
    filtered_pool = filtered_pool[filtered_pool["style_name"] == selected_style_filter]
filtered_pool = filtered_pool[filtered_pool["minutes"] >= min_mins_filter]

if filtered_pool.empty:
    st.warning("No players match the chosen filters. Try reducing the minimum minutes or resetting style filter.")
    st.stop()

# Format selector options
filtered_pool = filtered_pool.copy()
filtered_pool["label"] = filtered_pool.apply(
    lambda r: f"{r['name']} ({r['team_short']} - {r['position']}) — {r['style_name']} | Rating: {r['rating']:.2f}",
    axis=1,
)
# Sort dropdown by rating descending
sorted_pool = filtered_pool.sort_values(by="rating", ascending=False)
player_labels = sorted_pool["label"].tolist()

col_select, _ = st.columns([3, 2])
with col_select:
    selected_label = st.selectbox("Select Player to Inspect:", player_labels, index=0)

# Get selected player row
selected_player = sorted_pool[sorted_pool["label"] == selected_label].iloc[0]
player_id = int(selected_player["player_id"])
pos = selected_player["position"]

# Player Header Card
qual_badge = "✅ Qualified (>=180m)" if selected_player["is_qualified"] == 1 else "⚠️ Low Sample (<180m)"
st.markdown(
    f"""
    ### {selected_player['name']} &nbsp;•&nbsp; **{selected_player['team']}** &nbsp;•&nbsp; `{selected_player['position']}` &nbsp;•&nbsp; £{selected_player['price']:.1f}m
    #### 🎯 Playing Style Archetype: <span class='style-badge'>{selected_player['style_name']}</span> &nbsp;|&nbsp; {qual_badge}
    """,
    unsafe_allow_html=True,
)

# Primary KPI metrics row
kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
with kpi1:
    st.metric("Player Rating", f"{selected_player['rating']:.2f} / 10", f"{selected_player['minutes']} mins")
with kpi2:
    st.metric("Goals", f"{int(selected_player['goals'])}", f"{selected_player['goals_p90']:.2f} per 90")
with kpi3:
    st.metric("Expected Goals (xG)", f"{selected_player['xG']:.2f}", f"{selected_player['xG_p90']:.2f} per 90")
with kpi4:
    st.metric("Assists", f"{int(selected_player['assists'])}", f"{selected_player['assists_p90']:.2f} per 90")
with kpi5:
    st.metric("Expected Assists (xA)", f"{selected_player['xA']:.2f}", f"{selected_player['xA_p90']:.2f} per 90")
with kpi6:
    st.metric("FPL Fantasy Pts", f"{int(selected_player['total_points'])}", f"{int(selected_player['bps'])} BPS")

st.divider()

# Visualizations: Radar & Form
col_radar, col_form = st.columns(2)

with col_radar:
    st.subheader("Playing Style Radar vs Position Average")

    # Compute position benchmarks across qualified players
    pos_peers = players_df[(players_df["position"] == pos) & (players_df["is_qualified"] == 1)]
    if pos_peers.empty:
        pos_peers = players_df[players_df["position"] == pos]

    radar_categories = ["Goals/90", "xG/90", "Assists/90", "xA/90", "Shots/90", "KeyPass/90"]
    player_values = [
        float(selected_player["goals_p90"]),
        float(selected_player["xG_p90"]),
        float(selected_player["assists_p90"]),
        float(selected_player["xA_p90"]),
        float(selected_player["shots_p90"]),
        float(selected_player["key_passes_p90"]),
    ]
    avg_values = [
        float(pos_peers["goals_p90"].mean()),
        float(pos_peers["xG_p90"].mean()),
        float(pos_peers["assists_p90"].mean()),
        float(pos_peers["xA_p90"].mean()),
        float(pos_peers["shots_p90"].mean()),
        float(pos_peers["key_passes_p90"].mean()),
    ]

    radar_cats_closed = radar_categories + [radar_categories[0]]
    player_vals_closed = player_values + [player_values[0]]
    avg_vals_closed = avg_values + [avg_values[0]]

    fig_radar = go.Figure()
    fig_radar.add_trace(
        go.Scatterpolar(r=player_vals_closed, theta=radar_cats_closed, fill="toself",
                        name=selected_player["name"], line=dict(color="#1f77b4", width=2),
                        fillcolor="rgba(31, 119, 180, 0.35)")
    )
    fig_radar.add_trace(
        go.Scatterpolar(r=avg_vals_closed, theta=radar_cats_closed, fill="toself",
                        name=f"Avg {pos}", line=dict(color="#ff7f0e", width=2, dash="dash"),
                        fillcolor="rgba(255, 127, 14, 0.15)")
    )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, showticklabels=True)),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        template="plotly_white", height=380,
    )
    st.plotly_chart(fig_radar, width="stretch")

with col_form:
    st.subheader("Match Rating & 5-Game Rolling Form")
    p_form_df = load_player_form(player_id)

    if not p_form_df.empty:
        fig_p_form = go.Figure()
        fig_p_form.add_trace(go.Scatter(x=p_form_df["GW"], y=p_form_df["Rolling5Rating"],
                                         mode="lines+markers", name="Rolling 5 Rating",
                                         line=dict(color="#2ca02c", width=3), marker=dict(size=7)))
        fig_p_form.add_trace(go.Bar(x=p_form_df["GW"], y=p_form_df["MatchRating"],
                                     name="Single Match Rating", marker_color="#9edae5", opacity=0.6))
        fig_p_form.update_layout(xaxis_title="Gameweek", yaxis_title="Rating (0-10)",
                                  yaxis=dict(range=[0, 10.5]),
                                  legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
                                  template="plotly_white", height=380)
        st.plotly_chart(fig_p_form, width="stretch")
    else:
        st.info("No match form recorded for this player.")

st.divider()

# Similar Players (Style Twins) Section
st.subheader(f"👥 Similar Players (Tactical Style Twins for {selected_player['name']})")
st.caption("Discovered via cosine similarity across standardized per-90 metrics within the same position group.")

with st.spinner("Finding tactical twins..."):
    similar_df = find_similar_players(player_id, n=5)

if not similar_df.empty:
    cols_sim = st.columns(len(similar_df))
    for i, (_, sim_row) in enumerate(similar_df.iterrows()):
        with cols_sim[i]:
            st.markdown(
                f"""
                <div style="background:#f8f9fa; border:1px solid #dee2e6; border-radius:8px; padding:12px; text-align:center;">
                    <h4 style="margin:0; font-size:16px;">{sim_row['name']}</h4>
                    <p style="margin:2px 0; color:#6c757d; font-size:13px;"><b>{sim_row['team']}</b> ({sim_row['position']})</p>
                    <p style="margin:4px 0; font-size:12px; color:#0d6efd;"><b>{sim_row['style_name']}</b></p>
                    <div style="background:#e8f4fd; border-radius:4px; padding:4px; margin:6px 0;">
                        <span style="font-size:18px; font-weight:700; color:#0b5ed7;">{sim_row['similarity_pct']}%</span>
                        <span style="font-size:11px; color:#555;"> match</span>
                    </div>
                    <p style="margin:2px 0; font-size:12px;">Rating: <b>{sim_row['rating']:.2f}</b> | £{sim_row['price']:.1f}m</p>
                    <p style="margin:2px 0; font-size:11px; color:#666;">{sim_row['goals']}G, {sim_row['assists']}A ({sim_row['minutes']}m)</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.write("")
    with st.expander("📊 View Detailed Comparison Table"):
        display_sim = similar_df.rename(columns={
            "name": "Player", "team": "Club", "position": "Pos",
            "similarity_pct": "Similarity %", "rating": "Rating",
            "style_name": "Playing Style", "goals": "Goals",
            "assists": "Assists", "minutes": "Minutes", "price": "Price (£m)",
        })
        st.dataframe(display_sim.drop(columns=["player_id", "team_short"], errors="ignore"), width="stretch", hide_index=True)
else:
    st.info("No similar players found for this profile.")

st.divider()

# Detailed Match Log Table
st.subheader(f"📋 {selected_player['name']} Match-by-Match Log")
match_log_df = load_match_log(player_id)

if not match_log_df.empty:
    st.dataframe(match_log_df, width="stretch", hide_index=True)
else:
    st.info("No match logs found.")
