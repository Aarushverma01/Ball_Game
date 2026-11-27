"""
Team Analytics & Tactical Profiling Page
Displays comprehensive club metrics, form progression, playing style, squad breakdown, and match history.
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
st.set_page_config(page_title="Team Analytics | PL Analytics", page_icon="🛡️", layout="wide")

# Custom CSS styling
st.markdown(
    """
    <style>
    .kpi-metric {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 12px;
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .form-w { background-color: #28a745; color: white; border-radius: 4px; padding: 2px 6px; font-weight: bold; }
    .form-d { background-color: #6c757d; color: white; border-radius: 4px; padding: 2px 6px; font-weight: bold; }
    .form-l { background-color: #dc3545; color: white; border-radius: 4px; padding: 2px 6px; font-weight: bold; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ Premier League Team Analytics")
st.markdown("Detailed club profiles, recent form progression, playing style metrics, and full squad analysis.")

if not DEFAULT_DB_PATH.exists():
    st.error("Database not found! Please return to the Home page and initialize the database first.")
    st.stop()

conn = get_connection()

try:
    # Load all teams
    teams_df = pd.read_sql_query("SELECT team_id, name, short_name FROM teams ORDER BY name ASC", conn)
    if teams_df.empty:
        st.warning("No teams found in database.")
        st.stop()

    # Team selection
    col_sel, col_empty = st.columns([2, 3])
    with col_sel:
        selected_team_name = st.selectbox(
            "Select Club:",
            options=teams_df["name"].tolist(),
            index=0,
        )

    selected_team_row = teams_df[teams_df["name"] == selected_team_name].iloc[0]
    team_id = int(selected_team_row["team_id"])
    short_name = selected_team_row["short_name"]

    # Load team season features and standings rank
    season_features = pd.read_sql_query(
        """
        SELECT
            team_id, played, wins, draws, losses, points,
            goals_for, goals_against, goal_difference,
            home_points, away_points, shots_p_match,
            shots_on_target_p_match, corners_p_match,
            yellow_cards_p_match, red_cards_p_match,
            clean_sheets, points_p_match,
            RANK() OVER (ORDER BY points DESC, goal_difference DESC, goals_for DESC) AS league_pos
        FROM team_season_features
        """,
        conn,
    )
    team_stats = season_features[season_features["team_id"] == team_id]

    if team_stats.empty:
        st.warning(f"No season stats available for {selected_team_name}.")
        st.stop()

    ts = team_stats.iloc[0]
    league_pos = int(ts["league_pos"])

    # Load recent 5 form matches
    team_form_df = pd.read_sql_query(
        """
        SELECT gameweek, result, points, rolling_points_5, rolling_goals_for_5, rolling_goals_against_5
        FROM team_form
        WHERE team_id = ?
        ORDER BY gameweek ASC
        """,
        conn,
        params=(team_id,),
    )

    # Form badges string (e.g. W W D W L)
    recent_5_results = team_form_df["result"].tail(5).tolist() if not team_form_df.empty else []
    form_badges_html = " ".join(
        [f"<span class='form-{r.lower()}'>{r}</span>" for r in recent_5_results]
    )

    # Header Card
    st.markdown(
        f"""
        ### {selected_team_name} ({short_name}) &nbsp;•&nbsp; Position: **#{league_pos}** &nbsp;•&nbsp; Recent Form: {form_badges_html}
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    # Top KPI Metrics row
    kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
    with kpi1:
        st.metric("Points", f"{int(ts['points'])}", f"{ts['points_p_match']:.2f} PPG")
    with kpi2:
        st.metric("Record", f"{int(ts['wins'])}W - {int(ts['draws'])}D - {int(ts['losses'])}L")
    with kpi3:
        st.metric("Goal Diff", f"{int(ts['goal_difference']):+d}", f"{int(ts['goals_for'])} GF / {int(ts['goals_against'])} GA")
    with kpi4:
        st.metric("Home / Away Pts", f"{int(ts['home_points'])} H / {int(ts['away_points'])} A")
    with kpi5:
        st.metric("Shots / Match", f"{ts['shots_p_match']:.1f}", f"{ts['shots_on_target_p_match']:.1f} on target")
    with kpi6:
        st.metric("Clean Sheets", f"{int(ts['clean_sheets'])}", f"{ts['corners_p_match']:.1f} corners/m")

    st.divider()

    # Section Tabs
    tab_overview, tab_squad, tab_fixtures = st.tabs(
        ["📈 Form & Style Analysis", "👥 Squad Breakdown & Ratings", "📅 Fixtures & Schedule"]
    )

    # Tab 1: Form & Style Analysis
    with tab_overview:
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            st.subheader("Rolling 5-Match Form Progression")
            if not team_form_df.empty:
                fig_form = go.Figure()
                fig_form.add_trace(
                    go.Scatter(
                        x=team_form_df["gameweek"],
                        y=team_form_df["rolling_points_5"],
                        mode="lines+markers",
                        name="Rolling 5 Pts (Max 15)",
                        line=dict(color="#1f77b4", width=3),
                        marker=dict(size=8),
                    )
                )
                fig_form.add_trace(
                    go.Bar(
                        x=team_form_df["gameweek"],
                        y=team_form_df["points"],
                        name="Match Points (3/1/0)",
                        marker_color="#aec7e8",
                        opacity=0.5,
                    )
                )
                fig_form.update_layout(
                    xaxis_title="Gameweek",
                    yaxis_title="Points",
                    yaxis=dict(range=[0, 16]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    template="plotly_white",
                    height=360,
                )
                st.plotly_chart(fig_form, width="stretch")
            else:
                st.info("No match form recorded yet.")

        with col_chart2:
            st.subheader("Goals Scored vs Conceded (Rolling 5)")
            if not team_form_df.empty:
                fig_goals = go.Figure()
                fig_goals.add_trace(
                    go.Scatter(
                        x=team_form_df["gameweek"],
                        y=team_form_df["rolling_goals_for_5"],
                        mode="lines+markers",
                        name="Rolling Goals Scored (5G)",
                        line=dict(color="#2ca02c", width=3),
                    )
                )
                fig_goals.add_trace(
                    go.Scatter(
                        x=team_form_df["gameweek"],
                        y=team_form_df["rolling_goals_against_5"],
                        mode="lines+markers",
                        name="Rolling Goals Conceded (5G)",
                        line=dict(color="#d62728", width=3, dash="dot"),
                    )
                )
                fig_goals.update_layout(
                    xaxis_title="Gameweek",
                    yaxis_title="Goals",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    template="plotly_white",
                    height=360,
                )
                st.plotly_chart(fig_goals, width="stretch")
            else:
                st.info("No goal form data available.")

        # Playing Style Comparison against League Average
        st.subheader("Playing Style vs League Average")
        league_averages = season_features[
            ["shots_p_match", "shots_on_target_p_match", "corners_p_match", "yellow_cards_p_match", "clean_sheets"]
        ].mean()

        style_metrics = [
            ("Shots per Match", ts["shots_p_match"], league_averages["shots_p_match"]),
            ("Shots on Target per Match", ts["shots_on_target_p_match"], league_averages["shots_on_target_p_match"]),
            ("Corners per Match", ts["corners_p_match"], league_averages["corners_p_match"]),
            ("Yellow Cards per Match", ts["yellow_cards_p_match"], league_averages["yellow_cards_p_match"]),
            ("Clean Sheets", ts["clean_sheets"], league_averages["clean_sheets"]),
        ]

        style_df = pd.DataFrame(
            [
                {
                    "Metric": m[0],
                    f"{selected_team_name}": round(m[1], 2),
                    "League Average": round(m[2], 2),
                    "Difference": round(m[1] - m[2], 2),
                }
                for m in style_metrics
            ]
        )
        st.dataframe(style_df, width="stretch", hide_index=True)

    # Tab 2: Squad Breakdown & Ratings
    with tab_squad:
        st.subheader(f"{selected_team_name} Squad Performance & Ratings")
        squad_df = pd.read_sql_query(
            """
            SELECT
                p.name AS Player,
                p.position AS Pos,
                p.price AS [Price (£m)],
                p.total_minutes AS Minutes,
                p.goals AS Goals,
                p.assists AS Assists,
                ROUND(p.xG, 2) AS xG,
                ROUND(p.xA, 2) AS xA,
                ROUND(psf.goals_p90, 2) AS [G/90],
                ROUND(psf.assists_p90, 2) AS [A/90],
                ROUND(psf.xG_p90, 2) AS [xG/90],
                ROUND(psf.xA_p90, 2) AS [xA/90],
                psf.rating AS Rating,
                CASE WHEN psf.is_qualified = 1 THEN 'Yes' ELSE 'No' END AS [Qualified (>=180m)]
            FROM players p
            JOIN player_season_features psf ON p.player_id = psf.player_id
            WHERE p.team_id = ?
            ORDER BY psf.rating DESC, p.total_minutes DESC
            """,
            conn,
            params=(team_id,),
        )

        if not squad_df.empty:
            squad_df.index = range(1, len(squad_df) + 1)
            squad_df.index.name = "Rank"
            st.dataframe(squad_df, width="stretch")
        else:
            st.info("No squad players found for this club.")

    # Tab 3: Fixtures & Schedule
    with tab_fixtures:
        st.subheader(f"{selected_team_name} Match Schedule & Results")
        fixtures_query = """
            SELECT
                f.gameweek AS GW,
                f.kickoff_time AS [Kickoff (UTC)],
                th.name AS HomeTeam,
                f.home_score AS HomeScore,
                f.away_score AS AwayScore,
                ta.name AS AwayTeam,
                CASE
                    WHEN f.finished = 0 THEN 'Upcoming'
                    WHEN (f.home_team_id = ? AND f.home_score > f.away_score) OR (f.away_team_id = ? AND f.away_score > f.home_score) THEN 'Win'
                    WHEN f.home_score = f.away_score THEN 'Draw'
                    ELSE 'Loss'
                END AS Outcome
            FROM fixtures f
            JOIN teams th ON f.home_team_id = th.team_id
            JOIN teams ta ON f.away_team_id = ta.team_id
            WHERE f.home_team_id = ? OR f.away_team_id = ?
            ORDER BY f.gameweek ASC
        """
        team_fixtures = pd.read_sql_query(
            fixtures_query, conn, params=(team_id, team_id, team_id, team_id)
        )

        if not team_fixtures.empty:
            team_fixtures["Score"] = team_fixtures.apply(
                lambda r: f"{int(r['HomeScore'])} - {int(r['AwayScore'])}" if pd.notnull(r["HomeScore"]) else "vs",
                axis=1,
            )
            display_fixtures = team_fixtures[
                ["GW", "Kickoff (UTC)", "HomeTeam", "Score", "AwayTeam", "Outcome"]
            ]
            st.dataframe(display_fixtures, width="stretch", hide_index=True)
        else:
            st.info("No fixtures available.")

finally:
    conn.close()

