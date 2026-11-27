"""
Head-to-Head Comparison Page
Enables side-by-side comparative analytics for both Players and Teams:
1. Player vs Player: Key metrics, overlaid radar charts, and form trajectory comparison.
2. Team vs Team: Points, attack/defense style comparison, rolling form curves, and head-to-head match history.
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
st.set_page_config(page_title="Head-to-Head Comparison | PL Analytics", page_icon="⚖️", layout="wide")

st.title("⚖️ Head-to-Head Comparison")
st.markdown("Side-by-side comparative scouting for Premier League players and tactical comparison for clubs.")

if not DEFAULT_DB_PATH.exists():
    st.error("Database not found! Please initialize the database on the Home page first.")
    st.stop()

conn = get_connection()

try:
    mode = st.radio("Choose Comparison Mode:", ["👤 Player vs Player", "🛡️ Team vs Team"], horizontal=True)
    st.divider()

    # -------------------------------------------------------------
    # MODE 1: PLAYER VS PLAYER
    # -------------------------------------------------------------
    if mode == "👤 Player vs Player":
        players_query = """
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
                ROUND(p.xGI, 2) AS xGI,
                p.clean_sheets,
                p.saves,
                p.bonus,
                p.bps,
                p.total_points,
                ROUND(psf.goals_p90, 2) AS goals_p90,
                ROUND(psf.assists_p90, 2) AS assists_p90,
                ROUND(psf.xG_p90, 2) AS xG_p90,
                ROUND(psf.xA_p90, 2) AS xA_p90,
                ROUND(psf.shots_p90, 2) AS shots_p90,
                ROUND(psf.key_passes_p90, 2) AS key_passes_p90,
                ROUND(psf.bps_p90, 2) AS bps_p90,
                psf.rating,
                psf.is_qualified
            FROM players p
            JOIN teams t ON p.team_id = t.team_id
            JOIN player_season_features psf ON p.player_id = psf.player_id
            ORDER BY psf.rating DESC
        """
        all_players = pd.read_sql_query(players_query, conn)

        if all_players.empty:
            st.warning("No player feature data available.")
            st.stop()

        all_players["label"] = all_players.apply(
            lambda r: f"{r['name']} ({r['team_short']} - {r['position']})", axis=1
        )
        player_labels = all_players["label"].tolist()

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            p1_label = st.selectbox("Select Player 1:", player_labels, index=0)
        with col_p2:
            default_p2_idx = 1 if len(player_labels) > 1 else 0
            p2_label = st.selectbox("Select Player 2:", player_labels, index=default_p2_idx)

        p1 = all_players[all_players["label"] == p1_label].iloc[0]
        p2 = all_players[all_players["label"] == p2_label].iloc[0]

        # Top comparison card
        st.subheader("Key Performance Overview")
        m_col1, m_col2, m_col3, m_col4, m_col5, m_col6 = st.columns(6)

        with m_col1:
            diff_rating = round(p1["rating"] - p2["rating"], 2)
            st.metric("Rating (0-10)", f"{p1['rating']:.2f}", f"{diff_rating:+.2f} vs P2")
            st.caption(f"P2: {p2['rating']:.2f}")

        with m_col2:
            diff_g = int(p1["goals"] - p2["goals"])
            st.metric("Goals", f"{int(p1['goals'])}", f"{diff_g:+d} vs P2")
            st.caption(f"P2: {int(p2['goals'])}")

        with m_col3:
            diff_xg = round(p1["xG"] - p2["xG"], 2)
            st.metric("Expected Goals (xG)", f"{p1['xG']:.2f}", f"{diff_xg:+.2f} vs P2")
            st.caption(f"P2: {p2['xG']:.2f}")

        with m_col4:
            diff_a = p1["assists"] - p2["assists"]
            st.metric("Assists", f"{int(p1['assists'])}", f"{diff_a:+d} vs P2")
            st.caption(f"P2: {int(p2['assists'])}")

        with m_col5:
            diff_xa = round(p1["xA"] - p2["xA"], 2)
            st.metric("Expected Assists (xA)", f"{p1['xA']:.2f}", f"{diff_xa:+.2f} vs P2")
            st.caption(f"P2: {p2['xA']:.2f}")

        with m_col6:
            diff_pts = p1["total_points"] - p2["total_points"]
            st.metric("FPL Points", f"{int(p1['total_points'])}", f"{diff_pts:+d} vs P2")
            st.caption(f"P2: {int(p2['total_points'])}")

        st.divider()

        # Visualizations row: Overlaid Radar & Form Evolution
        col_viz1, col_viz2 = st.columns(2)

        with col_viz1:
            st.subheader("Playing Style Radar Comparison")
            radar_categories = ["Goals/90", "xG/90", "Assists/90", "xA/90", "Shots/90", "KeyPass/90"]
            p1_vals = [
                float(p1["goals_p90"]), float(p1["xG_p90"]), float(p1["assists_p90"]),
                float(p1["xA_p90"]), float(p1["shots_p90"]), float(p1["key_passes_p90"]),
            ]
            p2_vals = [
                float(p2["goals_p90"]), float(p2["xG_p90"]), float(p2["assists_p90"]),
                float(p2["xA_p90"]), float(p2["shots_p90"]), float(p2["key_passes_p90"]),
            ]

            radar_cats_closed = radar_categories + [radar_categories[0]]
            p1_closed = p1_vals + [p1_vals[0]]
            p2_closed = p2_vals + [p2_vals[0]]

            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=p1_closed,
                    theta=radar_cats_closed,
                    fill="toself",
                    name=p1["name"],
                    line=dict(color="#1f77b4", width=2),
                    fillcolor="rgba(31, 119, 180, 0.35)",
                )
            )
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=p2_closed,
                    theta=radar_cats_closed,
                    fill="toself",
                    name=p2["name"],
                    line=dict(color="#d62728", width=2),
                    fillcolor="rgba(214, 39, 40, 0.35)",
                )
            )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, showticklabels=True)),
                legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
                template="plotly_white",
                height=380,
            )
            st.plotly_chart(fig_radar, width="stretch")

        with col_viz2:
            st.subheader("Rolling 5 Form Progression Comparison")
            # Query form for both players
            form_query = """
                SELECT
                    pms.gameweek AS GW,
                    p.name AS Player,
                    pf.rolling_rating_5 AS Rolling5Rating
                FROM player_form pf
                JOIN player_match_stats pms ON pf.player_id = pms.player_id AND pf.fixture_id = pms.fixture_id
                JOIN players p ON pf.player_id = p.player_id
                WHERE pf.player_id IN (?, ?)
                ORDER BY pms.gameweek ASC
            """
            form_comp_df = pd.read_sql_query(
                form_query, conn, params=(int(p1["player_id"]), int(p2["player_id"]))
            )

            if not form_comp_df.empty:
                fig_form_comp = px.line(
                    form_comp_df,
                    x="GW",
                    y="Rolling5Rating",
                    color="Player",
                    markers=True,
                    color_discrete_map={p1["name"]: "#1f77b4", p2["name"]: "#d62728"},
                    labels={"GW": "Gameweek", "Rolling5Rating": "Rolling 5 Rating (0-10)"},
                    template="plotly_white",
                )
                fig_form_comp.update_layout(
                    yaxis=dict(range=[0, 10.5]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
                    height=380,
                )
                st.plotly_chart(fig_form_comp, width="stretch")
            else:
                st.info("No form progression data available for these players.")

        # Full side-by-side metric table
        st.subheader("Detailed Head-to-Head Statistics")
        comp_metrics = [
            ("Club", p1["team"], p2["team"]),
            ("Position", p1["position"], p2["position"]),
            ("Price (£m)", f"£{p1['price']:.1f}m", f"£{p2['price']:.1f}m"),
            ("Minutes Played", f"{int(p1['minutes'])}", f"{int(p2['minutes'])}"),
            ("Rating (0-10)", f"{p1['rating']:.2f}", f"{p2['rating']:.2f}"),
            ("Goals", f"{int(p1['goals'])}", f"{int(p2['goals'])}"),
            ("Goals per 90", f"{p1['goals_p90']:.2f}", f"{p2['goals_p90']:.2f}"),
            ("Expected Goals (xG)", f"{p1['xG']:.2f}", f"{p2['xG']:.2f}"),
            ("xG per 90", f"{p1['xG_p90']:.2f}", f"{p2['xG_p90']:.2f}"),
            ("Assists", f"{int(p1['assists'])}", f"{int(p2['assists'])}"),
            ("Assists per 90", f"{p1['assists_p90']:.2f}", f"{p2['assists_p90']:.2f}"),
            ("Expected Assists (xA)", f"{p1['xA']:.2f}", f"{p2['xA']:.2f}"),
            ("xA per 90", f"{p1['xA_p90']:.2f}", f"{p2['xA_p90']:.2f}"),
            ("Estimated Shots / 90", f"{p1['shots_p90']:.2f}", f"{p2['shots_p90']:.2f}"),
            ("Estimated Key Passes / 90", f"{p1['key_passes_p90']:.2f}", f"{p2['key_passes_p90']:.2f}"),
            ("BPS per 90", f"{p1['bps_p90']:.2f}", f"{p2['bps_p90']:.2f}"),
            ("FPL Fantasy Points", f"{int(p1['total_points'])}", f"{int(p2['total_points'])}"),
        ]

        side_by_side_df = pd.DataFrame(
            comp_metrics, columns=["Metric", p1["name"], p2["name"]]
        )
        st.dataframe(side_by_side_df, width="stretch", hide_index=True)

    # -------------------------------------------------------------
    # MODE 2: TEAM VS TEAM
    # -------------------------------------------------------------
    else:
        teams_query = """
            SELECT
                t.team_id,
                t.name,
                t.short_name,
                tsf.played,
                tsf.wins,
                tsf.draws,
                tsf.losses,
                tsf.points,
                tsf.goals_for,
                tsf.goals_against,
                tsf.goal_difference,
                tsf.home_points,
                tsf.away_points,
                tsf.shots_p_match,
                tsf.shots_on_target_p_match,
                tsf.corners_p_match,
                tsf.clean_sheets,
                tsf.points_p_match,
                RANK() OVER (ORDER BY tsf.points DESC, tsf.goal_difference DESC, tsf.goals_for DESC) AS league_pos
            FROM teams t
            JOIN team_season_features tsf ON t.team_id = tsf.team_id
            ORDER BY tsf.points DESC
        """
        all_teams = pd.read_sql_query(teams_query, conn)

        if all_teams.empty:
            st.warning("No team season feature data available.")
            st.stop()

        team_names = all_teams["name"].tolist()

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            t1_name = st.selectbox("Select Team 1:", team_names, index=0)
        with col_t2:
            default_t2_idx = 1 if len(team_names) > 1 else 0
            t2_name = st.selectbox("Select Team 2:", team_names, index=default_t2_idx)

        t1 = all_teams[all_teams["name"] == t1_name].iloc[0]
        t2 = all_teams[all_teams["name"] == t2_name].iloc[0]

        # Top KPI Cards
        st.subheader("Team Season Comparison")
        k1, k2, k3, k4, k5, k6 = st.columns(6)

        with k1:
            st.metric("League Position", f"#{int(t1['league_pos'])}", f"{int(t2['league_pos'] - t1['league_pos']):+d} vs T2")
            st.caption(f"T2: #{int(t2['league_pos'])}")

        with k2:
            diff_pts = int(t1["points"] - t2["points"])
            st.metric("Points", f"{int(t1['points'])}", f"{diff_pts:+d} vs T2")
            st.caption(f"T2: {int(t2['points'])}")

        with k3:
            st.metric("Record", f"{int(t1['wins'])}W-{int(t1['draws'])}D-{int(t1['losses'])}L")
            st.caption(f"T2: {int(t2['wins'])}W-{int(t2['draws'])}D-{int(t2['losses'])}L")

        with k4:
            diff_gd = int(t1["goal_difference"] - t2["goal_difference"])
            st.metric("Goal Difference", f"{int(t1['goal_difference']):+d}", f"{diff_gd:+d} vs T2")
            st.caption(f"T2: {int(t2['goal_difference']):+d}")

        with k5:
            st.metric("Shots / Match", f"{t1['shots_p_match']:.1f}", f"{t1['shots_p_match'] - t2['shots_p_match']:+.1f} vs T2")
            st.caption(f"T2: {t2['shots_p_match']:.1f}")

        with k6:
            st.metric("Clean Sheets", f"{int(t1['clean_sheets'])}", f"{int(t1['clean_sheets'] - t2['clean_sheets']):+d} vs T2")
            st.caption(f"T2: {int(t2['clean_sheets'])}")

        st.divider()

        # Rolling 5 Points Form Trajectory
        st.subheader("Rolling 5-Match Form Trajectory")
        t_form_query = """
            SELECT
                tf.gameweek AS GW,
                t.name AS Team,
                tf.rolling_points_5 AS Rolling5Points
            FROM team_form tf
            JOIN teams t ON tf.team_id = t.team_id
            WHERE tf.team_id IN (?, ?)
            ORDER BY tf.gameweek ASC
        """
        team_form_comp = pd.read_sql_query(
            t_form_query, conn, params=(int(t1["team_id"]), int(t2["team_id"]))
        )

        if not team_form_comp.empty:
            fig_t_form = px.line(
                team_form_comp,
                x="GW",
                y="Rolling5Points",
                color="Team",
                markers=True,
                color_discrete_map={t1["name"]: "#1f77b4", t2["name"]: "#2ca02c"},
                labels={"GW": "Gameweek", "Rolling5Points": "Rolling 5 Pts (Max 15)"},
                template="plotly_white",
            )
            fig_t_form.update_layout(
                yaxis=dict(range=[0, 16]),
                legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
                height=360,
            )
            st.plotly_chart(fig_t_form, width="stretch")

        # Head-to-Head Matches
        st.subheader(f"Head-to-Head: {t1_name} vs {t2_name}")
        h2h_query = """
            SELECT
                f.gameweek AS GW,
                f.kickoff_time AS [Kickoff (UTC)],
                th.name AS HomeTeam,
                f.home_score AS HomeScore,
                f.away_score AS AwayScore,
                ta.name AS AwayTeam,
                CASE WHEN f.finished = 1 THEN 'Finished' ELSE 'Scheduled' END AS Status
            FROM fixtures f
            JOIN teams th ON f.home_team_id = th.team_id
            JOIN teams ta ON f.away_team_id = ta.team_id
            WHERE (f.home_team_id = ? AND f.away_team_id = ?)
               OR (f.home_team_id = ? AND f.away_team_id = ?)
            ORDER BY f.gameweek ASC
        """
        h2h_df = pd.read_sql_query(
            h2h_query,
            conn,
            params=(int(t1["team_id"]), int(t2["team_id"]), int(t2["team_id"]), int(t1["team_id"])),
        )

        if not h2h_df.empty:
            h2h_df["Score"] = h2h_df.apply(
                lambda r: f"{int(r['HomeScore'])} - {int(r['AwayScore'])}" if pd.notnull(r["HomeScore"]) else "vs",
                axis=1,
            )
            st.dataframe(
                h2h_df[["GW", "Kickoff (UTC)", "HomeTeam", "Score", "AwayTeam", "Status"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No fixtures scheduled between these two clubs.")

        # Side-by-side Table
        st.subheader("Full Season Tactical Metrics")
        team_metrics_table = [
            ("League Position", f"#{int(t1['league_pos'])}", f"#{int(t2['league_pos'])}"),
            ("Matches Played", f"{int(t1['played'])}", f"{int(t2['played'])}"),
            ("Points", f"{int(t1['points'])}", f"{int(t2['points'])}"),
            ("Points per Match", f"{t1['points_p_match']:.2f}", f"{t2['points_p_match']:.2f}"),
            ("Wins", f"{int(t1['wins'])}", f"{int(t2['wins'])}"),
            ("Draws", f"{int(t1['draws'])}", f"{int(t2['draws'])}"),
            ("Losses", f"{int(t1['losses'])}", f"{int(t2['losses'])}"),
            ("Goals For", f"{int(t1['goals_for'])}", f"{int(t2['goals_for'])}"),
            ("Goals Against", f"{int(t1['goals_against'])}", f"{int(t2['goals_against'])}"),
            ("Goal Difference", f"{int(t1['goal_difference']):+d}", f"{int(t2['goal_difference']):+d}"),
            ("Home Points", f"{int(t1['home_points'])}", f"{int(t2['home_points'])}"),
            ("Away Points", f"{int(t1['away_points'])}", f"{int(t2['away_points'])}"),
            ("Shots per Match", f"{t1['shots_p_match']:.2f}", f"{t2['shots_p_match']:.2f}"),
            ("Shots on Target / Match", f"{t1['shots_on_target_p_match']:.2f}", f"{t2['shots_on_target_p_match']:.2f}"),
            ("Corners per Match", f"{t1['corners_p_match']:.2f}", f"{t2['corners_p_match']:.2f}"),
            ("Clean Sheets", f"{int(t1['clean_sheets'])}", f"{int(t2['clean_sheets'])}"),
        ]
        t_side_df = pd.DataFrame(team_metrics_table, columns=["Metric", t1_name, t2_name])
        st.dataframe(t_side_df, width="stretch", hide_index=True)

finally:
    conn.close()

