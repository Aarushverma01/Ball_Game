"""
Opponent Scouting & Matchup Planner Page
Provides tactical opponent scouting reports, form analysis, home vs away records,
strengths/weaknesses compared to league average, in-form danger men, and head-to-head matchup previews.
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
from src.scouting import scout_matchup, scout_team

# Page configuration
st.set_page_config(page_title="Opponent Scout | PL Analytics", page_icon="🎯", layout="wide")

st.title("🎯 Premier League Opponent Scouting & Matchup Planner")
st.markdown("Automated tactical scouting dossiers, strength/weakness diagnostics vs league norms, and pre-match matchup analysis.")

if not DEFAULT_DB_PATH.exists():
    st.error("Database not found! Please initialize the database on the Home page first.")
    st.stop()

conn = get_connection()

try:
    teams_df = pd.read_sql_query("SELECT team_id, name, short_name FROM teams ORDER BY name ASC", conn)
finally:
    conn.close()

if teams_df.empty:
    st.warning("No teams found in database.")
    st.stop()

team_options = dict(zip(teams_df["name"], teams_df["team_id"]))
team_names = list(team_options.keys())

# Top-level Tabs
tab_scout, tab_matchup = st.tabs(["📋 Single Team Scout Dossier", "⚔️ Pre-Match Head-to-Head Scout"])

with tab_scout:
    col_sel, _ = st.columns([2, 3])
    with col_sel:
        selected_team_name = st.selectbox("Select Team to Scout:", team_names, index=0)
    selected_team_id = team_options[selected_team_name]

    scout = scout_team(selected_team_id)

    if not scout:
        st.error(f"Could not load scouting report for {selected_team_name}.")
        st.stop()

    rec = scout["overall_record"]
    ha = scout["home_away_record"]

    # Header Summary Cards
    st.markdown(
        f"""
        ### 🛡️ **{scout['team_name']}** ({scout['short_name']}) &nbsp;•&nbsp; League Position: `#{scout['rank']}`
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.metric("League Position", f"#{scout['rank']}", f"{rec['points']} pts")
    with k2:
        st.metric("Record (W-D-L)", f"{rec['wins']}-{rec['draws']}-{rec['losses']}", f"{rec['played']} played")
    with k3:
        st.metric("Points Per Match", f"{rec['points_p_match']:.2f}", f"Form pts: {scout['form_points']}/15")
    with k4:
        st.metric("Goal Difference", f"{rec['goal_difference']:+d}", f"{rec['goals_for']} GF / {rec['goals_against']} GA")
    with k5:
        st.metric("Home PPM", f"{ha['home']['points_p_match']:.2f}", f"{ha['home']['wins']}W from {ha['home']['played']}")
    with k6:
        st.metric("Away PPM", f"{ha['away']['points_p_match']:.2f}", f"{ha['away']['wins']}W from {ha['away']['played']}")

    # Automated Natural English Tactical Narrative
    st.info(f"**Tactical Scout Assessment:**\n\n{scout['summary']}")

    st.divider()

    # Section 1: Recent Form & Home vs Away Breakdown
    col_form, col_ha = st.columns([1, 1])

    with col_form:
        st.subheader("🔥 Recent Form (Last 5 Matches)")
        recent_matches = scout["recent_form"]

        if recent_matches:
            # Visual Form Pills
            pill_cols = st.columns(len(recent_matches))
            for i, m in enumerate(recent_matches):
                with pill_cols[i]:
                    res_color = "#198754" if m["result"] == "W" else "#ffc107" if m["result"] == "D" else "#dc3545"
                    res_text_color = "#fff" if m["result"] != "D" else "#000"
                    st.markdown(
                        f"""
                        <div style="background:{res_color}; color:{res_text_color}; border-radius:6px; padding:8px 4px; text-align:center; font-weight:700;">
                            <div style="font-size:18px;">{m['result']}</div>
                            <div style="font-size:12px;">{m['score']}</div>
                            <div style="font-size:11px; opacity:0.9;">vs {m['opponent_short']} ({m['venue']})</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.write("")
            # Table of recent matches
            m_df = pd.DataFrame(recent_matches)[["gameweek", "venue", "opponent_name", "score", "result", "points"]].rename(
                columns={
                    "gameweek": "GW",
                    "venue": "Venue",
                    "opponent_name": "Opponent",
                    "score": "Score",
                    "result": "Result",
                    "points": "Pts",
                }
            )
            st.dataframe(m_df, width="stretch", hide_index=True)
        else:
            st.info("No completed matches found.")

    with col_ha:
        st.subheader("🏟️ Home vs Away Record")
        h_rec = ha["home"]
        a_rec = ha["away"]

        ha_comp_df = pd.DataFrame([
            {"Metric": "Matches Played", "Home": h_rec["played"], "Away": a_rec["played"]},
            {"Metric": "Wins - Draws - Losses", "Home": f"{h_rec['wins']}-{h_rec['draws']}-{h_rec['losses']}", "Away": f"{a_rec['wins']}-{a_rec['draws']}-{a_rec['losses']}"},
            {"Metric": "Points", "Home": h_rec["points"], "Away": a_rec["points"]},
            {"Metric": "Points / Match", "Home": f"{h_rec['points_p_match']:.2f}", "Away": f"{a_rec['points_p_match']:.2f}"},
            {"Metric": "Win Rate", "Home": f"{h_rec['win_pct']:.1f}%", "Away": f"{a_rec['win_pct']:.1f}%"},
            {"Metric": "Goals For / Against", "Home": f"{h_rec['goals_for']} / {h_rec['goals_against']}", "Away": f"{a_rec['goals_for']} / {a_rec['goals_against']}"},
            {"Metric": "Goal Difference", "Home": f"{h_rec['goal_diff']:+d}", "Away": f"{a_rec['goal_diff']:+d}"},
        ])
        st.dataframe(ha_comp_df, width="stretch", hide_index=True)

    st.divider()

    # Section 2: Strengths & Weaknesses vs League Average
    st.subheader("⚖️ Tactical Strengths & Weaknesses (vs League Average)")
    st.caption("Percentage deviation from the Premier League average for key performance indicators.")

    all_metrics = scout["strengths_and_weaknesses"]["all_metrics"]
    metrics_df = pd.DataFrame(all_metrics).sort_values(by="diff_pct", ascending=True)

    # Plotly horizontal bar chart
    colors = ["#198754" if val >= 0 else "#dc3545" for val in metrics_df["diff_pct"]]
    fig_sw = go.Figure(
        go.Bar(
            x=metrics_df["diff_pct"],
            y=metrics_df["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+0.1f}%" for v in metrics_df["diff_pct"]],
            textposition="outside",
        )
    )
    fig_sw.update_layout(
        title=f"{scout['team_name']} Metric Deviation vs League Average (%)",
        xaxis_title="% Difference from League Mean",
        yaxis_title="",
        template="plotly_white",
        height=380,
        margin=dict(l=20, r=40, t=40, b=20),
    )
    st.plotly_chart(fig_sw, width="stretch")

    col_str, col_weak = st.columns(2)
    with col_str:
        st.markdown("#### 🟢 Key Tactical Strengths")
        for s in scout["strengths_and_weaknesses"]["strengths"]:
            st.markdown(
                f"- **{s['label']}**: **{s['team_value']}** vs avg `{s['league_avg']}` "
                f"(<span style='color:green; font-weight:700;'>{s['diff_pct']:+0.1f}%</span>)",
                unsafe_allow_html=True,
            )

    with col_weak:
        st.markdown("#### 🔴 Key Vulnerabilities to Exploit")
        for w in scout["strengths_and_weaknesses"]["weaknesses"]:
            st.markdown(
                f"- **{w['label']}**: **{w['team_value']}** vs avg `{w['league_avg']}` "
                f"(<span style='color:red; font-weight:700;'>{w['diff_pct']:+0.1f}%</span>)",
                unsafe_allow_html=True,
            )

    st.divider()

    # Section 3: In-Form Danger Men & Upcoming Fixtures
    col_danger, col_upcoming = st.columns(2)

    with col_danger:
        st.subheader("⭐ Top In-Form Danger Men")
        st.caption("Ranked by 5-match rolling rating.")
        in_form_players = scout["top_in_form_players"]
        if in_form_players:
            p_display = pd.DataFrame(in_form_players).rename(
                columns={
                    "name": "Player",
                    "position": "Pos",
                    "style_name": "Playing Style",
                    "rolling_rating_5": "Form Rating",
                    "season_rating": "Season Rating",
                    "goals": "G",
                    "assists": "A",
                    "minutes": "Mins",
                }
            )
            st.dataframe(p_display.drop(columns=["player_id"], errors="ignore"), width="stretch", hide_index=True)
        else:
            st.info("No qualified in-form players recorded.")

    with col_upcoming:
        st.subheader("📅 Next Upcoming Fixtures")
        st.caption("Scheduled Premier League fixtures.")
        upcoming = scout["upcoming_fixtures"]
        if upcoming:
            up_df = pd.DataFrame(upcoming).rename(
                columns={
                    "gameweek": "GW",
                    "venue": "Venue",
                    "opponent_name": "Opponent",
                    "kickoff_time": "Kickoff",
                }
            )
            st.dataframe(up_df[["GW", "Venue", "Opponent", "Kickoff"]], width="stretch", hide_index=True)
        else:
            st.info("No upcoming fixtures scheduled.")


with tab_matchup:
    st.subheader("⚔️ Head-to-Head Pre-Match Tactical Comparison")
    st.caption("Side-by-side tactical breakdown for an upcoming fixture or hypothetical clash.")

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        team_a_name = st.selectbox("Select Team A (Home / Focus):", team_names, index=0)
    with col_t2:
        other_team_names = [t for t in team_names if t != team_a_name]
        team_b_name = st.selectbox("Select Team B (Away / Opponent):", other_team_names, index=0)

    team_a_id = team_options[team_a_name]
    team_b_id = team_options[team_b_name]

    matchup = scout_matchup(team_a_id, team_b_id)

    if matchup:
        st.info(f"**Tactical Preview:**\n\n{matchup['tactical_narrative']}")

        # Comparison table
        comp_df = pd.DataFrame(matchup["comparison"]).rename(
            columns={
                "Team A": team_a_name,
                "Team B": team_b_name,
            }
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

        # Head to head matches if any
        if matchup["h2h_matches"]:
            st.markdown("#### 📜 Head-to-Head Encounters This Season")
            st.dataframe(pd.DataFrame(matchup["h2h_matches"])[["gameweek", "home_name", "away_name", "score"]], width="stretch", hide_index=True)
        else:
            st.caption("No previous head-to-head fixtures played yet this season.")
    else:
        st.warning("Could not generate matchup comparison.")
