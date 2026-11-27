"""
Premier League Football Analytics App
Step 1: Setup and Data Collection Dashboard
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collector import download_all
from src.db import DEFAULT_DB_PATH, get_connection
from src.updater import update_data

# Page configuration
st.set_page_config(
    page_title="Premier League Football Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border: 1px solid #e9ecef;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 600;
        background-color: #d1e7dd;
        color: #0f5132;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar
st.sidebar.title("⚽ PL Analytics")
st.sidebar.markdown("**Step 5 of 5 (Complete)**: Styles, Similar Players & Scouting")
st.sidebar.divider()

st.sidebar.subheader("Data Controls")
if st.sidebar.button("🔄 Check & Update Data", use_container_width=True):
    with st.spinner("Checking for new matches & running pipeline..."):
        try:
            update_log = update_data()
            st.sidebar.info(update_log)
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Update error: {e}")

st.sidebar.divider()
st.sidebar.markdown(
    """
    **Project Roadmap:**
    - ✅ **Step 1:** Setup, Data Download & Database
    - ✅ **Step 2:** Match Updater & Feature Engineering
    - ✅ **Step 3:** Team, Player & Compare Pages
    - ✅ **Step 4:** Playing Style Clustering & Opponent Scouting
    - ✅ **Step 5:** Match Predictor, Polish & GitHub Actions
    """
)

# Main Page Header
st.title("⚽ Premier League Football Analytics")
st.markdown(
    "<div><span class='status-badge'>✅ All 5 Steps Complete</span> &nbsp; "
    "<span>Full-Season Analytics: Team Profiling · Player Archetypes · Opponent Scouting · Match Predictor</span></div>",
    unsafe_allow_html=True,
)
st.write("")

# Quick Navigation Callouts — 7 pages
nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)
with nav_col1:
    st.info("🛡️ **Teams**\n\nClub form, tactical style vs league average, squad list.")
with nav_col2:
    st.info("👟 **Player Profile**\n\nArchetype badge, radar chart, form, style twins.")
with nav_col3:
    st.info("⚖️ **Compare**\n\nPlayer vs Player and Team vs Team breakdown.")
with nav_col4:
    st.info("🎯 **Opponent Scout**\n\nTactical dossier, strengths/weaknesses, danger men.")
st.write("")
nav_col5, nav_col6, nav_col7, _ = st.columns(4)
with nav_col5:
    st.info("🎨 **Playing Styles**\n\nK-Means cluster scatter maps, archetype profiles.")
with nav_col6:
    st.info("🔮 **Match Predictor**\n\nHome Win / Draw / Away Win probabilities + factors.")
with nav_col7:
    st.info("ℹ️ **About & Data**\n\nSources, rating formula, limitations, architecture.")
st.write("")

# Check database existence
if not DEFAULT_DB_PATH.exists():
    st.warning("⚠️ Database (`data/football.db`) has not been created yet.")
    if st.button("🚀 Run Initial Data Download"):
        with st.spinner("Initializing database and fetching all records..."):
            download_all()
            st.success("Database created and populated!")
            st.rerun()
else:
    conn = get_connection()
    try:
        # Load Metadata
        meta_dict = {}
        try:
            meta_df = pd.read_sql_query("SELECT * FROM meta", conn)
            meta_dict = dict(zip(meta_df["key"], meta_df["value"]))
        except Exception:
            pass

        season_str = meta_dict.get("season", "2026/27")
        last_updated_raw = meta_dict.get("last_updated", "")
        if last_updated_raw:
            try:
                dt = datetime.fromisoformat(last_updated_raw)
                last_updated_formatted = dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            except Exception:
                last_updated_formatted = last_updated_raw[:19]
        else:
            last_updated_formatted = "Recently"

        # Count records
        try:
            n_teams = pd.read_sql_query("SELECT COUNT(*) AS c FROM teams", conn)["c"][0]
            n_players = pd.read_sql_query("SELECT COUNT(*) AS c FROM players", conn)["c"][0]
            n_fixtures_done = pd.read_sql_query("SELECT COUNT(*) AS c FROM fixtures WHERE finished = 1", conn)["c"][0]
            n_fixtures_total = pd.read_sql_query("SELECT COUNT(*) AS c FROM fixtures", conn)["c"][0]
            n_player_matches = pd.read_sql_query("SELECT COUNT(*) AS c FROM player_match_stats", conn)["c"][0]
        except Exception as e:
            st.error(f"Error querying database: {e}")
            n_teams, n_players, n_fixtures_done, n_fixtures_total, n_player_matches = 0, 0, 0, 0, 0

        # Top Metric Cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Season", season_str)
        with col2:
            st.metric("Teams", f"{n_teams} Clubs")
        with col3:
            st.metric("Players Loaded", f"{n_players}")
        with col4:
            st.metric("Matches Played", f"{n_fixtures_done} / {n_fixtures_total}")

        st.caption(f"🕒 Database last synced: **{last_updated_formatted}** | Storage: `{DEFAULT_DB_PATH}`")
        st.divider()

        # Tabs
        tab_ratings, tab_standings, tab_form, tab_overview = st.tabs(
            [
                "⭐ Player Ratings & Features",
                "🏆 Team Standings & Style",
                "📈 Form Tracker (Rolling 5)",
                "📊 Database Health (10 Tables)",
            ]
        )

        with tab_ratings:
            st.subheader("Player Season Features & Position-Adjusted Ratings")
            st.markdown(
                "Custom **0–10 rating** based on position-weighted per-90 metrics (goals/xG for forwards, "
                "assists/xA for midfielders, clean sheets/defense for defenders, saves for goalkeepers)."
            )

            # Check if player_season_features exists
            try:
                features_df = pd.read_sql_query(
                    """
                    SELECT
                        psf.name AS Player,
                        t.name AS Club,
                        psf.position AS Pos,
                        psf.minutes AS Minutes,
                        psf.goals_p90 AS [Goals/90],
                        psf.assists_p90 AS [Assists/90],
                        psf.xG_p90 AS [xG/90],
                        psf.xA_p90 AS [xA/90],
                        psf.shots_p90 AS [Shots/90],
                        psf.key_passes_p90 AS [KeyPass/90],
                        psf.rating AS Rating
                    FROM player_season_features psf
                    JOIN teams t ON psf.team_id = t.team_id
                    WHERE psf.is_qualified = 1
                    ORDER BY psf.rating DESC
                    """,
                    conn,
                )
                features_df.index = range(1, len(features_df) + 1)
                features_df.index.name = "Rank"

                # Position filter
                selected_pos = st.multiselect(
                    "Filter by Position:",
                    options=["All", "FWD", "MID", "DEF", "GKP"],
                    default=["All"],
                )
                if "All" not in selected_pos and selected_pos:
                    filtered_df = features_df[features_df["Pos"].isin(selected_pos)]
                else:
                    filtered_df = features_df

                try:
                    st.dataframe(filtered_df, width="stretch")
                except TypeError:
                    st.dataframe(filtered_df, use_container_width=True)
            except Exception as e:
                st.warning(f"Feature tables not built yet. Run updater or pipeline: {e}")

        with tab_standings:
            st.subheader(f"Team Season Features & Performance ({season_str})")
            try:
                teams_feat_df = pd.read_sql_query(
                    """
                    SELECT
                        t.name AS Club,
                        tsf.played AS P,
                        tsf.wins AS W,
                        tsf.draws AS D,
                        tsf.losses AS L,
                        tsf.points AS Pts,
                        tsf.goals_for AS GF,
                        tsf.goals_against AS GA,
                        tsf.goal_difference AS GD,
                        tsf.home_points AS [Home Pts],
                        tsf.away_points AS [Away Pts],
                        tsf.shots_p_match AS [Shots/M],
                        tsf.shots_on_target_p_match AS [SoT/M],
                        tsf.corners_p_match AS [Corners/M],
                        tsf.clean_sheets AS CS
                    FROM team_season_features tsf
                    JOIN teams t ON tsf.team_id = t.team_id
                    ORDER BY tsf.points DESC, tsf.goal_difference DESC, tsf.goals_for DESC
                    """,
                    conn,
                )
                teams_feat_df.index = range(1, len(teams_feat_df) + 1)
                teams_feat_df.index.name = "Pos"
                try:
                    st.dataframe(teams_feat_df, width="stretch")
                except TypeError:
                    st.dataframe(teams_feat_df, use_container_width=True)
            except Exception as e:
                st.warning(f"Team features not loaded: {e}")

        with tab_form:
            st.subheader("Rolling 5-Match Form Trends")
            form_col1, form_col2 = st.columns(2)

            with form_col1:
                st.markdown("#### Team Form (Rolling 5 Points)")
                try:
                    team_list = pd.read_sql_query("SELECT team_id, name FROM teams ORDER BY name", conn)
                    selected_team_name = st.selectbox("Select Team:", team_list["name"].tolist())
                    sel_team_id = int(team_list[team_list["name"] == selected_team_name]["team_id"].values[0])

                    tf_df = pd.read_sql_query(
                        """
                        SELECT
                            gameweek AS GW,
                            result AS Result,
                            points AS Points,
                            rolling_points_5 AS [Rolling 5 Pts],
                            rolling_goals_for_5 AS [Rolling 5 GF],
                            rolling_goals_against_5 AS [Rolling 5 GA]
                        FROM team_form
                        WHERE team_id = ?
                        ORDER BY gameweek ASC
                        """,
                        conn,
                        params=(sel_team_id,),
                    )
                    try:
                        st.dataframe(tf_df, width="stretch", hide_index=True)
                    except TypeError:
                        st.dataframe(tf_df, use_container_width=True, hide_index=True)
                except Exception as e:
                    st.warning(f"Team form unavailable: {e}")

            with form_col2:
                st.markdown("#### Player Form (Rolling 5 Rating)")
                try:
                    top_players_list = pd.read_sql_query(
                        """
                        SELECT p.player_id, p.name || ' (' || t.short_name || ')' AS label
                        FROM players p
                        JOIN teams t ON p.team_id = t.team_id
                        WHERE p.total_minutes >= 180
                        ORDER BY p.name ASC
                        """,
                        conn,
                    )
                    selected_player_label = st.selectbox("Select Player:", top_players_list["label"].tolist())
                    sel_player_id = int(top_players_list[top_players_list["label"] == selected_player_label]["player_id"].values[0])

                    pf_df = pd.read_sql_query(
                        """
                        SELECT
                            pms.gameweek AS GW,
                            pms.minutes AS Mins,
                            pms.goals AS G,
                            pms.assists AS A,
                            pf.match_rating AS [Match Rating],
                            pf.rolling_rating_5 AS [Rolling 5 Rating]
                        FROM player_form pf
                        JOIN player_match_stats pms ON pf.player_id = pms.player_id AND pf.fixture_id = pms.fixture_id
                        WHERE pf.player_id = ?
                        ORDER BY pms.gameweek ASC
                        """,
                        conn,
                        params=(sel_player_id,),
                    )
                    try:
                        st.dataframe(pf_df, width="stretch", hide_index=True)
                    except TypeError:
                        st.dataframe(pf_df, use_container_width=True, hide_index=True)
                except Exception as e:
                    st.warning(f"Player form unavailable: {e}")

        with tab_overview:
            st.subheader("Database Schema & Health Check")
            st.markdown("All **10 database tables** (6 core + 4 feature tables) are initialized:")

            # Query counts for all 10 tables
            all_tables = [
                ("teams", "Core clubs records and strength ratings"),
                ("players", "Player season totals, prices, and positions"),
                ("fixtures", "Complete match schedule and finished scores"),
                ("player_match_stats", "Per-player match-by-match performance stats"),
                ("team_match_stats", "Per-team match stats (shots, corners, cards)"),
                ("meta", "Execution metadata and timestamps"),
                ("player_season_features", "Per-90 underlying stats and custom rating (0-10)"),
                ("player_form", "Match ratings and 5-game rolling rating per player"),
                ("team_form", "Match results, points, and 5-game rolling form per team"),
                ("team_season_features", "Season stats, home/away points, and style metrics"),
            ]

            table_rows = []
            for t_name, t_desc in all_tables:
                try:
                    c = pd.read_sql_query(f"SELECT COUNT(*) AS c FROM {t_name}", conn)["c"][0]
                except Exception:
                    c = 0
                table_rows.append((t_name, t_desc, c))

            summary_df = pd.DataFrame(table_rows, columns=["Table Name", "Description", "Row Count"])
            try:
                st.dataframe(summary_df, width="stretch", hide_index=True)
            except TypeError:
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

    finally:
        conn.close()
