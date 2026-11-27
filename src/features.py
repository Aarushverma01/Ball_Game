"""
Feature engineering module for Premier League Football Analytics.
Builds advanced player and team feature tables:
1. player_season_features: Per-90 underlying statistics and position-adjusted rating (0-10)
2. player_form: Match-by-match player rating and 5-game rolling rating
3. team_form: Match-by-match results, points, and 5-game rolling points & goal trends
4. team_season_features: Comprehensive team statistics (home/away splits, shots, corners, discipline)
"""

import logging
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.db import DEFAULT_DB_PATH, get_connection

logger = logging.getLogger(__name__)

# Minimum minutes to be qualified for season rating leaderboard
MIN_MINUTES_QUALIFIED = 180


def calculate_player_season_rating(row: pd.Series) -> float:
    """
    Computes a position-adjusted player rating from 1.0 to 10.0 based on per-90 metrics.

    Formula Design:
    - Base rating for average Premier League regular: 5.2
    - Attackers (FWD): Weighted towards goals, xG, and box efficiency
      Rating = 5.2 + 1.8*min(G90, 1.2) + 0.9*min(xG90, 1.0) + 0.7*min(A90+xA90, 0.8)
             + 0.03*min(BPS90, 30) - 0.2*Y90 - 0.8*R90
    - Midfielders (MID): Balanced towards playmaking, transition, and goals
      Rating = 5.2 + 1.5*min(A90+xA90, 1.0) + 1.3*min(G90+xG90, 0.9) + 0.035*min(BPS90, 30)
             + 0.4*min(CS90, 0.8) - 0.2*Y90 - 0.8*R90
    - Defenders (DEF): Clean sheets, goal prevention, clearances/bps, and set-piece threat
      Rating = 5.2 + 1.8*min(CS90, 0.8) - 0.8*max(0, GC90 - 0.8) + 0.045*min(BPS90, 25)
             + 0.8*min(xGI90, 0.4) - 0.2*Y90 - 0.8*R90
    - Goalkeepers (GKP): Shot-stopping volume, clean sheets, and prevention
      Rating = 5.2 + 1.8*min(CS90, 0.8) + 0.3*min(Saves90, 5.0) - 0.8*max(0, GC90 - 0.8)
             + 0.035*min(BPS90, 25)
    All outputs are clamped strictly between 1.0 and 10.0 and rounded to 2 decimal places.
    """
    mins = row["minutes"]
    if mins < 45:
        return 5.0  # Unrated baseline for negligible sample size

    pos = row.get("position", "MID")
    gp90 = row.get("goals_p90", 0.0)
    ap90 = row.get("assists_p90", 0.0)
    xgp90 = row.get("xG_p90", 0.0)
    xap90 = row.get("xA_p90", 0.0)
    xgip90 = row.get("xGI_p90", 0.0)
    bps_p90 = row.get("bps_p90", 0.0)
    cs_p90 = row.get("clean_sheets_p90", 0.0)
    gc_p90 = row.get("goals_conceded_p90", 0.0)
    saves_p90 = row.get("saves_p90", 0.0)
    y_p90 = (row.get("yellow_cards", 0) / mins) * 90 if mins > 0 else 0.0
    r_p90 = (row.get("red_cards", 0) / mins) * 90 if mins > 0 else 0.0

    base = 5.2
    if pos == "FWD":
        score = (
            base
            + 1.8 * min(gp90, 1.2)
            + 0.9 * min(xgp90, 1.0)
            + 0.7 * min(ap90 + xap90, 0.8)
            + 0.03 * min(bps_p90, 30)
            - 0.2 * y_p90
            - 0.8 * r_p90
        )
    elif pos == "MID":
        score = (
            base
            + 1.5 * min(ap90 + xap90, 1.0)
            + 1.3 * min(gp90 + xgp90, 0.9)
            + 0.035 * min(bps_p90, 30)
            + 0.4 * min(cs_p90, 0.8)
            - 0.2 * y_p90
            - 0.8 * r_p90
        )
    elif pos == "DEF":
        score = (
            base
            + 1.8 * min(cs_p90, 0.8)
            - 0.8 * max(0.0, gc_p90 - 0.8)
            + 0.045 * min(bps_p90, 25)
            + 0.8 * min(xgip90, 0.4)
            - 0.2 * y_p90
            - 0.8 * r_p90
        )
    else:  # GKP
        score = (
            base
            + 1.8 * min(cs_p90, 0.8)
            + 0.3 * min(saves_p90, 5.0)
            - 0.8 * max(0.0, gc_p90 - 0.8)
            + 0.035 * min(bps_p90, 25)
        )

    return round(float(np.clip(score, 1.0, 10.0)), 2)


def calculate_match_rating(row: pd.Series, pos: str) -> float:
    """
    Computes a single-match performance rating (1.0 to 10.0) from match stats.
    """
    mins = row.get("minutes", 0)
    if mins <= 0:
        return 0.0

    # Base starts at 6.0 for a neutral starting performance
    base = 6.0
    g = row.get("goals", 0)
    a = row.get("assists", 0)
    xg = float(row.get("xG", 0.0) or 0.0)
    xa = float(row.get("xA", 0.0) or 0.0)
    bonus = row.get("bonus", 0)
    bps = row.get("bps", 0)
    cs = row.get("clean_sheets", 0)
    gc = row.get("goals_conceded", 0)
    yc = row.get("yellow_cards", 0)
    rc = row.get("red_cards", 0)
    saves = row.get("saves", 0)

    # Goals value by position
    if pos == "FWD":
        score = base + 1.4 * g + 0.9 * a + 0.4 * (xg + xa)
    elif pos == "MID":
        score = base + 1.6 * g + 1.1 * a + 0.5 * (xg + xa) + (0.5 if cs and mins >= 60 else 0)
    elif pos == "DEF":
        score = base + 2.0 * g + 1.2 * a + (1.0 if cs and mins >= 60 else -0.3 * max(0, gc - 1))
    else:  # GKP
        score = base + 0.25 * saves + (1.2 if cs and mins >= 60 else -0.3 * max(0, gc - 1))

    # General modifiers across all positions
    score += 0.3 * bonus + 0.02 * min(bps, 40)
    score -= 0.5 * yc + 2.5 * rc

    # Sub-60 min appearance dampening if player came on as substitute without impact
    if mins < 45 and (g + a) == 0:
        score = min(score, 6.0)

    return round(float(np.clip(score, 1.0, 10.0)), 2)


def build_player_season_features(conn: sqlite3.Connection) -> int:
    """
    Creates and populates the player_season_features table.
    """
    logger.info("Building player_season_features table...")
    players_df = pd.read_sql_query("""
        SELECT
            player_id, name, team_id, position, total_minutes AS minutes,
            goals, assists, clean_sheets, goals_conceded, yellow_cards,
            red_cards, saves, bonus, bps, total_points, xG, xA, xGI, xGC
        FROM players
    """, conn)

    if players_df.empty:
        logger.warning("No players found in database to build features.")
        return 0

    def p90(val, mins):
        return round((val / mins) * 90.0, 3) if mins > 0 else 0.0

    players_df["goals_p90"] = players_df.apply(lambda r: p90(r["goals"], r["minutes"]), axis=1)
    players_df["assists_p90"] = players_df.apply(lambda r: p90(r["assists"], r["minutes"]), axis=1)
    players_df["xG_p90"] = players_df.apply(lambda r: p90(r["xG"], r["minutes"]), axis=1)
    players_df["xA_p90"] = players_df.apply(lambda r: p90(r["xA"], r["minutes"]), axis=1)
    players_df["xGI_p90"] = players_df.apply(lambda r: p90(r["xGI"], r["minutes"]), axis=1)
    players_df["bps_p90"] = players_df.apply(lambda r: p90(r["bps"], r["minutes"]), axis=1)
    players_df["clean_sheets_p90"] = players_df.apply(lambda r: p90(r["clean_sheets"], r["minutes"]), axis=1)
    players_df["goals_conceded_p90"] = players_df.apply(lambda r: p90(r["goals_conceded"], r["minutes"]), axis=1)
    players_df["saves_p90"] = players_df.apply(lambda r: p90(r["saves"], r["minutes"]), axis=1)

    # Shots & Key Passes proxies based on underlying expected metrics (standard ~0.12 xG/shot, ~0.10 xA/key pass)
    players_df["shots_p90"] = players_df["xG_p90"].apply(lambda v: round(v / 0.12, 2) if v > 0 else 0.0)
    players_df["key_passes_p90"] = players_df["xA_p90"].apply(lambda v: round(v / 0.10, 2) if v > 0 else 0.0)

    # Qualification flag
    players_df["is_qualified"] = (players_df["minutes"] >= MIN_MINUTES_QUALIFIED).astype(int)

    # Rating
    players_df["rating"] = players_df.apply(calculate_player_season_rating, axis=1)

    # Create table
    conn.execute("DROP TABLE IF EXISTS player_season_features")
    conn.execute("""
        CREATE TABLE player_season_features (
            player_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            team_id INTEGER,
            position TEXT,
            minutes INTEGER,
            goals_p90 REAL,
            assists_p90 REAL,
            xG_p90 REAL,
            xA_p90 REAL,
            shots_p90 REAL,
            key_passes_p90 REAL,
            bps_p90 REAL,
            clean_sheets_p90 REAL,
            goals_conceded_p90 REAL,
            saves_p90 REAL,
            rating REAL,
            is_qualified INTEGER,
            FOREIGN KEY (player_id) REFERENCES players (player_id),
            FOREIGN KEY (team_id) REFERENCES teams (team_id)
        );
    """)

    cols = [
        "player_id", "name", "team_id", "position", "minutes",
        "goals_p90", "assists_p90", "xG_p90", "xA_p90",
        "shots_p90", "key_passes_p90", "bps_p90",
        "clean_sheets_p90", "goals_conceded_p90", "saves_p90",
        "rating", "is_qualified"
    ]
    players_df[cols].to_sql("player_season_features", conn, if_exists="append", index=False)
    conn.commit()
    logger.info(f"Saved {len(players_df)} rows in player_season_features.")
    return len(players_df)


def build_player_form(conn: sqlite3.Connection) -> int:
    """
    Creates and populates the player_form table with match_rating and rolling_rating_5.
    """
    logger.info("Building player_form table...")
    query = """
        SELECT
            pms.player_id, pms.fixture_id, pms.gameweek, pms.minutes,
            pms.goals, pms.assists, pms.xG, pms.xA, pms.bonus, pms.bps,
            pms.clean_sheets, pms.goals_conceded, pms.yellow_cards,
            pms.red_cards, pms.saves, p.position
        FROM player_match_stats pms
        JOIN players p ON pms.player_id = p.player_id
        JOIN fixtures f ON pms.fixture_id = f.fixture_id
        WHERE f.finished = 1
        ORDER BY pms.player_id, pms.gameweek ASC, pms.fixture_id ASC
    """
    df = pd.read_sql_query(query, conn)
    if df.empty:
        logger.warning("No player match records found for player_form.")
        return 0

    # Calculate match rating
    df["match_rating"] = df.apply(lambda r: calculate_match_rating(r, r["position"]), axis=1)

    # Calculate 5-match rolling rating per player for played matches
    records = []
    for player_id, group in df.groupby("player_id", sort=False):
        played_ratings = []
        for _, row in group.iterrows():
            m_rating = row["match_rating"]
            mins = row["minutes"]
            if mins > 0:
                played_ratings.append(m_rating)

            # Rolling average of up to last 5 matches played
            if played_ratings:
                window = played_ratings[-5:]
                rolling_5 = round(float(np.mean(window)), 2)
            else:
                rolling_5 = m_rating

            records.append({
                "player_id": int(row["player_id"]),
                "fixture_id": int(row["fixture_id"]),
                "gameweek": int(row["gameweek"]),
                "match_rating": float(m_rating),
                "rolling_rating_5": float(rolling_5),
            })

    form_df = pd.DataFrame(records)

    conn.execute("DROP TABLE IF EXISTS player_form")
    conn.execute("""
        CREATE TABLE player_form (
            player_id INTEGER,
            fixture_id INTEGER,
            gameweek INTEGER,
            match_rating REAL,
            rolling_rating_5 REAL,
            PRIMARY KEY (player_id, fixture_id),
            FOREIGN KEY (player_id) REFERENCES players (player_id),
            FOREIGN KEY (fixture_id) REFERENCES fixtures (fixture_id)
        );
    """)

    form_df.to_sql("player_form", conn, if_exists="append", index=False)
    conn.commit()
    logger.info(f"Saved {len(form_df)} rows in player_form.")
    return len(form_df)


def build_team_form(conn: sqlite3.Connection) -> int:
    """
    Creates and populates the team_form table with match results and 5-game rolling points & goals.
    """
    logger.info("Building team_form table...")
    # Gather home and away team outcomes from finished fixtures
    query = """
        SELECT
            fixture_id, gameweek, kickoff_time,
            home_team_id, away_team_id, home_score, away_score
        FROM fixtures
        WHERE finished = 1
        ORDER BY gameweek ASC, kickoff_time ASC, fixture_id ASC
    """
    fixtures_df = pd.read_sql_query(query, conn)
    if fixtures_df.empty:
        logger.warning("No finished fixtures for team_form.")
        return 0

    team_matches = []
    for _, f in fixtures_df.iterrows():
        fid = int(f["fixture_id"])
        gw = int(f["gameweek"])
        hid = int(f["home_team_id"])
        aid = int(f["away_team_id"])
        hs = int(f["home_score"])
        as_score = int(f["away_score"])

        # Home team perspective
        if hs > as_score:
            h_res, h_pts = "W", 3
            a_res, a_pts = "L", 0
        elif hs < as_score:
            h_res, h_pts = "L", 0
            a_res, a_pts = "W", 3
        else:
            h_res, h_pts = "D", 1
            a_res, a_pts = "D", 1

        team_matches.append({
            "team_id": hid,
            "fixture_id": fid,
            "gameweek": gw,
            "result": h_res,
            "points": h_pts,
            "gf": hs,
            "ga": as_score,
        })
        team_matches.append({
            "team_id": aid,
            "fixture_id": fid,
            "gameweek": gw,
            "result": a_res,
            "points": a_pts,
            "gf": as_score,
            "ga": hs,
        })

    matches_df = pd.DataFrame(team_matches)

    # Compute rolling 5 stats for each team
    rows = []
    for team_id, group in matches_df.groupby("team_id"):
        group = group.sort_values(by=["gameweek", "fixture_id"])
        recent_pts = []
        recent_gf = []
        recent_ga = []

        for _, row in group.iterrows():
            recent_pts.append(row["points"])
            recent_gf.append(row["gf"])
            recent_ga.append(row["ga"])

            # 5-match window
            w_pts = recent_pts[-5:]
            w_gf = recent_gf[-5:]
            w_ga = recent_ga[-5:]

            rows.append({
                "team_id": int(row["team_id"]),
                "fixture_id": int(row["fixture_id"]),
                "gameweek": int(row["gameweek"]),
                "result": row["result"],
                "points": int(row["points"]),
                "rolling_points_5": int(sum(w_pts)),
                "rolling_goals_for_5": int(sum(w_gf)),
                "rolling_goals_against_5": int(sum(w_ga)),
            })

    team_form_df = pd.DataFrame(rows)

    conn.execute("DROP TABLE IF EXISTS team_form")
    conn.execute("""
        CREATE TABLE team_form (
            team_id INTEGER,
            fixture_id INTEGER,
            gameweek INTEGER,
            result TEXT,
            points INTEGER,
            rolling_points_5 REAL,
            rolling_goals_for_5 REAL,
            rolling_goals_against_5 REAL,
            PRIMARY KEY (team_id, fixture_id),
            FOREIGN KEY (team_id) REFERENCES teams (team_id),
            FOREIGN KEY (fixture_id) REFERENCES fixtures (fixture_id)
        );
    """)

    team_form_df.to_sql("team_form", conn, if_exists="append", index=False)
    conn.commit()
    logger.info(f"Saved {len(team_form_df)} rows in team_form.")
    return len(team_form_df)


def build_team_season_features(conn: sqlite3.Connection) -> int:
    """
    Creates and populates the team_season_features table with overall records,
    home/away splits, and match style statistics (shots, corners, cards).
    """
    logger.info("Building team_season_features table...")
    teams_df = pd.read_sql_query("SELECT team_id, name FROM teams", conn)
    fixtures_df = pd.read_sql_query("SELECT * FROM fixtures WHERE finished = 1", conn)

    if teams_df.empty or fixtures_df.empty:
        logger.warning("Missing teams or fixtures to build team_season_features.")
        return 0

    # Team match stats (shots, corners, cards)
    match_stats_df = pd.read_sql_query("""
        SELECT
            team_id,
            COUNT(*) AS stat_matches,
            SUM(shots) AS total_shots,
            SUM(shots_on_target) AS total_sot,
            SUM(corners) AS total_corners,
            SUM(yellow) AS total_yellow,
            SUM(red) AS total_red
        FROM team_match_stats
        GROUP BY team_id
    """, conn)
    stats_map = match_stats_df.set_index("team_id").to_dict(orient="index") if not match_stats_df.empty else {}

    results = []
    for _, t in teams_df.iterrows():
        tid = int(t["team_id"])

        home_matches = fixtures_df[fixtures_df["home_team_id"] == tid]
        away_matches = fixtures_df[fixtures_df["away_team_id"] == tid]

        h_played = len(home_matches)
        a_played = len(away_matches)
        played = h_played + a_played

        if played == 0:
            continue

        h_gf = int(home_matches["home_score"].sum())
        h_ga = int(home_matches["away_score"].sum())
        a_gf = int(away_matches["away_score"].sum())
        a_ga = int(away_matches["home_score"].sum())

        gf = h_gf + a_gf
        ga = h_ga + a_ga
        gd = gf - ga

        h_wins = int((home_matches["home_score"] > home_matches["away_score"]).sum())
        h_draws = int((home_matches["home_score"] == home_matches["away_score"]).sum())
        h_losses = int((home_matches["home_score"] < home_matches["away_score"]).sum())
        h_points = h_wins * 3 + h_draws

        a_wins = int((away_matches["away_score"] > away_matches["home_score"]).sum())
        a_draws = int((away_matches["away_score"] == away_matches["home_score"]).sum())
        a_losses = int((away_matches["away_score"] < away_matches["home_score"]).sum())
        a_points = a_wins * 3 + a_draws

        wins = h_wins + a_wins
        draws = h_draws + a_draws
        losses = h_losses + a_losses
        points = wins * 3 + draws

        # Clean sheets
        h_cs = int((home_matches["away_score"] == 0).sum())
        a_cs = int((away_matches["home_score"] == 0).sum())
        clean_sheets = h_cs + a_cs

        # Match stats from team_match_stats
        st = stats_map.get(tid, {})
        shots = st.get("total_shots", 0)
        sot = st.get("total_sot", 0)
        corners = st.get("total_corners", 0)
        yellows = st.get("total_yellow", 0)
        reds = st.get("total_red", 0)

        shots_p_match = round(shots / played, 2) if played > 0 else 0.0
        sot_p_match = round(sot / played, 2) if played > 0 else 0.0
        corners_p_match = round(corners / played, 2) if played > 0 else 0.0
        yellow_p_match = round(yellows / played, 2) if played > 0 else 0.0
        red_p_match = round(reds / played, 2) if played > 0 else 0.0
        pts_p_match = round(points / played, 2) if played > 0 else 0.0

        results.append({
            "team_id": tid,
            "played": played,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "points": points,
            "goals_for": gf,
            "goals_against": ga,
            "goal_difference": gd,
            "home_points": h_points,
            "away_points": a_points,
            "shots_p_match": shots_p_match,
            "shots_on_target_p_match": sot_p_match,
            "corners_p_match": corners_p_match,
            "yellow_cards_p_match": yellow_p_match,
            "red_cards_p_match": red_p_match,
            "clean_sheets": clean_sheets,
            "points_p_match": pts_p_match,
        })

    season_df = pd.DataFrame(results).sort_values(by=["points", "goal_difference", "goals_for"], ascending=False)

    conn.execute("DROP TABLE IF EXISTS team_season_features")
    conn.execute("""
        CREATE TABLE team_season_features (
            team_id INTEGER PRIMARY KEY,
            played INTEGER,
            wins INTEGER,
            draws INTEGER,
            losses INTEGER,
            points INTEGER,
            goals_for INTEGER,
            goals_against INTEGER,
            goal_difference INTEGER,
            home_points INTEGER,
            away_points INTEGER,
            shots_p_match REAL,
            shots_on_target_p_match REAL,
            corners_p_match REAL,
            yellow_cards_p_match REAL,
            red_cards_p_match REAL,
            clean_sheets INTEGER,
            points_p_match REAL,
            FOREIGN KEY (team_id) REFERENCES teams (team_id)
        );
    """)

    season_df.to_sql("team_season_features", conn, if_exists="append", index=False)
    conn.commit()
    logger.info(f"Saved {len(season_df)} rows in team_season_features.")
    return len(season_df)


def build_all_features(db_path: str | Path | None = None) -> None:
    """
    Builds and populates all 4 required feature tables in the database:
    1. player_season_features
    2. player_form
    3. team_form
    4. team_season_features
    """
    logger.info("Starting feature engineering pipeline...")
    conn = get_connection(db_path)
    try:
        n_p_season = build_player_season_features(conn)
        n_p_form = build_player_form(conn)
        n_t_form = build_team_form(conn)
        n_t_season = build_team_season_features(conn)

        logger.info(
            f"Feature engineering complete: {n_p_season} player features, "
            f"{n_p_form} player form rows, {n_t_form} team form rows, "
            f"{n_t_season} team season rows."
        )
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    build_all_features()

