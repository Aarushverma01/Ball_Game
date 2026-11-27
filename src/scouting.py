"""
Scouting module for Premier League Football Analytics.
Provides:
1. scout_team(team_id): Comprehensive tactical profile of an opponent or team,
   including recent form, home vs away records, top in-form players,
   statistical strengths/weaknesses compared to league average,
   upcoming fixtures, and an automated natural English scout report.
2. scout_matchup(team_a_id, team_b_id): Head-to-head comparative analysis
   between two teams for pre-match tactical planning.
"""

import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.db import DEFAULT_DB_PATH, get_connection

logger = logging.getLogger(__name__)


def get_league_averages(conn: sqlite3.Connection) -> Dict[str, float]:
    """
    Computes league-wide per-match averages from team_season_features.
    """
    df = pd.read_sql_query("SELECT * FROM team_season_features", conn)
    if df.empty:
        return {}

    averages = {
        "points_p_match": float(df["points_p_match"].mean()),
        "goals_for_p_match": float((df["goals_for"] / df["played"].clip(lower=1)).mean()),
        "goals_against_p_match": float((df["goals_against"] / df["played"].clip(lower=1)).mean()),
        "clean_sheets_p_match": float((df["clean_sheets"] / df["played"].clip(lower=1)).mean()),
        "shots_p_match": float(df["shots_p_match"].mean()),
        "shots_on_target_p_match": float(df["shots_on_target_p_match"].mean()),
        "corners_p_match": float(df["corners_p_match"].mean()),
        "yellow_cards_p_match": float(df["yellow_cards_p_match"].mean()),
    }
    return averages


def scout_team(team_id: int, db_path: str | Path | None = None) -> Dict[str, Any]:
    """
    Builds a full tactical scouting report for a Premier League club.

    Parameters:
        team_id: FPL ID of the team
        db_path: Path to database file

    Returns:
        Dict containing:
        - team_id, team_name, short_name, rank
        - overall_record: played, wins, draws, losses, points, GF, GA, GD, points_p_match
        - recent_form: last 5 matches with opponent, score, venue, result, points
        - home_away_record: separate home and away performance records
        - top_in_form_players: top 3 players by recent form rating
        - strengths_and_weaknesses: top 3 strengths and top 3 weaknesses vs league average
        - upcoming_fixtures: next upcoming matches
        - summary: natural English narrative scouting report
    """
    conn = get_connection(db_path)
    try:
        # 1. Team basic info & league ranking
        league_table = pd.read_sql_query("""
            SELECT
                tsf.team_id,
                t.name AS team_name,
                t.short_name,
                tsf.played,
                tsf.wins,
                tsf.draws,
                tsf.losses,
                tsf.points,
                tsf.goals_for,
                tsf.goals_against,
                tsf.goal_difference,
                tsf.points_p_match,
                tsf.shots_p_match,
                tsf.shots_on_target_p_match,
                tsf.corners_p_match,
                tsf.clean_sheets,
                tsf.yellow_cards_p_match
            FROM team_season_features tsf
            JOIN teams t ON tsf.team_id = t.team_id
            ORDER BY tsf.points DESC, tsf.goal_difference DESC, tsf.goals_for DESC
        """, conn)

        if league_table.empty or team_id not in league_table["team_id"].values:
            logger.warning(f"Team {team_id} not found in team_season_features.")
            return {}

        league_table["rank"] = range(1, len(league_table) + 1)
        team_row = league_table[league_table["team_id"] == team_id].iloc[0]
        rank = int(team_row["rank"])
        team_name = str(team_row["team_name"])
        short_name = str(team_row["short_name"])

        overall_record = {
            "played": int(team_row["played"]),
            "wins": int(team_row["wins"]),
            "draws": int(team_row["draws"]),
            "losses": int(team_row["losses"]),
            "points": int(team_row["points"]),
            "goals_for": int(team_row["goals_for"]),
            "goals_against": int(team_row["goals_against"]),
            "goal_difference": int(team_row["goal_difference"]),
            "points_p_match": round(float(team_row["points_p_match"]), 2),
        }

        # 2. Recent form (last 5 finished matches)
        matches_query = """
            SELECT
                f.fixture_id,
                f.gameweek,
                f.kickoff_time,
                f.home_team_id,
                f.away_team_id,
                f.home_score,
                f.away_score,
                th.name AS home_team_name,
                th.short_name AS home_short,
                ta.name AS away_team_name,
                ta.short_name AS away_short
            FROM fixtures f
            JOIN teams th ON f.home_team_id = th.team_id
            JOIN teams ta ON f.away_team_id = ta.team_id
            WHERE (f.home_team_id = ? OR f.away_team_id = ?) AND f.finished = 1
            ORDER BY f.kickoff_time DESC, f.gameweek DESC
            LIMIT 5
        """
        recent_matches_df = pd.read_sql_query(matches_query, conn, params=(team_id, team_id))

        recent_form = []
        form_points = 0
        form_gf = 0
        form_ga = 0

        # Read in chronological order for form tracking
        for _, m in recent_matches_df.iloc[::-1].iterrows():
            is_home = (m["home_team_id"] == team_id)
            if is_home:
                gf = int(m["home_score"]) if pd.notna(m["home_score"]) else 0
                ga = int(m["away_score"]) if pd.notna(m["away_score"]) else 0
                opp_id = int(m["away_team_id"])
                opp_name = str(m["away_team_name"])
                opp_short = str(m["away_short"])
                venue = "H"
                score_str = f"{gf}-{ga}"
            else:
                gf = int(m["away_score"]) if pd.notna(m["away_score"]) else 0
                ga = int(m["home_score"]) if pd.notna(m["home_score"]) else 0
                opp_id = int(m["home_team_id"])
                opp_name = str(m["home_team_name"])
                opp_short = str(m["home_short"])
                venue = "A"
                score_str = f"{gf}-{ga}"

            if gf > ga:
                res = "W"
                pts = 3
            elif gf == ga:
                res = "D"
                pts = 1
            else:
                res = "L"
                pts = 0

            form_points += pts
            form_gf += gf
            form_ga += ga

            recent_form.append({
                "fixture_id": int(m["fixture_id"]),
                "gameweek": int(m["gameweek"]) if pd.notna(m["gameweek"]) else 0,
                "venue": venue,
                "is_home": is_home,
                "opponent_id": opp_id,
                "opponent_name": opp_name,
                "opponent_short": opp_short,
                "score": score_str,
                "goals_for": gf,
                "goals_against": ga,
                "result": res,
                "points": pts,
            })

        # 3. Home vs Away breakdown
        ha_query = """
            SELECT
                is_home,
                COUNT(*) AS played,
                SUM(CASE WHEN goals_for > goals_against THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN goals_for = goals_against THEN 1 ELSE 0 END) AS draws,
                SUM(CASE WHEN goals_for < goals_against THEN 1 ELSE 0 END) AS losses,
                SUM(goals_for) AS goals_for,
                SUM(goals_against) AS goals_against,
                SUM(CASE WHEN goals_for > goals_against THEN 3 WHEN goals_for = goals_against THEN 1 ELSE 0 END) AS points
            FROM team_match_stats
            WHERE team_id = ?
            GROUP BY is_home
        """
        ha_df = pd.read_sql_query(ha_query, conn, params=(team_id,))

        home_record = {"played": 0, "wins": 0, "draws": 0, "losses": 0, "goals_for": 0, "goals_against": 0, "goal_diff": 0, "points": 0, "points_p_match": 0.0, "win_pct": 0.0}
        away_record = {"played": 0, "wins": 0, "draws": 0, "losses": 0, "goals_for": 0, "goals_against": 0, "goal_diff": 0, "points": 0, "points_p_match": 0.0, "win_pct": 0.0}

        for _, r in ha_df.iterrows():
            rec = {
                "played": int(r["played"]),
                "wins": int(r["wins"]),
                "draws": int(r["draws"]),
                "losses": int(r["losses"]),
                "goals_for": int(r["goals_for"]),
                "goals_against": int(r["goals_against"]),
                "goal_diff": int(r["goals_for"] - r["goals_against"]),
                "points": int(r["points"]),
                "points_p_match": round(float(r["points"]) / max(int(r["played"]), 1), 2),
                "win_pct": round((float(r["wins"]) / max(int(r["played"]), 1)) * 100, 1),
            }
            if r["is_home"] == 1:
                home_record = rec
            else:
                away_record = rec

        # 4. Top 3 in-form players
        # Find player's latest rolling_rating_5 from player_form
        in_form_query = """
            SELECT
                p.player_id,
                p.name,
                p.position,
                COALESCE(ps.style_name, 'Unassigned') AS style_name,
                pf.rolling_rating_5,
                p.goals,
                p.assists,
                p.total_minutes AS minutes,
                psf.rating AS season_rating
            FROM player_form pf
            JOIN players p ON pf.player_id = p.player_id
            JOIN player_season_features psf ON p.player_id = psf.player_id
            LEFT JOIN player_styles ps ON p.player_id = ps.player_id
            WHERE p.team_id = ?
              AND p.total_minutes >= 180
              AND pf.gameweek = (SELECT MAX(gameweek) FROM player_form WHERE player_id = p.player_id)
            ORDER BY pf.rolling_rating_5 DESC
            LIMIT 3
        """
        in_form_df = pd.read_sql_query(in_form_query, conn, params=(team_id,))
        top_in_form = []
        for _, p_row in in_form_df.iterrows():
            top_in_form.append({
                "player_id": int(p_row["player_id"]),
                "name": str(p_row["name"]),
                "position": str(p_row["position"]),
                "style_name": str(p_row["style_name"]),
                "rolling_rating_5": round(float(p_row["rolling_rating_5"]), 2),
                "season_rating": round(float(p_row["season_rating"]), 2),
                "goals": int(p_row["goals"]),
                "assists": int(p_row["assists"]),
                "minutes": int(p_row["minutes"]),
            })

        # 5. Strengths & Weaknesses (compared with league average)
        league_avgs = get_league_averages(conn)
        played = max(int(team_row["played"]), 1)

        team_metrics = {
            "points_p_match": {"val": float(team_row["points_p_match"]), "label": "Points Per Match", "higher_better": True},
            "goals_for_p_match": {"val": float(team_row["goals_for"]) / played, "label": "Goals Scored Per Match", "higher_better": True},
            "goals_against_p_match": {"val": float(team_row["goals_against"]) / played, "label": "Defensive Solidity (Fewer Conceded)", "higher_better": False},
            "clean_sheets_p_match": {"val": float(team_row["clean_sheets"]) / played, "label": "Clean Sheet Rate", "higher_better": True},
            "shots_p_match": {"val": float(team_row["shots_p_match"]), "label": "Shots Created Per Match", "higher_better": True},
            "shots_on_target_p_match": {"val": float(team_row["shots_on_target_p_match"]), "label": "Shots On Target Per Match", "higher_better": True},
            "corners_p_match": {"val": float(team_row["corners_p_match"]), "label": "Corners Won Per Match", "higher_better": True},
            "yellow_cards_p_match": {"val": float(team_row["yellow_cards_p_match"]), "label": "Disciplinary Record (Fewer Cards)", "higher_better": False},
        }

        comparison_list = []
        for metric_key, info in team_metrics.items():
            team_val = info["val"]
            lg_avg = league_avgs.get(metric_key, 0.0)
            if lg_avg > 0:
                if info["higher_better"]:
                    pct_diff = ((team_val - lg_avg) / lg_avg) * 100
                else:
                    # Conceded / Cards: lower than average is a positive strength
                    pct_diff = ((lg_avg - team_val) / lg_avg) * 100
            else:
                pct_diff = 0.0

            comparison_list.append({
                "metric_key": metric_key,
                "label": info["label"],
                "team_value": round(team_val, 2),
                "league_avg": round(lg_avg, 2),
                "diff_pct": round(pct_diff, 1),
                "is_positive": pct_diff >= 0,
            })

        # Sort by diff_pct descending
        comparison_list.sort(key=lambda x: x["diff_pct"], reverse=True)
        top_strengths = comparison_list[:3]
        top_weaknesses = comparison_list[-3:][::-1]  # Most negative first

        # 6. Upcoming fixtures
        upcoming_query = """
            SELECT
                f.fixture_id,
                f.gameweek,
                f.kickoff_time,
                f.home_team_id,
                f.away_team_id,
                th.name AS home_team_name,
                th.short_name AS home_short,
                ta.name AS away_team_name,
                ta.short_name AS away_short
            FROM fixtures f
            JOIN teams th ON f.home_team_id = th.team_id
            JOIN teams ta ON f.away_team_id = ta.team_id
            WHERE (f.home_team_id = ? OR f.away_team_id = ?) AND f.finished = 0
            ORDER BY f.kickoff_time ASC, f.gameweek ASC
            LIMIT 5
        """
        upcoming_df = pd.read_sql_query(upcoming_query, conn, params=(team_id, team_id))
        upcoming_fixtures = []
        for _, u in upcoming_df.iterrows():
            is_h = (u["home_team_id"] == team_id)
            upcoming_fixtures.append({
                "fixture_id": int(u["fixture_id"]),
                "gameweek": int(u["gameweek"]) if pd.notna(u["gameweek"]) else 0,
                "kickoff_time": str(u["kickoff_time"]) if pd.notna(u["kickoff_time"]) else "",
                "venue": "H" if is_h else "A",
                "is_home": is_h,
                "opponent_id": int(u["away_team_id"] if is_h else u["home_team_id"]),
                "opponent_name": str(u["away_team_name"] if is_h else u["home_team_name"]),
                "opponent_short": str(u["away_short"] if is_h else u["home_short"]),
            })

        # 7. Generate natural English narrative scouting report
        summary_lines = []

        # Sentence 1: Position and overall trajectory
        summary_lines.append(
            f"{team_name} currently occupy position #{rank} in the Premier League table with "
            f"{overall_record['points']} points from {overall_record['played']} fixtures "
            f"({overall_record['wins']}W, {overall_record['draws']}D, {overall_record['losses']}L) "
            f"and a goal difference of {overall_record['goal_difference']:+d}."
        )

        # Sentence 2: Recent form
        w_count = sum(1 for m in recent_form if m["result"] == "W")
        d_count = sum(1 for m in recent_form if m["result"] == "D")
        l_count = sum(1 for m in recent_form if m["result"] == "L")
        form_seq = "".join(m["result"] for m in recent_form)
        if l_count == 0:
            form_desc = f"are unbeaten across their last {len(recent_form)} matches"
        elif w_count >= 4:
            form_desc = f"are on an outstanding run of {w_count} wins in their last {len(recent_form)} games"
        elif w_count == 0:
            form_desc = f"are currently enduring a difficult run without a win in {len(recent_form)} games"
        else:
            form_desc = f"have taken {form_points} points from their last {len(recent_form)} fixtures ({w_count}W-{d_count}D-{l_count}L)"
        summary_lines.append(f"In terms of momentum, they {form_desc} (recent form: {form_seq}).")

        # Sentence 3: Home vs Away disparity
        h_ppm = home_record["points_p_match"]
        a_ppm = away_record["points_p_match"]
        if h_ppm >= a_ppm + 0.6:
            venue_desc = (
                f"They demonstrate a pronounced home advantage, collecting {h_ppm} points per match at home "
                f"({home_record['wins']} wins from {home_record['played']}) compared to {a_ppm} on their travels."
            )
        elif a_ppm >= h_ppm + 0.6:
            venue_desc = (
                f"Remarkably, they perform significantly better on the road, picking up {a_ppm} points per match away "
                f"versus {h_ppm} in front of their home supporters."
            )
        else:
            venue_desc = (
                f"Their performance shows consistency across venues, earning {h_ppm} points per match at home "
                f"and {a_ppm} away."
            )
        summary_lines.append(venue_desc)

        # Sentence 4: Key tactical strengths & vulnerabilities
        str_desc = f"{top_strengths[0]['label'].lower()} ({top_strengths[0]['diff_pct']:+0.1f}% vs league avg)"
        if len(top_strengths) > 1 and top_strengths[1]['diff_pct'] > 0:
            str_desc += f" and {top_strengths[1]['label'].lower()} ({top_strengths[1]['diff_pct']:+0.1f}%)"

        weak_desc = f"{top_weaknesses[0]['label'].lower()} ({top_weaknesses[0]['diff_pct']:+0.1f}% vs league avg)"
        summary_lines.append(
            f"Tactically, their standout strength is {str_desc}, while opponents can target "
            f"their relative weakness in {weak_desc}."
        )

        # Sentence 5: Danger man & next challenge
        if top_in_form:
            danger_man = top_in_form[0]
            danger_text = (
                f"Key danger man {danger_man['name']} ({danger_man['style_name']}, form rating {danger_man['rolling_rating_5']:.2f}) "
                f"is their focal point."
            )
        else:
            danger_text = "The squad relies on collective tactical execution rather than an individual standout."

        if upcoming_fixtures:
            next_fix = upcoming_fixtures[0]
            next_text = f"Their next tactical test is against {next_fix['opponent_name']} ({'Home' if next_fix['is_home'] else 'Away'})."
        else:
            next_text = "No upcoming matches currently scheduled."

        summary_lines.append(f"{danger_text} {next_text}")

        summary = " ".join(summary_lines)

        return {
            "team_id": team_id,
            "team_name": team_name,
            "short_name": short_name,
            "rank": rank,
            "overall_record": overall_record,
            "recent_form": recent_form,
            "form_points": form_points,
            "home_away_record": {
                "home": home_record,
                "away": away_record,
            },
            "top_in_form_players": top_in_form,
            "strengths_and_weaknesses": {
                "strengths": top_strengths,
                "weaknesses": top_weaknesses,
                "all_metrics": comparison_list,
            },
            "upcoming_fixtures": upcoming_fixtures,
            "summary": summary,
        }

    finally:
        conn.close()


def scout_matchup(team_a_id: int, team_b_id: int, db_path: str | Path | None = None) -> Dict[str, Any]:
    """
    Compares two clubs head to head for pre-match tactical scouting.

    Parameters:
        team_a_id: First team ID (typically Home team)
        team_b_id: Second team ID (typically Away team)
        db_path: Path to database file
    """
    scout_a = scout_team(team_a_id, db_path)
    scout_b = scout_team(team_b_id, db_path)

    if not scout_a or not scout_b:
        return {}

    conn = get_connection(db_path)
    try:
        # Check finished head to head matches this season
        h2h_query = """
            SELECT
                f.fixture_id,
                f.gameweek,
                f.kickoff_time,
                f.home_team_id,
                f.away_team_id,
                f.home_score,
                f.away_score,
                th.name AS home_name,
                ta.name AS away_name
            FROM fixtures f
            JOIN teams th ON f.home_team_id = th.team_id
            JOIN teams ta ON f.away_team_id = ta.team_id
            WHERE ((f.home_team_id = ? AND f.away_team_id = ?)
               OR (f.home_team_id = ? AND f.away_team_id = ?))
              AND f.finished = 1
            ORDER BY f.kickoff_time DESC
        """
        h2h_df = pd.read_sql_query(h2h_query, conn, params=(team_a_id, team_b_id, team_b_id, team_a_id))
        h2h_matches = []
        for _, r in h2h_df.iterrows():
            h2h_matches.append({
                "fixture_id": int(r["fixture_id"]),
                "gameweek": int(r["gameweek"]) if pd.notna(r["gameweek"]) else 0,
                "home_name": str(r["home_name"]),
                "away_name": str(r["away_name"]),
                "score": f"{int(r['home_score'])}-{int(r['away_score'])}" if pd.notna(r["home_score"]) else "N/A",
            })

        # Comparison metrics table
        rec_a = scout_a["overall_record"]
        rec_b = scout_b["overall_record"]
        ha_a = scout_a["home_away_record"]["home"]
        ha_b = scout_b["home_away_record"]["away"]

        comparison_data = [
            {"Metric": "League Position", "Team A": f"#{scout_a['rank']}", "Team B": f"#{scout_b['rank']}"},
            {"Metric": "Total Points", "Team A": rec_a["points"], "Team B": rec_b["points"]},
            {"Metric": "Points / Match", "Team A": f"{rec_a['points_p_match']:.2f}", "Team B": f"{rec_b['points_p_match']:.2f}"},
            {"Metric": "Recent Form (Last 5 Pts)", "Team A": scout_a["form_points"], "Team B": scout_b["form_points"]},
            {"Metric": "Venue Record (A:Home / B:Away)", "Team A": f"{ha_a['wins']}W-{ha_a['draws']}D-{ha_a['losses']}L ({ha_a['points_p_match']:.2f} PPM)", "Team B": f"{ha_b['wins']}W-{ha_b['draws']}D-{ha_b['losses']}L ({ha_b['points_p_match']:.2f} PPM)"},
            {"Metric": "Goals Scored / Match", "Team A": f"{rec_a['goals_for'] / rec_a['played']:.2f}", "Team B": f"{rec_b['goals_for'] / rec_b['played']:.2f}"},
            {"Metric": "Goals Conceded / Match", "Team A": f"{rec_a['goals_against'] / rec_a['played']:.2f}", "Team B": f"{rec_b['goals_against'] / rec_b['played']:.2f}"},
            {"Metric": "Goal Difference", "Team A": f"{rec_a['goal_difference']:+d}", "Team B": f"{rec_b['goal_difference']:+d}"},
        ]

        # Tactical narrative summary
        narrative = (
            f"Matchup Analysis: {scout_a['team_name']} (#{scout_a['rank']}) host {scout_b['team_name']} (#{scout_b['rank']}). "
            f"{scout_a['team_name']} have accrued {scout_a['form_points']} points in their last 5 fixtures with a home record of "
            f"{ha_a['points_p_match']:.2f} PPM, while {scout_b['team_name']} travel with {scout_b['form_points']} points from their last 5 "
            f"and an away record of {ha_b['points_p_match']:.2f} PPM. "
            f"Key individual matchup: {scout_a['top_in_form_players'][0]['name'] if scout_a['top_in_form_players'] else scout_a['team_name']} "
            f"vs {scout_b['top_in_form_players'][0]['name'] if scout_b['top_in_form_players'] else scout_b['team_name']}."
        )

        return {
            "team_a": scout_a,
            "team_b": scout_b,
            "comparison": comparison_data,
            "h2h_matches": h2h_matches,
            "tactical_narrative": narrative,
        }

    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    rep = scout_team(1)
    print("\n--- SCOUTING REPORT FOR ARSENAL ---")
    print("Summary:", rep["summary"])
    print("Top Strengths:", [(s["label"], f"{s['diff_pct']:+0.1f}%") for s in rep["strengths_and_weaknesses"]["strengths"]])
    print("Top Weaknesses:", [(w["label"], f"{w['diff_pct']:+0.1f}%") for w in rep["strengths_and_weaknesses"]["weaknesses"]])
    print("Top In-Form Players:", [p["name"] + " (" + p["style_name"] + ")" for p in rep["top_in_form_players"]])
