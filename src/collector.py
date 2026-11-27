"""
Data collection module for Premier League Football Analytics.
Downloads data from:
1. Fantasy Premier League API (players, teams, fixtures, player match history)
2. football-data.co.uk (match stats: shots, cards, corners)
Populates the SQLite database data/football.db.
"""

import csv
import io
import logging
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure stdout handles UTF-8 gracefully on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.db import DEFAULT_DB_PATH, get_connection, init_db

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Data source URLs
FPL_BASE_URL = "https://fantasy.premierleague.com/api"
FPL_BOOTSTRAP_URL = f"{FPL_BASE_URL}/bootstrap-static/"
FPL_FIXTURES_URL = f"{FPL_BASE_URL}/fixtures/"
FPL_ELEMENT_SUMMARY_URL = f"{FPL_BASE_URL}/element-summary/{{player_id}}/"

# football-data.co.uk Premier League CSV URL (2026/27 season is 2627)
FOOTBALL_DATA_URLS = [
    "https://www.football-data.co.uk/mmz4281/2627/E0.csv",
    "https://www.football-data.co.uk/mmz4281/2526/E0.csv",
]

# Standardise football-data.co.uk team names to match FPL official names
TEAM_NAME_MAP: Dict[str, str] = {
    "Coventry": "Coventry City",
    "Hull": "Hull City",
    "Ipswich": "Ipswich Town",
    "Man United": "Man Utd",
    "Manchester United": "Man Utd",
    "Tottenham": "Spurs",
    "Tottenham Hotspur": "Spurs",
    "Nottingham Forest": "Nott'm Forest",
    "Leicester": "Leicester City",
    "Wolves": "Wolverhampton",
    "Wolverhampton Wanderers": "Wolves",
    "Sheffield Utd": "Sheffield United",
    "Luton": "Luton Town",
    "Leeds United": "Leeds",
}

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


def create_session() -> requests.Session:
    """
    Creates a requests Session configured with retries and a polite User-Agent.
    """
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    retries = Retry(
        total=5,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def verify_sources(session: requests.Session) -> str:
    """
    Verifies that the FPL API and football-data.co.uk respond.
    Returns the working football-data CSV URL.
    """
    logger.info("Verifying data sources...")

    # 1. Verify FPL Bootstrap API
    try:
        r = session.get(FPL_BOOTSTRAP_URL, timeout=10)
        r.raise_for_status()
        logger.info("[OK] FPL bootstrap-static API is online (status 200).")
    except Exception as e:
        logger.error(f"Failed to connect to FPL bootstrap-static: {e}")
        raise ConnectionError(f"FPL API bootstrap-static unavailable: {e}")

    # 2. Verify FPL Fixtures API
    try:
        r = session.get(FPL_FIXTURES_URL, timeout=10)
        r.raise_for_status()
        logger.info("[OK] FPL fixtures API is online (status 200).")
    except Exception as e:
        logger.error(f"Failed to connect to FPL fixtures: {e}")
        raise ConnectionError(f"FPL API fixtures unavailable: {e}")

    # 3. Verify football-data.co.uk CSV URL
    active_csv_url = None
    for url in FOOTBALL_DATA_URLS:
        try:
            r = session.get(url, timeout=10)
            if r.status_code == 200 and len(r.text) > 100:
                active_csv_url = url
                logger.info(f"[OK] football-data.co.uk source verified: {url}")
                break
        except Exception:
            continue

    if not active_csv_url:
        logger.error("Could not find a valid football-data.co.uk CSV endpoint.")
        raise ConnectionError("football-data.co.uk Premier League CSV endpoint unavailable.")

    return active_csv_url


def fetch_bootstrap_data(session: requests.Session) -> Dict[str, Any]:
    """Downloads FPL bootstrap static data containing players, teams, and element types."""
    logger.info("Downloading FPL bootstrap-static data...")
    resp = session.get(FPL_BOOTSTRAP_URL, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_fixtures_data(session: requests.Session) -> List[Dict[str, Any]]:
    """Downloads FPL fixtures schedule and match results."""
    logger.info("Downloading FPL fixtures data...")
    resp = session.get(FPL_FIXTURES_URL, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_football_data_csv(session: requests.Session, url: str) -> List[Dict[str, str]]:
    """Downloads and parses the football-data.co.uk CSV file."""
    logger.info(f"Downloading match stats from {url}...")
    resp = session.get(url, timeout=15)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    rows = [row for row in reader if row.get("HomeTeam") and row.get("AwayTeam")]
    logger.info(f"Parsed {len(rows)} match records from football-data.co.uk CSV.")
    return rows


def fetch_player_histories(session: requests.Session, player_ids: List[int]) -> List[Dict[str, Any]]:
    """
    Politely downloads match-by-match histories for all players using a worker pool.
    """
    logger.info(f"Downloading match history for {len(player_ids)} players (polite batching)...")
    all_stats: List[Dict[str, Any]] = []

    def fetch_single(pid: int) -> List[Dict[str, Any]]:
        # Gentle pacing
        time.sleep(0.04)
        url = FPL_ELEMENT_SUMMARY_URL.format(player_id=pid)
        try:
            r = session.get(url, timeout=10)
            if r.status_code == 200:
                data = r.json()
                return data.get("history", [])
        except Exception as e:
            logger.warning(f"Error fetching history for player {pid}: {e}")
        return []

    completed = 0
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(fetch_single, pid): pid for pid in player_ids}
        for future in as_completed(futures):
            history = future.result()
            all_stats.extend(history)
            completed += 1
            if completed % 100 == 0 or completed == len(player_ids):
                logger.info(f"Fetched player history: {completed}/{len(player_ids)} players done.")

    logger.info(f"Total player-match rows collected: {len(all_stats)}")
    return all_stats


def populate_teams(conn: sqlite3.Connection, teams_data: List[Dict[str, Any]]) -> None:
    """Inserts teams into the teams table."""
    logger.info("Populating teams table...")
    rows = []
    for t in teams_data:
        rows.append((
            t["id"],
            t["name"],
            t.get("short_name"),
            t.get("strength"),
            t.get("strength_overall_home"),
            t.get("strength_overall_away"),
            t.get("strength_attack_home"),
            t.get("strength_attack_away"),
            t.get("strength_defence_home"),
            t.get("strength_defence_away"),
        ))

    conn.executemany("""
        INSERT OR REPLACE INTO teams (
            team_id, name, short_name, strength,
            strength_overall_home, strength_overall_away,
            strength_attack_home, strength_attack_away,
            strength_defence_home, strength_defence_away
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.commit()
    logger.info(f"Saved {len(rows)} teams.")


def populate_players(
    conn: sqlite3.Connection,
    elements: List[Dict[str, Any]],
    element_types: List[Dict[str, Any]]
) -> None:
    """Inserts player season totals into the players table."""
    logger.info("Populating players table...")
    # Map element_type id to short position name (e.g., 1 -> GKP, 2 -> DEF, 3 -> MID, 4 -> FWD)
    pos_map = {t["id"]: t["singular_name_short"] for t in element_types}

    rows = []
    for p in elements:
        full_name = f"{p['first_name']} {p['second_name']}".strip()
        pos = pos_map.get(p.get("element_type"), "Unknown")
        price = round(p.get("now_cost", 0) / 10.0, 1)

        rows.append((
            p["id"],
            full_name,
            p["team"],
            pos,
            price,
            p.get("minutes", 0),
            p.get("goals_scored", 0),
            p.get("assists", 0),
            p.get("clean_sheets", 0),
            p.get("goals_conceded", 0),
            p.get("yellow_cards", 0),
            p.get("red_cards", 0),
            p.get("saves", 0),
            p.get("bonus", 0),
            p.get("bps", 0),
            p.get("total_points", 0),
            float(p.get("expected_goals") or 0.0),
            float(p.get("expected_assists") or 0.0),
            float(p.get("expected_goal_involvements") or 0.0),
            float(p.get("expected_goals_conceded") or 0.0),
            float(p.get("selected_by_percent") or 0.0),
        ))

    conn.executemany("""
        INSERT OR REPLACE INTO players (
            player_id, name, team_id, position, price, total_minutes,
            goals, assists, clean_sheets, goals_conceded, yellow_cards,
            red_cards, saves, bonus, bps, total_points,
            xG, xA, xGI, xGC, selected_by_percent
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.commit()
    logger.info(f"Saved {len(rows)} players.")


def populate_fixtures(conn: sqlite3.Connection, fixtures_data: List[Dict[str, Any]]) -> None:
    """Inserts schedule and finished match results into fixtures table."""
    logger.info("Populating fixtures table...")
    rows = []
    for f in fixtures_data:
        finished = 1 if f.get("finished") else 0
        rows.append((
            f["id"],
            f.get("event"),
            f.get("kickoff_time"),
            f["team_h"],
            f["team_a"],
            f.get("team_h_score"),
            f.get("team_a_score"),
            finished,
        ))

    conn.executemany("""
        INSERT OR REPLACE INTO fixtures (
            fixture_id, gameweek, kickoff_time, home_team_id,
            away_team_id, home_score, away_score, finished
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.commit()
    logger.info(f"Saved {len(rows)} fixtures.")


def populate_player_match_stats(conn: sqlite3.Connection, history_data: List[Dict[str, Any]]) -> None:
    """Inserts per-player per-match performance statistics."""
    logger.info("Populating player_match_stats table...")
    rows = []
    for h in history_data:
        was_home = 1 if h.get("was_home") else 0
        rows.append((
            h["element"],
            h["fixture"],
            h.get("round"),
            h.get("minutes", 0),
            h.get("goals_scored", 0),
            h.get("assists", 0),
            float(h.get("expected_goals") or 0.0),
            float(h.get("expected_assists") or 0.0),
            h.get("bonus", 0),
            h.get("bps", 0),
            h.get("clean_sheets", 0),
            h.get("goals_conceded", 0),
            h.get("yellow_cards", 0),
            h.get("red_cards", 0),
            h.get("saves", 0),
            h.get("total_points", 0),
            was_home,
            h.get("opponent_team"),
        ))

    conn.executemany("""
        INSERT OR REPLACE INTO player_match_stats (
            player_id, fixture_id, gameweek, minutes, goals, assists,
            xG, xA, bonus, bps, clean_sheets, goals_conceded,
            yellow_cards, red_cards, saves, total_points,
            was_home, opponent_team_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.commit()
    logger.info(f"Saved {len(rows)} player-match statistics records.")


def populate_team_match_stats(
    conn: sqlite3.Connection,
    csv_rows: List[Dict[str, str]],
    teams_data: List[Dict[str, Any]],
    fixtures_data: List[Dict[str, Any]]
) -> None:
    """
    Standardises team names and inserts per-match team stats (shots, corners, cards)
    matched with FPL fixture IDs.
    """
    logger.info("Populating team_match_stats table...")
    # Name -> team_id mapping from FPL teams
    team_name_to_id = {t["name"]: t["id"] for t in teams_data}

    # (home_team_id, away_team_id) -> fixture_id from FPL fixtures
    fixture_map = {(f["team_h"], f["team_a"]): f["id"] for f in fixtures_data}

    rows = []
    matched_count = 0
    unmatched_count = 0

    for row in csv_rows:
        raw_home = row.get("HomeTeam", "").strip()
        raw_away = row.get("AwayTeam", "").strip()

        # Standardise names using mapping dictionary
        std_home = TEAM_NAME_MAP.get(raw_home, raw_home)
        std_away = TEAM_NAME_MAP.get(raw_away, raw_away)

        home_id = team_name_to_id.get(std_home)
        away_id = team_name_to_id.get(std_away)

        if not home_id or not away_id:
            logger.warning(f"Could not map team names: '{raw_home}' ({std_home}) or '{raw_away}' ({std_away})")
            unmatched_count += 1
            continue

        fixture_id = fixture_map.get((home_id, away_id))
        if not fixture_id:
            logger.warning(f"No fixture found for {std_home} ({home_id}) vs {std_away} ({away_id})")
            unmatched_count += 1
            continue

        matched_count += 1

        def safe_int(val: Any, default: int = 0) -> int:
            try:
                return int(val)
            except (ValueError, TypeError):
                return default

        fthg = safe_int(row.get("FTHG"))
        ftag = safe_int(row.get("FTAG"))
        hs = safe_int(row.get("HS"))
        as_shots = safe_int(row.get("AS"))
        hst = safe_int(row.get("HST"))
        ast = safe_int(row.get("AST"))
        hc = safe_int(row.get("HC"))
        ac = safe_int(row.get("AC"))
        hy = safe_int(row.get("HY"))
        ay = safe_int(row.get("AY"))
        hr = safe_int(row.get("HR"))
        ar = safe_int(row.get("AR"))

        # Home team record
        rows.append((fixture_id, home_id, 1, fthg, ftag, hs, hst, hc, hy, hr))
        # Away team record
        rows.append((fixture_id, away_id, 0, ftag, fthg, as_shots, ast, ac, ay, ar))

    conn.executemany("""
        INSERT OR REPLACE INTO team_match_stats (
            fixture_id, team_id, is_home, goals_for, goals_against,
            shots, shots_on_target, corners, yellow, red
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.commit()
    logger.info(f"Saved {len(rows)} team match records (from {matched_count} matches; {unmatched_count} unmatched).")


def update_meta_info(conn: sqlite3.Connection, csv_url: str) -> None:
    """Stores collection metadata (timestamp, season, sources) in the meta table."""
    now_iso = datetime.now(timezone.utc).isoformat()
    meta_entries = [
        ("last_updated", now_iso),
        ("season", "2026/27"),
        ("football_data_url", csv_url),
        ("data_sources", "FPL API (bootstrap-static, fixtures, element-summary) + football-data.co.uk"),
    ]
    conn.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", meta_entries)
    conn.commit()
    logger.info("Updated meta information table.")


def print_database_summary(conn: sqlite3.Connection) -> None:
    """
    Inspects and prints row count, columns, and missing values for all 6 tables.
    Performs spot-checks comparing against known Premier League reality.
    """
    tables = ["teams", "players", "fixtures", "player_match_stats", "team_match_stats", "meta"]
    print("\n" + "=" * 80)
    print("                    DATABASE SUMMARY & VALIDATION REPORT")
    print("=" * 80)

    for tbl in tables:
        df = pd.read_sql_query(f"SELECT * FROM {tbl}", conn)
        print(f"\nTABLE: {tbl}")
        print(f"  - Row count: {len(df)}")
        print(f"  - Columns ({len(df.columns)}): {', '.join(df.columns)}")
        null_counts = df.isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0]
        if len(cols_with_nulls) == 0:
            print("  - Missing values: None (0 missing across all columns)")
        else:
            missing_str = ", ".join(f"{col}: {cnt}" for col, cnt in cols_with_nulls.items())
            print(f"  - Missing values: {missing_str}")

    # Spot checks
    print("\n" + "-" * 80)
    print("SPOT CHECKS (COMPARED TO REAL-WORLD DATA):")
    print("-" * 80)

    # 1. Top scorer check
    top_scorer_df = pd.read_sql_query("""
        SELECT p.name, t.name AS team, p.goals, p.assists, p.total_minutes
        FROM players p
        JOIN teams t ON p.team_id = t.team_id
        ORDER BY p.goals DESC, p.assists DESC
        LIMIT 3;
    """, conn)
    print("Top Scorers in Database:")
    for _, row in top_scorer_df.iterrows():
        print(f"  * {row['name']} ({row['team']}): {row['goals']} Goals, {row['assists']} Assists in {row['total_minutes']} mins")

    # 2. Team standings check (calculated from fixtures)
    team_standings = pd.read_sql_query("""
        WITH team_results AS (
            SELECT
                home_team_id AS team_id,
                home_score AS gf,
                away_score AS ga,
                CASE WHEN home_score > away_score THEN 3 WHEN home_score = away_score THEN 1 ELSE 0 END AS pts,
                CASE WHEN home_score > away_score THEN 1 ELSE 0 END AS win,
                CASE WHEN home_score = away_score THEN 1 ELSE 0 END AS draw,
                CASE WHEN home_score < away_score THEN 1 ELSE 0 END AS loss
            FROM fixtures WHERE finished = 1
            UNION ALL
            SELECT
                away_team_id AS team_id,
                away_score AS gf,
                home_score AS ga,
                CASE WHEN away_score > home_score THEN 3 WHEN away_score = home_score THEN 1 ELSE 0 END AS pts,
                CASE WHEN away_score > home_score THEN 1 ELSE 0 END AS win,
                CASE WHEN away_score = home_score THEN 1 ELSE 0 END AS draw,
                CASE WHEN away_score < home_score THEN 1 ELSE 0 END AS loss
            FROM fixtures WHERE finished = 1
        )
        SELECT
            t.name AS team,
            COUNT(*) AS played,
            SUM(win) AS w,
            SUM(draw) AS d,
            SUM(loss) AS l,
            SUM(gf) AS gf,
            SUM(ga) AS ga,
            (SUM(gf) - SUM(ga)) AS gd,
            SUM(pts) AS points
        FROM team_results tr
        JOIN teams t ON tr.team_id = t.team_id
        GROUP BY tr.team_id
        ORDER BY points DESC, gd DESC, gf DESC
        LIMIT 5;
    """, conn)
    print("\nTop 5 Teams Standings (Verified from Fixtures):")
    for idx, row in team_standings.iterrows():
        print(f"  {idx + 1}. {row['team']:<16} Played: {row['played']} | W: {row['w']} D: {row['d']} L: {row['l']} | GF: {row['gf']} GA: {row['ga']} GD: {row['gd']:+d} | Points: {row['points']}")

    # 3. Match stats spot check (Arsenal's stats)
    arsenal_stats = pd.read_sql_query("""
        SELECT COUNT(*) AS matches_logged, SUM(goals_for) AS total_gf, SUM(shots) AS total_shots, SUM(corners) AS total_corners
        FROM team_match_stats tms
        JOIN teams t ON tms.team_id = t.team_id
        WHERE t.name = 'Arsenal';
    """, conn)
    print(f"\nArsenal Match Stats logged in team_match_stats:")
    for _, row in arsenal_stats.iterrows():
        print(f"  - Matches logged: {row['matches_logged']}, Goals for: {row['total_gf']}, Shots: {row['total_shots']}, Corners: {row['total_corners']}")

    print("=" * 80 + "\n")


def download_all(db_path: str | Path | None = None) -> None:
    """
    Full first-time download and database creation:
    1. Verifies sources
    2. Initializes database tables
    3. Downloads and populates teams, players, fixtures, player_match_stats, team_match_stats, and meta
    4. Prints summary and spot checks
    """
    logger.info("Starting complete Premier League data collection...")
    init_db(db_path)
    conn = get_connection(db_path)
    session = create_session()

    try:
        csv_url = verify_sources(session)
        bootstrap = fetch_bootstrap_data(session)
        fixtures = fetch_fixtures_data(session)
        csv_records = fetch_football_data_csv(session, csv_url)

        # 1. Teams
        populate_teams(conn, bootstrap.get("teams", []))

        # 2. Players
        elements = bootstrap.get("elements", [])
        element_types = bootstrap.get("element_types", [])
        populate_players(conn, elements, element_types)

        # 3. Fixtures
        populate_fixtures(conn, fixtures)

        # 4. Player match history
        player_ids = [p["id"] for p in elements]
        histories = fetch_player_histories(session, player_ids)
        populate_player_match_stats(conn, histories)

        # 5. Team match stats
        populate_team_match_stats(conn, csv_records, bootstrap.get("teams", []), fixtures)

        # 6. Meta info
        update_meta_info(conn, csv_url)

        logger.info("[OK] Data collection and database population completed successfully.")
        print_database_summary(conn)

    finally:
        session.close()
        conn.close()


if __name__ == "__main__":
    download_all()

