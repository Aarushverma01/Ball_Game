"""
Database module for Premier League Football Analytics.
Provides get_connection() and init_db() to manage the SQLite database.
"""

import os
import sqlite3
from pathlib import Path

# Project directory and database path resolution
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "football.db"


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """
    Returns an active SQLite database connection.
    Ensures that parent directories exist.
    """
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path | None = None) -> None:
    """
    Initializes the database schema with the 6 required tables:
    - teams
    - players
    - fixtures
    - player_match_stats
    - team_match_stats
    - meta
    """
    conn = get_connection(db_path)
    cursor = conn.cursor()

    # 1. teams table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS teams (
            team_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            short_name TEXT,
            strength INTEGER,
            strength_overall_home INTEGER,
            strength_overall_away INTEGER,
            strength_attack_home INTEGER,
            strength_attack_away INTEGER,
            strength_defence_home INTEGER,
            strength_defence_away INTEGER
        );
    """)

    # 2. players table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS players (
            player_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            team_id INTEGER,
            position TEXT,
            price REAL,
            total_minutes INTEGER,
            goals INTEGER,
            assists INTEGER,
            clean_sheets INTEGER,
            goals_conceded INTEGER,
            yellow_cards INTEGER,
            red_cards INTEGER,
            saves INTEGER,
            bonus INTEGER,
            bps INTEGER,
            total_points INTEGER,
            xG REAL,
            xA REAL,
            xGI REAL,
            xGC REAL,
            selected_by_percent REAL,
            FOREIGN KEY (team_id) REFERENCES teams (team_id)
        );
    """)

    # 3. fixtures table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fixtures (
            fixture_id INTEGER PRIMARY KEY,
            gameweek INTEGER,
            kickoff_time TEXT,
            home_team_id INTEGER,
            away_team_id INTEGER,
            home_score INTEGER,
            away_score INTEGER,
            finished INTEGER,
            FOREIGN KEY (home_team_id) REFERENCES teams (team_id),
            FOREIGN KEY (away_team_id) REFERENCES teams (team_id)
        );
    """)

    # 4. player_match_stats table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS player_match_stats (
            player_id INTEGER,
            fixture_id INTEGER,
            gameweek INTEGER,
            minutes INTEGER,
            goals INTEGER,
            assists INTEGER,
            xG REAL,
            xA REAL,
            bonus INTEGER,
            bps INTEGER,
            clean_sheets INTEGER,
            goals_conceded INTEGER,
            yellow_cards INTEGER,
            red_cards INTEGER,
            saves INTEGER,
            total_points INTEGER,
            was_home INTEGER,
            opponent_team_id INTEGER,
            PRIMARY KEY (player_id, fixture_id),
            FOREIGN KEY (player_id) REFERENCES players (player_id),
            FOREIGN KEY (fixture_id) REFERENCES fixtures (fixture_id)
        );
    """)

    # 5. team_match_stats table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS team_match_stats (
            fixture_id INTEGER,
            team_id INTEGER,
            is_home INTEGER,
            goals_for INTEGER,
            goals_against INTEGER,
            shots INTEGER,
            shots_on_target INTEGER,
            corners INTEGER,
            yellow INTEGER,
            red INTEGER,
            PRIMARY KEY (fixture_id, team_id),
            FOREIGN KEY (fixture_id) REFERENCES fixtures (fixture_id),
            FOREIGN KEY (team_id) REFERENCES teams (team_id)
        );
    """)

    # 6. meta table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
    """)

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DEFAULT_DB_PATH}")

