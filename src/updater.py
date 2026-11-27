"""
Incremental updater module for Premier League Football Analytics.
Downloads ONLY new or changed match fixtures and corresponding player stats,
writes to the SQLite database without duplicates or data loss,
updates meta timestamps, and triggers the analytics pipeline.
Works offline gracefully without crashing.
"""

import csv
import io
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.collector import (
    FOOTBALL_DATA_URLS,
    FPL_BASE_URL,
    FPL_BOOTSTRAP_URL,
    FPL_ELEMENT_SUMMARY_URL,
    FPL_FIXTURES_URL,
    TEAM_NAME_MAP,
    USER_AGENT,
    create_session,
    populate_fixtures,
    populate_player_match_stats,
    populate_players,
    populate_team_match_stats,
    populate_teams,
)
from src.db import DEFAULT_DB_PATH, get_connection, init_db
from src.pipeline import run_pipeline

logger = logging.getLogger(__name__)


def get_stored_fixtures_state(conn) -> Tuple[Dict[int, Tuple[Optional[int], Optional[int], int]], Set[int]]:
    """
    Returns:
    1. Mapping of fixture_id -> (home_score, away_score, finished) from fixtures table
    2. Set of fixture_ids that have at least one record in player_match_stats
    """
    cursor = conn.cursor()
    fixtures_state = {}
    for row in cursor.execute("SELECT fixture_id, home_score, away_score, finished FROM fixtures"):
        fixtures_state[row[0]] = (row[1], row[2], row[3])

    fixtures_with_player_stats = set()
    for row in cursor.execute("SELECT DISTINCT fixture_id FROM player_match_stats"):
        fixtures_with_player_stats.add(row[0])

    return fixtures_state, fixtures_with_player_stats


def fetch_api_fixtures(session: requests.Session) -> List[Dict[str, Any]]:
    """Fetches full fixtures schedule and scores from FPL API."""
    resp = session.get(FPL_FIXTURES_URL, timeout=10)
    resp.raise_for_status()
    return resp.json()


def update_data(db_path: str | Path | None = None, force_offline: bool = False) -> str:
    """
    Incrementally checks for and ingests new or changed fixtures and player stats.

    Steps:
    1. Reads meta and current database fixtures state.
    2. Checks FPL API for newly finished or modified fixtures.
    3. If no new/changed matches exist, logs and returns 'no new matches'.
    4. If new/changed matches exist:
       - Updates fixtures table
       - Updates team match stats from football-data.co.uk
       - Updates player match stats ONLY for clubs involved in the new fixtures
       - Updates meta table timestamp and gameweek
       - Invokes run_pipeline() to refresh feature tables
    5. In case of network/API failure (or force_offline=True), safely preserves
       existing data and returns a clear warning message without crashing.

    Returns:
        Summary log string (e.g. "Added 10 matches, updated 240 players").
    """
    if force_offline:
        warning_msg = "Warning: Data sources unreachable (simulated offline mode). Existing database preserved."
        logger.warning(warning_msg)
        return warning_msg

    init_db(db_path)
    conn = get_connection(db_path)
    session = create_session()

    try:
        # Check connectivity and get latest fixtures
        try:
            api_fixtures = fetch_api_fixtures(session)
        except Exception as conn_err:
            warning_msg = f"Warning: Unable to reach Premier League APIs ({conn_err}). Existing database preserved."
            logger.warning(warning_msg)
            return warning_msg

        # Compare with existing database state
        db_fixtures, fixtures_with_player_stats = get_stored_fixtures_state(conn)

        # Detect new or changed fixtures:
        # A fixture is new/changed if:
        # 1. Marked finished in API but not marked finished in DB (or missing from DB)
        # 2. Score in API differs from DB
        # 3. Marked finished in DB, but has missing player_match_stats
        new_or_changed: List[Dict[str, Any]] = []
        affected_team_ids: Set[int] = set()

        for f in api_fixtures:
            fid = f["id"]
            is_finished = bool(f.get("finished"))
            h_score = f.get("team_h_score")
            a_score = f.get("team_a_score")

            if not is_finished:
                continue

            stored = db_fixtures.get(fid)
            needs_update = False

            if stored is None:
                needs_update = True
            else:
                stored_h, stored_a, stored_fin = stored
                if not stored_fin:
                    needs_update = True
                elif stored_h != h_score or stored_a != a_score:
                    needs_update = True
                elif fid not in fixtures_with_player_stats:
                    needs_update = True

            if needs_update:
                new_or_changed.append(f)
                affected_team_ids.add(f["team_h"])
                affected_team_ids.add(f["team_a"])

        if not new_or_changed:
            msg = "No new matches found. Database is already up to date."
            logger.info(msg)
            return msg

        logger.info(f"Found {len(new_or_changed)} new/changed finished fixtures across {len(affected_team_ids)} teams.")

        # 1. Update fixtures table
        populate_fixtures(conn, new_or_changed)

        # 2. Update football-data.co.uk CSV match stats for new matches
        try:
            # Download football-data.co.uk CSV
            csv_url = FOOTBALL_DATA_URLS[0]
            resp = session.get(csv_url, timeout=10)
            if resp.status_code == 200:
                reader = csv.DictReader(io.StringIO(resp.text))
                csv_rows = [row for row in reader if row.get("HomeTeam") and row.get("AwayTeam")]
                teams_data = [{"id": r[0], "name": r[1]} for r in conn.execute("SELECT team_id, name FROM teams").fetchall()]
                populate_team_match_stats(conn, csv_rows, teams_data, new_or_changed)
        except Exception as e:
            logger.warning(f"Could not update match stats from football-data.co.uk: {e}")

        # 3. Update player match stats for affected players
        # Get player IDs belonging to the affected teams
        placeholders = ",".join("?" * len(affected_team_ids))
        cursor = conn.cursor()
        player_rows = cursor.execute(
            f"SELECT player_id FROM players WHERE team_id IN ({placeholders})",
            list(affected_team_ids),
        ).fetchall()
        target_player_ids = [r[0] for r in player_rows]

        # Fetch element-summary for affected players
        logger.info(f"Fetching match history for {len(target_player_ids)} players in updated teams...")
        new_fixture_ids = {f["id"] for f in new_or_changed}
        collected_stats = []

        def fetch_player_history(pid: int) -> List[Dict[str, Any]]:
            url = FPL_ELEMENT_SUMMARY_URL.format(player_id=pid)
            try:
                r = session.get(url, timeout=10)
                if r.status_code == 200:
                    history = r.json().get("history", [])
                    # Filter only for the new/changed fixtures
                    return [h for h in history if h.get("fixture") in new_fixture_ids]
            except Exception:
                pass
            return []

        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {executor.submit(fetch_player_history, pid): pid for pid in target_player_ids}
            for fut in as_completed(futures):
                collected_stats.extend(fut.result())

        if collected_stats:
            populate_player_match_stats(conn, collected_stats)
            logger.info(f"Updated {len(collected_stats)} player-match statistics records.")

        # 4. Refresh season player totals from bootstrap-static
        try:
            b_resp = session.get(FPL_BOOTSTRAP_URL, timeout=10)
            if b_resp.status_code == 200:
                b_data = b_resp.json()
                populate_players(conn, b_data.get("elements", []), b_data.get("element_types", []))
        except Exception as e:
            logger.warning(f"Could not refresh player season totals: {e}")

        # 5. Save updated metadata in meta table
        now_iso = datetime.now(timezone.utc).isoformat()
        max_gw_row = conn.execute("SELECT MAX(gameweek) FROM fixtures WHERE finished = 1").fetchone()
        max_gw = max_gw_row[0] if max_gw_row and max_gw_row[0] is not None else 0

        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_updated', ?)", (now_iso,))
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_completed_gw', ?)", (str(max_gw),))
        conn.commit()

        # 6. Execute analytics pipeline
        logger.info("Triggering downstream analytics pipeline...")
        run_pipeline(db_path)

        summary_msg = f"Added {len(new_or_changed)} matches, updated {len(collected_stats)} player match records."
        logger.info(f"[OK] {summary_msg}")
        return summary_msg

    finally:
        session.close()
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    result = update_data()
    print("\nResult:", result)

