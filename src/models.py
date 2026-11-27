"""
Machine learning models for Premier League Football Analytics.
Provides:
1. run_clustering(): KMeans clustering on per-90 features per position group
   with human-readable tactical style labels saved in player_styles table.
2. find_similar_players(player_id, n=5): Cosine similarity search on scaled
   per-90 features within the same position group.
"""

import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src.db import DEFAULT_DB_PATH, get_connection

logger = logging.getLogger(__name__)

# Position-specific feature columns for clustering & similarity
POSITION_FEATURES: Dict[str, List[str]] = {
    "FWD": ["goals_p90", "assists_p90", "xG_p90", "xA_p90", "shots_p90", "key_passes_p90", "bps_p90"],
    "MID": ["goals_p90", "assists_p90", "xG_p90", "xA_p90", "shots_p90", "key_passes_p90", "bps_p90", "clean_sheets_p90"],
    "DEF": ["clean_sheets_p90", "goals_conceded_p90", "goals_p90", "assists_p90", "xG_p90", "xA_p90", "bps_p90"],
    "GKP": ["saves_p90", "clean_sheets_p90", "goals_conceded_p90", "bps_p90"],
}

# Number of clusters chosen by silhouette analysis & tactical interpretability:
# FWD: k=3 (Silhouette=0.346) -> Target Striker, Creative Forward, Support Striker
# MID: k=3 (Silhouette=0.260) -> Goalscoring Midfielder, Advanced Playmaker, Ball-Winning Midfielder
# DEF: k=3 (Silhouette=0.246) -> Attacking Wing-Back, Commanding Centre-Back, Traditional Stopper
# GKP: k=2 (Silhouette=0.324) -> Commanding Sweeper-Keeper, Shot-Stopping Goalkeeper
POSITION_K: Dict[str, int] = {
    "FWD": 3,
    "MID": 3,
    "DEF": 3,
    "GKP": 2,
}


def label_clusters(pos: str, km: KMeans, cols: List[str], df_subset: pd.DataFrame) -> Dict[int, str]:
    """
    Assigns human-readable tactical style names to clusters based on centroid values.
    """
    centers = pd.DataFrame(km.cluster_centers_, columns=cols)
    mapping = {}

    if pos == "FWD":
        # Identify top scoring cluster, top creative cluster, and support cluster
        g_idx = centers["goals_p90"].idxmax()
        remaining = [i for i in range(len(centers)) if i != g_idx]
        a_idx = max(remaining, key=lambda i: centers.loc[i, "assists_p90"] + centers.loc[i, "xA_p90"])
        sup_idx = [i for i in range(len(centers)) if i not in (g_idx, a_idx)][0]

        mapping[g_idx] = "Clinical Finisher / Target Striker"
        mapping[a_idx] = "Creative / Playmaking Forward"
        mapping[sup_idx] = "Pressing / Support Striker"

    elif pos == "MID":
        # Attacking/goalscoring, playmaker, ball-winning
        g_idx = centers["goals_p90"].idxmax()
        remaining = [i for i in range(len(centers)) if i != g_idx]
        a_idx = max(remaining, key=lambda i: centers.loc[i, "assists_p90"] + centers.loc[i, "key_passes_p90"])
        def_idx = [i for i in range(len(centers)) if i not in (g_idx, a_idx)][0]

        mapping[g_idx] = "Goalscoring / Attacking Midfielder"
        mapping[a_idx] = "Advanced Playmaker"
        mapping[def_idx] = "Ball-Winning / Holding Midfielder"

    elif pos == "DEF":
        # Attacking fullbacks, commanding center-backs, stoppers
        att_idx = centers["xA_p90"].idxmax()
        remaining = [i for i in range(len(centers)) if i != att_idx]
        cs_idx = max(remaining, key=lambda i: centers.loc[i, "clean_sheets_p90"] - centers.loc[i, "goals_conceded_p90"])
        stop_idx = [i for i in range(len(centers)) if i not in (att_idx, cs_idx)][0]

        mapping[att_idx] = "Attacking Wing-Back"
        mapping[cs_idx] = "Commanding Centre-Back"
        mapping[stop_idx] = "Traditional Stopper"

    elif pos == "GKP":
        # Sweeper/commanding keeper vs high-volume shot stopper
        cs_idx = centers["clean_sheets_p90"].idxmax()
        save_idx = [i for i in range(len(centers)) if i != cs_idx][0]

        mapping[cs_idx] = "Commanding Sweeper-Keeper"
        mapping[save_idx] = "Shot-Stopping Goalkeeper"

    return mapping


def run_clustering(db_path: str | Path | None = None) -> Dict[str, Any]:
    """
    Executes KMeans clustering on per-90 features separately for each position group.
    Creates and populates the player_styles table with readable style names.
    """
    logger.info("Running player playing style clustering...")
    conn = get_connection(db_path)

    try:
        df = pd.read_sql_query("SELECT * FROM player_season_features", conn)
        if df.empty:
            logger.warning("No player season features available for clustering.")
            return {}

        # Table schema for player_styles
        conn.execute("DROP TABLE IF EXISTS player_styles")
        conn.execute("""
            CREATE TABLE player_styles (
                player_id INTEGER PRIMARY KEY,
                position_group TEXT NOT NULL,
                cluster_id INTEGER NOT NULL,
                style_name TEXT NOT NULL,
                FOREIGN KEY (player_id) REFERENCES players (player_id)
            );
        """)

        results = []
        cluster_summary = {}

        for pos, cols in POSITION_FEATURES.items():
            pos_df = df[df["position"] == pos].copy()
            if pos_df.empty:
                continue

            qualified_mask = pos_df["is_qualified"] == 1
            qual_df = pos_df[qualified_mask].copy()
            unqual_df = pos_df[~qualified_mask].copy()

            k = POSITION_K.get(pos, 3)

            if len(qual_df) >= k:
                X_qual = qual_df[cols].values
                scaler = StandardScaler()
                X_qual_scaled = scaler.fit_transform(X_qual)

                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = km.fit_predict(X_qual_scaled)
                qual_df["cluster_id"] = labels

                # Silhouette score check
                sil = silhouette_score(X_qual_scaled, labels) if len(qual_df) > k else 0.0
                cluster_names = label_clusters(pos, km, cols, qual_df)
                qual_df["style_name"] = qual_df["cluster_id"].map(cluster_names)

                cluster_summary[pos] = {
                    "k": k,
                    "silhouette": round(sil, 3),
                    "styles": list(cluster_names.values()),
                    "qualified_count": len(qual_df),
                }

                # Save qualified players
                for _, row in qual_df.iterrows():
                    results.append((int(row["player_id"]), pos, int(row["cluster_id"]), row["style_name"]))

                # Map unqualified players to nearest cluster or unassigned label
                if not unqual_df.empty:
                    X_unqual = unqual_df[cols].values
                    X_unqual_scaled = scaler.transform(X_unqual)
                    unqual_preds = km.predict(X_unqual_scaled)
                    for idx, (_, row) in enumerate(unqual_df.iterrows()):
                        pred_c = int(unqual_preds[idx])
                        style_label = f"{cluster_names.get(pred_c, 'Unassigned')} (Low Mins)"
                        results.append((int(row["player_id"]), pos, pred_c, style_label))
            else:
                for _, row in pos_df.iterrows():
                    results.append((int(row["player_id"]), pos, 0, "Unassigned"))

        conn.executemany("""
            INSERT OR REPLACE INTO player_styles (player_id, position_group, cluster_id, style_name)
            VALUES (?, ?, ?, ?)
        """, results)
        conn.commit()

        logger.info(f"Clustering complete: Saved {len(results)} player styles across {len(cluster_summary)} position groups.")
        return cluster_summary

    finally:
        conn.close()


def find_similar_players(player_id: int, n: int = 5, db_path: str | Path | None = None) -> pd.DataFrame:
    """
    Finds the n most similar players within the same position group using
    cosine similarity on scaled per-90 metrics.

    Returns DataFrame with:
    [player_id, name, team, position, similarity, rating, style_name, goals, assists, minutes, price]
    """
    conn = get_connection(db_path)
    try:
        # Get target player's position
        target_info = conn.execute(
            "SELECT player_id, position FROM players WHERE player_id = ?", (player_id,)
        ).fetchone()

        if not target_info:
            return pd.DataFrame()

        pos = target_info[1]
        cols = POSITION_FEATURES.get(pos, POSITION_FEATURES["MID"])

        # Query all players in the same position
        query = f"""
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
                psf.rating,
                COALESCE(ps.style_name, 'Unassigned') AS style_name,
                {', '.join('psf.' + c for c in cols)}
            FROM players p
            JOIN teams t ON p.team_id = t.team_id
            JOIN player_season_features psf ON p.player_id = psf.player_id
            LEFT JOIN player_styles ps ON p.player_id = ps.player_id
            WHERE p.position = ? AND p.total_minutes >= 90
        """
        peers_df = pd.read_sql_query(query, conn, params=(pos,))

        if peers_df.empty or player_id not in peers_df["player_id"].values:
            # Fallback without minutes restriction if target player has low minutes
            query_all = f"""
                SELECT
                    p.player_id, p.name, t.name AS team, t.short_name AS team_short,
                    p.position, p.price, p.total_minutes AS minutes, p.goals, p.assists,
                    psf.rating, COALESCE(ps.style_name, 'Unassigned') AS style_name,
                    {', '.join('psf.' + c for c in cols)}
                FROM players p
                JOIN teams t ON p.team_id = t.team_id
                JOIN player_season_features psf ON p.player_id = psf.player_id
                LEFT JOIN player_styles ps ON p.player_id = ps.player_id
                WHERE p.position = ?
            """
            peers_df = pd.read_sql_query(query_all, conn, params=(pos,))

        if peers_df.empty or player_id not in peers_df["player_id"].values:
            return pd.DataFrame()

        # Compute cosine similarity on scaled features
        X = peers_df[cols].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        target_idx = peers_df[peers_df["player_id"] == player_id].index[0]
        sim_matrix = cosine_similarity(X_scaled)
        peers_df["similarity"] = sim_matrix[target_idx]

        # Exclude the player themselves and take top n
        similar_df = (
            peers_df[peers_df["player_id"] != player_id]
            .sort_values(by="similarity", ascending=False)
            .head(n)
            .copy()
        )

        similar_df["similarity_pct"] = (similar_df["similarity"] * 100).clip(0, 100).round(1)

        result_cols = [
            "player_id", "name", "team", "team_short", "position",
            "similarity_pct", "rating", "style_name", "goals", "assists",
            "minutes", "price"
        ]
        return similar_df[result_cols].reset_index(drop=True)

    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# MATCH PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────

def _build_match_features(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Builds a leakage-free feature matrix for each finished match.
    Features use ONLY information available BEFORE the match kicks off:
      - Home / Away team rolling form from the PREVIOUS gameweek
      - Home / Away cumulative season stats up to but NOT including this match
      - Home advantage flag

    Returns one row per match (home_team perspective) with:
      fixture_id, gameweek, label (0=away win, 1=draw, 2=home win),
      + pre-match feature columns.
    """
    # All finished fixtures
    fx = pd.read_sql_query(
        """SELECT fixture_id, gameweek, home_team_id, away_team_id,
                  home_score, away_score
           FROM fixtures WHERE finished = 1
           ORDER BY gameweek, fixture_id""",
        conn,
    )
    if fx.empty:
        return pd.DataFrame()

    # Determine target label (outcome from HOME perspective)
    fx["label"] = fx.apply(
        lambda r: 2 if r["home_score"] > r["away_score"]
        else (1 if r["home_score"] == r["away_score"] else 0),
        axis=1,
    )

    # team_form ordered by fixture_id (chronological)
    tf = pd.read_sql_query(
        "SELECT * FROM team_form ORDER BY fixture_id", conn
    )
    # team_match_stats for cumulative averages
    tms = pd.read_sql_query("SELECT * FROM team_match_stats", conn)

    rows = []
    for _, fix in fx.iterrows():
        gw = int(fix["gameweek"])
        h_id = int(fix["home_team_id"])
        a_id = int(fix["away_team_id"])
        fix_id = int(fix["fixture_id"])

        # Rolling form for each team BEFORE this fixture
        h_prev = tf[(tf["team_id"] == h_id) & (tf["fixture_id"] < fix_id)]
        a_prev = tf[(tf["team_id"] == a_id) & (tf["fixture_id"] < fix_id)]

        h_last = h_prev.iloc[-1] if not h_prev.empty else None
        a_last = a_prev.iloc[-1] if not a_prev.empty else None

        # Cumulative stats before this match
        h_tms = tms[(tms["team_id"] == h_id) & (tms["fixture_id"] < fix_id)]
        a_tms = tms[(tms["team_id"] == a_id) & (tms["fixture_id"] < fix_id)]

        def safe(series, col, default=0.0):
            if series is None or len(series) == 0:
                return default
            val = series[col].mean() if isinstance(series, pd.DataFrame) else series[col]
            return float(val) if pd.notna(val) else default

        def team_home_ppm(t_id, before_fix):
            """Points per home game for team t_id using matches before fix."""
            h_matches = tms[
                (tms["team_id"] == t_id)
                & (tms["fixture_id"] < before_fix)
                & (tms["is_home"] == 1)
            ]
            if h_matches.empty:
                return 0.0
            pts = sum(
                3 if r["goals_for"] > r["goals_against"]
                else (1 if r["goals_for"] == r["goals_against"] else 0)
                for _, r in h_matches.iterrows()
            )
            return pts / len(h_matches)

        def team_away_ppm(t_id, before_fix):
            """Points per away game for team t_id using matches before fix."""
            a_matches = tms[
                (tms["team_id"] == t_id)
                & (tms["fixture_id"] < before_fix)
                & (tms["is_home"] == 0)
            ]
            if a_matches.empty:
                return 0.0
            pts = sum(
                3 if r["goals_for"] > r["goals_against"]
                else (1 if r["goals_for"] == r["goals_against"] else 0)
                for _, r in a_matches.iterrows()
            )
            return pts / len(a_matches)

        h_gf = safe(h_tms, "goals_for")
        h_ga = safe(h_tms, "goals_against")
        a_gf = safe(a_tms, "goals_for")
        a_ga = safe(a_tms, "goals_against")

        rows.append({
            "fixture_id": fix_id,
            "gameweek": gw,
            "label": int(fix["label"]),
            # Home team features
            "h_rolling_pts5": safe(h_last, "rolling_points_5") if h_last is not None else 0.0,
            "h_rolling_gf5": safe(h_last, "rolling_goals_for_5") if h_last is not None else 0.0,
            "h_rolling_ga5": safe(h_last, "rolling_goals_against_5") if h_last is not None else 0.0,
            "h_avg_gf": h_gf,
            "h_avg_ga": h_ga,
            "h_gd_avg": h_gf - h_ga,
            "h_home_ppm": team_home_ppm(h_id, fix_id),
            # Away team features
            "a_rolling_pts5": safe(a_last, "rolling_points_5") if a_last is not None else 0.0,
            "a_rolling_gf5": safe(a_last, "rolling_goals_for_5") if a_last is not None else 0.0,
            "a_rolling_ga5": safe(a_last, "rolling_goals_against_5") if a_last is not None else 0.0,
            "a_avg_gf": a_gf,
            "a_avg_ga": a_ga,
            "a_gd_avg": a_gf - a_ga,
            "a_away_ppm": team_away_ppm(a_id, fix_id),
            # Differential features
            "pts5_diff": (safe(h_last, "rolling_points_5") if h_last is not None else 0.0)
                       - (safe(a_last, "rolling_points_5") if a_last is not None else 0.0),
            "gf5_diff": (safe(h_last, "rolling_goals_for_5") if h_last is not None else 0.0)
                      - (safe(a_last, "rolling_goals_for_5") if a_last is not None else 0.0),
        })

    return pd.DataFrame(rows)


# Column names for the predictor (must stay consistent across train & predict)
PREDICTOR_FEATURE_COLS = [
    "h_rolling_pts5", "h_rolling_gf5", "h_rolling_ga5",
    "h_avg_gf", "h_avg_ga", "h_gd_avg", "h_home_ppm",
    "a_rolling_pts5", "a_rolling_gf5", "a_rolling_ga5",
    "a_avg_gf", "a_avg_ga", "a_gd_avg", "a_away_ppm",
    "pts5_diff", "gf5_diff",
]


def train_predictor(db_path: str | Path | None = None) -> Dict[str, Any]:
    """
    Trains a Logistic Regression model to predict match outcomes
    (0 = Away Win, 1 = Draw, 2 = Home Win) using only pre-match information.

    Strategy:
    - Time-based train / test split: earlier gameweeks train, later ones test.
      We use roughly the first 70% of gameweeks for training and 30% for testing
      so the model never sees future results during training (no data leakage).
    - Baseline: always predicts Home Win (most common outcome in football).
    - Model: Logistic Regression with L2 regularisation on scaled features.
    - Results are saved to two new tables: match_predictions (live predictions
      for unplayed games) and predictor_meta (accuracy metrics).

    Returns:
        Dict with accuracy, baseline_accuracy, n_train, n_test, feature_importance,
        and a note if data is too small for reliable results.
    """
    import pickle
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    logger.info("Training match outcome predictor...")
    conn = get_connection(db_path)
    try:
        df = _build_match_features(conn)
        if df.empty or len(df) < 10:
            logger.warning("Not enough match data to train predictor (need at least 10 finished matches).")
            return {"error": "Not enough data", "n_matches": len(df)}

        # Time-based split: sort by gameweek, train on first 70%
        df = df.sort_values(["gameweek", "fixture_id"]).reset_index(drop=True)
        split_idx = max(1, int(len(df) * 0.70))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        X_train = train_df[PREDICTOR_FEATURE_COLS].fillna(0.0)
        y_train = train_df["label"]
        X_test = test_df[PREDICTOR_FEATURE_COLS].fillna(0.0)
        y_test = test_df["label"]

        # Scale features
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        # Train Logistic Regression
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf.fit(X_train_sc, y_train)

        # Accuracy on held-out test set
        y_pred = clf.predict(X_test_sc)
        accuracy = float((y_pred == y_test.values).mean()) if len(y_test) > 0 else 0.0

        # Baseline: always predict Home Win (class 2) — most common PL result
        baseline_pred = [2] * len(y_test)
        baseline_accuracy = float((np.array(baseline_pred) == y_test.values).mean()) if len(y_test) > 0 else 0.0

        # Feature importance (coefficients for each class)
        coef_df = pd.DataFrame(
            clf.coef_,
            columns=PREDICTOR_FEATURE_COLS,
            index=["Away Win", "Draw", "Home Win"],
        ).T.round(3)

        # Save model bytes to predictor_meta for later use in predict_match()
        import io
        model_bytes = pickle.dumps({"clf": clf, "scaler": scaler})

        conn.execute("DROP TABLE IF EXISTS predictor_meta")
        conn.execute("""
            CREATE TABLE predictor_meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        conn.execute(
            "INSERT OR REPLACE INTO predictor_meta (key, value) VALUES (?, ?)",
            ("model_pkl_hex", model_bytes.hex()),
        )
        conn.execute(
            "INSERT OR REPLACE INTO predictor_meta (key, value) VALUES (?, ?)",
            ("accuracy", str(round(accuracy, 4))),
        )
        conn.execute(
            "INSERT OR REPLACE INTO predictor_meta (key, value) VALUES (?, ?)",
            ("baseline_accuracy", str(round(baseline_accuracy, 4))),
        )
        conn.execute(
            "INSERT OR REPLACE INTO predictor_meta (key, value) VALUES (?, ?)",
            ("n_train", str(len(train_df))),
        )
        conn.execute(
            "INSERT OR REPLACE INTO predictor_meta (key, value) VALUES (?, ?)",
            ("n_test", str(len(test_df))),
        )
        conn.execute(
            "INSERT OR REPLACE INTO predictor_meta (key, value) VALUES (?, ?)",
            ("n_total", str(len(df))),
        )
        conn.commit()

        small_data_note = ""
        if len(df) < 50:
            small_data_note = (
                f"⚠️  Only {len(df)} finished matches available. With a small dataset, "
                "accuracy figures are noisy and predictions have wide uncertainty intervals. "
                "Results will improve as the season progresses."
            )

        result = {
            "accuracy": round(accuracy, 4),
            "baseline_accuracy": round(baseline_accuracy, 4),
            "n_train": len(train_df),
            "n_test": len(test_df),
            "n_total": len(df),
            "feature_importance": coef_df.to_dict(),
            "small_data_note": small_data_note,
        }
        logger.info(
            f"Predictor trained: accuracy={accuracy:.1%}, baseline={baseline_accuracy:.1%}, "
            f"train={len(train_df)}, test={len(test_df)}"
        )
        return result

    finally:
        conn.close()


def predict_match(
    home_team_id: int,
    away_team_id: int,
    db_path: str | Path | None = None,
) -> Dict[str, Any]:
    """
    Predicts the outcome probabilities of a match between two teams using
    the trained Logistic Regression model.

    Parameters:
        home_team_id: FPL team ID of the home team
        away_team_id: FPL team ID of the away team

    Returns:
        Dict with:
        - prob_home_win, prob_draw, prob_away_win  (floats, sum to 1.0)
        - predicted_outcome: 'Home Win' | 'Draw' | 'Away Win'
        - key_factors: list of descriptive strings explaining the prediction
        - model_accuracy, baseline_accuracy, small_data_note
        - error key if model not trained yet
    """
    import pickle
    from sklearn.linear_model import LogisticRegression

    conn = get_connection(db_path)
    try:
        # Load model from DB
        row = conn.execute(
            "SELECT value FROM predictor_meta WHERE key = 'model_pkl_hex'"
        ).fetchone()
        if row is None:
            return {"error": "Model not trained yet. Run train_predictor() first."}

        model_bytes = bytes.fromhex(row[0])
        model_data = pickle.loads(model_bytes)
        clf: LogisticRegression = model_data["clf"]
        scaler = model_data["scaler"]

        # Build features using the latest available data for both teams
        tf = pd.read_sql_query("SELECT * FROM team_form ORDER BY fixture_id", conn)
        tms = pd.read_sql_query("SELECT * FROM team_match_stats", conn)

        def latest_rolling(t_id: int) -> Dict[str, float]:
            rows = tf[tf["team_id"] == t_id]
            if rows.empty:
                return {"pts5": 0.0, "gf5": 0.0, "ga5": 0.0}
            last = rows.iloc[-1]
            return {
                "pts5": float(last["rolling_points_5"]) if pd.notna(last["rolling_points_5"]) else 0.0,
                "gf5": float(last["rolling_goals_for_5"]) if pd.notna(last["rolling_goals_for_5"]) else 0.0,
                "ga5": float(last["rolling_goals_against_5"]) if pd.notna(last["rolling_goals_against_5"]) else 0.0,
            }

        def season_avgs(t_id: int) -> Dict[str, float]:
            rows = tms[tms["team_id"] == t_id]
            if rows.empty:
                return {"avg_gf": 0.0, "avg_ga": 0.0, "gd_avg": 0.0}
            avg_gf = float(rows["goals_for"].mean())
            avg_ga = float(rows["goals_against"].mean())
            return {"avg_gf": avg_gf, "avg_ga": avg_ga, "gd_avg": avg_gf - avg_ga}

        def home_ppm(t_id: int) -> float:
            rows = tms[(tms["team_id"] == t_id) & (tms["is_home"] == 1)]
            if rows.empty:
                return 0.0
            pts = sum(
                3 if r["goals_for"] > r["goals_against"]
                else (1 if r["goals_for"] == r["goals_against"] else 0)
                for _, r in rows.iterrows()
            )
            return pts / len(rows)

        def away_ppm(t_id: int) -> float:
            rows = tms[(tms["team_id"] == t_id) & (tms["is_home"] == 0)]
            if rows.empty:
                return 0.0
            pts = sum(
                3 if r["goals_for"] > r["goals_against"]
                else (1 if r["goals_for"] == r["goals_against"] else 0)
                for _, r in rows.iterrows()
            )
            return pts / len(rows)

        h_roll = latest_rolling(home_team_id)
        a_roll = latest_rolling(away_team_id)
        h_seas = season_avgs(home_team_id)
        a_seas = season_avgs(away_team_id)

        feature_vec = pd.DataFrame([{
            "h_rolling_pts5": h_roll["pts5"],
            "h_rolling_gf5": h_roll["gf5"],
            "h_rolling_ga5": h_roll["ga5"],
            "h_avg_gf": h_seas["avg_gf"],
            "h_avg_ga": h_seas["avg_ga"],
            "h_gd_avg": h_seas["gd_avg"],
            "h_home_ppm": home_ppm(home_team_id),
            "a_rolling_pts5": a_roll["pts5"],
            "a_rolling_gf5": a_roll["gf5"],
            "a_rolling_ga5": a_roll["ga5"],
            "a_avg_gf": a_seas["avg_gf"],
            "a_avg_ga": a_seas["avg_ga"],
            "a_gd_avg": a_seas["gd_avg"],
            "a_away_ppm": away_ppm(away_team_id),
            "pts5_diff": h_roll["pts5"] - a_roll["pts5"],
            "gf5_diff": h_roll["gf5"] - a_roll["gf5"],
        }])[PREDICTOR_FEATURE_COLS].fillna(0.0)

        X_scaled = scaler.transform(feature_vec)
        probs = clf.predict_proba(X_scaled)[0]

        # classes_ order: Away Win(0), Draw(1), Home Win(2)
        class_map = {c: i for i, c in enumerate(clf.classes_)}
        p_away = float(probs[class_map.get(0, 0)])
        p_draw = float(probs[class_map.get(1, 1)])
        p_home = float(probs[class_map.get(2, 2)])

        predicted_idx = int(clf.predict(X_scaled)[0])
        outcome_labels = {0: "Away Win", 1: "Draw", 2: "Home Win"}
        predicted_outcome = outcome_labels[predicted_idx]

        # Pull accuracy meta
        def get_meta(key: str) -> str:
            r = conn.execute(
                "SELECT value FROM predictor_meta WHERE key = ?", (key,)
            ).fetchone()
            return r[0] if r else "N/A"

        accuracy_val = get_meta("accuracy")
        baseline_val = get_meta("baseline_accuracy")
        n_total = get_meta("n_total")
        n_test = get_meta("n_test")

        small_note = ""
        if int(n_total) < 50:
            small_note = (
                f"⚠️ Only {n_total} finished matches in dataset — predictions carry "
                "significant uncertainty at this early stage of the season."
            )

        # Build key factor explanation strings
        key_factors = []
        pts_diff = h_roll["pts5"] - a_roll["pts5"]
        if abs(pts_diff) >= 3:
            stronger = "Home side" if pts_diff > 0 else "Away side"
            key_factors.append(
                f"{stronger} has {abs(pts_diff):.0f} more rolling-5 points, indicating much better recent form."
            )
        elif abs(pts_diff) >= 1:
            stronger = "Home side" if pts_diff > 0 else "Away side"
            key_factors.append(f"{stronger} has slightly better recent form (+{abs(pts_diff):.0f} rolling pts).")

        h_hppm = home_ppm(home_team_id)
        a_appm = away_ppm(away_team_id)
        if h_hppm > 0:
            key_factors.append(f"Home team earns {h_hppm:.2f} PPM at home this season.")
        if a_appm > 0:
            key_factors.append(f"Away team earns {a_appm:.2f} PPM on the road this season.")

        gd_diff = h_seas["gd_avg"] - a_seas["gd_avg"]
        if abs(gd_diff) >= 0.5:
            better = "Home" if gd_diff > 0 else "Away"
            key_factors.append(
                f"{better} side has a superior per-match goal difference ({gd_diff:+.2f} differential)."
            )

        if not key_factors:
            key_factors.append("Both teams have similar statistical profiles — close matchup expected.")

        return {
            "prob_home_win": round(p_home, 3),
            "prob_draw": round(p_draw, 3),
            "prob_away_win": round(p_away, 3),
            "predicted_outcome": predicted_outcome,
            "key_factors": key_factors,
            "model_accuracy": accuracy_val,
            "baseline_accuracy": baseline_val,
            "n_matches_trained": n_total,
            "n_test_matches": n_test,
            "small_data_note": small_note,
        }

    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    summary = run_clustering()
    print("Clustering Summary:", summary)
    res = train_predictor()
    print("Predictor:", {k: v for k, v in res.items() if k != "feature_importance"})
