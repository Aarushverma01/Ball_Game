"""
About & Data Sources Page
Explains data origins, the rating formula, clustering methodology,
FPL vs official stats differences, and project architecture.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="About & Data | PL Analytics", page_icon="ℹ️", layout="wide")

st.title("ℹ️ About This App & Data Sources")
st.markdown("Everything you need to know about where the data comes from, how the numbers are calculated, and the app's limitations.")

st.divider()

# ── 1. Data Sources ────────────────────────────────────────────────────────────
st.subheader("📡 Data Sources")
st.markdown(
    """
    This app downloads all data automatically — you never need to upload a file.

    | Source | What It Provides | URL |
    |--------|-----------------|-----|
    | **Fantasy Premier League API** | Player stats, team info, fixtures, per-match history | `fantasy.premierleague.com/api/` |
    | **football-data.co.uk** | Match results, shots, corners, cards (official boxscores) | `football-data.co.uk/mmz4281/2627/E0.csv` |

    > **Note on FPL vs Official Statistics:** FPL records stats under its own Fantasy rules. This means:
    > - Goals and assists may differ slightly from Premier League official totals (FPL has its own assist attribution rules).
    > - "Total points" is an FPL Fantasy scoring metric, not a league metric.
    > - xG and xA figures are sourced from FPL's underlying data feed.
    """
)

st.divider()

# ── 2. Player Rating Formula ────────────────────────────────────────────────────
st.subheader("⭐ Position-Adjusted Player Rating (0 – 10)")
st.markdown(
    """
    Each player receives a custom **position-adjusted season rating** from **1.0 to 10.0**, calibrated so
    that ~6.0–6.5 represents an average Premier League regular starter, 7.5–8.5 is high quality, and 9.0+ is
    world-class / exceptional form.

    **All statistics are first normalised to per-90-minute rates** (e.g. `goals_p90 = goals / minutes × 90`).

    | Position | Formula (simplified) |
    |----------|----------------------|
    | **FWD** | Base 5.2 + (goals_p90 × 1.8) + (xG_p90 × 0.9) + (assists+xA p90 × 0.7) + BPS bonus |
    | **MID** | Base 5.2 + (assists+xA p90 × 1.5) + (goals+xG p90 × 1.3) + clean_sheets bonus + BPS |
    | **DEF** | Base 5.2 + (clean_sheets_p90 × 1.8) − (excess goals conceded × 0.8) + xGI bonus + BPS |
    | **GKP** | Base 5.2 + (clean_sheets_p90 × 1.8) + (saves_p90 × 0.3) − (excess goals conceded × 0.8) |

    Yellow cards subtract 0.2 per 90 and red cards subtract 0.8 per 90 for all positions.
    Players with fewer than **180 minutes** played are marked as `⚠️ Low Sample` and may have inflated or deflated ratings.
    All ratings are clamped to `[1.0, 10.0]`.
    """
)

st.divider()

# ── 3. Playing Style Clustering ─────────────────────────────────────────────────
st.subheader("🎨 Playing Style Archetypes (K-Means Clustering)")
st.markdown(
    """
    Players are grouped into **tactical archetypes** using **unsupervised K-Means clustering** on
    standardised per-90 metrics, performed **separately for each position group** (FWD, MID, DEF, GKP).

    **How it works:**
    1. Only players with ≥ 180 minutes are used as "qualified" cluster centres — this avoids small-sample distortion.
    2. Features are scaled with `StandardScaler` so no single stat dominates.
    3. The number of clusters (*k*) is chosen by **silhouette score** (higher = better-separated clusters) balanced with tactical interpretability.
    4. Each cluster is automatically labelled by inspecting which stats are highest at its centroid:
       - Forwards: highest `goals_p90` → "Clinical Finisher / Target Striker"; highest creative output → "Creative / Playmaking Forward"; etc.
       - Midfielders, Defenders, Goalkeepers: similar logic applied.
    5. Players with < 180 minutes are assigned to the nearest cluster and tagged `(Low Mins)` to flag uncertainty.

    | Position | *k* | Silhouette | Archetypes |
    |----------|-----|-----------|------------|
    | FWD | 3 | 0.346 | Clinical Finisher, Creative Forward, Pressing Striker |
    | MID | 3 | 0.260 | Goalscoring Midfielder, Advanced Playmaker, Ball-Winning Midfielder |
    | DEF | 3 | 0.246 | Attacking Wing-Back, Commanding Centre-Back, Traditional Stopper |
    | GKP | 2 | 0.324 | Commanding Sweeper-Keeper, Shot-Stopping Goalkeeper |
    """
)

st.divider()

# ── 4. Match Predictor ──────────────────────────────────────────────────────────
st.subheader("🔮 Match Outcome Predictor")
st.markdown(
    """
    The predictor uses **Logistic Regression** trained exclusively on **pre-match information**
    — no data leakage from the match result itself.

    **Features used:**
    - Rolling 5-match points, goals scored, and goals conceded for both teams
    - Season average goals for/against per match
    - Home PPM (points per match at home) and Away PPM
    - Point and goal differential between both teams

    **Train/Test split:** Time-based — first ~70% of gameweeks train the model, final ~30% evaluate it.
    This correctly simulates real prediction conditions (you never train on future data).

    **Baseline:** Always predicting Home Win (the most frequent outcome in English football).
    The app reports both model accuracy and baseline accuracy so you can judge honestly.

    > ⚠️ **Important:** With fewer than ~200 matches, the model has limited statistical power.
    > Predictions carry significant uncertainty and should not be used for betting or financial decisions.
    > Accuracy improves as the season progresses and more data becomes available.
    """
)

st.divider()

# ── 5. Auto-Update System ───────────────────────────────────────────────────────
st.subheader("🔄 Automatic Data Updates")
st.markdown(
    """
    The app includes a fully automated incremental update system:

    1. **`python -m src.updater`** — checks the FPL API for newly finished fixtures since the last update.
    2. Only **new or changed data** is downloaded (not a full re-fetch) — fast and API-friendly.
    3. After storing new data, the full analytics pipeline runs automatically:
       - `build_all_features()` — recomputes per-90 stats and player ratings
       - `run_clustering()` — refreshes style archetypes
       - `train_predictor()` — retrains the match predictor on the latest data
    4. If the network is unavailable, existing data is preserved and a clear warning is shown — no crashes.

    You can also click **"🔄 Check & Update Data"** in the sidebar of the Home page.
    """
)

st.divider()

# ── 6. Architecture ─────────────────────────────────────────────────────────────
st.subheader("🏗️ Project Architecture")
st.markdown(
    """
    ```
    FPL API + football-data.co.uk
            │
            ▼
    src/collector.py ──► data/football.db (6 raw tables)
            │
    src/updater.py   ──► incremental sync
            │
    src/features.py  ──► player_season_features, player_form, team_form, team_season_features
            │
    src/models.py    ──► player_styles (K-Means), predictor_meta (Logistic Regression)
            │
    src/scouting.py  ──► scout_team(), scout_matchup() (computed on-demand)
            │
    Streamlit Pages  ──► 1_Teams, 2_Player_Profile, 3_Compare,
                         4_Opponent_Scout, 5_Playing_Styles, 6_Match_Predictor
    ```
    """
)

st.divider()

# ── 7. Limitations ──────────────────────────────────────────────────────────────
st.subheader("⚠️ Known Limitations")
st.markdown(
    """
    - **Small sample size:** With only 9+ gameweeks of data, some statistics and predictions have wide confidence intervals.
    - **FPL vs official stats:** Player goal and assist tallies may differ slightly from Premier League official records due to FPL's own attribution rules.
    - **No player injury/availability data:** The predictor doesn't account for key player absences.
    - **No live odds integration:** Probabilities are model-estimated, not market-calibrated.
    - **xG/xA availability:** xG and xA figures depend on FPL providing them; some matches may have zero values if not reported.
    - **Clustering stability:** With few qualified players per position (especially GKP and FWD), cluster assignments can shift significantly between updates.
    """
)

st.divider()

st.caption("Built with Python · Streamlit · Pandas · scikit-learn · Plotly · SQLite · FPL API · football-data.co.uk")
