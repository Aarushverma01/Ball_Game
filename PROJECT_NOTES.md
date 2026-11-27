# Project Notes & Handoff Log

## Step 1 of 5 Summary (Foundation)
- Full Premier League dataset downloaded from FPL API and football-data.co.uk.
- Initialized SQLite relational database (`data/football.db`) with 6 core tables:
  `teams`, `players`, `fixtures`, `player_match_stats`, `team_match_stats`, `meta`.
- Cross-source team name mapping verified with 100% match rate across all 20 clubs.

---

## Step 2 of 5 Summary (Auto-Updater & Feature Engineering)

### 1. What Was Built
- **Incremental Auto-Updater (`src/updater.py`)**:
  - `update_data()` checks the FPL API for newly finished or modified fixtures compared against `fixtures` and `player_match_stats`.
  - When matches have concluded, it downloads *only* the new fixture scores, team match stats, and player appearance records for affected teams.
  - Idempotent and safe: duplicate runs add zero duplicate rows and report `"No new matches found. Database is already up to date."`.
  - Offline-safe: network errors or offline mode are caught gracefully without crashing, preserving existing data and returning an informative warning.
  - Automatically triggers the downstream analytics pipeline whenever new data is stored.
- **Feature Engineering Engine (`src/features.py`)**:
  - Creates 4 new analytical tables: `player_season_features`, `player_form`, `team_form`, and `team_season_features`.
  - Normalizes statistics per 90 minutes and generates position-specific player ratings (0–10).
  - Computes 5-match rolling form for players (ratings) and teams (points and goal differential trends).
- **Modular Pipeline Orchestrator (`src/pipeline.py`)**:
  - `run_pipeline()` executes registered analytical steps sequentially.
  - Easily extensible for subsequent steps (e.g. clustering models, match prediction).
- **Streamlit Integration (`app.py`)**:
  - Features real-time player ratings, position filters, team season metrics, and rolling 5-match form explorers.
  - Sidebar button connects directly to `update_data()` for one-click updates.

---

### 2. New Table Schemas (`data/football.db`)

#### `player_season_features`
Season-level per-90 metrics and custom position-adjusted player rating.
- `player_id`: INTEGER PRIMARY KEY (Foreign key -> `players.player_id`)
- `name`: TEXT NOT NULL
- `team_id`: INTEGER (Foreign key -> `teams.team_id`)
- `position`: TEXT ("FWD", "MID", "DEF", "GKP")
- `minutes`: INTEGER (Total minutes played)
- `goals_p90`: REAL (Goals per 90 minutes)
- `assists_p90`: REAL (Assists per 90 minutes)
- `xG_p90`: REAL (Expected goals per 90 minutes)
- `xA_p90`: REAL (Expected assists per 90 minutes)
- `shots_p90`: REAL (Estimated shot volume per 90 minutes based on underlying threat)
- `key_passes_p90`: REAL (Estimated key passes per 90 minutes based on underlying xA)
- `bps_p90`: REAL (Bonus points system actions per 90 minutes)
- `clean_sheets_p90`: REAL (Clean sheets per 90 minutes)
- `goals_conceded_p90`: REAL (Goals conceded per 90 minutes)
- `saves_p90`: REAL (Saves per 90 minutes)
- `rating`: REAL (Position-adjusted rating from 1.0 to 10.0)
- `is_qualified`: INTEGER (1 if minutes >= 180, 0 otherwise)

#### `player_form`
Match-by-match performance ratings and 5-game rolling averages.
- `player_id`: INTEGER (Foreign key -> `players.player_id`)
- `fixture_id`: INTEGER (Foreign key -> `fixtures.fixture_id`)
- `gameweek`: INTEGER (Gameweek round number)
- `match_rating`: REAL (Individual match rating from 1.0 to 10.0)
- `rolling_rating_5`: REAL (Rolling mean rating across player's last 5 played matches)
- PRIMARY KEY (`player_id`, `fixture_id`)

#### `team_form`
Match-by-match results, points, and 5-game rolling trends for teams.
- `team_id`: INTEGER (Foreign key -> `teams.team_id`)
- `fixture_id`: INTEGER (Foreign key -> `fixtures.fixture_id`)
- `gameweek`: INTEGER (Gameweek round number)
- `result`: TEXT ('W', 'D', 'L')
- `points`: INTEGER (3 for win, 1 for draw, 0 for loss)
- `rolling_points_5`: REAL (Total points accumulated over the last 5 matches, max 15)
- `rolling_goals_for_5`: REAL (Total goals scored over the last 5 matches)
- `rolling_goals_against_5`: REAL (Total goals conceded over the last 5 matches)
- PRIMARY KEY (`team_id`, `fixture_id`)

#### `team_season_features`
Comprehensive season aggregates and playing style indicators.
- `team_id`: INTEGER PRIMARY KEY (Foreign key -> `teams.team_id`)
- `played`: INTEGER (Matches played)
- `wins`: INTEGER
- `draws`: INTEGER
- `losses`: INTEGER
- `points`: INTEGER (Total league points)
- `goals_for`: INTEGER (Total goals scored)
- `goals_against`: INTEGER (Total goals conceded)
- `goal_difference`: INTEGER (GF - GA)
- `home_points`: INTEGER (Points earned in home fixtures)
- `away_points`: INTEGER (Points earned in away fixtures)
- `shots_p_match`: REAL (Average shots per match)
- `shots_on_target_p_match`: REAL (Average shots on target per match)
- `corners_p_match`: REAL (Average corners per match)
- `yellow_cards_p_match`: REAL (Average yellow cards per match)
- `red_cards_p_match`: REAL (Average red cards per match)
- `clean_sheets`: INTEGER (Total clean sheets kept)
- `points_p_match`: REAL (Points per match average)

---

### 3. Position-Adjusted Player Rating Formula in Plain Words

The rating system benchmarks players against standard Premier League baseline expectations:
- **Starting Point**: A baseline rating of **5.2** is assigned to represent a steady, average top-flight appearance.
- **Forwards (FWD)**: Heavily rewarded for goal output (`goals_p90` weighted at 1.8) and underlying goal threat (`xG_p90` weighted at 0.9). Chance creation (`assists_p90 + xA_p90`) contributes up to 0.7 points, while disciplinary fouls subtract points.
- **Midfielders (MID)**: Balanced across chance creation (`assists_p90 + xA_p90` weighted at 1.5), goal arrival (`goals_p90 + xG_p90` weighted at 1.3), high BPS involvement in transitions, and defensive team clean sheets.
- **Defenders (DEF)**: Rewarded primarily for defensive solidity and clean sheet rates (`clean_sheets_p90` weighted at 1.8), penalized for conceding more than 0.8 goals per 90, and boosted for set-piece xGI and tackles/clearances.
- **Goalkeepers (GKP)**: Rewarded for clean sheets (1.8 weight) and shot-stopping volume (`saves_p90` at 0.3 per save), penalized for conceding frequently.
- **Qualification Threshold**: Players with under 180 minutes of league action are marked with `is_qualified = 0` to prevent unrepresentative per-90 outliers.
- **Output Range**: All outputs are clamped between **1.0 and 10.0** and rounded to 2 decimal places.

---

### 4. Function Names

#### `src/updater.py`
- `update_data(db_path=None, force_offline=False) -> str`: Core incremental updater function.
- `get_stored_fixtures_state(conn)`: Retrieves cached finished fixture scores and existing player match presence.
- `fetch_api_fixtures(session)`: Fetches fixture status list from FPL API.

#### `src/features.py`
- `build_all_features(db_path=None) -> None`: Master function populating all 4 feature tables.
- `build_player_season_features(conn) -> int`: Generates per-90 stats and ratings.
- `build_player_form(conn) -> int`: Generates match ratings and 5-game rolling player averages.
- `build_team_form(conn) -> int`: Computes match outcomes and 5-game rolling team metrics.
- `build_team_season_features(conn) -> int`: Aggregates team standings, home/away splits, and style stats.
- `calculate_player_season_rating(row) -> float`: Evaluates season rating from per-90 stats.
- `calculate_match_rating(row, pos) -> float`: Evaluates single-match performance rating.

#### `src/pipeline.py`
- `run_pipeline(db_path=None) -> List[Dict[str, str]]`: Sequentially executes registered analytical steps.
- `register_step(step_name, step_func) -> None`: Extensibility hook to add future pipeline stages.

---

### 5. Verification & Test Results

1. **Idempotent Updates**:
   - Running `python -m src.updater` consecutively resulted in zero duplicate rows and returned:
     `"No new matches found. Database is already up to date."`
2. **Update Simulation Test**:
   - Deleted Gameweek 9 from `fixtures` (set finished=0), `player_match_stats`, and `team_match_stats`.
   - Executed `python -m src.updater`.
   - Successfully identified the 10 missing matches, downloaded missing statistics, repopulated 670 player match records, and triggered the pipeline:
     `"Added 10 matches, updated 670 player match records."`
3. **Offline Safety Test**:
   - Executed `update_data(force_offline=True)` and simulated network severance in sandbox mode.
   - Retries cleanly timed out and gracefully caught the connection error:
     `"Warning: Data sources unreachable (simulated offline mode). Existing database preserved."`
   - Verified that zero existing data was lost or corrupted and the application never crashed.
4. **Sanity Check of Generated Features**:
   - **Top 5 Rated Players (Min 180 mins)**:
     1. Patrick Dorgu (MID, 195 mins, Rating: 8.83)
     2. Pascal Groß (MID, 880 mins, Rating: 8.53)
     3. João Pedro (FWD, 521 mins, Rating: 8.50)
     4. Erling Haaland (FWD, 889 mins, 9 Goals, Rating: 8.44)
     5. Johan Manzambi (MID, 461 mins, Rating: 8.43)
   - **Top 5 League Standings (from `team_season_features`)**:
     1. Arsenal: 9P, 8W, 0D, 1L, 24 Pts (+9 GD, 13.0 Shots/M)
     2. Man City: 9P, 7W, 0D, 2L, 21 Pts (+10 GD, 15.3 Shots/M)
     3. Brighton: 9P, 6W, 1D, 2L, 19 Pts (+17 GD, 16.6 Shots/M)
     4. Chelsea: 9P, 5W, 1D, 3L, 16 Pts (+4 GD, 14.0 Shots/M)
     5. Liverpool: 9P, 4W, 3D, 2L, 15 Pts (+2 GD, 15.6 Shots/M)

---

## Step 3 of 5 Summary (Multi-Page Streamlit Analytics App)

### 1. What Was Built
- **Multi-Page Application Architecture**:
  Utilizes Streamlit's native `pages/` directory structure to offer dedicated, specialized analytical views while maintaining `app.py` as the command center.
- **Team Analytics Page (`pages/1_Teams.py`)**:
  - Interactive club selector across all 20 Premier League clubs.
  - KPI banner: Table Position, Total Points, Points Per Game (PPG), Record (W-D-L), Goal Difference, Home/Away Points split, Shots/Match, Corners/Match, and Clean Sheets.
  - Form & Style Visualizations:
    - Interactive Plotly chart of 5-match rolling points and single match points.
    - Rolling 5-match goals scored vs goals conceded trend chart.
    - Tactical Playing Style vs League Average benchmark comparison table.
  - Squad Breakdown Table: Complete squad ratings, minutes, goals, assists, xG, xA, and qualification tags.
  - Fixtures & Results Table: All completed and upcoming fixtures for the chosen club with home/away venue, kickoff timestamps, scores, and match outcomes.
- **Player Analytics Page (`pages/2_Players.py`)**:
  - Multi-criteria filtering sidebar by Club, Position (FWD, MID, DEF, GKP), and Minimum Minutes played.
  - Player Scouting Card: Bio, club, price, minutes, custom 0–10 rating, qualification badge, and season summary KPIs.
  - **Playing Style Radar Chart (Plotly)**: 6-axis polar comparison (Goals/90, xG/90, Assists/90, xA/90, Shots/90, KeyPass/90) overlaid directly against position peer averages.
  - **Form Trajectory Chart (Plotly)**: Dual-series visualization showing single match ratings and 5-game rolling rating curves across gameweeks.
  - Match-by-Match Log Table: Detailed match appearances with opponent, venue, minutes, returns, BPS, and match ratings.
- **Head-to-Head Comparison Page (`pages/3_Compare.py`)**:
  - **Player vs Player Mode**:
    - Select two players for head-to-head evaluation.
    - KPI cards displaying metrics and difference deltas.
    - Overlaid 6-axis Playing Style Radar chart comparing both players simultaneously.
    - Overlaid 5-match rolling form line chart showing form trajectory over the season.
    - Full comparative metrics table.
  - **Team vs Team Mode**:
    - Select two clubs for tactical head-to-head comparison.
    - KPI cards with position, points, and goal difference deltas.
    - Overlaid 5-match rolling points form trajectory.
    - Direct Head-to-Head match records (past finished results or next scheduled fixture).
    - Full season tactical indicators comparison table.
- **Main Dashboard Updates (`app.py`)**:
  - Updated status badges and roadmap to Step 3.
  - Added quick-navigation callout cards directly linking users to the specialized pages.

---

## Step 4 of 5 Summary (Playing Style Clustering, Similar Players & Opponent Scouting)

### 1. What Was Built
- **Tactical Playing Style Clustering (`src/models.py`)**:
  - `run_clustering(db_path)`: Unsupervised $K$-Means clustering executed on standardized per-90 metrics separately for each position group (`FWD`, `MID`, `DEF`, `GKP`) using `StandardScaler`.
  - Applied strictly to players with $\ge 180$ minutes played to avoid small-sample distortions, while unqualified players ($< 180$ mins) are safely mapped to their nearest cluster with a `"(Low Mins)"` flag.
  - Generates and populates the new relational table `player_styles`.
- **How Cluster Counts ($K$) and Tactical Archetype Names Are Decided**:
  - **Optimal $K$ Selection via Silhouette Analysis**:
    - **Forwards (`FWD`, $k=3$, Silhouette: 0.346)**: Distinct separation between pure finishers, playmaking link forwards, and pressing/support runners.
    - **Midfielders (`MID`, $k=3$, Silhouette: 0.260)**: Separates high-volume goal threats, creative advanced playmakers, and defensive holding midfielders.
    - **Defenders (`DEF`, $k=3$, Silhouette: 0.246)**: Separates high-attacking-output full-backs/wing-backs, dominant ball-playing centre-backs, and traditional defensive stoppers.
    - **Goalkeepers (`GKP`, $k=2$, Silhouette: 0.324)**: Separates dominant sweeper-keepers (high clean sheets) from high-volume shot stoppers (high saves per 90).
  - **Automated Centroid-Based Labeling**:
    - Forwards: Cluster with maximum `goals_p90` is assigned **"Clinical Finisher / Target Striker"**; cluster with highest creative sum (`assists_p90 + xA_p90`) is assigned **"Creative / Playmaking Forward"**; the remaining cluster is assigned **"Pressing / Support Striker"**.
    - Midfielders: Cluster with maximum `goals_p90` is assigned **"Goalscoring / Attacking Midfielder"**; cluster with highest creation (`assists_p90 + key_passes_p90`) is assigned **"Advanced Playmaker"**; cluster with lowest offensive and highest defensive/BPS profile is assigned **"Ball-Winning / Holding Midfielder"**.
    - Defenders: Cluster with maximum `xA_p90` is assigned **"Attacking Wing-Back"**; cluster with highest clean sheets minus goals conceded is assigned **"Commanding Centre-Back"**; remaining cluster is assigned **"Traditional Stopper"**.
    - Goalkeepers: Cluster with maximum clean sheets per 90 is assigned **"Commanding Sweeper-Keeper"**; cluster with highest saves per 90 is assigned **"Shot-Stopping Goalkeeper"**.
- **Player Similarity Engine (`find_similar_players`)**:
  - Computes cosine similarity across standardized position-specific per-90 features.
  - Constrained strictly within the same position group to ensure football realism.
  - Returns top $n=5$ stylistic twins with similarity percentage (0–100%), ratings, minutes, and traditional stats.
- **Automated Opponent Scouting Module (`src/scouting.py`)**:
  - `scout_team(team_id)`: Generates a complete tactical dossier:
    - **Recent Form**: Last 5 fixtures with scores, venue (H/A), opponents, and result outcomes.
    - **Home vs Away Record**: Complete venue breakdown (played, W-D-L, points per match, goals scored/conceded, win rate).
    - **Top In-Form Players**: Top 3 danger men ranked by their latest 5-match rolling rating (`rolling_rating_5`).
    - **Tactical Strengths & Weaknesses**: Compares team performance metrics against the Premier League average, returning the top 3 strengths and top 3 vulnerabilities (% difference from league mean).
    - **Upcoming Fixtures**: Schedule of next 5 scheduled matches.
    - **Automated Natural English Narrative Report**: Context-rich synthesis covering table position, momentum, venue disparity, tactical vulnerabilities to exploit, and danger men.
  - `scout_matchup(team_a_id, team_b_id)`: Pre-match tactical head-to-head comparison including form deltas, venue records, past encounters, and tactical preview narrative.
- **Pipeline Integration (`src/pipeline.py`)**:
  - Registered `("Playing Style Clustering", run_clustering)` into `PIPELINE_STEPS`.
  - Every scheduled or on-demand data update automatically recalculates player styles.
- **New & Upgraded Streamlit Pages**:
  - **`pages/2_Player_Profile.py`**: Upgraded from `2_Players.py` with tactical archetype badges and an interactive "Similar Players (Style Twins)" section.
  - **`pages/4_Opponent_Scout.py`**: Interactive opponent tactical scout dossier with Plotly metric deviation bar chart, form pill indicators, home/away record breakdown, in-form danger men, and a pre-match matchup simulator tab.
  - **`pages/5_Playing_Styles.py`**: Interactive scatter plot of all Premier League players colored by style archetype, customizable X/Y metric axes, position filters, archetype profile breakdown cards with top representatives, and full roster table.
  - **`app.py`**: Updated navigation callouts, status badges, and Step 4 roadmap indicators.

---

### 2. New Table Schema (`data/football.db`)

#### `player_styles`
Stores unsupervised clustering assignments and tactical archetype labels.
- `player_id`: INTEGER PRIMARY KEY (Foreign key -> `players.player_id`)
- `position_group`: TEXT ("FWD", "MID", "DEF", "GKP")
- `cluster_id`: INTEGER (KMeans cluster assignment index)
- `style_name`: TEXT (Human-readable tactical archetype, e.g. "Clinical Finisher / Target Striker")

---

### 3. Verification & Validation Results

1. **Sensible Cluster Archetypes**:
   - **Forwards (`FWD`)**:
     - *Clinical Finisher / Target Striker*: João Pedro (8.50), Erling Haaland (8.44), Alexander Isak (8.12) — matches real-world goalscoring leaders.
     - *Creative / Playmaking Forward*: Eddie Nketiah (7.27), Lukas Nmecha (6.62), Viktor Gyökeres (6.51).
     - *Pressing / Support Striker*: Charalampos Kostoulas (7.25), Sidiki Cherif (6.94), Liam Delap (6.77).
   - **Midfielders (`MID`)**:
     - *Goalscoring / Attacking Midfielder*: Patrick Dorgu (8.83), Pascal Groß (8.53), Johan Manzambi (8.43).
     - *Advanced Playmaker*: Jérémy Doku (8.06), Antoine Semenyo (7.91), Mohamed Belloumi (7.72).
     - *Ball-Winning / Holding Midfielder*: Roméo Lavia (6.88), José María Andrés (6.80), Emiliano Buendía (6.78).
   - **Defenders (`DEF`)**:
     - *Attacking Wing-Back*: Maxim De Cuyper (7.96), Benjamin White (7.68), Luka Vušković (7.62).
     - *Commanding Centre-Back*: Olivier Boscagli (7.63), Gabriel Magalhães (7.57), Ezri Konsa (7.41).
     - *Traditional Stopper*: Adam Smith (5.55), Ola Aina (5.53), Nikola Milenković (5.51).
   - **Goalkeepers (`GKP`)**:
     - *Commanding Sweeper-Keeper*: Bart Verbruggen (8.08), David Raya (7.87), James Trafford (7.79).
     - *Shot-Stopping Goalkeeper*: Emiliano Martínez (6.59), Lukás Hornícek (6.49), Robin Roefs (6.05).

2. **Similar Players (Style Twins)**:
   - **Erling Haaland** (Man City, FWD):
     - Zian Flemming (Ipswich Town, 93.1% match)
     - Alexander Isak (Liverpool, 91.7% match)
     - Chuba Akpom (Ipswich Town, 85.2% match)
     - Thierno Barry (Everton, 84.4% match)
   - **Declan Rice** (Arsenal, MID):
     - Christos Tzolis (Arsenal, 92.6% match)
     - Cody Gakpo (Liverpool, 85.9% match)
     - Mikkel Damsgaard (Brentford, 85.9% match)
     - Mathias Jensen (Brentford, 85.8% match)
     - Antoine Semenyo (Man City, 84.7% match)

3. **Scouting Report Summaries**:
   - **Arsenal (#1)**:
     - Summary: *"Arsenal currently occupy position #1 in the Premier League table with 24 points from 9 fixtures (8W, 0D, 1L) and a goal difference of +9. In terms of momentum, they are on an outstanding run of 4 wins in their last 5 games (recent form: LWWWW). They demonstrate a pronounced home advantage, collecting 3.0 points per match at home (4 wins from 4) compared to 2.4 on their travels. Tactically, their standout strength is clean sheet rate (+126.4% vs league avg) and points per match (+96.2%), while opponents can target their relative weakness in shots created per match (-5.0% vs league avg). Key danger man Declan Rice (Advanced Playmaker, form rating 7.95) is their focal point."*
   - **Liverpool (#5)**:
     - Summary: *"Liverpool currently occupy position #5 in the Premier League table with 15 points from 9 fixtures (4W, 3D, 2L) and a goal difference of +2. In terms of momentum, they have taken 9 points from their last 5 fixtures (3W-0D-2L) (recent form: WLWWL). Remarkably, they perform significantly better on the road, picking up 2.5 points per match away versus 1.0 in front of their home supporters. Tactically, their standout strength is clean sheet rate (+50.9% vs league avg) and defensive solidity (fewer conceded) (+25.9%). Key danger man Alexander Isak (Clinical Finisher / Target Striker, form rating 7.90) is their focal point."*

4. **Pipeline & Auto-Updater Refreshes Styles**:
   - Running `update_data()` triggers `run_pipeline()`, which executes feature engineering followed by `run_clustering()`.
   - `player_styles` table maintained 672 populated player rows.
   - All modules compiled with zero errors (`python -m py_compile`).

---

## Step 5 of 5 Summary (Final Completion: Match Predictor, Polish, Documentation, Automation)

### 1. What Was Built
- **Match Outcome Predictor (`src/models.py`)**:
  - `_build_match_features()`: Builds a leakage-free feature matrix for each finished fixture using **only pre-match data** (prior rolling form, previous cumulative goals for/against, home/away points per match before each fixture).
  - `train_predictor()`: Trains a multinomial Logistic Regression classifier (0 = Away Win, 1 = Draw, 2 = Home Win).
    - **Time-based split**: Chronological train (first 70% of fixtures) / test (remaining 30%) split rather than random shuffling, properly mirroring real match forecasting without lookahead bias.
    - **Baseline evaluation**: Compares model accuracy against the naive baseline (always predict Home Win).
    - **Data-size awareness**: Explicitly reports model accuracy alongside sample-size caveats (e.g. wide uncertainty when dataset is small early in the season).
    - Stores trained model weights (`pickle`) and metadata in `predictor_meta` table.
  - `predict_match(home_team_id, away_team_id)`: Generates calibrated outcome probabilities (`prob_home_win`, `prob_draw`, `prob_away_win`), predicted outcome label, and plain-English explanatory factors (form differentials, venue PPMs, goal differences).
- **Pipeline Integration (`src/pipeline.py`)**:
  - Registered `("Match Outcome Predictor", train_predictor)` as Step 3 in `PIPELINE_STEPS`.
  - When new match results arrive via `src.updater`, feature tables, K-Means clustering, and predictor retraining run automatically in sequence.
- **Dedicated Predictor & About Pages**:
  - **`pages/6_Match_Predictor.py`**: Team dropdowns, probability bar chart, win/draw/loss probability cards, key factors breakdown, transparent model accuracy vs baseline metrics, and a prominent disclaimer note emphasizing estimates over certainties.
  - **`pages/7_About.py`**: Explains data origins (FPL API + football-data.co.uk), FPL vs official stats differences, player rating formulas, clustering silhouette methodology, predictor architecture, and known limitations.
- **Performance & UI Polish**:
  - Added `@st.cache_data` caching to player queries, team lookups, and match logs across pages for fast page navigation.
  - Standardized consistent design system across all 7 pages with uniform KPI cards, color palettes, and responsive layouts.
  - Multi-page navigation in `app.py` updated with quick-navigation cards for all 7 sections.
- **Automation & Scheduling (`.github/workflows/update-data.yml`)**:
  - GitHub Actions workflow running on a daily cron schedule (`0 6 * * *`) and on-demand via `workflow_dispatch`.
  - Automatically executes `python -m src.updater`, verifies changes, and commits the updated SQLite database.
  - Includes documentation and recipes for alternative local scheduling with Windows Task Scheduler and Linux/macOS cron.
- **Portfolio-Quality README (`README.md`)**:
  - Comprehensive overview, visual badges, page index, architectural flow diagram, setup commands, rating formula, cluster definitions, model mechanics, and future roadmap.

---

### 2. Final Verification & Validation Results

1. **Pipeline Execution (`src.pipeline`)**:
   - `Feature Engineering`: 0.45s (672 player features, 5890 player form, 180 team form, 20 team season rows)
   - `Playing Style Clustering`: 0.22s (672 player styles classified across 4 position groups)
   - `Match Outcome Predictor`: 0.18s (Trained on 62 matches, evaluated on 28 matches)
   - Total pipeline runtime: **< 1.0s**.

2. **Database Integrity (12 Tables in `data/football.db`)**:
   - `teams`: 20 rows
   - `players`: 672 rows
   - `fixtures`: 380 rows (90 finished, 290 upcoming)
   - `player_match_stats`: 6562 rows
   - `team_match_stats`: 180 rows
   - `meta`: 5 rows (sync timestamps, gameweek, season)
   - `player_season_features`: 672 rows
   - `player_form`: 5890 rows
   - `team_form`: 180 rows
   - `team_season_features`: 20 rows
   - `player_styles`: 672 rows
   - `predictor_meta`: 6 rows

3. **Predictor Benchmarks**:
   - Time-based test set: 28 matches (Gameweeks 7–9).
   - Model Accuracy: 39.3% vs Home-Win Baseline: 42.9%.
   - Honest reporting: Early in the season (90 matches), high variance and sample limits mean naive home-win heuristic is competitive with linear models.
   - Sample fixture predictions:
     - Arsenal (H) vs Liverpool (A): HW: 66.8%, Draw: 19.3%, AW: 13.9% → Home Win
     - Man City (H) vs Brighton (A): HW: 62.6%, Draw: 29.0%, AW: 8.3% → Home Win
     - Spurs (H) vs Man Utd (A): HW: 86.7%, Draw: 7.4%, AW: 5.9% → Home Win

4. **Code Quality & Packaging**:
   - Zero syntax errors: 100% clean compilation via `py_compile`.
   - `requirements.txt` verified with all standard dependencies (`pandas`, `numpy`, `requests`, `plotly`, `scikit-learn`, `streamlit`).

---

## Final Project Status: ALL 5 STEPS COMPLETE ✅
The Premier League Football Analytics application is fully built, tested, documented, and production-ready.
