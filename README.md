# ⚽ Premier League Football Analytics

> A full-stack Python data pipeline and interactive Streamlit dashboard that automatically downloads, processes, and visualises Premier League match data — with playing style clustering, automated opponent scouting dossiers, and a match outcome predictor.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)](https://scikit-learn.org/)
[![SQLite](https://img.shields.io/badge/SQLite-Database-green?logo=sqlite)](https://sqlite.org/)

---

## 🌟 Features

| Category | Features |
|----------|----------|
| **Data** | Auto-downloads from FPL API & football-data.co.uk · Incremental updates · 11 SQLite tables |
| **Player Analytics** | Custom 0–10 position-adjusted rating · per-90 stats · form trajectory · match log |
| **Team Analytics** | League table · tactical style vs league average · home/away splits · fixtures |
| **Playing Styles** | K-Means clustering per position (FWD/MID/DEF/GKP) · interactive scatter plot |
| **Similar Players** | Cosine similarity style twins within position group |
| **Opponent Scouting** | Automated tactical dossier · strengths/weaknesses · danger men · NLP narrative |
| **Match Predictor** | Logistic Regression · leakage-free time-based split · honest accuracy disclosure |
| **CI/CD** | GitHub Actions daily auto-update workflow · manual trigger |

---

## 📸 App Pages

| # | Page | Description |
|---|------|-------------|
| 🏠 | Home (`app.py`) | Dashboard overview, database stats, one-click update |
| 🛡️ | Teams | Club form, tactical style radar vs league, squad ratings |
| 👟 | Player Profile | Archetype badge, radar chart, form trend, style twins |
| ⚖️ | Compare | Player vs Player / Team vs Team side-by-side |
| 🎯 | Opponent Scout | Automated tactical dossier with generated English narrative |
| 🎨 | Playing Styles | Scatter plot coloured by archetype, archetype explorer |
| 🔮 | Match Predictor | Win/Draw/Loss probabilities with key factor breakdown |
| ℹ️ | About & Data | Data sources, formulas, methodology, limitations |

> **Screenshots:** Add `screenshots/` folder with images to display here.

---

## 🏗️ Architecture

```
FPL API (fantasy.premierleague.com)        football-data.co.uk (boxscores CSV)
        │                                           │
        └──────────────┬────────────────────────────┘
                       │
              src/collector.py  ◄── First-time full download
              src/updater.py    ◄── Incremental daily sync
                       │
              data/football.db  (SQLite — 11 tables)
              ┌────────────────────────────────────┐
              │  teams · players · fixtures        │
              │  player_match_stats                │
              │  team_match_stats · meta           │
              └────────────────────────────────────┘
                       │
              src/features.py  ◄── Per-90 stats, player ratings, rolling form
                       │
              src/models.py    ◄── K-Means clustering + Logistic Regression predictor
                       │
              src/scouting.py  ◄── scout_team(), scout_matchup() (computed on demand)
                       │
              Streamlit (pages/*.py)
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/football-analytics.git
cd football-analytics
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Download Data & Build Database

```bash
python -m src.collector
```

This will:
- Fetch all 20 teams, 672+ players, all fixtures, and match-by-match stats from the FPL API
- Fetch official boxscore stats (shots, corners, cards) from football-data.co.uk
- Build `data/football.db` with 6 raw tables
- Run the full analytics pipeline (features → clustering → predictor)
- Print a row-count summary for every table

### 3. Launch the Dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔄 Keeping Data Up to Date

### Manual Update

```bash
python -m src.updater
```

- Downloads only **new or changed** fixtures/stats since the last run — fast and API-friendly.
- Runs the full analytics pipeline automatically after ingesting new data.
- Handles offline mode gracefully (logs a warning, preserves existing data, never crashes).
- Running twice with no new matches prints: *"No new matches found. Database is already up to date."*

### Scheduled Update — Windows Task Scheduler

1. Open Task Scheduler → Create Basic Task → Name it "PL Data Update"
2. Trigger: Daily at a convenient time (e.g. 07:00)
3. Action: Start a Program
   - Program: `C:\path\to\your\.venv\Scripts\python.exe`
   - Arguments: `-m src.updater`
   - Start in: `C:\path\to\football-analytics`

### Scheduled Update — Linux / macOS cron

```bash
# Edit your crontab
crontab -e

# Add this line to run daily at 07:00 AM
0 7 * * * /path/to/.venv/bin/python -m src.updater >> /path/to/football-analytics/updater.log 2>&1
```

### GitHub Actions (CI/CD)

A workflow is configured at `.github/workflows/update-data.yml`:
- **Scheduled:** Runs daily at 06:00 UTC
- **Manual:** Trigger from the GitHub Actions tab → `update-data` → Run workflow

If the database file is small (<100 MB), changes are committed directly to the repository. For larger databases, see the workflow file for the Git LFS / S3 storage option.

---

## ⭐ Player Rating Formula (0 – 10)

All stats are normalised per 90 minutes. Base score for an average regular starter: **5.2**.

| Position | Key Drivers |
|----------|-------------|
| **FWD** | Goals/90 (×1.8), xG/90 (×0.9), Assists+xA/90 (×0.7), BPS bonus |
| **MID** | Assists+xA/90 (×1.5), Goals+xG/90 (×1.3), Clean sheets bonus, BPS |
| **DEF** | Clean sheets/90 (×1.8), Goals conceded penalty, xGI bonus, BPS |
| **GKP** | Clean sheets/90 (×1.8), Saves/90 (×0.3), Goals conceded penalty |

Yellow cards: −0.2/90 · Red cards: −0.8/90 · All ratings clamped to `[1.0, 10.0]`  
Players with < 180 minutes are flagged `⚠️ Low Sample`.

---

## 🎨 Playing Style Clustering

**Algorithm:** K-Means on `StandardScaler`-normalised per-90 metrics, separately per position group.  
**Cluster count:** Chosen by silhouette score + tactical interpretability.

| Position | *k* | Silhouette | Style Archetypes |
|----------|-----|-----------|-----------------|
| FWD | 3 | 0.346 | Clinical Finisher · Creative Forward · Pressing Striker |
| MID | 3 | 0.260 | Goalscoring Midfielder · Advanced Playmaker · Ball-Winning Midfielder |
| DEF | 3 | 0.246 | Attacking Wing-Back · Commanding Centre-Back · Traditional Stopper |
| GKP | 2 | 0.324 | Commanding Sweeper-Keeper · Shot-Stopping Goalkeeper |

Cluster names are assigned automatically by inspecting which stats are highest at each centroid (e.g. highest `goals_p90` → "Clinical Finisher").

---

## 🔮 Match Predictor

**Model:** Logistic Regression with L2 regularisation  
**Features (all pre-match, no leakage):**
- Rolling 5-match points, goals for/against for both teams
- Season average goals for/against per match
- Home/Away points per match (venue-split)
- Form and goal differential between both teams

**Train/Test split:** Time-based — first ~70% of gameweeks train, last ~30% evaluate.  
The simple baseline (always predict Home Win) is reported alongside model accuracy so you can assess honestly.

> ⚠️ Predictions carry inherent uncertainty. With fewer than ~200 matches, the model is data-limited. Use as one analytical input — not for betting or financial decisions.

---

## 📊 Data Sources

| Source | URL | Contents |
|--------|-----|----------|
| Fantasy Premier League API | `fantasy.premierleague.com/api/bootstrap-static/` | Teams, players, positions, season totals |
| FPL Fixtures | `fantasy.premierleague.com/api/fixtures/` | All fixtures, scores, GW assignments |
| FPL Player History | `fantasy.premierleague.com/api/element-summary/{id}/` | Per-match player stats, xG, xA |
| football-data.co.uk | `football-data.co.uk/mmz4281/2627/E0.csv` | Official shots, corners, cards |

**FPL vs Official Stats Note:** FPL records stats under its own Fantasy rules. Goals and assists may differ slightly from Premier League official totals due to FPL's own attribution rules.

---

## ⚠️ Limitations

- **Small dataset:** With 9 gameweeks (~90 matches), statistical models have wide confidence intervals. Everything improves as the season progresses.
- **No injury/availability data:** The predictor can't account for key absences, tactical rotations, or suspensions.
- **FPL attribution differences:** Some goal and assist attributions differ from official PL records.
- **xG/xA coverage:** Dependent on FPL providing these; some early-season matches may show zeros.
- **No live data:** Updates require running `src.updater` or waiting for the daily GitHub Action.

---

## 💡 Future Ideas

- Confidence intervals on predictions using bootstrap sampling
- Player injury/availability flag integration
- Expected league table from xG/xA simulation
- Fantasy team recommendation engine
- Deployment to Streamlit Community Cloud with database hosted on Supabase
- ELO-style team strength ratings for better prediction features

---

## 🗂️ Project Structure

```
football/
├── data/
│   └── football.db             # SQLite database (11 tables)
├── pages/
│   ├── 1_Teams.py              # Team Analytics & form
│   ├── 2_Player_Profile.py     # Player profile, archetypes, style twins
│   ├── 3_Compare.py            # Head-to-head comparison
│   ├── 4_Opponent_Scout.py     # Opponent scouting dossier
│   ├── 5_Playing_Styles.py     # K-Means style explorer
│   ├── 6_Match_Predictor.py    # Match outcome predictor
│   └── 7_About.py              # Data sources, methodology
├── src/
│   ├── __init__.py
│   ├── db.py                   # Connection & schema init
│   ├── collector.py            # First-time data download
│   ├── updater.py              # Incremental auto-updater
│   ├── features.py             # Feature engineering & ratings
│   ├── pipeline.py             # Modular pipeline runner
│   ├── models.py               # K-Means clustering + predictor
│   └── scouting.py             # Opponent scouting engine
├── .github/
│   └── workflows/
│       └── update-data.yml     # Daily GitHub Actions workflow
├── app.py                      # Streamlit home dashboard
├── requirements.txt
├── README.md
└── PROJECT_NOTES.md            # Engineering handoff log
```

---

## 📦 Requirements

```
streamlit
pandas
numpy
requests
plotly
scikit-learn
```

Install with: `pip install -r requirements.txt`

---

## 📄 Licence

MIT — free to use, modify, and distribute.
