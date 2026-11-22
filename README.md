# NBA Prediction Engine

A probabilistic NBA prediction model that evaluates team strength using Bayesian inference. Instead of relying on static Elo ratings, it dynamically tracks Dean Oliver’s Four Factors to generate highly accurate win probabilities and point spreads.

## How It Works

* **The Baseline:** Evaluates teams across four critical metrics (eFG%, TOV%, ORB%, FTR) while automatically adjusting for strength of schedule.
* **The Training:** Uses PyMC to iterate through chronological box scores, constantly updating a team's offensive and defensive baselines after every single game.
* **The Simulation:** Pits opposing distributions against each other in 10,000 parallel Monte Carlo simulations, injecting game-day variance to project the final score.

## Tech Stack

* **Python**
* **PyMC** (Bayesian updating & posterior generation)
* **NumPy** (Vectorized Monte Carlo simulations)
* **Pandas** (Data cleaning & ingestion)
* **JSON** (Lightweight state management)

## Project Layout

```
code/              the model and the daily pipeline (update, simulation, predictions site)
code/research/     model fitting, backtests, accuracy report, log comparisons
model_runs/        preseason ratings, season replays and their prediction logs
data/              saved betting lines
reports/           accuracy report vs Vegas and baselines
scripts/           Windows Task Scheduler install / uninstall
tests/             pytest suite (runs offline against a fake NBA.com)
priors.json        the live team ratings
applied_games.json every game already applied this season
model_params.json  fitted model constants (noise, home court, rest, pace)
prediction_log.csv each game's prediction, logged before the result is applied
```

## Future Features (v2.0)

* **Automated Daily Updater (ETL):** Integration with `nba_api` to fetch overnight box scores and update the model's saved state via online learning, without retraining historical data.
* **Autoregressive Time-Decay:** Giving more mathematical weight to recent games and win streaks.
* **Dynamic Pace Distributions:** Team-specific possession curves to accurately project final scores.
* **Home-Court Advantage:** Algorithmic adjustments to team baselines based on the venue.

## Predictions Website

Builds a simple web page with the model's picks for this week's games.

```bash
pip install -r requirements.txt
python code/build_site.py            # today + the next 6 days
open site/index.html                 # or just double-click it
```

* **Schedule:** pulled from NBA.com's free public schedule (falls back to ESPN's public scoreboard). No API key needed.
* **Predictions:** each game runs `simulate_factors` from `code/simulation.py` (10,000 sims) using `priors.json`.
* **Swapping in a retrained model:** overwrite `priors.json`, or run `python code/build_site.py --priors path/to/new_priors.json`. The website only talks to the model through `code/predict.py`, so if the model's interface changes, that's the only file to update.
* Finished games show the final score and whether the model's pick was right. `site/predictions.json` has the same data as JSON.
* Options: `--start YYYY-MM-DD` and `--days N` to pick a different window.
