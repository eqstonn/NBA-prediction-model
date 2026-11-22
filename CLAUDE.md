# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A Bayesian NBA game predictor. Each team has independent **offensive** and **defensive** bell curves (mean + std) for Dean Oliver's Four Factors: eFG%, TOV%, ORB%, FTR. These are learned game-by-game with PyMC and stored in `priors.json`. Predictions are 10,000-draw Monte Carlo sims that turn the factors into points.

- **Strength of schedule:** a game's expected factor = `(team offense + opponent defense) / 2`. The observed value updates *both* curves, so a strong game against a good defense moves the rating more than the same game against a bad one.
- **Prior → posterior:** after each game, the posterior mean/std is written back and becomes that team's prior for its next game.

### Current state and goal

- `priors.json` was trained on all games **before the current (2026-27) season** started, using the Kaggle "NBA Dataset: Box Scores and Stats (1947 - Today)" CSV.
- **Next goal:** take games played this season, update the priors from each one (online learning, no retraining from scratch), and keep predicting upcoming games. The README's v2.0 "Automated Daily Updater" (fetch box scores with `nba_api`) is this feature.
- **Other v2.0 roadmap items:** time decay so recent games weigh more, and garbage-time filtering (15+ point margins in the 4th quarter). Dynamic pace (Phase 7) and the home-court boost (Phase 8) are live, together with the fitted simulation σ (the **pace-home switch**, see the comparisons in Gotchas). Rest days / back-to-backs (Phase 9) are live too since the **rest switch** (the live model is pace-home-rest).

## Commands

The user is on **Windows** with a venv in `venv/`. Run everything from the **repo root**.

```powershell
.\venv\Scripts\Activate.ps1          # activate (PowerShell)
pip install -r requirements.txt

python code/build_site.py                                # predictions site for today + next 6 days -> site/index.html
python code/build_site.py --start 2026-11-16 --days 7    # custom window
python code/build_site.py --priors other_priors.json     # or set $env:NBA_PRIORS
python code/simulation.py                                # quick CLI sim of 3 hard-coded matchups
python code/dynamic_model.py --out x.json --before 2026-10-03     # TRAINING into a NEW file with the live defaults (paces + home boost + rest; 3 years before the cutoff, ~1 s)
python code/dynamic_model.py --out x.json --before 2026-10-03 --pace off --home off --sigma-update legacy   # = model_runs/priors_pre_2026-27_exact.json
python code/dynamic_model.py --out x.json --before 2026-10-03 --all-history --engine pymc   # every game before the cutoff, sampled (hours)
python code/state_manager.py                             # DESTRUCTIVE: resets priors.json to flat league-average defaults
python code/update.py --start-season                     # new season: priors.json <- model_runs/priors_pre_2026-27_pace-home-rest.json, std 0.1/sqrt(20); clears applied_games.json
python code/update.py --start-season --n 10              # same, prior worth N=10 games (std 0.1/sqrt(10))
python code/update.py --start-season --from model_runs/priors_pre_2026-27.json --pace off   # reset from the frozen snapshot (no paces)
python code/update.py --update                           # apply every finished, not-yet-applied 2026-27 game (saves after each game)
python code/update.py --update --through 2026-11-01 --limit 20   # stop at a date / after N games
python code/update.py --update --lines off               # same without saving betting lines (default on; needs $env:ODDS_API_KEY)
python code/daily.py                                     # Phase 11 daily run: --update (live defaults) + morning lines + build_site (log: logs/daily_YYYY-MM-DD.log)
python code/daily.py --pregame                           # closing-line snapshot if due (1 h before the first tip-off ET, else 6 PM ET); once a day
python code/daily.py --dry-run                           # what a run would do now, local files only (add --pregame for that mode); writes nothing
powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1     # register the two Task Scheduler tasks (the user runs it; uninstall_tasks.ps1 removes them)
python code/injuries.py                                  # Phase 12: fetch the injury report (ESPN, CBS backup) -> data/injuries_2026-27.csv (gitignored) + key players
python code/build_site.py --injuries off                 # site without injury warnings; --key-top 5 --key-mpg 25 --injury-days 2 are the defaults; --seed N = same win % every build
python code/lines.py                                     # one betting-lines snapshot of upcoming games -> data/lines_2026-27.csv (1 Odds API request)
python code/lines.py --closing                           # print each finished game's closing line (no request)
python code/research/historical_lines.py                          # match stats/betting/nba_2008-2026.csv (Kaggle) to the training games; --out to save
python code/research/report.py                                    # accuracy report vs Vegas + baselines -> reports/accuracy_report.md + calibration.png (~1.5 min)
python code/research/backtest.py                                  # live-procedure backtest of 2024-25 + 2025-26 (prints accuracy / Brier per season, ~1 min)
python code/research/fit_calib.py --diagnose                      # Phase 10b: where the underconfidence comes from (~3 min, writes nothing)
python code/research/fit_calib.py --overwrite                     # refit the win-probability temperature on 2024-25 -> model_params.json["calib"] (~25 s)
python code/research/fit_calib.py --evaluate --old-log model_runs/log_pace-home-rest.csv --new-log model_runs/log_calib.csv   # test on 2025-26 + 2026-27
python code/update.py --replay --from model_runs/priors_pre_2026-27_pace-home-rest.json --out x.json --log x.csv --calib on   # = model_runs/log_calib.csv
python code/research/fit_react.py --diagnose                      # Phase 10c: why the ratings under-react (~7 min, writes nothing)
python code/research/fit_react.py --overwrite                     # refit N, M (grid) + the react calibration temperature on 2024-25 -> model_params.json["react"] (~8 min)
python code/research/fit_react.py --evaluate --old-log model_runs/log_pace-home-rest.csv --new-log model_runs/log_react.csv   # test on 2025-26 + 2026-27 (~40 s)
python code/update.py --replay --react on --from model_runs/priors_pre_2026-27_pace-home-rest.json --out x.json --log x.csv   # = model_runs/log_react.csv
python code/update.py --trial 5                          # DRY RUN: first 5 games of 2026-27 in memory; prints mean changes + timing, writes nothing
python code/update.py --trial 5 --m 20                   # same with per-game drift tau = 0.1/20 (default M=30)
python code/update.py --replay --from model_runs/priors_pre_2026-27_pace-home-rest.json --out x.json --log x.csv
                                                         # rebuild the season into another file with the live defaults (= log_pace-home-rest.csv);
                                                         # never touches priors.json/applied_games.json
python code/research/compare.py model_runs/log_base.csv log_other.csv        # side-by-side accuracy of 2+ prediction logs
python code/research/fit_sigma.py --overwrite                     # refit per-factor noise sigma on the training data -> model_params.json (~45 s)
python code/research/fit_sim.py --overwrite                       # refit factor correlation, points formula, pace sigma -> model_params.json (~5 s)
python code/research/fit_home.py --overwrite                      # refit the home-court boost -> model_params.json["home"] (~15 s)
python code/research/fit_rest.py --overwrite                      # refit the rest (back-to-back) effect -> model_params.json["rest"] (~3 s)
python code/dynamic_model.py --out x.json --before 2026-10-03 --rest off   # = model_runs/priors_pre_2026-27_pace-home.json (the previous live model)
python code/update.py --replay --from model_runs/priors_pre_2026-27_pace-home.json --out x.json --log x.csv --rest off   # = model_runs/log_pace-home.csv
python code/research/train_calibration.py --variants old-live live --home off on   # old vs new live simulation on ~2,600 training games (~40 s)
python code/research/train_calibration.py --home off on           # every simulation variant (~2 min)
python code/research/train_calibration.py --variants live --rest off on   # the live model without / with rest (~30 s)
# LIVE DEFAULTS everywhere (params.py): --engine exact, --sigma-update fitted, --sigma-sim fitted, --pace on,
#        --sim-corr off, --home on, --rest on. They need priors with team paces (priors.json,
#        priors_pre_2026-27_pace-home-rest.json) and each team's rest (NBA.com's schedules, stats/schedules/).
# The previous live model (pace-home) is --rest off (from priors_pre_2026-27_pace-home.json; reproduces log_pace-home.csv).
# The previous live model (Phase 6) is --sigma-sim legacy --pace off --home off (from priors_pre_2026-27_sigma-update.json;
#        reproduces log_sigma-update.csv exactly). Adding --sigma-update legacy reproduces log_exact.csv exactly.
# Noise: --sigma-update fitted|legacy (update.py, dynamic_model.py) and --sigma-sim fitted|legacy (update.py, build_site.py).
# Simulation (Phase 7): --sim-corr on|off and --pace on|off (update.py, build_site.py; --pace also dynamic_model.py).
# Home court (Phase 8): --home on|off (update.py, dynamic_model.py, build_site.py).
# Rest (Phase 9): --rest on|off (update.py, dynamic_model.py, build_site.py; train_calibration.py --rest off on),
#        default on (live since the rest switch).
# Calibration (Phase 10b): --calib on|off (update.py, build_site.py, backtest.py, report.py; train_calibration.py
#        --calib off on), default OFF (not live; waiting on the user's decision).
# Reactivity (Phase 10c): --react on|off (update.py, backtest.py, report.py; build_site.py for the calib temperature),
#        default OFF (not live). On = N, M from model_params.json["react"]; --n/--m (default 20/30) can't be combined with it.
# --replay and dynamic_model.py never replace an existing output file unless you pass --overwrite.

python -m pytest tests                                   # tests (~95 s; real PyMC fits + a fake NBA.com; never touch the real priors.json)
```

No linter or build step. The repo is on GitHub (`eqstonn/NBA-prediction-model`). **Never commit, push or open PRs. The user makes all commits and pushes themselves**, even when a task spec says "commit": make changes, leave them uncommitted, and hand over a commit message plus the exact `git add` commands. `.gitignore` ignores `stats/`, `site/`, `venv/`, `__pycache__/` and `.pytest_cache/`.

## Architecture

All code is in `code/` as flat scripts that import each other by bare module name (`from data_prep import ...`). Run them as `python code/<file>.py`, not with `-m`.

**Repo layout:**
- `code/`: the model and the live pipeline (everything the daily run, `--update`, training and the site use).
- `code/research/`: one-off research and evaluation scripts: `fit_*.py`, `backtest.py`, `report.py`, `compare.py`, `train_calibration.py`, `historical_lines.py`. Each starts with `sys.path.insert(0, <code/>)` so it can import the model modules; run them as `python code/research/<file>.py`. Nothing in `code/` imports them (keep it that way); the tests put both folders on `sys.path` (`tests/fake_nba.py`).
- Repo root: only the live state, `priors.json`, `applied_games.json`, `model_params.json`, `prediction_log.csv`.
- `model_runs/`: every other priors file and prediction log: the preseason trainings `priors_pre_2026-27*.json` (incl. the frozen snapshot and `--start-season`'s source), the season replays `priors_2026-27_*.json` and their logs `log_*.csv` (incl. `log_pace-home-rest.csv`, the live log the site and report read). Wherever this file names one of them, it lives there (`update.RUNS_DIR`, `dynamic_model.RUNS_DIR`). Write new experiment outputs there too (`--out model_runs/x.json --log model_runs/x.csv`).
- **Replay tests and the season:** the `test_*replay*reproduces*` tests replay every game in the real `applied_games.json` and compare with the 210-game logs, so they fail once more games are applied (236 since 2026-11-21's daily run). Replaying only the first 210 games still reproduces them byte for byte (checked 2026-11-21 after the move).

**Training path:** `data_prep.py` → `dynamic_model.py` → a new priors file
- `data_prep.py` reads the Kaggle `TeamStatisticsExtended.csv`, which isn't in the repo. Training looks for it at `stats/TeamStatisticsExtended.csv` or `stats/NBA-DataSet/TeamStatisticsExtended.csv` (the unzipped dataset, currently there), or takes `--csv`. `clean_data_frame(df, before, years)` drops rows without `gameId`/`gameType`, keeps games before `before` and within `years` of it (`years=None`: all history), and sorts chronologically. Called without `before`, it keeps the original behavior: the last 3 years up to today. It then selects the camelCase Four Factor columns (`effectiveFieldGoalPercentage`, `teamTurnoverPercentage`, `offensiveReboundPercentage`, `freeThrowAttemptRate`). Factors are fractions (e.g. eFG ≈ 0.54), not percents.
- `dynamic_model.py --out FILE --before DATE [--years 3 | --all-history] [--engine exact|pymc]` starts every team in the window from `state_manager.default_priors` (flat league averages, std 0.05). Each row (one per team per game, so each game twice) goes through `bayes_update.update_game(priors, row, tau=0)`, and the result is written to `--out`. With no flags it trains the live model (fitted σ, team paces, home boost, rest). It refuses to write `priors_pre_2026-27.json`, `priors_pre_2026-27_pace-home.json`, `priors_pre_2026-27_pace-home-rest.json`, `priors.json`, `applied_games.json`, `priors_2026-27_base.json` or `model_params.json`. **Use `--before 2026-10-03`**, the first day of the 2026-27 preseason. The Kaggle file gives a `gameType` only to *this* season's preseason games (Oct 3–16, 2026; older preseasons have none and are dropped), so a later cutoff would train on 2026-27 preseason games and add a 38th team ("Lions", `50015`). With 2026-10-03 and the default 3 years, training gets exactly the original's 3,963 games (2023-10-24 to 2026-06-13: regular season, playoffs, play-in, the 2025 Cup final, and 2026 All-Star games, which only touch the 7 non-NBA All-Star team keys) and its 37 teams. The old in-place mode (update `priors.json`, window relative to today) is gone, because it double-counted this season.
- **`priors_pre_2026-27_exact.json`** is that 3-year exact retrain. It differs from the PyMC-trained frozen file by a median 0.0026 (max 0.025) on NBA means, and the frozen stds are ~8% smaller. Same window, same game types, no restart double-counting (all three were checked by sweeping the alternatives). The cause is MCMC error compounding over ~250 chained fits per curve with tau = 0.
- `bayes_update.py` holds the shared per-row update. `update_game(priors, game, tau, random_seed, engine, sigma)` takes `game = {"team", "opponent", "eFG", "TOV", "ORB", "FTR"}`, the team's offensive line. Per factor `f` the model is offense `N(m_o, s_o²)`, defense `N(m_d, s_d²)`, observed `N((o+d)/2, σ_f²)`. It writes back each curve's posterior mean/std. With `tau > 0`, the curves in this fit are first widened to `sqrt(std² + tau²)`.
  - **Noise σ_f** (`params.py`, Phase 6) is set **separately for the update and the simulation**.
    - `"fitted"` = `model_params.json["sigma"]` (eFG 0.0637, TOV 0.0364, ORB 0.0719, FTR 0.0854).
    - `"legacy"` = the pre-Phase-6 values, fixed in code: the update used 0.05 for every factor, the simulation 0.05/0.02/0.05/0.02 (`params.LEGACY_UPDATE_SIGMA` / `LEGACY_SIM_SIGMA`).
    - **Defaults everywhere: fitted for the update and the simulation** (`params.update_sigma()`, `params.sim_sigma()`; training, `--update`, `--replay`, `simulation.py`, `predict.py`, `build_site.py`, the prediction log). Phase 6 used legacy for the simulation, which only scored best with the old points formula (pace off); see the comparisons below.
    - Override with `--sigma-update` / `--sigma-sim`, or by passing `sigma=` dicts.
  - **`fit_sigma.py`** estimated σ from the training data only (Kaggle, 3 years before 2026-10-03; no 2026-27 game). Method: the one-step-ahead (prequential) predictive likelihood. For each candidate σ it runs the exact training pass and scores each row's actual value under the forecast `N((m_o+m_d)/2, (s_o²+s_d²)/4 + σ²)` made before that row. It then picks the best σ per factor on a grid (0.005 steps, then 0.0001). At the optimum the squared standardized residuals average 0.99–1.00. Training has tau = 0, so σ also absorbs some team change across the 3 seasons. `model_params.json["sigma_fit"]` records the data, method and log-likelihoods.
  - **`engine="exact"` (default everywhere):** the closed-form conjugate (Kalman) update in `_fit_exact`. With `V = (s_o² + s_d²)/4 + σ_f²` and `surprise = y − (m_o + m_d)/2`: `m_o' = m_o + (s_o²/2)/V · surprise`, `s_o' = sqrt(s_o² − (s_o²/2)²/V)`, and the same for defense. Instant, exact, no seeds needed.
  - **`engine="pymc"`:** the original PyMC model in `_fit_pymc` (NUTS, `pm.sample(1000)`). Same answer plus sampling noise: over the 2026-27 replay, median 0.0012 and max 0.0050 from exact, with no bias. Kept for model extensions that aren't Normal/linear (bounded priors, Student-t, learned σ, hierarchical).
  - pymc is imported lazily (`_pymc()`), only on the first PyMC fit; `PYTENSOR_FLAGS="cxx="` is set at the top of the module before that. **Import pymc only through this module.**
- `--engine exact|pymc` is accepted by `dynamic_model.py` and `update.py` (`--update`, `--replay`, `--trial`). `--sigma-update` is accepted by both. `--sigma-sim` is accepted by `update.py` (`--update`, `--replay`) and `build_site.py`. `--sim-corr` likewise by `update.py` and `build_site.py`; `--pace` by those two and `dynamic_model.py`. Every `applied_games.json` entry records `engine`, `sigma_update`, `sigma_sim`, `sim_corr`, `pace`, `home`, `rest` and `neutral` (the 210 games before the switches were rewritten with the live settings when each went live).
- **`fit_sim.py`** (Phase 7) fits three more `model_params.json` sections from the training data only. It keeps `sigma`/`sigma_fit` as they are, and `fit_sigma.py` keeps these three likewise. Fits are scored on NBA-vs-NBA games.
  - `factor_corr`: the 8×8 correlation of the game noise, ordered `params.CORR_LABELS` (team eFG/TOV/ORB/FTR, then opponent). It is the correlation of the standardized one-step-ahead residuals of the exact training pass (the same residuals `fit_sigma.py` scores). Each game is one 8-vector, used in both team orders, after a one-season burn-in. Every value is small: the largest are TOV–ORB within a team (+0.20) and FTR–opponent FTR (+0.14); eFG–opponent eFG is only +0.03.
  - `points`: constants of the corrected points formula, `ft_pct` 0.7819, `possession_offset` 2.071 and `rebound_chances` 0.9204 (see the prediction path).
  - `pace`: the game noise `sigma` (4.84 possessions, the predictive-likelihood maximum) and training's flat start (`start_mean` 99.91, `start_std` 5).
- **Pace** (`--pace on`), stored as `priors[team]["pace"] = {"mean", "std"}` in possessions per game.
  - **Model:** game possessions ~ N((pace_a + pace_b)/2, σ_pace²), updated exactly by `bayes_update.update_pace`. It uses `conjugate_pair`, the same formula as offense/defense.
  - **Training:** `dynamic_model.py --pace on` adds it, using each game's average of the two teams' Kaggle `possessions`; the factor curves come out identical to `--pace off`. `priors_pre_2026-27_pace.json` is the sigma-update training plus paces.
  - **In season:** the reset sets pace stds to 2σ_pace/√N and drift is tau = 2σ_pace/M per game. This is the ratings' 0.1 = 2 × 0.05 rule in pace units.
  - **Data:** in season, possessions come from NBA.com's `boxscoreadvancedv3`, cached in `stats/boxscores_advanced/<gameId>.json` (all 210 games are cached). A game without them is skipped and not recorded.
- **Home court** (`--home on`, Phase 8; `model_params.json["home"]`, fitted by **`fit_home.py`** from training data only). The home team's offensive line gets `home["offense"][f]` added to its expected value, `(o + d)/2 + boost`, and the away team's line gets `home["defense"][f]`. This happens in the update (`update_game(..., offset=)`, which fits `y − offset`) and in the simulation (team_a = home).
  - **Only the gap is identifiable.** Per factor the data pin down only the gap δ_f = offense − defense. A shift common to both lines is the same thing as a different league level of the ratings, and only neutral games could separate them (15 in training). Profiled after the first season, it changes the log-likelihood by < 1.5 over ±0.01. So the gap is split evenly, offense +δ/2 and defense −δ/2, and the ratings are neutral-site strength.
  - **Fit:** per-factor δ by the one-step-ahead likelihood of the exact training pass with the boost (as `fit_sigma.py`). Results, as gap (SE): eFG +0.0086 (0.0014), TOV −0.0016 (0.0008), ORB +0.0023 (0.0016), FTR +0.0052 (0.0019). That is about +2 pts of home margin.
  - **No pace boost:** an additive possessions boost (±1) and a home-tempo weight both change the log-likelihood by ≈ 0.
  - **Neutral sites get no boost.** `boxscores.neutral_flags` uses NBA.com's `ScheduleLeagueV2`: `isNeutral`, or an arena in a different state/country than the home team's usual one. The 2023-24 schedule never sets `isNeutral`; the state rule catches its Mexico City, Paris and Las Vegas games and agrees with `isNeutral` in later seasons. The Spurs' Austin games stay home games, as on NBA.com.
  - **Neutral-flag data:** schedules are cached in `stats/schedules/<season>.json`; `--update` refreshes the current one, and training / `--replay --home on` read the cache and download only what's missing. `--home off` never reads them.
  - **2026-27 neutral games:** `0022600189` DEN @ IND (Mexico City, the only one among the 210 applied), `0062600001` the NBA Cup final (Hinkle Fieldhouse, Indianapolis), `0022600075` Paris and `0022600076` Manchester.
  - **Recorded data:** game dicts carry `"neutral"`, and new `applied_games.json` entries record `neutral` and `home`. `schedule.py` sets `neutral` for the website (NBA.com `isNeutral` / ESPN `neutralSite`).
  - **Files:** `priors_pre_2026-27_home.json` = the sigma-update training with the boost; `priors_2026-27_home.json` / `log_home.csv` = its replay (legacy sim σ, pace off).
  - **Live files (pace-home):** `priors_pre_2026-27_pace-home.json` = training with the live defaults (= the home training's factor curves + the pace training's paces; `--start-season`'s source, read-only); `priors_2026-27_pace-home.json` / `log_pace-home.csv` = its replay with N=20, M=30.
- **Rest** (`--rest on`, Phase 9, default on since the rest switch; `model_params.json["rest"]`, fitted by **`fit_rest.py`** from training data only).
  - **Rest days** (`rest.py`) come from NBA.com's season schedules (the same `stats/schedules/` cache as the neutral flags; `rest.rest_games(ids)` reads it and downloads only what's missing). Per team and game: `days` off since its previous game in the same season, category `"b2b"` (0), `"1"`, `"2+"`, and on back-to-backs `traveled` (last night's `arenaName` differs). Counted games: types 002/004/005/006 with known teams, not postponed; preseason (001) and All-Star (003) don't count. **Openers are `"2+"`**, and the previous season never counts, however close.
  - **Data check:** NBA.com and Kaggle agree on every training game's date. NBA.com also has 6 games the Kaggle CSV lacks altogether (2023 and 2024 Cup finals, 4 regular-season games); they count for rest, so 10 training rows get `"1"` where Kaggle's dates alone say `"2+"`.
  - **Counts:** training team-games: b2b 1,309 (876 traveled, 433 same arena: mostly home-home), 1 day 4,899, 2+ 1,704; 1,112 of 3,963 games have a team on a b2b. **2026-27 (210 games): 61 games with a team on a b2b, 13 with both, so 48 where rest differs.**
  - **Model:** a line's expected value gets `rest["offense"][rest of the offense team] + rest["defense"][rest of the defense team]` ("2+" = 0), added to the home boost (`params.rest_offsets`, `combine_offsets`). Game dicts carry `"rest": {"home": cat, "away": cat}` (`update.add_rest`); `simulate_factors(..., rest, rest_a, rest_b)`, `predict_game(..., rest, rest_home, rest_away)`; the website uses `rest.rest_lookup` (by team and date, since ESPN ids aren't NBA ids). With rest on, the simulation needs both teams' rest (ValueError otherwise) and `apply_game` needs `game["rest"]` (KeyError). `--update` takes rest from the schedule **plus every finished game** (`rest.rest_games(..., extra_games=)`), so a game the schedule leaves out (the game log ∪ schedule gotcha) still gets its rest and counts for its teams' next games; replays and training read the schedule only. `applied_games.json` entries record `rest`.
  - **Fit method:** the same one-step-ahead likelihood as `fit_home.py`, but solved exactly: in the exact (Kalman) update the variances don't depend on the observations and the means are linear in `y − offset`, so the forecast residuals are exactly linear in the rest parameters (checked to 1e-15). One training pass per parameter gives the linear map; the maximum is weighted least squares with exact SEs.
  - **Form chosen: the rest difference, back-to-backs only** (`defense = −offense`, one parameter per factor; two equally rested teams get nothing). Best AIC of 7 forms (+17.0). Both-teams vs difference: LR χ² 1.3 on 4 df, p = 0.87 (8.9 on 8, p = 0.35 with 1 day); a 1-day effect: p = 0.70; splitting b2b by travel: p = 0.29 (same-arena b2bs even look worse). On a held-out third season every difference form gains (+1.1 to +2.4), the chosen one +2.0.
  - **Effect** on a line whose offense is on a b2b (opposite sign when its defense is), SE: eFG −0.0063 (0.0015), TOV +0.0013 (0.0009), ORB −0.0037 (0.0017), FTR −0.0008 (0.0020). **A b2b team vs a rested one: −2.57 pts of margin (SE 0.52)**, at league-average teams and pace; eFG alone is −1.84.
  - **No pace effect:** b2b −0.14 (0.16) possessions per team. Refitting the home gap jointly with rest moves it by ≤ 0.0001, so rest and home aren't confounded.
  - **Live files (pace-home-rest):** `priors_pre_2026-27_pace-home-rest.json` (training with the live defaults; factor curves differ from pace-home, paces identical; `--start-season`'s source, read-only), `priors_2026-27_pace-home-rest.json` / `log_pace-home-rest.csv` (replay, N=20, M=30).
- **`train_calibration.py`** checks every simulation setting on the training data, with no 2026-27 game. Its variants spell out every switch: `live` = fitted sim σ + pace (the live simulation), `old-live` = legacy sim σ, pace off (Phase 6); `--home` defaults to on. It runs the exact training pass (plus paces, plus the boost with `--home on`) and simulates each NBA game after the first season one step ahead, with the home team as team_a. It prints Brier, accuracy, confidence, totals, home margin, simulated vs real margin SD and slope, plus paired Brier differences with SEs.
- **The live model is the pace-home-rest pipeline**: `priors.json` = `priors_2026-27_pace-home-rest.json` (exact training + exact replay from `priors_pre_2026-27_pace-home-rest.json`, N=20, M=30; fitted σ in the update and the simulation, team paces, home boost, rest, sim_corr off). All 210 games in `applied_games.json` are recorded as `engine: "exact"`, `sigma_update: "fitted"`, `sigma_sim: "fitted"`, `sim_corr: "off"`, `pace: "on"`, `home: "on"`, `rest: "on"` plus their `neutral` flag (only `0022600189`), keyed in (date, gameId) order, the same order as `log_pace-home-rest.csv`. Before that, the pace-home pipeline was live (`priors_2026-27_pace-home.json`, commit `1200818`), then the Phase 6 sigma-update pipeline (`priors_2026-27_sigma-update.json`), and before that `priors_2026-27_exact.json` (commit `ba4fdd3`). Use the defaults for everything.
- `state_manager.default_priors(team_ids)` returns the flat starting curves; `initialize_priors` writes them to `priors.json` (destructive).

**In-season path:** `priors_pre_2026-27.json` (frozen) → `update.py` → `priors.json` + `applied_games.json`
- `update.start_season(n, from_path, pace)` reads only the preseason file: `update.START_PRIORS_PATH` = `priors_pre_2026-27_pace-home-rest.json` by default, or `--from` (e.g. the frozen snapshot, which has no paces and so needs `--pace off`; with pace on a source without paces is refused before anything is written). For the 30 NBA teams (`schedule.NBA_TEAMS`) it keeps every mean and sets every std to `0.1/sqrt(n)` (pace std `2σ_pace/sqrt(n)`), so last season counts as `n` games of evidence. The 7 non-NBA teams are copied unchanged. It writes `priors.json` and resets `applied_games.json` to `{}`, which maps `game_id` → info for games already applied.
- `update.write_json` writes atomically and raises `PermissionError` if pointed at a read-only preseason file (`update.READ_ONLY_PATHS`: the frozen snapshot, `priors_pre_2026-27_pace-home.json` and `priors_pre_2026-27_pace-home-rest.json`). Route all writes through it.
- `boxscores.py` is the 2026-27 data source (NBA.com via nba_api, not Kaggle). Its only network functions are `_download_game_log`, `_download_schedule` (also cached per season in `stats/schedules/` for the neutral-site flags), `_download_box_score` and `_download_advanced_box_score` (possessions, only with `--pace on`); tests replace all four (`tests/fake_nba.py`).
  - **Endpoints:** every request goes through nba_api to `https://stats.nba.com/stats/<endpoint>`: `leaguegamelog`, `scheduleleaguev2`, `boxscorefourfactorsv3` and `boxscoreadvancedv3`.
  - **Game list = game log ∪ schedule.** The game log is unreliable: on 2026-11-17/18 it listed 205, 204, 209 games and kept leaving out the final DEN @ IND game (`0022600189`, Nov 7, Mexico City). So `fetch_finished_games` also takes the `ScheduleLeagueV2` games with `gameStatus == 3`. `combine_game_lists` merges the two by gameId (the game log's details win) and prints a `WARNING:` for each game missing from either list or differing in date, teams or score. `run_update` returns these as `"disagreements"`.
  - **Which games:** from the game log, only the season types `"Regular Season"` and `"IST"` (NBA Cup) are requested, nothing else. Schedule games get their season type from the gameId and the NBA Cup label/subtype. `select_games` keeps game IDs starting `002` (regular season, which includes Cup group games, quarterfinals and semifinals) or `006` (Cup final, listed only under IST), played on or after `OPENING_NIGHT = 2026-10-20`, sorted by (date, gameId). Preseason is `001`/`"Pre Season"`, play-in `005`, playoffs `004`.
  - **Four factors:** from NBA.com's `BoxScoreFourFactorsV3`, the source of the Kaggle columns. **Don't recompute factors from basic box scores**: NBA.com's ORB%/TOV% include team rebounds and its own possession count, so simple formulas are off by up to ~0.05. `get_game_factors` returns `(factors, None)` or `(None, reason)`. Complete box scores are cached in `stats/boxscores/<gameId>.json` (gitignored); incomplete ones are never cached.
  - Every request is throttled (0.6 s) and retried 4 times with backoff of 2, 4 and 8 s.
- `update.apply_game(priors, game, m)` makes two `update_game` calls per game (home offense vs away defense, then away vs home) with `tau = 0.1/m` (M=30). So each of the two teams' 8 curves widens once per game. Stds then settle near ~0.019 instead of collapsing.
- `update.run_update(through, limit, m)` (`--update`) loads `applied_games.json`, skips games already in it, and applies the rest oldest first.
  - **Skipped games:** a game whose box score can't be downloaded or is incomplete is skipped and **not recorded**, so the next run retries it. It is then applied after later-dated games, slightly out of order.
  - **Crash-safe saving:** each game is saved with three atomic writes: `applied_games.json` gets the entry with `"pending": <fingerprint of new priors>`, then `priors.json`, then the pending mark is removed. `load_applied()` resolves a leftover pending entry by fingerprint (kept if `priors.json` has the game, dropped otherwise). A fit error aborts the run with nothing half-saved.
  - **`applied_games.json` entries:** `{gameId: {"date", "matchup", "score", "nba_cup"}}`. Its key order is the order games were actually applied.
  - **Seeded fits (pymc engine):** PyMC fits use `random_seed = update.fit_seed(gameId)` (the gameId as an int), so runs are reproducible. The first 210 games (through 2026-11-17) were applied before this, without seeds.
- **Prediction log** (`predlog.py`): before a game is applied, `log_prediction` predicts it from the current priors with `predict.predict_game(..., seed=predlog.PREDICT_SEED)` and appends a row to `prediction_log.csv` (`--log` overrides). Columns: `date, game_id, home, away, predicted_winner, win_pct, proj_home, proj_away, actual_home, actual_away`; `win_pct` is the predicted winner's probability in percent. `append_rows` skips game_ids already in the file, so reruns never duplicate rows. Each run ends by printing the log's winner accuracy, spread MAE and Brier score (`predlog.metrics`). The log only covers games applied after this feature was added; `log_base.csv` from a replay covers the whole season.
- **Replay** (`update.replay`, `--replay --from --out --log`): reset from `--from` (N via `--n`), then every game in `applied_games.json` sorted by (date, gameId), each predicted + logged before it is applied, from the box-score cache (no network if cached). It writes only `--out` (at the end) and `--log` (rebuilt from scratch), and refuses outputs that are `priors.json`, `applied_games.json`, `prediction_log.csv` or the `--from` file. Use it to test model changes on the same season, then `compare.py` the logs.
- **`compare.py`** scores 2+ logs on the games present in every log and marks the best value per row with `*`.
- Cost: with the exact engine, fitting is instant (the whole 210-game replay takes ~1 s), so the time goes to the simulation for the prediction log and ~0.9 s per box-score download. With `--engine pymc`, it's about 3–5 s per game on AC power (2 fits, mostly PyTensor recompiling the model each time); the 210-game PyMC replay took 69 min on battery. **On battery the laptop throttles badly**, so run PyMC jobs plugged in.

**Betting lines (Phase 10a; data only, the model never reads them):**
- `lines.py` saves Vegas lines from The Odds API (`GET /v4/sports/basketball_nba/odds`, `regions=us`, `markets=h2h,spreads,totals`: **one request = 3 credits**, free plan 500/month). The key comes **only** from the `ODDS_API_KEY` environment variable; it must never be written to a file, printed or put in an error message (`lines.redact`; `_download_odds` raises `from None` because the request URL holds the key). `.env` is gitignored. `_download_odds` is the only network function; no retries.
- **`data/lines_2026-27.csv` is append-only** (committed): one row per upcoming game per run, `fetched_at` (UTC) + NBA.com `game_id`, `spread_home` (negative = home favored), `total`, `ml_home`/`ml_away`, vig-free `home_win_prob`, `n_books_*`. Consensus = median across the US books; moneylines are medians of decimal odds converted back to American. `append_rows` refuses a file with other columns and never rewrites rows. Unmatched games go to `data/lines_unmatched_2026-27.csv` and are printed as warnings; raw responses to `stats/odds/` (gitignored). Started games are not saved (live odds).
- **Matching:** US Eastern date of `commence_time` + home/away team names (`NAME_TO_ID`; The Odds API says "Los Angeles Clippers") against NBA.com's cached schedule (refreshed once if a game doesn't match); then the same with home/away swapped (`flipped`, neutral sites), the numbers always from NBA.com's home side.
- **Closing line** (`closing_line(s)`) = a game's last snapshot with `fetched_at` < tip-off (the `tipoff_utc` of its newest snapshot). A morning `--update` only gives the morning line; run `python code/lines.py` near tip-off for real closing lines.
- `update.py --update` takes one snapshot after listing games (`--lines on|off`, default on, only with `--update`). No key or a failed request prints a `WARNING` and the update goes on; `run_update` returns it as `"lines"`. Tests: conftest's autouse fixture removes the key, makes `_download_odds` raise and points the lines files at a temp folder.
- **`historical_lines.py`**: the training seasons' lines from Kaggle "NBA Betting Data | October 2007 to June 2026" (`cviaxmiwnptr`, `nba_2008-2026.csv`, needs a Kaggle login, put at `stats/betting/`). Spread + total for every game; **moneylines are empty from mid 2022-23 on**. Matched by (date, home, away) to the training games (NBA vs NBA, 3,956): **100% matched** (checked 2026-11-19). 5 score disagreements are data errors, not other games (NBA.com checked); the 6 extra betting rows are the 2023/2024 Cup finals and the 4 games the Kaggle training CSV lacks.

**Win-probability calibration (Phase 10b; `--calib`, default off, NOT live):**
- **Problem:** in the live-procedure backtest the model is underconfident: confidence 62.5% vs 66.5% accuracy, in almost every bin.
- **Diagnosis** (`fit_calib.py --diagnose`, both backtest seasons): simulated margin SD 16.2 vs real margins 14.6 from the projection (RMS). The simulated variance is 94% factor game noise, 6% rating uncertainty, 0% pace noise, so scaling rating uncertainty or pace can't fix it (with no rating uncertainty at all the SD is still 15.7). The per-factor game noise is about right: live one-step-ahead residuals have 91–98% of the predicted variance (no double counting worth fixing). The calibrated P is ≈ Φ(proj / 11.9) instead of ≈ Φ(proj / 16.2), and the gap has three similar parts: (1) independent factor noise draws (real errors partly cancel in the margin; `--sim-corr on` narrows 2024-25 to 14.95 vs 14.27 real but still needs a temperature of 1.24); (2) projected margins too small, actual = 1.11 × projected (the ratings under-react: an update question, N / M / update σ); (3) fat-tailed real margins.
- **Fix:** no single noise cause, so a post-hoc probit temperature, P' = Φ(a·Φ⁻¹(P)) (`params.calibrate_win_prob`, applied in `simulate_factors`; P is clipped to [5e-5, 1 − 5e-5]). It is monotone (same picks, same accuracy) and leaves the scores and margin SD alone; `team_a_win_pct_raw` keeps P. `--replay --calib on` ends in the same priors (`priors_2026-27_calib.json` == `priors_2026-27_pace-home-rest.json`).
- **Fit:** `model_params.json["calib"]`, a = **1.3612 (SE 0.0968)**, maximum likelihood on the 2024-25 live-procedure backtest only (1,316 games; log-lik −806.76 → −799.54), for the live simulation settings.
- **Tests:** 2025-26 backtest (1,322): conf − acc −4.0 → −0.2 pts, Brier 0.2145 → 0.2122 (**−0.0023 ± 0.0010, −2.2 SE**), log loss −0.0047 ± 0.0029. 2026-27 (`log_calib.csv` vs `log_pace-home-rest.csv`, 210): conf − acc −5.1 → −1.2, Brier 0.2110 → 0.2082 (**−0.0028 ± 0.0025, −1.1 SE**), log loss −0.0071 ± 0.0070. Accuracy and spread MAE identical everywhere.
- **Training-pass check** (`train_calibration.py --variants live --calib off on`): calibration makes that setup overconfident (+3.9 pts) and worse (+0.0017 Brier, 2.2 SE). Expected: the training pass's ratings are stale and its projections too spread (slope 0.89 vs 1.11 live), so the temperature only applies to the live procedure.
- `applied_games.json` entries record `calib` for games applied from now on (the 210 earlier ones don't have the key; `test_live.py` keeps `calib` out of `LIVE` for that reason).

**Rating reactivity (Phase 10c; `--react`, default off, NOT live):**
- **Problem:** in the live-procedure backtest actual margins are ~1.11 × projected (1.094 in 2024-25, 1.126 in 2025-26): the ratings are compressed toward average.
- **Diagnosis** (`fit_react.py --diagnose`):
  - **By month, the slope grows through the season:** Oct–Dec 0.94, Feb–Apr 1.33 (both seasons pooled).
  - **The preseason priors go stale:** projected alone, never updated, their slope falls from ~0.75–0.9 in Oct/Nov to 0.1–0.7 by March. They are already below 1 in October, so they are not too shrunk; stretching them 1.2× away from the average doesn't help (Brier 0.2126 vs 0.2124).
  - **By rating:** the miss grows by +0.11 margin points per net-rating point (2.4 SE), a uniform compression.
  - **σ-update scale is not a separate cause:** σ × c gives exactly the same means as N × c², M × c (the exact update depends only on variance ratios; checked to 2e-16). The fitted σ is right (Phase 10b).
  - **Cause:** N=20 makes the 3-year preseason ratings worth 20 games, and with M=30 that anchor fades too slowly, so the ratings stay tied to stale preseason means. Lowering N removes the anchor (the biggest Brier lever); lowering M only fades it.
- **Fit:** `model_params.json["react"]`, the lowest one-step-ahead Brier on a 7×6 grid (N 1–20 × M 10–40) of full live-procedure runs of **2024-25 only**.
  - Result: **N=2, M=24**. Brier 0.2124 → 0.2100, log loss 0.6130 → 0.6075, slope 0.965.
  - Flat for N 2–5 and M 18–40.
  - Refitted calibration temperature: **1.2718** (SE 0.089), used by `--calib on --react on`; 1.3612 stays for react off (`params.calib_temperature(react)`).
- **Switch:** `--react on|off` on update.py (`--start-season`, `--update`, `--replay`, `--trial`), backtest.py and report.py.
  - With react on, N and M come from the section and `--n` / `--m` are refused (`update.season_settings`). `--n`/`--m` now default to None and resolve to 20 / 30.
  - `build_site.py --react` only picks the calibration temperature.
  - `applied_games.json` entries record `react` from now on.
  - Unlike calib it changes the priors: `priors_2026-27_react.json` / `log_react.csv` = `--replay --react on` from `priors_pre_2026-27_pace-home-rest.json`.
- **Tests:**
  - **2025-26 backtest (1,322):** Brier 0.2145 → 0.2092 (**−0.0054 ± 0.0013, −4.2 SE**), log loss −4.3 SE, winners 66.2% → 67.1%, spread MAE 11.67 → 11.54, slope 1.126 → 0.991. Calibrated on both: −0.0049 (−3.1 SE).
  - **2026-27 (210):** Brier 0.2110 → 0.2115 (**+0.0005 ± 0.0059, +0.1 SE**), log loss +0.3 SE, winners 67.6% → 70.0%, spread MAE 11.96 → 12.23, slope 1.067 → 0.748. Calibrated on both: +0.0026 (+0.4 SE).
  - In the backtests the gain is largest in each season's first 210 games (−0.0077, −0.0155), so 2026-27 is inconclusive, not a contradiction.
  - Not recommended live yet under the rule "better Brier on both test sets"; re-check as 2026-27 grows (replay 2 s, `--evaluate` ~40 s).
- **Making it live** would need: `DEFAULT_REACT_MODE = "on"`, `priors.json` ← `priors_2026-27_react.json` (the ratings differ), `react: "on"` for the recorded games, the CLAUDE.md live text and the report regenerated.

**Accuracy report (Phase 10):** `report.py` reads only (training CSV, Kaggle betting CSV, the prediction logs, `data/lines_2026-27.csv`) and writes only `reports/accuracy_report.md` + `reports/calibration.png` (matplotlib, Agg backend).
- **Predictors:** the live model; Vegas = Φ(−spread_home / SD) with SD = RMS(margin + spread) over the 3,956 training games (**13.83**, mean residual −0.09); Vegas moneyline (no vig) only where `lines.py` saved one (none in training: the Kaggle moneylines stop in 2022-23); always home (P = training home win rate 0.549); better record so far in the season (earlier days only, P = 0.649, ties → home).
- **Samples:** training MAIN = `backtest.py`, the live in-season procedure on 2024-25 and 2025-26 (2,638 games): per season, preseason priors from `dynamic_model.train_priors` (the live recipe, in memory; `run_training` = it + the file write) on the 3 years before Oct 3 of that season, `update.reset_priors` (N = 20), then each game `predict.predict_game` (log seed) before `update.apply_game` (M = 30). Games from the Kaggle CSV incl. playoffs / play-in; neutral and rest flags from NBA.com schedules (2021-22 and 2022-23 are cached too now). The Kaggle file has no `gameType` for 2021-22, so 2024-25's priors use 2022-23 + 2023-24 only. Training SECONDARY = `train_calibration.run_pass(..., with_ids=True)`'s live variant (2,636 games: the training pass, tau = 0, no reset, first season burn-in). 2026-27 = `log_pace-home-rest.csv` then `prediction_log.csv` (first wins), with closing lines only where a snapshot precedes tip-off (0 games on 2026-11-19; grows as lines are saved).
- **Result (2026-11-19):** live-procedure backtest 66.5% / Brier 0.2135 vs Vegas 68.9% / 0.1994 (+0.0140, 7.3 SE; Vegas better on every metric); vs home +11.4 pts / −0.034; vs better record −0.013 Brier (6.0 SE), +1.3 pts on winners (1.5 SE, level). The model is underconfident there (confidence 62.5% vs accuracy 66.5%). Live procedure − training pass: −0.0120 Brier (8.1 SE), +4.0 pts. Training pass alone: 62.5% / 0.2255 (it trails the better record on winners). 2026-27 (210 games, no Vegas yet): 67.6% / 0.2110, better record 65.7% (+0.5 SE).
- Resume bullets are generated from the numbers with a 2-SE rule (`verdict`): "beat" / "trailed" only at |z| ≥ 2, "close to Vegas" only when the Brier difference is within noise.

**Daily automatic run (Phase 11):** `code/daily.py`, run by Windows Task Scheduler (`scripts/install_tasks.ps1`, which the user runs; `scripts/uninstall_tasks.ps1`). It only schedules existing steps with the live defaults and never commits.
- **Morning (default), in order:**
  1. `update.run_update(lines="off")`, which is `--update`.
  2. One morning `lines.fetch_lines` snapshot. It is taken here, not inside the update, so a failure in one never blocks the other.
  3. The site step: `injuries.update_report` (retried like any step; a failure is a WARNING, and the site is built without warnings), then `build_site.main([], injury_report=..., injury_error=...)`. It still runs if step 1 failed, from the unchanged priors.
- **`--pregame`:** a lines snapshot, then the site step again (fresh injury report + rebuild: late injury news). Each is done at most once per Eastern day (state `pregame_lines` / `pregame_site`), and a failed one is retried by the next trigger.
  - Due 1 h before the day's first known tip-off (`pregame_plan`, from the cached `stats/schedules/2026-27.json`). TBD times (midnight ET / "TBD") and postponed games are ignored; 6 PM ET if there is no schedule or no time.
  - The task fires every 15 min from 10:00 local for 14 h. Runs before the due time exit at once ("not due"); the first run after it takes the snapshot, so it catches up after sleep.
  - No request on days without games or once every game has started.
  - A failed request is not marked done, so the next trigger retries it.
- **Safety:**
  - **Lock:** an OS lock on `logs/daily.lock` (msvcrt / flock, released when the process dies). A second run exits 4.
  - **Retries:** each step gets 3 attempts, 60 s then 180 s apart (`STEP_WAITS`), on top of boxscores' per-request retries. The Odds API is retried only on no response / 429 / 5xx (`lines.OddsAPIError.status` / `.retryable`), never on 401 / no credits. After the last attempt the step is skipped with a WARNING.
  - **Priors:** `priors.json` / `applied_games.json` are only written by run_update's crash-safe save, so a failure keeps exactly the games applied before it. A listing failure writes nothing.
  - **Log:** everything printed is also appended to `logs/daily_YYYY-MM-DD.log` (local date). `logs/` is gitignored and holds the log, the lock and `daily_state.json`.
- **Exit codes:** 0 OK; 1 warnings (no key, lines failed or skipped, games skipped); 2 argparse; 3 a step failed after its retries (update, site, or the pre-game snapshot); 4 locked.
- **Odds API credits:**
  - At most one morning and one pre-game snapshot per Eastern day: 6 credits/day, ≤ 186/month of the free 500. `--force-lines` allows another snapshot the same day.
  - The last x-requests-remaining count is kept in `daily_state.json` and printed.
  - Under 3 credits (counted today): skip. A count from an earlier day or month still gets one try.
  - A pre-game snapshot is skipped if it would leave fewer than 3 credits for each remaining day's morning snapshot.
- **ODDS_API_KEY:** read from the environment, else from `HKCU\Environment` (`_registry_key`; the tests patch it to None). It is never printed or stored.
- **Summary:** games applied / skipped, lines saved, credits left, site games, warnings, and a `git add` line listing only the tracked data files the run changed (`priors.json`, `applied_games.json`, `prediction_log.csv`, `data/lines_*.csv`).
- **`--dry-run`:** reads only local files (cached schedule, `applied_games.json`, state) and prints the plan. No network, no log, no lock file, writes nothing (tested, and checked on the real repo and under pythonw).
- **Tasks:**
  - Both use `venv\Scripts\pythonw.exe` (no console; `Tee` handles `sys.stdout` being None), working directory = repo.
  - Settings: StartWhenAvailable (catch-up), run on battery, MultipleInstances IgnoreNew, Interactive logon (no admin, no stored password). `-WhenLoggedOff` = S4U, which needs an elevated shell.
- **Related changes:** `build_site.main` now returns `{"games", "source", "start", "end"}` and writes `site/` files atomically.

**Injury warnings (Phase 12; DISPLAY ONLY: the model, predictions, priors and logs never read them):**
- **`injuries.py`, sources** (free, no key; only `_download_espn` / `_download_cbs` go online, and conftest's autouse fixture refuses both and points `INJURIES_PATH` at a temp folder):
  - **ESPN** `site.api.espn.com/.../nba/injuries` (JSON) first. ESPN's status is only Out / Day-To-Day, so a Day-To-Day player's game status is read from its note ("is questionable for Friday's game" → Questionable; doubtful; probable / expected to play / available; ruled out / is out for).
  - **Stale notes:** a note naming a weekday is ignored if the nearest such weekday to the note's date (±3 days; ESPN's `date` is the last update, which can be the day after the game) is before the fetch date, so the status stays Day-To-Day.
  - **CBS** `cbssports.com/nba/injuries/` (HTML, stdlib parser) is the backup: "Game Time Decision" → Questionable, "Expected to be out…" / "Out for the season" → Out.
  - Both fail or are empty → `InjuryFetchError`.
  - NBA.com's official report is a PDF that pypdf can't extract cleanly (checked), so it isn't used.
- **Matching:** teams by name (`team_id_for`, plus the "LA Clippers" alias); unmatched teams are printed and kept with an empty team_id. Players by `norm_name` (accents, punctuation and Jr./III dropped): within the team first, then league-wide if the name is unique.
- **CSV:** every fetch is appended to `data/injuries_2026-27.csv` (`FIELDS`, with `fetched_at`; `lines.append_rows`, never rewritten). It is **gitignored**, because ESPN's / CBS's terms don't allow republishing.
- **Key players:** minutes per game this season from the cached NBA.com advanced box scores (`stats/boxscores_advanced/`, player `minutes`; no extra request). The team is the one of the player's latest game (dates from `applied_games.json`).
  - Key = team top `TOP_N`=5 by mpg, or `MIN_MPG`=25+ (`key_players`; `build_site --key-top / --key-mpg`).
  - Players with no minutes this season are never key (their absence is already in the ratings).
  - Check (2026-11-19): 471 players, 162 key.
- **Levels:** strong = Out, Doubtful; mild = Questionable, plain Day-To-Day; Probable = none.
- **Site** (`build_site.py`):
  - **Order:** `build_predictions` first; then `injury_warnings` (fetch unless daily passed `injury_report` / `injury_error`; never raises) and `annotate_injuries`, which only adds `row["injuries"]`.
  - **Which games:** not final, and within `--injury-days` (2 = today + tomorrow ET; statuses are about the next game).
  - **Cards** show "⚠ Tatum (Out)" (red strong / amber mild). One note line under the header: "Predictions don't account for injuries…", the rule, the source and fetch time (ET).
  - **Fetch failure:** a note plus a printed WARNING, never a crash.
  - **`predictions.json`** gets `"injuries"` meta. `--injuries off`, `--seed N` (reproducible win %).
- **Check:** real build, `--seed 1`, injuries off vs on, 48 games: every prediction identical, rows differ only by the `injuries` key. Also covered by `test_predictions_identical_with_and_without_warnings`.
- **daily.py:** the morning site step = injuries + site within the step retries. `--pregame` also refreshes injuries and rebuilds the site (above). The summary prints the warnings count.
- Also fixed the site footer, which said "No home-court adjustment yet" (home and rest have been live since Phases 8 and 9).

**Track record on the site (Phase 13; DISPLAY ONLY: reads logs / lines / the report, writes nothing):**
- **Data:** `track_record.build(today)` (`code/track_record.py`; no import of report.py, which pulls in the training stack).
  - **Logs:** the live prediction logs `LIVE_LOGS` (= `report.LIVE_LOGS`, tested): `log_pace-home-rest.csv` then `prediction_log.csv` (appended by `--update` before each game is applied). The first log wins on a duplicate.
  - **Scoring as report.py does:** a 50/50 pick counts half; Brier = mean (P(home) − home won)²; confidence = mean P of the pick.
  - **Contents:** the season (games, right, accuracy, Brier, confidence), the last 7 days up to `today` (ET), the 10 most recent games, the backtest headline and Vegas this season.
- **Backtest headline:** `parse_backtest` reads the first table after `## Training seasons, main` in `reports/accuracy_report.md` (Model / Vegas (spread) / Home team: games, winner accuracy, Brier), plus "Generated" and "SD = **13.83 points**". Regenerating the report updates the site; an unreadable report → None (the section leaves it out).
- **Vegas this season:** only logged games with a closing line (`lines.closing_lines`: the last snapshot before tip-off), P = Φ(−spread_home / SD) as report.py's "Vegas (spread)". Shown with the game count once there is at least one.
- **Site:** `build_site.render_track_record` adds a "How accurate is it?" section after the games:
  - stat tiles (winners picked "x of N games", Brier, average confidence vs % right, last 7 days W–L with % and games);
  - the one-line Brier explanation (`BRIER_LINE`);
  - the backtest sentence and the Vegas sentence, with game counts next to every %;
  - the recent-results table (date, game, pick + win %, final, ✓ right / ✗ wrong).
  - `predictions.json` gets `"track_record"`. Built after the predictions (`track_record_for` never raises; a failure shows a note), so the predictions can't change: a real same-seed build with and without it gave identical rows for all 44 games, and a test checks the same.
- **Check (2026-11-20):** 210 games, 67.6% (142 of 210), Brier 0.211, confidence 62.5%, last 7 days 20–7. These are the report's 2026-27 numbers. Backtest 66.5% / Vegas 68.9% / home 55.0% on 2,638 games. No logged game has a closing line yet, so no Vegas line on the site.
- **Rebuilds:** with every site build, so with the daily run (morning, after `--update` logs the new games) and the pre-game rebuild.

**Prediction path:** `priors.json` → `simulation.py` → `predict.py` → `build_site.py` (+ `schedule.py`)
- `simulation.simulate_factors(team_a, team_b, priors, seed=None, sigma=None, sim_corr="off", pace="on", home="on", neutral=False, rest="on", rest_a=None, rest_b=None)` does the following (`seed=None` = fresh randomness, as the website uses; an int = reproducible, as the prediction log uses; `sigma=None` = `params.sim_sigma()`, fitted by default). With the defaults it needs team paces in the priors and both teams' rest (`"b2b"`, `"1"`, `"2+"`); the quick CLI sim (`python code/simulation.py`) has no dates and passes `"2+"` for both, which adds nothing.
  - draws each side's offense and defense factors, blends them `(o + d)/2`
  - adds game noise σ_f per factor (fitted: 0.0637/0.0364/0.0719/0.0854; legacy: 0.05/0.02/0.05/0.02). `sim_corr="off"`: drawn independently for each factor and team (`independent_factors`, the original draw order). `"on"`: the 8 noises are drawn jointly with `factor_corr` (`correlated_factors`, Cholesky).
  - converts to points. `pace="off"`: `legacy_points`, the original `possessions = 100·(1−TOV)·(1+ORB·(1−eFG))`, `points = possessions·(2·eFG + 0.77·FTR)`. Its "possessions" are really FGA, and it ignores free-throw possessions: +9.7% FGA, **+21.6 pts per game even with the actual possessions; the fixed 100 adds only +0.2**. `pace="on"`: possessions ~ N((pace_a + pace_b)/2, σ_pace²) from the teams' pace curves, then `points()`: `FGA = (poss + 2.071)(1−TOV)/(1 + 0.44·FTR − 0.9204·ORB·(1−eFG))`, `points = FGA·(2·eFG + 0.7819·FTR)`. That is NBA.com's own definitions solved for FGA. On actual factors + possessions it is off by −0.13 per game on training data and −0.8 on 2026-27, MAE ~3.1.
  - also returns `margin_sd` (SD of the simulated margins) and `possessions`; `predict_game` doesn't pass them on.
  - Both switches off = the old simulation draw for draw.
  - `home="on"` (with `neutral=False`): team_a (the home team) gets the home boost's offense shifts on its line and team_b the defense shifts. `"off"` adds nothing, so the draws are unchanged.
- `predict.py` is the **only** interface between the website and the model. `predict_game(home_id, away_id, model, rest_home=, rest_away=)` (live defaults; `neutral=True` for a neutral site) returns `{home_win_pct, away_win_pct, home_score, away_score}`, or `None` if a team isn't in the priors. If the model's internals change, keep this return shape and only edit this file. Home team = `team_a`.
- `schedule.fetch_games(start, days)` tries NBA.com's public schedule JSON and falls back to ESPN's scoreboard. Both are normalized to one game dict shape (documented at the top of `schedule.py`). ESPN abbreviations are mapped back to NBA team IDs. NBA.com currently returns 403 to our request, so in practice ESPN is used.
- `build_site.py` writes a static `site/index.html` (self-contained HTML/CSS/JS) and `site/predictions.json`. Finished games are graded against the model's pick.

### `priors.json` shape

Keys are **NBA.com team IDs as strings** (e.g. `"1610612738"` = BOS):
```
{ "<teamId>": { "offense": {"eFG": {"mean", "std"}, "TOV": ..., "ORB": ..., "FTR": ...},
                "defense": { ...same four... } } }
```
It has 37 keys: the 30 NBA teams plus a few non-NBA teams from the Kaggle data. "Defense" factors are what the team *allows*.

## Gotchas

- **`priors_pre_2026-27.json` is a frozen, read-only snapshot** of `priors.json` from before any 2026-27 games were applied (git tag `pretrained-2025-26`). No code may ever write to it. Read it to reset or compare. The live pipeline restarts from `priors_pre_2026-27_pace-home-rest.json` instead (`--start-season`, also read-only); a restart from the frozen snapshot is `--start-season --from priors_pre_2026-27.json --pace off`.
- **Updates are not idempotent.** Feeding the same game twice moves the priors twice. Any in-season updater must record which games it has already applied. Note that ESPN `game_id`s are ESPN event IDs, not NBA `gameId`s.
- **Never train on 2026-27 games, including the preseason.** Always pass `--before 2026-10-03` to `dynamic_model.py`; the in-season updater applies this season's games.
- **Model comparisons so far** (210 games, through 2026-11-17, `compare.py`): `log_base.csv` (PyMC training + PyMC season) gets 69.0% of winners, spread MAE 12.08, Brier 0.2085. `log_exact.csv` (exact training + exact season) gets 71.0%, 12.02, 0.2065. The gain comes from the clean retraining, not the season engine (same start, engine only: Brier −0.0005). It is 1.5 standard errors, so not yet significant.
  - **Phase 6:** `log_sigma.csv` (fitted σ in update and simulation) gets 69.5%, spread MAE 11.98, Brier 0.2100, avg confidence 62.1%. **`log_sigma-update.csv`** (fitted update σ, legacy simulation σ: the Phase 6 defaults and live model) gets 69.5%, **11.98, 0.2057**, avg confidence 66.9%. That is the best Brier and spread so far, but only −0.4 SE vs `log_exact`, so not significant. Fitted σ in the simulation only gives 0.2104.
  - **Why fitted σ hurts in the simulation:** the simulation draws the four factors independently, so with the true per-factor σ its margin SD is 19.9 pts against 15.5 in real games. Win % becomes too timid: average confidence 62% vs 71% accuracy. Real factor errors are correlated (e.g. more missed shots, more offensive rebound chances). `compare.py` shows avg confidence next to winner accuracy for this calibration check.
  - **Phase 7** (`compare.py` now also shows projected vs actual total and the margin error SD):
    - **The replays:**
      - `log_corr.csv` (`--sim-corr on`, fitted sim σ): 69.5%, Brier 0.2084, confidence 63.5%, total 248.2.
      - `log_pace.csv` (`--pace on`, legacy sim σ): 70.0%, 0.2084, 65.7%, **total 227.0 vs 227.4 actual**.
      - `log_corr-pace.csv` (both on, fitted sim σ): 69.5%, 0.2101, 63.4%, total 226.8; its simulated margin SD is 14.9 vs the real 15.4.
      - None beats `log_sigma-update` (0.2057). The combined one is +0.0045, 1.3 paired SE, not significant.
    - **Why the old simulation looked calibrated:** two errors cancelled. The old formula stretches projected margins (real margins are only 0.85× the projection), and its legacy σ makes the simulated spread too narrow (13.6 vs 15.5 real). With the corrected formula the scale is right (1.05).
    - **Why the correct spread looks timid this season:** the 210 games' accuracy (69.5–70%) is ~2 SE above what their own 15.4-point error spread predicts (62.7%).
    - **On training data the order reverses** (`train_calibration.py`: 2,636 NBA training games, seasons 2–3 of the window, no 2026-27 game). There the then-live simulation is 6.0 pts overconfident (Brier 0.2346). Combined (corr-pace): 0.2290, overconfident by 1.6 pts, **−0.0056 = 5.0 paired SE better**. Pace + fitted σ without the correlation does as well; the correlation alone adds little.
    - The correlation was not made live; pace is live since the pace-home switch (below). `priors_2026-27_corr.json` equals `priors_2026-27_sigma-update.json`, and `priors_2026-27_corr-pace.json` equals `priors_2026-27_pace.json`: the simulation settings never change the update.
  - **Phase 8, home court:**
    - **This season:** `log_home.csv` (`--home on`, otherwise the Phase 6 settings) gets 67.6%, Brier 0.2064, confidence 67.3%, spread MAE 12.12, projected home margin +2.04 vs +1.36 actual (the Phase 6 model's is −0.10). Versus `log_sigma-update`: +0.0008 Brier = **+0.2 paired SE**, i.e. no measurable difference. The 22 picks it flips all go to the home team, which won 9 of them.
    - **Training check:** home on helps every simulation variant. For the Phase 6 simulation, Brier 0.2316 vs 0.2346, **−0.0030 = 2.8 paired SE**, and accuracy 62.7% vs 60.9%. Projected home margin is +1.70 with the corrected formula (+2.15 with the old one) vs +1.80 actual. The best variant is pace + fitted σ + home: 0.2264 (−0.0082, 5.5 SE), confidence − accuracy −0.3 pts.
    - Made live together with pace + fitted sim σ (the pace-home switch, below).
  - **Pace-home switch (live):** pace + fitted sim σ + home, sim_corr off, N=20, M=30.
    - **This season:** `log_pace-home.csv` gets 65.7%, spread MAE 12.04, Brier 0.2117, confidence 62.5%, total 226.9 vs 227.4 actual, home margin +1.54 vs +1.36. Versus `log_sigma-update`: **+0.0060 Brier = +1.3 paired SE** (20 picks differ, the new pick is right in 6); versus `log_home`: +0.0053 (+1.3 SE). Worse on these 210 games, but not significantly, and these games' accuracy is ~2 SE above what their own error spread predicts (Phase 7 note).
    - **Training check** (`train_calibration.py --variants old-live live --home off on`, 2,636 games): old live (old-live, home off) Brier 0.2346, overconfident by 6.0 pts; **live (home on) 0.2264, confidence − accuracy −0.3 pts, −0.0082 = 5.5 paired SE better**. Live without home: 0.2289 (−4.5 SE); old-live with home: 0.2316 (−2.8 SE). The switch was made on this evidence.
  - **Phase 9, rest** (live settings + `--rest on`):
    - **This season:** `log_pace-home-rest.csv` gets 67.6% (vs 65.7%), spread MAE 11.96 (12.04), Brier 0.2110 (0.2117), confidence 62.5% (62.5%), total 226.9 vs 227.4 (unchanged), home margin +1.50 vs +1.36 actual (+1.54). Versus `log_pace-home`: **−0.0007 Brier = −0.4 paired SE**; 10 picks differ, the rest pick is right in 7. On the 48 games where exactly one team was on a b2b, that team's margin was −2.38 actual, +0.76 projected by the live model, −1.81 with rest (Brier −0.0015, SE 0.0079).
    - **Training check** (`train_calibration.py --variants live --rest off on`, home on): 0.2264 → **0.2255, −0.0009 = −1.6 paired SE**, confidence − accuracy +0.1 pts. The rest effect was fitted on these same games (4 parameters), so this is slightly optimistic.
    - **Made live** (the rest switch): the same steps as the pace-home switch, `--rest on` as the default, `priors.json` <- `priors_2026-27_pace-home-rest.json`, `rest: "on"` recorded for all 210 games.
- **Trained stds collapsed** to ~0.005 because training never re-inflates them (tau=0). The season reset (`0.1/sqrt(N)`) plus per-game tau is what fixes this for 2026-27.
- **Per-game mean shift = gain × (observed − expected)**, with gain = `(s_o²/2)/V`. At season-start stds the gain is 0.093 with σ = 0.05. With the fitted σ it is about 0.16 for TOV, 0.06 for eFG, 0.05 for ORB and 0.034 for FTR. A fixed cap like "< 0.01" fails on real games, so `test_per_game_mean_shifts_damped` checks `shift ≤ max_gain(σ_f) × |surprise|` for both σ modes.
- **Smart App Control is on** on this machine. The first import of scipy/pandas DLLs after an install can be blocked ("An Application Control policy has blocked this file") or take ~35 s while Windows checks them. Re-running usually works.
- NBA.com's CDN schedule JSON returns 403, but `stats.nba.com` through `nba_api` works.
- `state_manager.initialize_priors` uses a CWD-relative `priors.json`; `dynamic_model.py`, `update.py` and `predict.py` resolve paths from `REPO_ROOT`.
- **Windows compatibility:** don't use `strftime` codes like `%-d` or `%-I` (Linux/macOS only). Always pass `encoding="utf-8"` when reading or writing files, because the default here is cp1252.
- `build_site.py` uses `zoneinfo` for US Eastern time. On Windows this needs the `tzdata` package, which is listed in `requirements.txt`.
