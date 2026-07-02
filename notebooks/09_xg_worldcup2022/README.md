# Expected Goals (xG) Model — World Cup 2022

![Summary Dashboard](09_figures/09_summary_dashboard.png)

## Results

| Metric | XGBoost + 360 freeze-frame | StatsBomb xG (benchmark) |
|---|---|---|
| AUC | **0.814** | 0.887 |
| Log-loss | **0.225** | 0.218 |
| Brier score | **0.062** | 0.065 |

Built from public data only — no proprietary tracking feed — and lands within ~0.07 AUC of
StatsBomb's own commercial model, with comparable calibration.

## Problem

Estimate the probability that a given shot becomes a goal, using only information available
at the moment of the shot: location, body part, shot context, and defender positioning.

## Dataset

FIFA World Cup 2022 — 64 matches, 1,494 shots. StatsBomb Open Data (CC BY-NC-SA 4.0), pulled
via the `statsbombpy` API client. Includes full 360 freeze-frame player-tracking data for
~96% of shots.

## Pipeline

1. **Data acquisition** — `statsbombpy` API pull, all 64 matches
2. **Feature engineering** — shot geometry (distance, angle to goal), shot context (body part, technique, pressure, type), and a custom 360-derived feature: defenders positioned in the shooter's angular cone to goal
3. **Modeling** — Logistic Regression baseline → XGBoost, with and without 360 features
4. **Evaluation** — ROC-AUC, log-loss, Brier score, calibration curve, benchmarked directly against StatsBomb's own published xG
5. **Visualization** — shot maps, feature importance, calibration plots

Full code and step-by-step narrative: [`09_xg_model_worldcup2022.ipynb`](09_xg_model_worldcup2022.ipynb)

## Business insights

Beyond the model itself, this kind of shot-quality framework supports several practical
use cases in a club's data/performance workflow:

- **Shot selection coaching** — flag low-percentage shot attempts (high defender count in cone, tight angle) to inform in-game and training feedback on decision-making
- **Finishing evaluation** — compare actual goals scored against cumulative xG per player to identify finishers consistently outperforming shot quality (a recruitment/scouting signal)
- **Defensive shot suppression** — the defenders-in-cone feature can be inverted to evaluate how well a defense restricts high-quality shooting positions, useful for opposition analysis
- **Set-piece value** — shot type (free kick, penalty, open play) is already separated in the model, enabling set-piece-specific shot quality analysis

## Team-level xG and win probability

The per-shot model extends naturally to team and match level by summing predicted xG
across all of a team's shots:

![Team xG vs Goals](09_figures/09_team_xg_vs_goals.png)

A few standouts: **France scored 10 goals from 6.84 xG** (+3.16) — clinical finishing well
above shot quality. **Brazil and Morocco/Tunisia both underperformed their xG** despite
generating real chances, the kind of pattern that's useful for separating "bad luck" from
"needs better finishers."

Match-level xG totals were also converted into win/draw/loss probabilities using a
Poisson model (each team's goals modeled as Poisson(team xG)). This correctly identified
the actual match favorite in **47.6% of matches** — a modest but expected result given
football's low-scoring, high-variance nature; xG-based win models are a useful prior, not
a replacement for tactical and squad-level analysis.

### Interactive tool: Team xG Explorer

[`team_xg_explorer.html`](team_xg_explorer.html) — pick any of the 32 World Cup 2022
teams to see their shot map, total xG vs. actual goals, and match-by-match win
probabilities. Built as a standalone HTML/JS tool, no server required.



The most distinctive engineered feature — not present in standard xG tutorials — counts
opposing players inside the shooter's angular cone to goal, derived from 360 freeze-frame
data:

| Defenders in cone | Goal conversion rate | n shots |
|---|---|---|
| 0 | 35.0% | 117 |
| 1 | 12.4% | 688 |
| 2 | 5.3% | 419 |
| 3+ | 1.9% | 212 |

A clean, monotonic relationship that measurably improved log-loss and calibration over
geometry alone — a direct, data-confirmed version of the football intuition that a blocked
shooting lane lowers scoring chances regardless of distance or angle.

## Stack

Python · pandas · NumPy · scikit-learn · XGBoost · statsbombpy · Matplotlib

## Future improvements

- Expected threat (xT) / possession-value modeling — valuing all on-ball actions, not just shots
- Player similarity or passing-network analysis as a complementary, non-xG project
- Re-running this pipeline on World Cup 2026 shot data once open event data is released

---

## Data attribution

This project uses [StatsBomb Open Data ↗](https://github.com/statsbomb/open-data)
(CC BY-NC-SA 4.0). As required by StatsBomb's usage terms, the data source is credited
here as **StatsBomb**, with their logo (see [StatsBomb Media Pack ↗](https://statsbomb.com/media-pack/))
displayed below.

![StatsBomb](statsbomb_logo.svg) 

