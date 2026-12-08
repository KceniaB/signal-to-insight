"""
Shot Chance widget: data + model builder
========================================

Builds `shot_chance_data.js` for the live "Shot Chance" widget on the homepage.

Data:  StatsBomb Open Data, FIFA World Cup 2022 (competition 43, season 106), all 64 matches.
       © StatsBomb, used under the StatsBomb Public Data User Agreement (non-commercial use,
       StatsBomb credited as the data source). https://github.com/statsbomb/open-data

What it does
1. Downloads the shots and line-ups of all 64 matches (cached locally).
2. Keeps open-play shots from normal and extra time (no penalties, free kicks, corners
   or shoot-out kicks).
3. Fits a small logistic regression: P(goal) from distance to goal, the angle of the goal
   mouth seen from the shot, and header vs foot. Coefficients go to the browser, which
   computes the chance for any spot the visitor taps.
4. Cross-validates it (5-fold, 20 repeats) and compares with StatsBomb's own xG on the
   same shots.
5. Tests whether teams (and players) differ in finishing beyond luck (goals vs model-expected
   goals): (a) a Poisson-gamma (negative binomial) fit of the spread between groups, and
   (b) a simulation test of the over-dispersion of goals around expected goals.
6. Exports every shot with its team, so the browser can show a team's own record near any
   spot (blended with the all-team model; see the widget code in index.html).
7. Team habits: where each team shoots from (left / centre / right lane) and where its shots on
   target (goals + saves) crossed the goal line (left / middle / right third, low / high half).
   StatsBomb's y axis runs from the attacker's left (0) to right (80), checked against the average
   position of left and right backs; so "left" here is the shooter's left = the keeper's right.

Run:  python build_shot_chance.py            (writes shot_chance_data.js next to this file)
"""
import json, os, sys, urllib.request, concurrent.futures as cf
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("STATSBOMB_CACHE", os.path.join(HERE, "_statsbomb_cache"))
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
YD = 0.9144                       # StatsBomb pitch units are yards (120 x 80)
GOAL_X, POST_L, POST_R = 120, 36, 44
os.makedirs(CACHE, exist_ok=True)


def get(path):
    """Download a StatsBomb open-data JSON file once, then read it from the cache."""
    local = os.path.join(CACHE, path.replace("/", "_"))
    if not os.path.exists(local):
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=120) as r:
            data = r.read()
        with open(local, "wb") as f:
            f.write(data)
    with open(local, encoding="utf-8") as f:
        return json.load(f)


# ── 1. Data ──────────────────────────────────────────────────────────────────
matches = sorted(get("matches/43/106.json"), key=lambda m: (m["match_date"], m["kick_off"]))
print("matches:", len(matches))


def shots_of(m):
    rows = []
    for e in get(f"events/{m['match_id']}.json"):
        if e["type"]["name"] != "Shot":
            continue
        s = e["shot"]
        rows.append(dict(match_id=m["match_id"], period=e["period"], minute=e["minute"],
                         team=e["team"]["name"], player_id=e["player"]["id"],
                         x=e["location"][0], y=e["location"][1],
                         end_y=s["end_location"][1], end_z=(s["end_location"][2] if len(s["end_location"]) > 2 else None),
                         body_part=s["body_part"]["name"], shot_type=s["type"]["name"],
                         outcome=s["outcome"]["name"], sb_xg=s.get("statsbomb_xg")))
    return rows


with cf.ThreadPoolExecutor(8) as ex:
    shots = pd.DataFrame([r for rows in ex.map(shots_of, matches) for r in rows])
    lineups = list(ex.map(lambda m: get(f"lineups/{m['match_id']}.json"), matches))

names = {}
for lu in lineups:
    for t in lu:
        for p in t["lineup"]:
            names[p["player_id"]] = p.get("player_nickname") or p["player_name"]

print("all shots:", len(shots))
d = shots[(shots.period < 5) & (shots.shot_type == "Open Play")].copy().reset_index(drop=True)
d["goal"] = (d.outcome == "Goal").astype(int)
print(f"open-play shots: {len(d)}, goals: {d.goal.sum()} ({d.goal.mean():.1%})")

# ── 2. Features ──────────────────────────────────────────────────────────────
dx = GOAL_X - d.x
d["dist_m"] = np.hypot(dx, d.y - 40) * YD
d["angle"] = np.abs(np.arctan2(POST_R - d.y, dx) - np.arctan2(POST_L - d.y, dx))   # radians
d["head"] = (d.body_part == "Head").astype(int)
FEATURES = ["dist_m", "angle", "head"]
X, y = d[FEATURES].values, d.goal.values


def new_model():
    return LogisticRegression(C=np.inf, max_iter=5000)   # no regularisation


# ── 3. Cross-validation ──────────────────────────────────────────────────────
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
res = {"model": [], "statsbomb": []}
for tr, te in cv.split(X, y):
    p = new_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    s = np.clip(d.sb_xg.values[te], 1e-6, 1 - 1e-6)
    for k, q in (("model", p), ("statsbomb", s)):
        res[k].append((roc_auc_score(y[te], q), brier_score_loss(y[te], q), log_loss(y[te], q)))
metrics = {k: dict(zip(["auc", "brier", "logloss"], np.mean(v, axis=0).round(4).tolist())) for k, v in res.items()}
for k, v in metrics.items():
    print(f"CV {k:10s} AUC {v['auc']:.3f}  Brier {v['brier']:.4f}  log-loss {v['logloss']:.4f}")

model = new_model().fit(X, y)
coef = dict(zip(FEATURES, model.coef_[0].round(5).tolist()))
coef["intercept"] = round(float(model.intercept_[0]), 5)
d["xg"] = model.predict_proba(X)[:, 1]
print("coefficients:", coef)

# ── 4. Do teams (or players) differ in finishing beyond luck? ────────────────
def spread_test(col, n_sim=5000, seed=0):
    """Goals vs model-expected goals per group (team or player).
    (a) Goals ~ Poisson(k * xG), k ~ Gamma(a, a): fit a (huge a = no spread between groups).
    (b) Simulation test: is (goals - xG) more spread out across groups than luck alone gives?"""
    g = d.groupby(col).agg(G=("goal", "sum"), E=("xg", "sum"), n=("goal", "size"))
    G, E = g.G.values, g.E.values

    def nb_nll(log_a):
        a = np.exp(log_a)
        return -np.sum(gammaln(G + a) - gammaln(a) - gammaln(G + 1) + a * np.log(a / (a + E)) + G * np.log(E / (a + E)))

    fit = minimize_scalar(nb_nll, bounds=(-5, 15), method="bounded")
    poisson_nll = -np.sum(G * np.log(E) - E - gammaln(G + 1))
    lr = max(0.0, 2 * (poisson_nll - fit.fun))
    V = d.assign(v=d.xg * (1 - d.xg)).groupby(col).v.sum().loc[g.index].values
    obs = np.sum((G - E) ** 2 / V)
    idx = d[col].map({k: i for i, k in enumerate(g.index)}).values
    rng = np.random.default_rng(seed)
    sim = np.array([np.sum((np.bincount(idx, weights=rng.random(len(d)) < d.xg.values, minlength=len(g)) - E) ** 2 / V)
                    for _ in range(n_sim)])
    p = float((np.sum(sim >= obs) + 1) / (n_sim + 1))
    print(f"{col}: groups {len(g)}, median shots {g.n.median():.0f}, NB alpha {np.exp(fit.x):.3g}, LR {lr:.3f}, "
          f"dispersion {obs:.1f} vs luck {sim.mean():.1f}, p = {p:.3f}")
    return g, {"groups": int(len(g)), "median_shots": float(g.n.median()), "max_shots": int(g.n.max()),
               "nb_alpha": float(np.exp(fit.x)), "lr_stat": round(lr, 4), "p_spread": round(p, 3)}


_, player_test = spread_test("player_id")
team_g, team_test = spread_test("team")

# ── 5. Team habits (shooting lanes and where shots on target went) ──────────
ON_TARGET = {"Goal", "Saved", "Saved to Post"}
d["lane"] = np.select([d.y < 30, d.y > 50], [0, 2], 1)                 # 0 left · 1 centre · 2 right (six-yard-box width)
ot = d[d.outcome.isin(ON_TARGET) & d.end_z.notna()].copy()
ot["third"] = np.select([ot.end_y < 36 + 8 / 3, ot.end_y > 44 - 8 / 3], [0, 2], 1)
ot["high"] = (ot.end_z >= 2.67 / 2).astype(int)                         # goal is 8 x 2.67 yards
habits_all = {"lanes": np.bincount(d.lane, minlength=3).tolist(), "thirds": np.bincount(ot.third, minlength=3).tolist(),
              "high": int(ot.high.sum()), "on_target": int(len(ot))}
print("all teams: lanes L/C/R", habits_all["lanes"], "| on target", len(ot), "thirds L/M/R", habits_all["thirds"],
      f"| high {ot.high.mean():.0%}")

# ── 6. Export for the browser ────────────────────────────────────────────────
OUT = {"Goal": 0, "Saved": 1, "Saved to Post": 1, "Saved Off Target": 1,
       "Off T": 2, "Wayward": 2, "Post": 2, "Blocked": 3}   # 0 goal · 1 saved by keeper · 2 missed · 3 blocked
teams = sorted(d.team.unique())
tidx = {t: i for i, t in enumerate(teams)}
midx = {m["match_id"]: i for i, m in enumerate(matches)}
data = {
    "source": "StatsBomb Open Data · FIFA World Cup 2022 · 64 matches",
    "model": {"coef": coef, "features": "distance (m), goal-mouth angle (rad), header (0/1)",
              "n_shots": int(len(d)), "n_goals": int(d.goal.sum()), "cv": metrics},
    "team_test": team_test,
    "habits_all": habits_all,
    "player_test": player_test,
    "teams": teams,
    # per team: open-play shots, goals, model-expected goals
    "team_totals": [[int(team_g.loc[t, "n"]), int(team_g.loc[t, "G"]), round(float(team_g.loc[t, "E"]), 2)] for t in teams],
    "matches": [[m["home_team"]["home_team_name"], m["away_team"]["away_team_name"], m["competition_stage"]["name"]] for m in matches],
    # one row per shot: x, y (yards), outcome code, header, team index, match index, minute, model chance x1000,
    # and for shots on target: where the ball crossed the goal line (end y, end z in yards), else null
    "shots": [[round(r.x, 1), round(r.y, 1), OUT[r.outcome], int(r.head), tidx[r.team], midx[r.match_id],
               int(r.minute), int(round(r.xg * 1000)),
               *((round(r.end_y, 2), round(r.end_z, 2)) if (r.outcome in ON_TARGET and pd.notna(r.end_z)) else (None, None))]
              for r in d.itertuples()],
}
missing = set(d.outcome) - set(OUT)
assert not missing, missing
path = os.path.join(HERE, "shot_chance_data.js")
with open(path, "w", encoding="utf-8") as f:
    f.write("// Built by build_shot_chance.py. Data: StatsBomb Open Data (FIFA World Cup 2022), "
            "used under the StatsBomb Public Data User Agreement.\n")
    f.write("window.SHOT_CHANCE = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
print("wrote", path, f"({os.path.getsize(path) / 1024:.0f} KB)")
