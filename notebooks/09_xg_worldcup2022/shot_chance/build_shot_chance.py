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
5. Tests whether players differ in finishing beyond luck (goals vs model-expected goals):
   (a) a Poisson-gamma (negative binomial) fit of the spread between players, and
   (b) a simulation test of the over-dispersion of goals around expected goals.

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

# ── 4. Do players differ in finishing beyond luck? ───────────────────────────
g = d.groupby("player_id").agg(G=("goal", "sum"), E=("xg", "sum"), n=("goal", "size"))


def nb_nll(log_a):
    """Goals ~ Poisson(k * xG), k ~ Gamma(a, a): negative log marginal likelihood."""
    a, G, E = np.exp(log_a), g.G.values, g.E.values
    return -np.sum(gammaln(G + a) - gammaln(a) - gammaln(G + 1) + a * np.log(a / (a + E)) + G * np.log(E / (a + E)))


fit = minimize_scalar(nb_nll, bounds=(-5, 15), method="bounded")
poisson_nll = -np.sum(g.G * np.log(g.E) - g.E - gammaln(g.G + 1))
alpha = float(np.exp(fit.x))
lr_stat = max(0.0, 2 * (poisson_nll - fit.fun))
print(f"NB spread between players: alpha = {alpha:.3g} (huge alpha = no spread); LR stat vs no spread = {lr_stat:.3f}")

# simulation test: is (goals - xG) more spread out across players than luck alone gives?
V = d.assign(v=d.xg * (1 - d.xg)).groupby("player_id").v.sum().loc[g.index].values
obs_T = np.sum((g.G.values - g.E.values) ** 2 / V)
rng = np.random.default_rng(0)
pid = d.player_id.map({p: i for i, p in enumerate(g.index)}).values
sim_T = np.empty(5000)
for i in range(sim_T.size):
    Gs = np.bincount(pid, weights=rng.random(len(d)) < d.xg.values, minlength=len(g))
    sim_T[i] = np.sum((Gs - g.E.values) ** 2 / V)
p_spread = float((np.sum(sim_T >= obs_T) + 1) / (sim_T.size + 1))
print(f"dispersion statistic {obs_T:.1f} (players: {len(g)}), simulated mean {sim_T.mean():.1f}, p = {p_spread:.3f}")

# ── 5. Export for the browser ────────────────────────────────────────────────
OUT = {"Goal": 0, "Saved": 1, "Saved to Post": 1, "Saved Off Target": 1,
       "Off T": 2, "Wayward": 2, "Post": 2, "Blocked": 3}   # 0 goal · 1 saved by keeper · 2 missed · 3 blocked
teams = sorted(d.team.unique())
players = (d.groupby(["player_id", "team"]).size().reset_index(name="n")
             .sort_values(["team", "n"], ascending=[True, False]))
pidx = {p: i for i, p in enumerate(players.player_id)}
midx = {m["match_id"]: i for i, m in enumerate(matches)}
data = {
    "source": "StatsBomb Open Data · FIFA World Cup 2022 · 64 matches",
    "model": {"coef": coef, "features": "distance (m), goal-mouth angle (rad), header (0/1)",
              "n_shots": int(len(d)), "n_goals": int(d.goal.sum()), "cv": metrics},
    "finishing_test": {"players": int(len(g)), "median_shots": float(g.n.median()), "max_shots": int(g.n.max()),
                       "nb_alpha": alpha, "lr_stat": round(lr_stat, 4), "p_spread": round(p_spread, 3)},
    "teams": teams,
    "players": [[names.get(r.player_id, str(r.player_id)), teams.index(r.team)] for r in players.itertuples()],
    "matches": [[m["home_team"]["home_team_name"], m["away_team"]["away_team_name"], m["competition_stage"]["name"]] for m in matches],
    # one row per shot: x, y (yards), outcome code, header, player index, match index, minute, model chance x1000
    "shots": [[round(r.x, 1), round(r.y, 1), OUT[r.outcome], int(r.head), pidx[r.player_id], midx[r.match_id],
               int(r.minute), int(round(r.xg * 1000))] for r in d.itertuples()],
}
missing = set(d.outcome) - set(OUT)
assert not missing, missing
path = os.path.join(HERE, "shot_chance_data.js")
with open(path, "w", encoding="utf-8") as f:
    f.write("// Built by build_shot_chance.py. Data: StatsBomb Open Data (FIFA World Cup 2022), "
            "used under the StatsBomb Public Data User Agreement.\n")
    f.write("window.SHOT_CHANCE = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
print("wrote", path, f"({os.path.getsize(path) / 1024:.0f} KB)")
