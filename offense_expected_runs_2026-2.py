"""
2026 MLB: how well do team BA, OBP, and ISO explain runs scored?
Includes data cleaning and validation.

Pulls team hitting stats from the MLB Stats API, validates them (including a
cross-check against the standings endpoint), fits a simple linear model
(runs ~ BA + OBP + ISO) across the 30 teams, and charts:
  1-3. each stat vs. actual runs scored (with a trend line)
  4.   expected runs (from the model) vs. actual runs scored

Install: pip install requests pandas numpy matplotlib
"""

import sys
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEASON = 2026
BASE = "https://statsapi.mlb.com/api/v1"


def get_json(path, **params):
    r = requests.get(f"{BASE}/{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def to_float(value):
    """Rate stats arrive as strings like '.255'. Placeholders like '.---' or
    '-.--' (no at-bats) become NaN instead of crashing."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


# ---- 1. Pull team hitting stats (regular season only) ----
data = get_json("teams/stats", stats="season", group="hitting", season=SEASON,
                sportIds=1, gameType="R")

rows = []
for s in data["stats"][0]["splits"]:
    st = s["stat"]
    rows.append({
        "id": s["team"]["id"],  # stable key; names can change
        "team": s["team"]["name"],
        "G": to_float(st.get("gamesPlayed")),
        "BA": to_float(st.get("avg")),
        "OBP": to_float(st.get("obp")),
        "SLG": to_float(st.get("slg")),
        "R": to_float(st.get("runs")),
    })

df = pd.DataFrame(rows)
df["ISO"] = df["SLG"] - df["BA"]  # isolated power = SLG - BA

# ---- 2. Second source: standings (runs scored / allowed) ----
standings = get_json("standings", leagueId="103,104", season=SEASON,
                     standingsTypes="regularSeason")
st_rows = [{"id": t["team"]["id"], "RS": t["runsScored"], "RA": t["runsAllowed"]}
           for division in standings["records"] for t in division["teamRecords"]]
st_df = pd.DataFrame(st_rows).set_index("id")
alt_rs = df["id"].map(st_df["RS"])

# ---- 3. Validation ----
failures = []

def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {detail}" if not ok and detail else ""))
    if not ok:
        failures.append(name)

print(f"\nValidating {SEASON} data...")
check("30 teams", len(df) == 30, f"got {len(df)}")
check("no duplicate teams", df["id"].is_unique and df["team"].is_unique)
check("no missing/unparseable values",
      not df[["G", "BA", "OBP", "SLG", "R"]].isna().any().any(),
      str(df.loc[df[["G", "BA", "OBP", "SLG", "R"]].isna().any(axis=1), "team"].tolist()))
check("games played 158-165", df["G"].between(158, 165).all(),
      str(df.loc[~df["G"].between(158, 165), ["team", "G"]].to_dict("records")))
check("BA plausible (.200-.300)", df["BA"].between(0.200, 0.300).all())
check("OBP plausible (.270-.370)", df["OBP"].between(0.270, 0.370).all())
check("ISO plausible (.090-.230)", df["ISO"].between(0.090, 0.230).all())
check("runs plausible (500-1000)", df["R"].between(500, 1000).all())
check("OBP >= BA and SLG >= BA for every team",
      ((df["OBP"] >= df["BA"]) & (df["SLG"] >= df["BA"])).all())
check("runs match standings runsScored", (df["R"] == alt_rs).all(),
      str(df.loc[df["R"] != alt_rs, ["team", "R"]].assign(standings=alt_rs).to_dict("records")))
check("league RS == league RA (standings)", st_df["RS"].sum() == st_df["RA"].sum(),
      f"RS={st_df['RS'].sum()}, RA={st_df['RA'].sum()}")

if failures:
    print(f"\n{len(failures)} validation check(s) failed. Stopping before analysis.")
    sys.exit(1)
print("All checks passed.")

# Non-blocking diagnostic: collinearity between predictors
features = ["BA", "OBP", "ISO"]
corr = df[features].corr()
print("\nPredictor correlations:")
print(corr.round(2).to_string())
if abs(corr.loc["BA", "OBP"]) > 0.85:
    print("WARNING: BA and OBP are highly correlated; individual coefficients may be unstable.")
print()

# ---- 4. Fit runs ~ BA + OBP + ISO (ordinary least squares) ----
X = np.column_stack([np.ones(len(df)), df[features].values])
y = df["R"].values

beta, *_ = np.linalg.lstsq(X, y, rcond=None)
df["exp_R"] = (X @ beta).round(0)
resid = y - X @ beta

ss_res = (resid ** 2).sum()
ss_tot = ((y - y.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot

# Leave-one-out error: how well would the model predict a team it never saw?
# (hat-matrix shortcut, so no refitting loop is needed)
H = X @ np.linalg.inv(X.T @ X) @ X.T
loo_resid = resid / (1 - np.diag(H))
loo_mae = np.abs(loo_resid).mean()

df["diff"] = (df["R"] - df["exp_R"]).astype(int)  # + = scored more than the model expects
df = df.sort_values("diff", ascending=False).reset_index(drop=True)

# ---- 5. Print results ----
print(f"{SEASON} MLB: actual vs. expected runs (model: R ~ BA + OBP + ISO)\n")
print(df[["team", "BA", "OBP", "ISO", "R", "exp_R", "diff"]].to_string(
    index=False,
    formatters={"BA": "{:.3f}".format, "OBP": "{:.3f}".format, "ISO": "{:.3f}".format,
                "R": "{:.0f}".format, "exp_R": "{:.0f}".format, "diff": "{:+d}".format}))

print(f"\nR^2 (in-sample): {r2:.3f}")
print(f"Mean absolute error (in-sample):      {np.abs(resid).mean():.1f} runs")
print(f"Mean absolute error (leave-one-out):  {loo_mae:.1f} runs")
print("\nEffect on runs per +0.010 change in each stat (others held constant):")
for name, b in zip(features, beta[1:]):
    print(f"  {name}: {b * 0.010:+.1f} runs")

# ---- 6. Charts ----
fig, axes = plt.subplots(2, 2, figsize=(13, 11))

def label_points(ax, xs, ys):
    for (_, r), xv, yv in zip(df.iterrows(), xs, ys):
        ax.annotate(r["team"].split()[-1], (xv, yv), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")

# Panels 1-3: each stat vs. actual runs
for ax, feat in zip(axes.flat[:3], features):
    ax.scatter(df[feat], df["R"])
    slope, intercept = np.polyfit(df[feat], df["R"], 1)
    xs = np.linspace(df[feat].min(), df[feat].max(), 50)
    ax.plot(xs, slope * xs + intercept, linestyle="--", color="gray")
    r = np.corrcoef(df[feat], df["R"])[0, 1]
    ax.set_title(f"{feat} vs. runs scored (r = {r:.2f})")
    ax.set_xlabel(feat)
    ax.set_ylabel("Actual runs scored")
    label_points(ax, df[feat], df["R"])

# Panel 4: expected vs actual runs
ax = axes.flat[3]
ax.scatter(df["exp_R"], df["R"], color="tab:red")
lo = min(df["exp_R"].min(), df["R"].min()) - 20
hi = max(df["exp_R"].max(), df["R"].max()) + 20
ax.plot([lo, hi], [lo, hi], linestyle="--", color="gray")  # perfect-prediction line
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_title(f"Expected vs. actual runs (R² = {r2:.2f})")
ax.set_xlabel("Expected runs (from BA, OBP, ISO)")
ax.set_ylabel("Actual runs scored")
label_points(ax, df["exp_R"], df["R"])

fig.suptitle(f"{SEASON} MLB offense: BA, OBP, ISO and runs scored", fontsize=14)
plt.tight_layout()
plt.savefig("offense_expected_runs_2026.png", dpi=150)
plt.show()
