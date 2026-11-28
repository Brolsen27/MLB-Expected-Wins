"""
2026 MLB run prevention: how well do ERA/WHIP and FIP explain runs allowed?
Includes data cleaning and validation.

Pulls team pitching stats from the MLB Stats API, validates them (including a
cross-check against the standings endpoint), computes FIP, fits two simple
linear models across the 30 teams, and charts the results by team:
  Model 1: runs allowed ~ ERA + WHIP
  Model 2: runs allowed ~ FIP

Note: ERA is built from earned runs, which are most of the runs allowed, so
Model 1 will fit almost perfectly by construction. FIP is the more informative
model, because it uses only strikeouts, walks, hit batters, and home runs.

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
    """Rate stats arrive as strings like '4.12'. Placeholders like '-.--'
    or '.---' become NaN instead of crashing."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def innings_to_float(value):
    """Innings pitched are written '1442.1', where the digit after the point
    is outs (0, 1, or 2), not a decimal. 1442.1 = 1442 and 1/3 innings."""
    try:
        whole, _, frac = str(value).partition(".")
        outs = int(frac) if frac else 0
        if outs not in (0, 1, 2):
            return np.nan
        return int(whole) + outs / 3
    except (TypeError, ValueError):
        return np.nan


def short_name(team):
    """Last word of the team name, except for two-word nicknames."""
    parts = team.split()
    return " ".join(parts[-2:]) if parts[-1] in ("Sox", "Jays") else parts[-1]


# ---- 1. Pull team pitching stats (regular season only) ----
data = get_json("teams/stats", stats="season", group="pitching", season=SEASON,
                sportIds=1, gameType="R")

rows = []
for s in data["stats"][0]["splits"]:
    st = s["stat"]
    rows.append({
        "id": s["team"]["id"],  # stable key; names can change
        "team": s["team"]["name"],
        "G": to_float(st.get("gamesPlayed")),
        "IP": innings_to_float(st.get("inningsPitched")),
        "ERA": to_float(st.get("era")),
        "WHIP": to_float(st.get("whip")),
        "H": to_float(st.get("hits")),
        "BB": to_float(st.get("baseOnBalls")),
        "HBP": to_float(st.get("hitByPitch", st.get("hitBatsmen"))),
        "K": to_float(st.get("strikeOuts")),
        "HR": to_float(st.get("homeRuns")),
        "ER": to_float(st.get("earnedRuns")),
        "RA": to_float(st.get("runs")),  # in the pitching group, "runs" = runs allowed
    })

df = pd.DataFrame(rows)

# ---- 2. Compute FIP ----
# FIP = (13*HR + 3*(BB+HBP) - 2*K) / IP + constant
# The constant is set so league FIP equals league ERA.
raw_fip = (13 * df["HR"] + 3 * (df["BB"] + df["HBP"]) - 2 * df["K"]) / df["IP"]
lg_era = 9 * df["ER"].sum() / df["IP"].sum()
lg_raw_fip = ((13 * df["HR"].sum() + 3 * (df["BB"].sum() + df["HBP"].sum()) - 2 * df["K"].sum())
              / df["IP"].sum())
fip_constant = lg_era - lg_raw_fip
df["FIP"] = raw_fip + fip_constant

# ---- 3. Second source: standings (runs scored / allowed) ----
standings = get_json("standings", leagueId="103,104", season=SEASON,
                     standingsTypes="regularSeason")
st_rows = [{"id": t["team"]["id"], "RS": t["runsScored"], "RA": t["runsAllowed"]}
           for division in standings["records"] for t in division["teamRecords"]]
st_df = pd.DataFrame(st_rows).set_index("id")
alt_ra = df["id"].map(st_df["RA"])

# ---- 4. Validation ----
failures = []

def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {detail}" if not ok and detail else ""))
    if not ok:
        failures.append(name)

def range_check(label, col, lo, hi, fmt="{:.2f}"):
    """Plausibility check that names the offending teams and values on failure."""
    bad = df[~df[col].between(lo, hi)]
    detail = ", ".join(f"{r['team']} ({fmt.format(r[col])})" for _, r in bad.iterrows())
    check(f"{label} plausible ({fmt.format(lo)}-{fmt.format(hi)})", bad.empty, detail)


num_cols = ["G", "IP", "ERA", "WHIP", "H", "BB", "HBP", "K", "HR", "ER", "RA"]
bad_rows = df[df[num_cols].isna().any(axis=1)]

print(f"\nValidating {SEASON} data...")
check("30 teams", len(df) == 30, f"got {len(df)}")
check("no duplicate teams", df["id"].is_unique and df["team"].is_unique)
check("no missing/unparseable values", bad_rows.empty, str(bad_rows["team"].tolist()))
check("games played 158-165", df["G"].between(158, 165).all(),
      str(df.loc[~df["G"].between(158, 165), ["team", "G"]].to_dict("records")))
range_check("innings pitched", "IP", 1350, 1500, "{:.0f}")
range_check("ERA", "ERA", 2.50, 6.50)
range_check("WHIP", "WHIP", 1.00, 1.60)
range_check("FIP", "FIP", 3.00, 5.50)
range_check("runs allowed", "RA", 500, 1000, "{:.0f}")
check("FIP constant plausible (2.50-4.00)", 2.50 <= fip_constant <= 4.00,
      f"constant = {fip_constant:.2f}")
check("earned runs <= runs allowed", (df["ER"] <= df["RA"]).all())
check("ERA matches 9*ER/IP (within 0.02)",
      ((df["ERA"] - 9 * df["ER"] / df["IP"]).abs() <= 0.02).all(),
      "usually means innings pitched were parsed wrong")
check("WHIP matches (H+BB)/IP (within 0.02)",
      ((df["WHIP"] - (df["H"] + df["BB"]) / df["IP"]).abs() <= 0.02).all())
check("runs allowed match standings runsAllowed", (df["RA"] == alt_ra).all(),
      str(df.loc[df["RA"] != alt_ra, ["team", "RA"]].assign(standings=alt_ra).to_dict("records")))
check("league RS == league RA (standings)", st_df["RS"].sum() == st_df["RA"].sum(),
      f"RS={st_df['RS'].sum()}, RA={st_df['RA'].sum()}")

if failures:
    print(f"\n{len(failures)} validation check(s) failed. Stopping before analysis.")
    sys.exit(1)
print("All checks passed.")

# Non-blocking diagnostic: collinearity between predictors
corr = df[["ERA", "WHIP", "FIP"]].corr()
print("\nPredictor correlations:")
print(corr.round(2).to_string())
if abs(corr.loc["ERA", "WHIP"]) > 0.85:
    print("WARNING: ERA and WHIP are highly correlated; individual coefficients may be unstable.")
print(f"\nLeague ERA: {lg_era:.2f}   FIP constant: {fip_constant:.2f}\n")

# ---- 5. Fit models (ordinary least squares) ----
def fit(features):
    X = np.column_stack([np.ones(len(df)), df[features].values])
    y = df["RA"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    resid = y - fitted
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # Leave-one-out error via the hat-matrix shortcut (no refitting loop)
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    loo_mae = np.abs(resid / (1 - np.diag(H))).mean()
    return beta, fitted, r2, np.abs(resid).mean(), loo_mae

MODELS = {"ERA + WHIP": ["ERA", "WHIP"], "FIP": ["FIP"]}
results = {name: fit(feats) for name, feats in MODELS.items()}

df["exp_RA_ew"] = results["ERA + WHIP"][1].round(0)
df["exp_RA_fip"] = results["FIP"][1].round(0)
# diff = actual - expected: NEGATIVE means the team allowed fewer runs than the model predicts
df["diff_ew"] = (df["RA"] - df["exp_RA_ew"]).astype(int)
df["diff_fip"] = (df["RA"] - df["exp_RA_fip"]).astype(int)
df = df.sort_values("diff_fip").reset_index(drop=True)

# ---- 6. Print results ----
print(f"{SEASON} MLB: actual vs. expected runs allowed")
print("(diff = actual - expected; negative = allowed fewer runs than the model predicts)\n")
print(df[["team", "ERA", "WHIP", "FIP", "RA", "exp_RA_ew", "diff_ew", "exp_RA_fip", "diff_fip"]].to_string(
    index=False,
    formatters={"ERA": "{:.2f}".format, "WHIP": "{:.2f}".format, "FIP": "{:.2f}".format,
                "RA": "{:.0f}".format, "exp_RA_ew": "{:.0f}".format, "exp_RA_fip": "{:.0f}".format,
                "diff_ew": "{:+d}".format, "diff_fip": "{:+d}".format}))

print("\nModel comparison:")
print(f"  {'model':<12} {'R^2':>6} {'MAE (in-sample)':>17} {'MAE (leave-one-out)':>21}")
for name, (beta, _, r2, mae, loo) in results.items():
    print(f"  {name:<12} {r2:>6.3f} {mae:>14.1f} runs {loo:>16.1f} runs")

print("\nEffect on runs allowed:")
beta_ew = results["ERA + WHIP"][0]
print(f"  ERA +0.10 (WHIP held constant):  {beta_ew[1] * 0.10:+.1f} runs")
print(f"  WHIP +0.01 (ERA held constant):  {beta_ew[2] * 0.01:+.1f} runs")
print(f"  FIP +0.10:                       {results['FIP'][0][1] * 0.10:+.1f} runs")

# ---- 7. Charts ----
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

def label_points(ax, xs, ys):
    for team, xv, yv in zip(df["team"], xs, ys):
        ax.annotate(short_name(team), (xv, yv), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")

# Top row: each stat vs. actual runs allowed
for ax, feat in zip(axes[0], ["ERA", "WHIP", "FIP"]):
    ax.scatter(df[feat], df["RA"])
    slope, intercept = np.polyfit(df[feat], df["RA"], 1)
    xs = np.linspace(df[feat].min(), df[feat].max(), 50)
    ax.plot(xs, slope * xs + intercept, linestyle="--", color="gray")
    r = np.corrcoef(df[feat], df["RA"])[0, 1]
    ax.set_title(f"{feat} vs. runs allowed (r = {r:.2f})")
    ax.set_xlabel(feat)
    ax.set_ylabel("Actual runs allowed")
    label_points(ax, df[feat], df["RA"])

# Bottom left and middle: expected vs. actual runs allowed, one panel per model
def expected_vs_actual(ax, exp_col, title, color):
    ax.scatter(df[exp_col], df["RA"], color=color)
    lo = min(df[exp_col].min(), df["RA"].min()) - 20
    hi = max(df[exp_col].max(), df["RA"].max()) + 20
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="gray")  # perfect-prediction line
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title(title)
    ax.set_xlabel("Expected runs allowed")
    ax.set_ylabel("Actual runs allowed")
    label_points(ax, df[exp_col], df["RA"])

expected_vs_actual(axes[1, 0], "exp_RA_ew",
                   f"ERA + WHIP model (R² = {results['ERA + WHIP'][2]:.2f})", "tab:blue")
expected_vs_actual(axes[1, 1], "exp_RA_fip",
                   f"FIP model (R² = {results['FIP'][2]:.2f})", "tab:red")

# Bottom right: FIP-model difference by team
ax = axes[1, 2]
order = df.sort_values("diff_fip", ascending=False)  # so the best prevention sits at the top
colors = ["tab:green" if d < 0 else "tab:red" for d in order["diff_fip"]]
ax.barh(order["team"], order["diff_fip"], color=colors)
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_title("Runs allowed vs. FIP-model expectation\n(green = allowed fewer than expected)")
ax.set_xlabel("Actual minus expected runs allowed")
ax.tick_params(axis="y", labelsize=7)

fig.suptitle(f"{SEASON} MLB run prevention: ERA, WHIP, FIP and runs allowed", fontsize=14)
plt.tight_layout()
plt.savefig("run_prevention_2026.png", dpi=150)
plt.show()
