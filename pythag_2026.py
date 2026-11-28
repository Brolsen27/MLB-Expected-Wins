"""
Pythagorean expectation for the 2026 MLB season, with data validation.

Pulls runs scored / runs allowed / record from the public MLB Stats API,
validates the data (including a cross-check against a second endpoint),
computes expected wins, and shows who over- or under-performed.

Install: pip install requests pandas matplotlib
"""

import sys
import requests
import pandas as pd
import matplotlib.pyplot as plt

SEASON = 2026
EXPONENT = 1.83  # common baseball exponent; 2.0 is the "classic" version
BASE = "https://statsapi.mlb.com/api/v1"


def get_json(path, **params):
    r = requests.get(f"{BASE}/{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


# ---- 1. Pull standings (league IDs 103 = AL, 104 = NL) ----
data = get_json("standings", leagueId="103,104", season=SEASON,
                standingsTypes="regularSeason")

rows = []
for division in data["records"]:
    for t in division["teamRecords"]:
        rows.append({
            "id": t["team"]["id"],  # stable key; names can change
            "team": t["team"]["name"],
            "W": t["wins"],
            "L": t["losses"],
            "RS": t["runsScored"],
            "RA": t["runsAllowed"],
        })

df = pd.DataFrame(rows)
df["G"] = df["W"] + df["L"]

# ---- 2. Second source for cross-checking runs ----
# Hitting "runs" = runs scored; pitching "runs" = runs allowed.
def team_runs(group):
    d = get_json("teams/stats", stats="season", group=group, season=SEASON,
                 sportIds=1, gameType="R")  # gameType R = regular season only
    return {s["team"]["id"]: int(s["stat"]["runs"]) for s in d["stats"][0]["splits"]}

alt_rs = df["id"].map(team_runs("hitting"))
alt_ra = df["id"].map(team_runs("pitching"))

# ---- 3. Validation ----
failures = []

def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {detail}" if not ok and detail else ""))
    if not ok:
        failures.append(name)

print(f"\nValidating {SEASON} data...")
check("30 teams", len(df) == 30, f"got {len(df)}")
check("no duplicate teams", df["id"].is_unique and df["team"].is_unique)
check("no missing values", not df[["W", "L", "RS", "RA"]].isna().any().any())
check("games played 158-165",
      df["G"].between(158, 165).all(),
      str(df.loc[~df["G"].between(158, 165), ["team", "G"]].to_dict("records")))
check("league RS == league RA", df["RS"].sum() == df["RA"].sum(),
      f"RS={df['RS'].sum()}, RA={df['RA'].sum()}")
check("runs scored plausible (500-1000)", df["RS"].between(500, 1000).all())
check("runs allowed plausible (500-1000)", df["RA"].between(500, 1000).all())
check("wins plausible (40-125)", df["W"].between(40, 125).all())
check("RS matches teams/stats hitting", (df["RS"] == alt_rs).all(),
      str(df.loc[df["RS"] != alt_rs, ["team", "RS"]].assign(alt=alt_rs).to_dict("records")))
check("RA matches teams/stats pitching", (df["RA"] == alt_ra).all(),
      str(df.loc[df["RA"] != alt_ra, ["team", "RA"]].assign(alt=alt_ra).to_dict("records")))

if failures:
    print(f"\n{len(failures)} validation check(s) failed. Stopping before analysis.")
    sys.exit(1)
print("All checks passed.\n")

# ---- 4. Pythagorean expectation ----
df["exp_win_pct"] = df["RS"] ** EXPONENT / (df["RS"] ** EXPONENT + df["RA"] ** EXPONENT)
df["exp_W"] = (df["exp_win_pct"] * df["G"]).round(1)
df["diff"] = (df["W"] - df["exp_W"]).round(1)  # + = outperformed run differential
df["run_diff"] = df["RS"] - df["RA"]

df = df.sort_values("diff", ascending=False).reset_index(drop=True)

# ---- 5. Print results ----
print(f"{SEASON} MLB: actual vs. Pythagorean wins (exponent={EXPONENT})\n")
print(df[["team", "W", "exp_W", "diff", "RS", "RA", "run_diff"]].to_string(index=False))

print(f"\nMean absolute error: {df['diff'].abs().mean():.2f} wins")
print(f"Biggest overperformer:  {df.iloc[0]['team']} ({df.iloc[0]['diff']:+.1f})")
print(f"Biggest underperformer: {df.iloc[-1]['team']} ({df.iloc[-1]['diff']:+.1f})")

# ---- 6. Plot: actual vs expected wins ----
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(df["exp_W"], df["W"])
lo, hi = df[["W", "exp_W"]].min().min() - 3, df[["W", "exp_W"]].max().max() + 3
ax.plot([lo, hi], [lo, hi], linestyle="--", color="gray")  # perfect-prediction line

for _, r in df.iterrows():
    ax.annotate(r["team"].split()[-1], (r["exp_W"], r["W"]),
                fontsize=7, xytext=(3, 3), textcoords="offset points")

ax.set_xlabel("Expected wins (Pythagorean)")
ax.set_ylabel("Actual wins")
ax.set_title(f"{SEASON} MLB: actual vs. expected wins")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
plt.tight_layout()
plt.savefig("pythag_2026.png", dpi=150)
plt.show()
