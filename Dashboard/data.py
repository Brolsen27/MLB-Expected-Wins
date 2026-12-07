"""Data loading and validation for the MLB Wins Explorer dashboard."""

import pandas as pd
import requests

BASE = "https://statsapi.mlb.com/api/v1"
EXPONENT = 1.83  # Pythagorean exponent


def _get(path, **params):
    r = requests.get(f"{BASE}/{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def _team_runs(group, season):
    """Runs by team id from teams/stats. Hitting 'runs' = scored; pitching 'runs' = allowed."""
    d = _get("teams/stats", stats="season", group=group, season=season,
             sportIds=1, gameType="R")
    return {s["team"]["id"]: int(s["stat"]["runs"]) for s in d["stats"][0]["splits"]}


def load_team_data(season):
    """Return (df, checks). checks is a list of (name, passed, detail)."""
    data = _get("standings", leagueId="103,104", season=season,
                standingsTypes="regularSeason")
    df = pd.DataFrame([
        {"id": t["team"]["id"], "team": t["team"]["name"], "W": t["wins"],
         "L": t["losses"], "RS": t["runsScored"], "RA": t["runsAllowed"]}
        for division in data["records"] for t in division["teamRecords"]
    ])
    df["G"] = df["W"] + df["L"]
    df["run_diff"] = df["RS"] - df["RA"]
    df["exp_win_pct"] = df["RS"] ** EXPONENT / (df["RS"] ** EXPONENT + df["RA"] ** EXPONENT)
    df["exp_W"] = (df["exp_win_pct"] * df["G"]).round(1)
    df["diff"] = (df["W"] - df["exp_W"]).round(1)  # + = won more than run differential suggests

    alt_rs = df["id"].map(_team_runs("hitting", season))
    alt_ra = df["id"].map(_team_runs("pitching", season))

    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), "" if ok else detail))

    check("30 teams", len(df) == 30, f"got {len(df)}")
    check("no duplicate teams", df["id"].is_unique and df["team"].is_unique)
    check("no missing values", not df[["W", "L", "RS", "RA"]].isna().any().any())
    check("games played 158-165", df["G"].between(158, 165).all(),
          str(df.loc[~df["G"].between(158, 165), ["team", "G"]].to_dict("records")))
    check("league RS == league RA", df["RS"].sum() == df["RA"].sum(),
          f"RS={df['RS'].sum()}, RA={df['RA'].sum()}")
    check("runs scored plausible (500-1000)", df["RS"].between(500, 1000).all(),
          str(df.loc[~df["RS"].between(500, 1000), ["team", "RS"]].to_dict("records")))
    check("runs allowed plausible (500-1000)", df["RA"].between(500, 1000).all(),
          str(df.loc[~df["RA"].between(500, 1000), ["team", "RA"]].to_dict("records")))
    check("wins plausible (40-125)", df["W"].between(40, 125).all(),
          str(df.loc[~df["W"].between(40, 125), ["team", "W"]].to_dict("records")))
    check("RS matches teams/stats hitting", (df["RS"] == alt_rs).all(),
          str(df.loc[df["RS"] != alt_rs, ["team", "RS"]].to_dict("records")))
    check("RA matches teams/stats pitching", (df["RA"] == alt_ra).all(),
          str(df.loc[df["RA"] != alt_ra, ["team", "RA"]].to_dict("records")))
    return df, checks
