"""Data loading and validation for the MLB Wins Explorer dashboard."""

import numpy as np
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


def _to_float(value):
    """Rate stats arrive as strings like '.255'. Placeholders become NaN instead of crashing."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def load_batting(season):
    """Team BA, OBP, SLG, and derived ISO (SLG - BA), keyed by team id."""
    d = _get("teams/stats", stats="season", group="hitting", season=season,
             sportIds=1, gameType="R")
    b = pd.DataFrame([
        {"id": s["team"]["id"], "BA": _to_float(s["stat"].get("avg")),
         "OBP": _to_float(s["stat"].get("obp")), "SLG": _to_float(s["stat"].get("slg"))}
        for s in d["stats"][0]["splits"]
    ])
    b["ISO"] = b["SLG"] - b["BA"]
    return b


def _innings_to_float(value):
    """Innings are written '1442.1', where the digit after the point is outs (0-2),
    not a decimal. 1442.1 = 1442 and 1/3 innings."""
    try:
        whole, _, frac = str(value).partition(".")
        outs = int(frac) if frac else 0
        return int(whole) + outs / 3 if outs in (0, 1, 2) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_pitching(season):
    """Team ERA, WHIP, and the counting stats needed for FIP, keyed by team id."""
    d = _get("teams/stats", stats="season", group="pitching", season=season,
             sportIds=1, gameType="R")
    rows = []
    for s in d["stats"][0]["splits"]:
        st = s["stat"]
        rows.append({
            "id": s["team"]["id"],
            "IP": _innings_to_float(st.get("inningsPitched")),
            "ERA": _to_float(st.get("era")),
            "WHIP": _to_float(st.get("whip")),
            "H": _to_float(st.get("hits")),
            "BB": _to_float(st.get("baseOnBalls")),
            "HBP": _to_float(st.get("hitByPitch", st.get("hitBatsmen"))),
            "K": _to_float(st.get("strikeOuts")),
            "HR": _to_float(st.get("homeRuns")),
            "ER": _to_float(st.get("earnedRuns")),
        })
    return pd.DataFrame(rows)


def _fit_runs(df, features, target):
    """Fit target ~ features across all teams (ordinary least squares).
    Returns (fitted values, model info with R^2 and leave-one-out error)."""
    X = np.column_stack([np.ones(len(df)), df[features].to_numpy()])
    y = df[target].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    resid = y - fitted
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    H = X @ np.linalg.pinv(X.T @ X) @ X.T  # hat-matrix shortcut for leave-one-out error (pinv tolerates collinearity)
    loo_mae = np.abs(resid / (1 - np.diag(H))).mean()
    return fitted, {"r2": r2, "loo_mae": loo_mae}


def load_team_data(season):
    """Return (df, checks, models).
    checks is a list of (name, passed, detail). models is {"batting": info, "pitching": info},
    where info holds R^2 and leave-one-out error, or is None if that data is incomplete."""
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

    # Batting: BA, OBP, SLG, ISO, plus expected runs from those rate stats
    df = df.merge(load_batting(season), on="id", how="left")
    models = {"batting": None, "pitching": None}
    df["exp_R"] = np.nan
    if len(df) > 4 and df[["BA", "OBP", "ISO", "RS"]].notna().all().all():
        try:
            df["exp_R"], models["batting"] = _fit_runs(df, ["BA", "OBP", "ISO"], "RS")
        except np.linalg.LinAlgError:
            pass  # the Batting tab shows a warning instead of crashing

    # Pitching: ERA, WHIP, FIP, plus expected runs allowed from FIP
    df = df.merge(load_pitching(season), on="id", how="left")
    # FIP = (13*HR + 3*(BB+HBP) - 2*K) / IP + constant; the constant makes league FIP equal league ERA
    lg_era = 9 * df["ER"].sum() / df["IP"].sum()
    lg_raw_fip = ((13 * df["HR"].sum() + 3 * (df["BB"].sum() + df["HBP"].sum()) - 2 * df["K"].sum())
                  / df["IP"].sum())
    fip_constant = lg_era - lg_raw_fip
    df["FIP"] = ((13 * df["HR"] + 3 * (df["BB"] + df["HBP"]) - 2 * df["K"]) / df["IP"]
                 + fip_constant)
    df["exp_RA"] = np.nan
    if len(df) > 4 and df[["FIP", "RA"]].notna().all().all():
        try:
            df["exp_RA"], models["pitching"] = _fit_runs(df, ["FIP"], "RA")
        except np.linalg.LinAlgError:
            pass  # the Pitching tab shows a warning instead of crashing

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

    bat_cols = ["BA", "OBP", "SLG", "ISO"]
    missing = df[df[bat_cols].isna().any(axis=1)]
    check("batting stats present for all teams", missing.empty, str(missing["team"].tolist()))

    def range_check(label, col, lo, hi, fmt="{:.3f}"):
        bad = df[~df[col].between(lo, hi)]
        check(f"{label} plausible ({fmt.format(lo)}-{fmt.format(hi)})", bad.empty,
              ", ".join(f"{r['team']} ({fmt.format(r[col])})" for _, r in bad.iterrows()))

    range_check("BA", "BA", 0.200, 0.300)
    range_check("OBP", "OBP", 0.270, 0.370)
    range_check("ISO", "ISO", 0.090, 0.230)
    check("OBP >= BA and SLG >= BA for every team",
          ((df["OBP"] >= df["BA"]) & (df["SLG"] >= df["BA"])).all())

    pit_cols = ["IP", "ERA", "WHIP", "H", "BB", "HBP", "K", "HR", "ER", "FIP"]
    missing_p = df[df[pit_cols].isna().any(axis=1)]
    check("pitching stats present for all teams", missing_p.empty, str(missing_p["team"].tolist()))
    range_check("innings pitched", "IP", 1350, 1500, "{:.0f}")
    range_check("ERA", "ERA", 2.50, 6.50, "{:.2f}")
    range_check("WHIP", "WHIP", 1.00, 1.60, "{:.2f}")
    range_check("FIP", "FIP", 3.00, 5.50, "{:.2f}")
    check("FIP constant plausible (2.50-4.00)", 2.50 <= fip_constant <= 4.00,
          f"constant = {fip_constant:.2f}")
    check("earned runs <= runs allowed", (df["ER"] <= df["RA"]).all())
    check("ERA matches 9*ER/IP (within 0.02)",
          ((df["ERA"] - 9 * df["ER"] / df["IP"]).abs() <= 0.02).all(),
          "usually means innings pitched were parsed wrong")
    check("WHIP matches (H+BB)/IP (within 0.02)",
          ((df["WHIP"] - (df["H"] + df["BB"]) / df["IP"]).abs() <= 0.02).all())
    return df, checks, models
