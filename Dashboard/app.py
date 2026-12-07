"""MLB Wins Explorer: home screen = actual vs. expected wins; pick a team to drill in.

Run:  streamlit run app.py
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from data import EXPONENT, load_team_data

SEASON = 2026

st.set_page_config(page_title="MLB Wins Explorer", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Loading MLB data...")
def get_data(season):
    return load_team_data(season)


def short_name(team):
    parts = team.split()
    return " ".join(parts[-2:]) if parts[-1] in ("Sox", "Jays") else parts[-1]


def build_chart(df, selected):
    lo = min(df["exp_W"].min(), df["W"].min()) - 3
    hi = max(df["exp_W"].max(), df["W"].max()) + 3
    is_sel = (df["team"] == selected).to_numpy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", hoverinfo="skip",
                             line=dict(dash="dash", color="gray"), showlegend=False))
    fig.add_trace(go.Scatter(
        x=df["exp_W"], y=df["W"], mode="markers+text",
        text=[short_name(t) for t in df["team"]],
        textposition="top center", textfont=dict(size=9),
        marker=dict(size=np.where(is_sel, 17, 11).tolist(),
                    color=np.where(is_sel, "crimson", "steelblue").tolist()),
        selected=dict(marker=dict(opacity=1)),
        unselected=dict(marker=dict(opacity=1)),  # don't fade other teams on click
        customdata=df[["team", "RS", "RA", "diff"]].to_numpy(),
        hovertemplate=("<b>%{customdata[0]}</b><br>Actual wins: %{y}<br>"
                       "Expected wins: %{x}<br>Difference: %{customdata[3]:+.1f}<br>"
                       "RS: %{customdata[1]} | RA: %{customdata[2]}<br>"
                       "<i>Click to select</i><extra></extra>"),
        showlegend=False))
    fig.update_layout(
        height=560, margin=dict(t=30, b=10),
        xaxis=dict(title="Expected wins (Pythagorean)", range=[lo, hi]),
        yaxis=dict(title="Actual wins", range=[lo, hi], scaleanchor="x"))
    return fig


def clicked_team(df, chart_key):
    """Team name from a click on the chart's team dots, or None."""
    state = st.session_state.get(chart_key)
    if not state:
        return None
    for p in state["selection"]["points"]:
        if p.get("curve_number") == 1:  # trace 0 is the dashed reference line
            return df.iloc[p["point_index"]]["team"]
    return None


# ---- Load ----
try:
    df, checks, models = get_data(SEASON)
except Exception as e:
    st.error(f"Could not load {SEASON} data from the MLB Stats API: {e}")
    st.stop()

# ---- Home: expected wins chart ----
st.title("MLB Wins Explorer")
st.caption(f"{SEASON} season. Expected wins use Pythagorean expectation "
           f"(exponent {EXPONENT}) from runs scored and runs allowed.")

failed = [c for c in checks if not c[1]]
if failed:
    st.warning(f"{len(failed)} data check(s) failed. See 'Data checks' at the bottom of the page.")

# A click on the chart sets the team dropdown. Each consumed click swaps in a fresh
# chart key, which clears the chart's own selection state, so the dots behave like
# buttons (clicking the same team twice still works).
st.session_state.setdefault("chart_n", 0)
chart_key = f"wins_chart_{st.session_state['chart_n']}"
clicked = clicked_team(df, chart_key)
if clicked:
    st.session_state["team_choice"] = clicked
    st.session_state["chart_n"] += 1
    chart_key = f"wins_chart_{st.session_state['chart_n']}"

choice = st.selectbox("Select a team", ["All teams"] + sorted(df["team"]), key="team_choice")
selected = None if choice == "All teams" else choice

st.plotly_chart(build_chart(df, selected), key=chart_key,
                on_select="rerun", selection_mode="points")
st.caption("Click a team's dot to see its breakdown below. Teams above the dashed line won more "
           "games than their run differential suggests; teams below it won fewer.")

# ---- Team drill-down ----
if selected:
    row = df[df["team"] == selected].iloc[0]
    st.header(selected)
    cols = st.columns(5)
    cols[0].metric("Actual wins", int(row["W"]), f"{row['diff']:+.1f} vs. expected")
    cols[1].metric("Expected wins", f"{row['exp_W']:.1f}")
    cols[2].metric("Runs scored", int(row["RS"]))
    cols[3].metric("Runs allowed", int(row["RA"]))
    cols[4].metric("Run differential", f"{int(row['run_diff']):+d}")

    batting, pitching = st.tabs(["Batting", "Pitching"])
    with batting:
        if models["batting"] is None:
            st.warning("Batting data is incomplete. See 'Data checks' at the bottom of the page.")
        else:
            cols = st.columns(5)
            for col, stat in zip(cols[:3], ["BA", "OBP", "ISO"]):
                col.metric(stat, f"{row[stat]:.3f}",
                           f"{row[stat] - df[stat].mean():+.3f} vs. league")
            cols[3].metric("Expected runs", f"{row['exp_R']:.0f}")
            cols[4].metric("Actual runs", int(row["RS"]),
                           f"{row['RS'] - row['exp_R']:+.0f} vs. expected")
            st.caption(
                "BA, OBP, and ISO are compared with the league average. Expected runs come from a "
                "linear model of runs scored on BA, OBP, and ISO across all 30 teams "
                f"(R² = {models['batting']['r2']:.2f}; typical error about "
                f"{models['batting']['loo_mae']:.0f} runs for a team the model hasn't seen).")
    with pitching:
        if models["pitching"] is None:
            st.warning("Pitching data is incomplete. See 'Data checks' at the bottom of the page.")
        else:
            cols = st.columns(5)
            for col, stat in zip(cols[:3], ["ERA", "WHIP", "FIP"]):
                col.metric(stat, f"{row[stat]:.2f}",
                           f"{row[stat] - df[stat].mean():+.2f} vs. league",
                           delta_color="inverse")  # lower is better, so below league shows green
            cols[3].metric("Expected runs allowed", f"{row['exp_RA']:.0f}")
            cols[4].metric("Actual runs allowed", int(row["RA"]),
                           f"{row['RA'] - row['exp_RA']:+.0f} vs. expected",
                           delta_color="inverse")
            st.caption(
                "ERA, WHIP, and FIP are compared with the league average (lower is better). "
                "Expected runs allowed come from a linear model of runs allowed on FIP across all "
                f"30 teams (R² = {models['pitching']['r2']:.2f}; typical error about "
                f"{models['pitching']['loo_mae']:.0f} runs for a team the model hasn't seen). "
                "FIP uses only strikeouts, walks, hit batters, and home runs, so a gap between "
                "actual and expected runs allowed points to defense, sequencing, and luck.")
else:
    st.info("Click a team on the chart, or pick one from the dropdown, to see its breakdown.")

# ---- Details ----
with st.expander("Full table"):
    st.dataframe(df.sort_values("diff", ascending=False)
                 [["team", "W", "exp_W", "diff", "RS", "RA", "run_diff"]],
                 hide_index=True)

with st.expander("Data checks"):
    for name, ok, detail in checks:
        st.write(f"{'✅' if ok else '❌'} {name}" + (f" — {detail}" if detail else ""))

# ---- Credits ----
st.divider()
st.caption("Created by Brett Olsen, 2026. Data from the MLB Stats API (statsapi.mlb.com).")
