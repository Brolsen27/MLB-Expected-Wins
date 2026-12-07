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
        marker=dict(size=np.where(is_sel, 16, 9).tolist(),
                    color=np.where(is_sel, "crimson", "steelblue").tolist()),
        customdata=df[["team", "RS", "RA", "diff"]].to_numpy(),
        hovertemplate=("<b>%{customdata[0]}</b><br>Actual wins: %{y}<br>"
                       "Expected wins: %{x}<br>Difference: %{customdata[3]:+.1f}<br>"
                       "RS: %{customdata[1]} | RA: %{customdata[2]}<extra></extra>"),
        showlegend=False))
    fig.update_layout(
        height=650, margin=dict(t=30, b=10),
        xaxis=dict(title="Expected wins (Pythagorean)", range=[lo, hi]),
        yaxis=dict(title="Actual wins", range=[lo, hi], scaleanchor="x"))
    return fig


# ---- Load ----
try:
    df, checks = get_data(SEASON)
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

choice = st.selectbox("Select a team", ["All teams"] + sorted(df["team"]))
selected = None if choice == "All teams" else choice

st.plotly_chart(build_chart(df, selected))
st.caption("Teams above the dashed line won more games than their run differential suggests; "
           "teams below it won fewer.")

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
        st.info("Coming soon: BA, OBP, ISO, and expected runs scored vs. actual.")
    with pitching:
        st.info("Coming soon: ERA, WHIP, FIP, and expected runs allowed vs. actual.")
else:
    st.info("Select a team above to see its breakdown.")

# ---- Details ----
with st.expander("Full table"):
    st.dataframe(df.sort_values("diff", ascending=False)
                 [["team", "W", "exp_W", "diff", "RS", "RA", "run_diff"]],
                 hide_index=True)

with st.expander("Data checks"):
    for name, ok, detail in checks:
        st.write(f"{'✅' if ok else '❌'} {name}" + (f" — {detail}" if detail else ""))
