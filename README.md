# MLB Wins Explorer (working title)

An exploration of **why MLB teams win as many games as they do**, built on public MLB data.

## Goal

Build a navigable dashboard where anyone can pick a team and a season and see:

1. How many games the team actually won
2. How many it "should" have won based on runs scored and runs allowed
3. Which pieces of its offense (and eventually pitching, defense, and luck) explain the gap

The dashboard is the end goal. The scripts in this repo are the groundwork: getting the data, checking it, and testing which stats explain wins.

## Project structure

```
.
├── README.md
├── pythag_2026.py                  # exploratory
├── offense_expected_runs_2026.py   # exploratory
├── run_prevention_2026.py          # exploratory
└── dashboard/
    ├── app.py                      # Streamlit app: home chart, team selector, tabs
    ├── data.py                     # data loading and validation
    └── requirements.txt
```

### Dashboard (`dashboard/`)

A Streamlit app. The home screen is the actual vs. expected wins chart for all 30 teams. Selecting a team shows its record, expected wins, runs scored, runs allowed, and run differential. The Batting and Pitching tabs are placeholders until the models from the exploratory scripts are added. The app also shows the results of its data checks.

### Exploratory scripts (project root)

These are for research. Ideas get tested here first, then moved into the dashboard once they hold up. Each script pulls 2026 data, validates it, and stops if any check fails.

| File | What it does |
|---|---|
| `pythag_2026.py` | Compares each 2026 team's actual wins to Pythagorean expected wins (from runs scored and allowed) |
| `offense_expected_runs_2026.py` | Models each team's expected runs from BA, OBP, and ISO, then compares to actual runs scored |
| `run_prevention_2026.py` | Models runs allowed from ERA + WHIP and from FIP, then compares to actual runs allowed. The ERA + WHIP fit is close to circular by construction, so FIP is the informative model |

**Workflow:** test an idea in an exploratory script, then move the logic into `dashboard/data.py` and surface it in the matching tab.

## Stats used

| Stat | Meaning | Used for |
|---|---|---|
| W, L, G | Wins, losses, games played | Actual record; scaling expected wins to games played |
| RS | Runs scored | Pythagorean expectation; actual runs in the offense model |
| RA | Runs allowed | Pythagorean expectation |
| BA | Batting average | Offense model input |
| OBP | On-base percentage | Offense model input |
| SLG | Slugging percentage | Used to derive ISO |
| ISO | Isolated power (SLG - BA) | Offense model input |

**Derived values**
- **Expected wins** = `RS^1.83 / (RS^1.83 + RA^1.83) x G`
- **Expected runs** = linear regression of runs on BA, OBP, and ISO across the 30 teams
- **Difference** = actual minus expected (positive means the team beat what the numbers predict)

**Data source:** the MLB Stats API (`statsapi.mlb.com`), using the `standings` and `teams/stats` endpoints. It is unofficial and undocumented, so fields can change.

## Guiding beliefs (draft: edit to match your own)

- **Wins are mostly explained by runs scored and runs allowed.** Run differential is the best simple starting point for any team's season.
- **Runs come from getting on base and hitting for power.** OBP and ISO capture those two skills more cleanly than batting average alone.
- **A gap between actual and expected results is a question, not an error.** Sequencing, bullpen usage, close-game results, and plain luck can all push a team away from its expected record, and the dashboard should help people investigate that.
- **Simple, transparent models beat black boxes here.** A user should be able to see how an expected number was calculated and what went into it.
- **Validate before analyzing.** Every dataset gets sanity checks and a cross-check against a second source before any conclusions are drawn.
- **Be honest about limits.** With 30 teams per season and overlapping stats like BA and OBP, individual model coefficients should be treated cautiously.

## Dashboard goals

**Core**
- Select a team and season
- See actual vs. expected wins, with the run scored / run allowed breakdown
- See how the team's BA, OBP, and ISO compare to the league and what that implies for runs
- Click into the gap: which factor explains why the team over- or underperformed

**Later**
- Compare two teams or two seasons side by side
- Plain-language explanations alongside each chart
- Show how much of a result is likely skill versus luck

## Roadmap

- [x] Pythagorean expected wins for 2026
- [x] Offense model (BA, OBP, ISO to expected runs)
- [x] Data validation and cross-source checks
- [x] Run prevention exploration: ERA, WHIP, and FIP vs. runs allowed
- [ ] Add defense to the run prevention model
- [ ] Multi-season data, joined on team ID
- [ ] Luck factors: one-run game record, bullpen performance
- [ ] Park factors
- [x] Dashboard prototype: expected wins home chart and team selector (Streamlit)
- [ ] Dashboard Batting tab (BA, OBP, ISO, expected runs)
- [ ] Dashboard Pitching tab (ERA, WHIP, FIP, expected runs allowed)
- [ ] Publish the dashboard

## Known limitations

- The offense model is fit and evaluated on the same 30 teams. A leave-one-out error is reported to partly address this.
- BA and OBP are highly correlated, so their separate coefficients can be unstable.
- Offense and run prevention are modeled in separate exploratory scripts. They are not yet combined, and neither is in the dashboard yet. Defense and baserunning are not modeled.
- Only the 2026 season is covered.

## Running

**Exploratory scripts** (from the project root):

```
pip install requests pandas numpy matplotlib
python pythag_2026.py
python offense_expected_runs_2026.py
python run_prevention_2026.py
```

Each script prints a validation report, then its results, and saves a chart as a PNG.

**Dashboard:**

```
cd dashboard
pip install -r requirements.txt
streamlit run app.py
```