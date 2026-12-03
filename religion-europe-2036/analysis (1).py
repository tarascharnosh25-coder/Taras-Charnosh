"""
Religion in the Netherlands, 2036: believing, belonging, practice
Data: EVS Trend File 1981-2017 (GESIS ZA7503 v3.0.0), Netherlands = ISO 528, 5 waves.

Run:  python analysis.py  path/to/ZA7503_v3-0-0.sav
Outputs go to ./results (tables as CSV, charts as PNG).
The raw data is NOT included in the repository (GESIS terms); download it from GESIS.
"""
import sys, os, glob, subprocess, warnings
try:
    import pyreadstat
except ImportError:                      # e.g. Google Colab: install what is missing
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyreadstat", "statsmodels"])
    import pyreadstat
import numpy as np, pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(2036)
# data file: path given on the command line, otherwise the first ZA7503*.sav found nearby
_arg = [a for a in sys.argv[1:] if a.lower().endswith(".sav")]
_found = glob.glob("ZA7503*.sav") + glob.glob("/content/ZA7503*.sav") + glob.glob("/content/**/ZA7503*.sav", recursive=True)
SAV = _arg[0] if _arg else (_found[0] if _found else "ZA7503_v3-0-0.sav")
if not os.path.exists(SAV):
    raise SystemExit("Data file not found. Upload ZA7503_v3-0-0.sav to the same folder as this script.")
COUNTRY, OUT, N_BOOT = 528, "results", 300
os.makedirs(OUT, exist_ok=True)

DIMS = {
    "believing": "Believes in God (F050 = yes)",
    "belonging": "Belongs to a religious denomination (F024 = yes)",
    "practice":  "Attends religious services at least monthly (F028 = 1-3)",
}

# ---------------------------------------------------------------- 1. data
cols = ["S002EVS", "S003", "S020", "S017", "X002", "X003", "F050", "F024", "F028"]
raw, _ = pyreadstat.read_sav(SAV, usecols=cols, encoding="latin1", apply_value_formats=False)
d = raw[raw.S003 == COUNTRY].copy()
for c in ["X002", "X003", "F050", "F024", "F028"]:
    d.loc[d[c] < 0, c] = np.nan          # EVS missing codes are negative
d = d.rename(columns={"S002EVS": "wave", "S020": "year", "S017": "w", "X002": "birth", "X003": "age"})
d["believing"] = np.where(d.F050.isna(), np.nan, (d.F050 == 1).astype(float))
d["belonging"] = np.where(d.F024.isna(), np.nan, (d.F024 == 1).astype(float))
d["practice"]  = np.where(d.F028.isna(), np.nan, d.F028.isin([1, 2, 3]).astype(float))
d = d[(d.age >= 18) & d.birth.notna() & (d.w > 0)].copy()
d["year"] = d.year.astype(int)
YEARS = [int(y) for y in sorted(d.year.unique())]          # [1981, 1990, 1999, 2008, 2017]
bins = [-np.inf, 1929, 1939, 1949, 1959, 1969, 1979, 1989, np.inf]
labs = ["<=1929", "1930s", "1940s", "1950s", "1960s", "1970s", "1980s", "1990s"]
d["cohort"] = pd.cut(d.birth, bins=bins, labels=labs)
print("Netherlands, adults with known birth year:", len(d), "| waves:", YEARS)

def wmean(g, dim):
    g = g[g[dim].notna()]
    return np.average(g[dim], weights=g.w) * 100 if len(g) else np.nan

# ---------------------------------------------------------------- 2. descriptive tables
rows = []
for dim in DIMS:
    for y in YEARS:
        g = d[d.year == y]
        rows.append(dict(dimension=dim, year=y, pct=wmean(g, dim), n=int(g[dim].notna().sum())))
by_wave = pd.DataFrame(rows)
by_wave.to_csv(f"{OUT}/table1_by_wave.csv", index=False)

rows = []
for dim in DIMS:
    for y in YEARS:
        for c in labs:
            g = d[(d.year == y) & (d.cohort == c)]
            n = int(g[dim].notna().sum())
            rows.append(dict(dimension=dim, year=y, cohort=c, n=n, pct=wmean(g, dim) if n >= 30 else np.nan))
by_cohort = pd.DataFrame(rows)
by_cohort.to_csv(f"{OUT}/table2_by_cohort_wave.csv", index=False)

# ---------------------------------------------------------------- 3. the forecasting system
def fit(train, dim):
    t = train[train[dim].notna()]
    X = sm.add_constant(pd.DataFrame({"b": (t.birth - 1950) / 10, "t": (t.year - 2000) / 10}))
    return sm.GLM(t[dim].astype(float), X, family=sm.families.Binomial(), freq_weights=t.w).fit().params.values

def predict(params, ages, w, target_year, period_year):
    """Share in `target_year`, assuming the age structure `ages` (weights w);
    `period_year` is the period term: = target_year (period trend continues)
    or = last observed year (period effect frozen, only cohort replacement)."""
    birth = target_year - ages
    z = params[0] + params[1] * (birth - 1950) / 10 + params[2] * (period_year - 2000) / 10
    return np.average(1 / (1 + np.exp(-z)), weights=w) * 100

def project(train, dim, target_year):
    last = train.year.max()
    ref = train[(train.year == last)]
    ages, w = ref.age.values, ref.w.values
    # age distribution of the last training wave is used for the target year
    p = fit(train, dim)
    a, b = predict(p, ages, w, target_year, target_year), predict(p, ages, w, target_year, last)
    boots = []
    for _ in range(N_BOOT):
        s = train.iloc[RNG.integers(0, len(train), len(train))]
        pb = fit(s, dim)
        boots += [predict(pb, ages, w, target_year, target_year), predict(pb, ages, w, target_year, last)]
    lo, hi = np.percentile(boots, [5, 95])
    return dict(central=(a + b) / 2, scen_trend=a, scen_cohort_only=b, lo=lo, hi=hi)

# ---------------------------------------------------------------- 4. back-casts (self-test)
bc = []
for train_to, target in [(1999, 2008), (1999, 2017), (2008, 2017)]:
    tr = d[d.year <= train_to]
    for dim in DIMS:
        r = project(tr, dim, target)
        actual = wmean(d[d.year == target], dim)
        naive = wmean(d[d.year == train_to], dim)
        bc.append(dict(dimension=dim, trained_through=train_to, predicted_year=target,
                       horizon_years=target - train_to, actual=actual, predicted=r["central"],
                       range_lo=r["lo"], range_hi=r["hi"],
                       inside_range=bool(r["lo"] <= actual <= r["hi"]),
                       abs_error_pp=abs(r["central"] - actual),
                       naive_no_change_error_pp=abs(naive - actual)))
bc = pd.DataFrame(bc)
bc.round(1).to_csv(f"{OUT}/table3_backcast.csv", index=False)
print("\nBACK-CAST\n", bc.round(1).to_string(index=False))

# 5. forecast to 2036. Range = wider of (a) 90% bootstrap interval, (b) central +/- mean back-cast error,
#    because back-casts show the model can be off by more than sampling noise alone.
fc = []
for dim in DIMS:
    r = project(d, dim, 2036)
    mae = bc[bc.dimension == dim].abs_error_pp.mean()      # typical back-cast miss, in pp
    fc.append(dict(dimension=dim, last_observed_2017=wmean(d[d.year == 2017], dim),
                   forecast_2036=r["central"],
                   range_lo=min(r["lo"], r["central"] - mae), range_hi=max(r["hi"], r["central"] + mae),
                   boot_lo=r["lo"], boot_hi=r["hi"], backcast_mae_pp=mae,
                   scenario_trend_continues=r["scen_trend"], scenario_cohort_replacement_only=r["scen_cohort_only"]))
fc = pd.DataFrame(fc)
fc.round(1).to_csv(f"{OUT}/table4_forecast_2036.csv", index=False)
print("\nFORECAST 2036\n", fc.round(1).to_string(index=False))

# ---------------------------------------------------------------- 6. charts
titles = {"believing": "Believing", "belonging": "Belonging", "practice": "Practice"}
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for i, dim in enumerate(DIMS):
    g = by_wave[by_wave.dimension == dim]
    ax[i].plot(g.year, g.pct, "o-", color="#1f4e79")
    ax[i].set_title(titles[dim]); ax[i].set_xlabel("Survey year"); ax[i].grid(alpha=.3)
ax[0].set_ylabel("% of adults"); fig.suptitle("Netherlands, EVS 1981-2017: all adults"); fig.tight_layout()
fig.savefig(f"{OUT}/fig1_by_wave.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
cmap = plt.get_cmap("viridis", len(labs))
for i, dim in enumerate(DIMS):
    for k, c in enumerate(labs):
        g = by_cohort[(by_cohort.dimension == dim) & (by_cohort.cohort == c)].dropna(subset=["pct"])
        ax[i].plot(g.year, g.pct, "o-", ms=3, color=cmap(k), label=c)
    ax[i].set_title(titles[dim]); ax[i].set_xlabel("Survey year"); ax[i].grid(alpha=.3)
ax[0].set_ylabel("% of cohort (n >= 30)"); ax[2].legend(title="Born", fontsize=8)
fig.suptitle("By birth cohort and wave"); fig.tight_layout()
fig.savefig(f"{OUT}/fig2_by_cohort.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for i, dim in enumerate(DIMS):
    g = by_wave[by_wave.dimension == dim]; f = fc[fc.dimension == dim].iloc[0]
    ax[i].plot(g.year, g.pct, "o-", color="#1f4e79", label="Observed")
    ax[i].errorbar([2036], [f.forecast_2036], yerr=[[f.forecast_2036 - f.range_lo], [f.range_hi - f.forecast_2036]],
                   fmt="s", color="#c0392b", capsize=6, label="Forecast 2036 (range)")
    ax[i].plot([2017, 2036], [g.pct.iloc[-1], f.forecast_2036], "--", color="#c0392b", alpha=.5)
    ax[i].set_title(titles[dim]); ax[i].set_xlabel("Year"); ax[i].grid(alpha=.3)
ax[0].set_ylabel("% of adults"); ax[0].legend(fontsize=8); fig.tight_layout()
fig.savefig(f"{OUT}/fig3_forecast_2036.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for i, dim in enumerate(DIMS):
    g = by_wave[by_wave.dimension == dim]
    ax[i].plot(g.year, g.pct, "o-", color="#1f4e79", label="Observed")
    for (tt, ty), col in zip([(1999, 2008), (1999, 2017), (2008, 2017)], ["#e67e22", "#8e44ad", "#16a085"]):
        r = bc[(bc.dimension == dim) & (bc.trained_through == tt) & (bc.predicted_year == ty)].iloc[0]
        ax[i].errorbar([ty + (0.6 if tt == 2008 else 0)], [r.predicted],
                       yerr=[[r.predicted - r.range_lo], [r.range_hi - r.predicted]],
                       fmt="s", color=col, capsize=5, label=f"trained to {tt} -> {ty}")
    ax[i].set_title(titles[dim]); ax[i].set_xlabel("Year"); ax[i].grid(alpha=.3)
ax[0].set_ylabel("% of adults"); ax[0].legend(fontsize=7); fig.suptitle("Back-casts: model 'predicts' waves it has not seen")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_backcast.png", dpi=150); plt.close(fig)
print("\nDone. Files in", OUT)
