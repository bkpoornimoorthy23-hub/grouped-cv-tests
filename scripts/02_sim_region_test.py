"""Pilot of the proposed region-level test for comparing two crop-yield models under region-blocked CV.

For each replicate (CY-Bench maize, 400 random regions, up to 3,000 region-years):
  - 5-fold region-blocked CV repeated twice; both models (A, B) are fitted on identical folds.
  - Existing fold-level tests on the 10 paired fold R² differences: naive paired t, sign test, corrected resampled t.
  - Proposed region-level tests on d_g = mean over region g's records of (squared error of A - squared error of B),
    averaged over the 2 repeats (each region is always predicted by a model that never saw it):
        perm  : sign-flip permutation test of mean(d_g) = 0 (4,999 flips, two-sided)
        gt    : one-sample t-test of d_g
        gwil  : Wilcoxon signed-rank test of d_g
Cells: null (base+noise1 vs base+noise2), power (planted effect BETA * sd(yield) * x), label (region code, no transferable info),
hardnull (A gets x1, B gets x2, yield += BETA * sd(yield) * (x1 + x2)), spatial (B gets a predictor constant within each region).
Usage: python scripts/02_sim_region_test.py CELL REPS [BETA]   -> appends to gsim_<cell>[_<beta>].csv, resumable.
The environment variable VARIANT runs the same comparison in a sensitivity setting (default: base, the setting above):
  reg100, reg1000 (100 or 1,000 regions), k10 (10-fold CV), rf (Random Forest), wheat, country (folds hold out whole
  countries; no country indicators; a country-level sign-flip test is added). Output: gsim_<variant>_<cell>[_<beta>].csv.
  Further variants: reg2000 (2,000 regions, 3,000 records); dense1000, dense2000, dense4000 (1,000, 2,000 or 4,000 regions
  with 7.5 records per region, as at the baseline); k10r10 (10-fold CV repeated 10 times, the usual design of the
  corrected repeated k-fold test); r10 and dense4000r10 (400 or 4,000 dense regions, five-fold CV repeated 10 times,
  adding the repeat-augmented unit-level test described in run()). Cell proxy: B gets a noisy copy of an input both models already have (correlation 0.9).
"""
import os, sys, time, zlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import DATA, WORK
OUTDIR = os.path.join(HERE, "..", "outputs", "gsim"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)
from scipy import stats
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor

CELL = sys.argv[1]; REPS = int(sys.argv[2]); BETA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
VAR = os.environ.get("VARIANT", "base")
OUT = "gsim_" + ("" if VAR == "base" else VAR + "_") + CELL + (f"_{BETA:g}" if len(sys.argv) > 3 else "") + ".csv"
NPERM = 4999; K = 10 if VAR in ("k10", "k10r10") else 5; R = 10 if VAR in ("k10r10", "r10", "dense4000r10") else 2
NREG = {"reg100": 100, "reg1000": 1000, "reg2000": 2000, "dense1000": 1000, "dense2000": 2000, "dense4000": 4000, "dense4000r10": 4000}.get(VAR, 400)
N = int(7.5 * NREG) if VAR.startswith("dense") else 3000

cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv")
cb = cb[(cb.crop == ("wheat" if VAR == "wheat" else "maize")) & (cb["yield"] > 0)].reset_index(drop=True)
WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
      "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
REGS = cb.adm_id.unique()

def model():
    if VAR == "rf": return RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=3, max_features=0.5, n_jobs=1, random_state=0)
    return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=1, verbosity=0)
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

def signflip(dg, rng):
    obs = dg.mean(); perm = (rng.choice([-1.0, 1.0], size=(NPERM, len(dg))) * dg).mean(1)
    return (1 + (np.abs(perm) >= abs(obs)).sum()) / (NPERM + 1)

def run(XA, XB, y, g, seed, units, groups=None):
    fold_d, sqA, sqB = [], np.zeros((R, len(y))), np.zeros((R, len(y)))
    for k, rs in enumerate(seed + 7919 * j for j in range(R)):
        for tr, te in GroupKFold(n_splits=K, shuffle=True, random_state=rs).split(XA, groups=g):
            pa = model().fit(XA.iloc[tr], y[tr]).predict(XA.iloc[te]); pb = model().fit(XB.iloc[tr], y[tr]).predict(XB.iloc[te])
            fold_d.append(r2(y[te], pb) - r2(y[te], pa)); sqA[k, te] = (y[te] - pa) ** 2; sqB[k, te] = (y[te] - pb) ** 2
    d = np.array(fold_d); k = len(d); m = d.mean(); s2 = d.var(ddof=1)
    out = dict(mean_diff=m, sd_diff=np.sqrt(s2), n_diff=k,
               p_naive_t=2 * stats.t.sf(abs(m / np.sqrt(s2 / k)), k - 1),
               p_corrected_t=2 * stats.t.sf(abs(m / np.sqrt((1 / k + 1 / (K - 1)) * s2)), k - 1),
               p_sign=stats.binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue if (d != 0).any() else 1.0)
    dg = pd.Series((sqA - sqB).mean(0)).groupby(units).mean().values      # region-level gains of B over A
    rng = np.random.default_rng(seed + 99)
    out.update(n_regions=len(dg), mean_region_gain=dg.mean(), p_perm=signflip(dg, rng),
               p_gt=stats.ttest_1samp(dg, 0).pvalue,
               p_gwil=stats.wilcoxon(dg).pvalue if (dg != 0).any() else 1.0)
    if R >= 3:   # repeat-augmented unit-level test: variance of the mean gain = between-unit part + between-repeat part
        dgr = np.array([pd.Series(sqA[j] - sqB[j]).groupby(units).mean().values for j in range(R)])   # repeats x units
        Dr = dgr.mean(1); G = dgr.shape[1]
        v_data = dgr.mean(0).var(ddof=1) / G; v_part = Dr.var(ddof=1) / R; v = v_data + v_part
        df = v ** 2 / (v_data ** 2 / (G - 1) + v_part ** 2 / (R - 1))
        out.update(v_data=v_data, v_part=v_part, df_aug=df, p_aug=2 * stats.t.sf(abs(Dr.mean() / np.sqrt(v)), df))
    if groups is not None:   # gains of the held-out groups themselves (countries), as a coarser unit
        dc = pd.Series((sqA - sqB).mean(0)).groupby(groups).mean().values
        out.update(n_groups=len(dc), mean_group_gain=dc.mean(), p_perm_group=signflip(dc, np.random.default_rng(seed + 199)))
    return out

done = set(pd.read_csv(OUT).rep) if os.path.exists(OUT) else set()
t0 = time.time(); nd = 0
for rep in range(REPS):
    if rep in done: continue
    key = f"g|{CELL}|{BETA:g}|{rep}" if VAR == "base" else f"g|{VAR}|{CELL}|{BETA:g}|{rep}"
    rng = np.random.default_rng(zlib.crc32(key.encode()))  # deterministic seed per setting, cell and replicate
    regs = rng.choice(REGS, NREG, replace=False); c = cb[cb.adm_id.isin(regs)]
    c = c.sample(min(N, len(c)), random_state=rep).reset_index(drop=True); n = len(c)
    X = (c[WS].astype(float) if VAR == "country" else pd.get_dummies(c[["country"]]).astype(float).join(c[WS])); y = c["yield"].values.copy()
    g = (c.country if VAR == "country" else c.adm_id).values
    if CELL == "null":
        XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=rng.normal(size=n))
    elif CELL == "power":
        x = rng.normal(size=n); y = y + BETA * y.std() * x; XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=x)
    elif CELL == "label":
        code = pd.Series(rng.uniform(size=len(regs)), index=regs); XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=c.adm_id.map(code).values)
    elif CELL == "hardnull":   # two different real predictors of equal effect: models differ, expected skill equal
        x1, x2 = rng.normal(size=n), rng.normal(size=n); y = y + BETA * y.std() * (x1 + x2); XA, XB = X.assign(v=x1), X.assign(v=x2)
    elif CELL == "proxy":      # B adds a redundant copy of an existing input: no new information, but a different model
        z = (c["tavg_mean"] - c["tavg_mean"].mean()) / c["tavg_mean"].std()
        XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=0.9 * z.values + np.sqrt(1 - 0.81) * rng.normal(size=n))
    elif CELL == "spatial":    # a real predictor that is constant within each region
        xr = pd.Series(rng.normal(size=len(regs)), index=regs); x = c.adm_id.map(xr).values; y = y + BETA * y.std() * x
        XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=x)
    r = run(XA, XB, y, g, rep, c.adm_id.values, c.country.values if VAR == "country" else None)
    pd.DataFrame([dict(rep=rep, variant=VAR, cell=CELL, beta=BETA, **r)]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    nd += 1
    if nd % 10 == 0: print(f"{OUT}: {len(done)+nd} reps, {time.time()-t0:.0f} s", flush=True)
print(f"{OUT}: finished, {time.time()-t0:.0f} s", flush=True)
