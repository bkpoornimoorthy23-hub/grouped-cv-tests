"""Worked example on real data: does the verdict on a model comparison depend on the folds and the test?

CY-Bench maize, the 800 randomly chosen regions of the real-data application (numpy seed 2027), all years.
Base model A: country indicators + 12 weather and soil variables + year (without the country indicators under
country-blocked folds, where a held-out country's indicator is never seen in training). Two comparisons:
  satellite: B = A + five satellite indices (NDVI mean, max, 90th percentile; FPAR mean, max)
  label    : B = A + a fake region label (a random constant per region; no information beyond region identity)
Each comparison is run with random, region-blocked and country-blocked folds: five-fold CV repeated twice
(10 paired R² differences) for the paired t, Wilcoxon, sign and corrected t-tests, and five replications of
two-fold CV for the 5x2cv F-test. XGBoost (100 trees, depth 4, learning rate 0.1). From the same ten fits, the
region-level and country-level sign-flip tests (4,999 flips) use the out-of-fold squared errors, averaged over the two
repeats within each region or country; each is valid only when the folds hold out that unit. Output: real_example.csv
"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import WORK
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "summary"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)
cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv"); cb = cb[(cb.crop == "maize") & (cb["yield"] > 0)]
rng = np.random.default_rng(2027)
regs = rng.choice(cb.adm_id.unique(), 800, replace=False); c = cb[cb.adm_id.isin(regs)].reset_index(drop=True)
WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
      "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
SAT = ["ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max"]
XA = pd.get_dummies(c[["country"]], dtype=float).join(c[WS]); y = c["yield"].values; n = len(y)
lab = np.random.default_rng(11).uniform(size=c.adm_id.nunique())
XL = XA.assign(region_label=c.adm_id.map(pd.Series(lab, index=c.adm_id.unique())).values)
XS = XA.join(c[SAT])

def model(): return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=1, verbosity=0)
def r2(yt, p): return 1 - ((yt - p) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
def scores(X, folds): return np.array([r2(y[te], model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])) for tr, te in folds])
def scores_oof(X, folds, per_rep=5):   # fold R² and out-of-fold squared errors, averaged over the repeats
    sc, sq = [], np.zeros((len(folds) // per_rep, n))
    for i, (tr, te) in enumerate(folds):
        p = model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te]); sc.append(r2(y[te], p)); sq[i // per_rep, te] = (y[te] - p) ** 2
    return np.array(sc), sq.mean(0)
def signflip(gain, units, seed, nperm=4999):
    dg = pd.Series(gain).groupby(units).mean().values; obs = dg.mean()
    perm = (np.random.default_rng(seed).choice([-1.0, 1.0], size=(nperm, len(dg))) * dg).mean(1)
    return dg, (1 + (np.abs(perm) >= abs(obs)).sum()) / (nperm + 1)
def folds(scheme, k, seed):
    if scheme == "random": return list(KFold(k, shuffle=True, random_state=seed).split(np.arange(n)))
    g = (c.adm_id if scheme == "region" else c.country).values
    return list(GroupKFold(k, shuffle=True, random_state=seed).split(np.arange(n), groups=g))

rows = []
XA_all, XS_all, XL_all = XA, XS, XL
for scheme in ["random", "region", "country"]:
    keep = [col for col in XA_all.columns if not (scheme == "country" and col.startswith("country_"))]
    XA = XA_all[keep]; XS = XS_all[keep + SAT]; XL = XL_all[keep + ["region_label"]]
    f10 = folds(scheme, 5, 1) + folds(scheme, 5, 2)
    f52 = [folds(scheme, 2, 100 + i) for i in range(5)]
    sA10, eA = scores_oof(XA, f10); sA52 = [scores(XA, f) for f in f52]
    for comp, XB in [("satellite", XS), ("label", XL)]:
        sB10, eB = scores_oof(XB, f10); d = sB10 - sA10
        dr, p_reg = signflip(eA - eB, c.adm_id.values, 5); dc, p_cty = signflip(eA - eB, c.country.values, 6); k = len(d); m = d.mean(); s2 = d.var(ddof=1)
        d52 = np.array([scores(XB, f) - a for f, a in zip(f52, sA52)]); v = ((d52 - d52.mean(1, keepdims=True)) ** 2).sum(1)
        try: pw = stats.wilcoxon(d).pvalue
        except ValueError: pw = 1.0
        npos = int((d > 0).sum()); nz = int((d != 0).sum())
        rows.append(dict(scheme=scheme, comparison=comp, r2_A=sA10.mean(), r2_B=sB10.mean(), mean_gain=m, sd_gain=np.sqrt(s2), positive_folds=npos,
                         p_naive_t=2 * stats.t.sf(abs(m / np.sqrt(s2 / k)), k - 1), p_wilcoxon=pw, p_sign=stats.binomtest(npos, nz).pvalue if nz else 1.0,
                         p_corrected_t=2 * stats.t.sf(abs(m / np.sqrt((1 / k + 0.25) * s2)), k - 1),
                         p_f52=stats.f.sf((d52 ** 2).sum() / (2 * v.sum()), 10, 5), mean_gain_52=d52.mean(),
                         n_regions=len(dr), mean_region_gain=dr.mean(), pos_regions=int((dr > 0).sum()), p_region=p_reg,
                         n_countries=len(dc), mean_country_gain=dc.mean(), pos_countries=int((dc > 0).sum()), p_country=p_cty))
        print(rows[-1]["scheme"], comp, round(m, 4), flush=True)
pd.DataFrame(rows).to_csv("real_example.csv", index=False)
print("records", n, "regions", c.adm_id.nunique(), "countries", c.country.nunique())
