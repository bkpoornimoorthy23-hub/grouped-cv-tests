"""Summary tables and figures for the paper (Tables 1-3, Figures 1-3; Supplementary Tables S1-S4).

Reads the replicates written by scripts 01-04 from outputs/{sim,gsim,sens,summary} (or the folder in OUT_ROOT) and writes
sim_summary.csv (Table 1), gsim_summary.csv (Table 3), sens_summary.csv (Table 2) and Figures 1-3 into outputs/summary.
Rates carry Wilson 95% intervals (alpha = 0.05 throughout).
"""
import glob, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from statsmodels.stats.proportion import proportion_confint
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from figstyle import apply_figure_style, panel_letter, set_frame

D0 = os.path.abspath(os.environ.get("OUT_ROOT", os.path.join(HERE, "..", "outputs"))); os.chdir(D0); os.makedirs("summary", exist_ok=True)
def wilson(k, n): return proportion_confint(k, n, method="wilson")

# ---------------- Table 1: fold-level tests
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("sim/sim_*.csv"))], ignore_index=True)
TESTS = {"p_naive_t": "Paired t (naive)", "p_wilcoxon": "Wilcoxon", "p_sign": "Sign test",
         "p_corrected_t": "Corrected t", "p_f52": "5×2cv F-test"}
rows = []
for (cell, sch, beta), g in D.groupby(["cell", "scheme", "beta"]):
    null = cell.endswith(("null", "null_b", "null_r")) or cell == "C_label"
    for t, lab in TESTS.items():
        if t not in g or g[t].isna().all(): continue
        gg = g.dropna(subset=[t])
        if cell == "C_label":
            k = int(((gg[t] < 0.05) & (gg.mean_diff > 0)).sum()); what = "says label helps"
        elif null:
            k = int((gg[t] < 0.05).sum()); what = "false alarm (two-sided)"
        else:
            md = gg.mean_diff_52 if t == "p_f52" else gg.mean_diff
            k = int(((gg[t] < 0.05) & (md > 0)).sum()); what = "detects real gain"
        lo, hi = wilson(k, len(gg))
        rows.append(dict(cell=cell, scheme=sch, beta=beta, test=lab, n=len(gg), rate=k / len(gg), lo=lo, hi=hi,
                         outcome=what, mean_gain=g.mean_diff.mean()))
S = pd.DataFrame(rows); S.to_csv("summary/sim_summary.csv", index=False)

# ---------------- Table 2: region-level vs fold-level tests
G = pd.concat([pd.read_csv(f, keep_default_na=False) for f in sorted(glob.glob("gsim/gsim_*.csv"))], ignore_index=True)
G["variant"] = G["variant"].replace("", np.nan).fillna("base") if "variant" in G else "base"
for col in ["beta", "mean_diff", "p_naive_t", "p_sign", "p_corrected_t", "p_perm", "p_gt", "p_gwil", "mean_region_gain", "sd_diff", "n_diff", "p_perm_group", "mean_group_gain", "p_aug", "v_data", "v_part", "df_aug"]:
    if col in G: G[col] = pd.to_numeric(G[col], errors="coerce")
GT = [("p_naive_t", "Fold paired t", "mean_diff"), ("p_sign", "Fold sign test", "mean_diff"),
      ("p_corrected_t", "Fold corrected t", "mean_diff"), ("p_perm", "NEW region sign-flip", "mean_region_gain"),
      ("p_gt", "NEW region t", "mean_region_gain"), ("p_gwil", "NEW region Wilcoxon", "mean_region_gain"),
      ("p_perm_group", "NEW country sign-flip", "mean_group_gain"), ("p_aug", "NEW repeat-augmented", "mean_region_gain")]
rows = []
for (var, cell, beta), g in G.groupby(["variant", "cell", "beta"]):
    for t, lab, d in GT:
        if t not in g or g[t].isna().all(): continue
        if cell in ("null", "hardnull", "proxy"): k = int((g[t] < 0.05).sum()); what = "false alarm"
        else: k = int(((g[t] < 0.05) & (g[d] > 0)).sum()); what = "says B better"
        lo, hi = wilson(k, len(g))
        rows.append(dict(variant=var, cell=cell, beta=beta, test=lab, outcome=what, n=len(g), rate=round(k / len(g), 3), lo=round(lo, 3), hi=round(hi, 3)))
pd.DataFrame(rows).to_csv("summary/gsim_summary.csv", index=False)
# region-level sign-flip test at lower significance levels (Section 5.3)
ra = []
for (var, cell, beta), g in G.groupby(["variant", "cell", "beta"]):
    for al in (0.05, 0.04, 0.03, 0.025):
        k = int(((g.p_perm < al) if cell in ("null", "hardnull", "proxy") else ((g.p_perm < al) & (g.mean_region_gain > 0))).sum())
        row = dict(variant=var, cell=cell, beta=beta, alpha=al, n=len(g), rate=k / len(g))
        if "p_aug" in g and g.p_aug.notna().all():
            row["rate_aug"] = int(((g.p_aug < al) if cell in ("null", "hardnull", "proxy") else ((g.p_aug < al) & (g.mean_region_gain > 0))).sum()) / len(g)
        ra.append(row)
pd.DataFrame(ra).to_csv("summary/region_test_alpha.csv", index=False)

# ---------------- Figure 2: calibration of fold-level tests
TL = ["Paired t (naive)", "Wilcoxon", "Sign test", "Corrected t", "5×2cv F-test"]
COL = {"Paired t (naive)": "#C44E52", "Wilcoxon": "#DD8452", "Sign test": "#8C8C8C", "Corrected t": "#1F4E89", "5×2cv F-test": "#55A868"}
MK = {"Paired t (naive)": "o", "Wilcoxon": "s", "Sign test": "^", "Corrected t": "D", "5×2cv F-test": "v"}
apply_figure_style(sizes=(9, 8, 7))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]; cells = [("K_null", "Farm records\nrandom"), ("C_null_r", "CY-Bench\nrandom"), ("C_null_b", "CY-Bench\nblocked")]
for j, t in enumerate(TL):
    for i, (c, _) in enumerate(cells):
        r = S[(S.cell == c) & (S.test == t)]
        if len(r) == 0: continue
        r = r.iloc[0]; x = i + (j - 2) * 0.14
        ax.errorbar(x, 100 * r.rate, yerr=[[max(0, 100 * (r.rate - r.lo))], [max(0, 100 * (r.hi - r.rate))]], fmt=MK[t], color=COL[t], ms=4, lw=0.8, capsize=0, label=t if i == 0 else None)
ax.axhline(5, color="#555555", lw=0.7, ls="--")
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in cells]); ax.set_ylabel("False alarms (%)"); ax.set_title("No real effect")
ax.set_ylim(bottom=-0.5); ax.margins(x=0.08)
for ax, cell, lab, xl in [(axs[1], "K_power", "Farm records, random folds", "Planted effect (β, log yield)"),
                          (axs[2], "C_power_b", "CY-Bench, region-blocked", "Planted effect (β × SD of yield)")]:
    for t in TL:
        r = S[(S.cell == cell) & (S.test == t)].sort_values("beta")
        if len(r) == 0: continue
        ax.errorbar(r.beta, 100 * r.rate, yerr=[np.clip(100 * (r.rate - r.lo), 0, None), np.clip(100 * (r.hi - r.rate), 0, None)], fmt="-" + MK[t], color=COL[t], ms=4, lw=1, capsize=0)
    ax.set_ylim(-3, 103); ax.set_xlabel(xl); ax.set_title(lab); ax.margins(x=0.08)
    ax.set_xticks(sorted(S[S.cell == cell].beta.unique()))
axs[1].set_ylabel("Real gains detected (%)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.2)
for a, l in zip(axs, "abc"): panel_letter(a, l, dx=-0.22 if l == "a" else -0.2)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("summary/Figure_2_calibration.png"); plt.close(fig)


# ---------------- Table 2: sensitivity of the fold-level tests
def W(k, n): lo, hi = proportion_confint(k, n, method="wilson"); return lo, hi
# ---- calibration sensitivity
if glob.glob("sens/sens_*.csv"):
    Z = pd.concat([pd.read_csv(f, keep_default_na=False) for f in glob.glob("sens/sens_*.csv")], ignore_index=True); rows = []
    T = {"p_naive_t": "Paired t", "p_wilcoxon": "Wilcoxon", "p_sign": "Sign", "p_corrected_t": "Corrected t", "p_f52": "5x2cv F"}
    for (v, cell), g in Z.groupby(["variant", "cell"]):
        for t, lab in T.items():
            md = g.mean_diff_52 if t == "p_f52" else g.mean_diff
            k = int(((g[t] < 0.05) if cell in ("null", "hardnull", "proxy") else ((g[t] < 0.05) & (md > 0))).sum()); lo, hi = W(k, len(g))
            rows.append(dict(variant=v, cell={"null": "no_effect"}.get(cell, cell), test=lab, n=len(g), rate=k / len(g), lo=lo, hi=hi, mean_gain=g.mean_diff.mean()))
        if cell in ("null", "hardnull", "proxy"):   # true vs estimated variance of the mean fold difference
            k_ = g.n_diff.iloc[0]; K = k_ // 2; ratio = 1 / (K - 1); vc = "var_check" if cell == "null" else "var_check_hardnull"
            tn = g.mean_diff.var(ddof=1) / (g.sd_diff ** 2 / k_).mean()
            rows.append(dict(variant=v, cell=vc, test="true/naive", n=len(g), rate=tn))
            rows.append(dict(variant=v, cell=vc, test="true/corrected", n=len(g), rate=g.mean_diff.var(ddof=1) / (g.sd_diff ** 2 * (1 / k_ + ratio)).mean()))
            # implied correlation of the fold differences: true/naive = 1 + k rho / (1 - rho)
            q = (tn - 1) / k_; rows.append(dict(variant=v, cell=vc, test="implied rho", n=len(g), rate=q / (1 + q)))
    pd.DataFrame(rows).to_csv("summary/sens_summary.csv", index=False)

# ---------------- Figures 1 and 3
TESTS = [("Paired t", "Paired t (naive)", "#C44E52", "o"), ("Wilcoxon", "Wilcoxon", "#DD8452", "s"), ("Sign", "Sign test", "#8C8C8C", "^"),
         ("Corrected t", "Corrected t", "#1F4E89", "D"), ("5x2cv F", "5×2cv F-test", "#55A868", "v")]

def make_fig1(path="Figure_1_design.png"):
    apply_figure_style(sizes=(9, 8, 7))
    fig, ax = plt.subplots(figsize=(7.2, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")
    cols = ["#4C72B0", "#55A868", "#DD8452", "#8172B3"]
    def grid(x0, y0, title, assign, note):
        ax.text(x0 + 13, y0 + 20.5, title, ha="center", va="bottom", fontsize=8, fontweight="bold")
        for ci in range(2):           # two countries
            for ri in range(3):       # three regions per country
                for yi in range(4):   # four years per region
                    f = assign(ci, ri, yi)
                    ax.add_patch(Rectangle((x0 + ci * 13.5 + ri * 4.2, y0 + yi * 4.6), 3.6, 4.0, fc="#D62728" if f == 0 else "#DDDDDD", ec="white", lw=0.6))
        ax.text(x0 + 6.3, y0 - 1.2, "country 1", ha="center", va="top", fontsize=7, color="#444444")
        ax.text(x0 + 19.8, y0 - 1.2, "country 2", ha="center", va="top", fontsize=7, color="#444444")
        ax.text(x0 + 13, y0 - 5.2, note, ha="center", va="top", fontsize=7, color="#444444", linespacing=1.2)
    rnd = np.random.default_rng(3).integers(0, 4, size=(2, 3, 4)); rnd[0, 0, 1] = 0; rnd[1, 2, 2] = 0
    grid(2, 34, "Random folds", lambda ci, ri, yi: rnd[ci, ri, yi], "test records share regions\nwith training records")
    grid(36, 34, "Region-blocked folds", lambda ci, ri, yi: 0 if (ci, ri) in [(0, 1), (1, 0)] else 1, "whole regions held out;\nneighbours stay in training")
    grid(70, 34, "Country-blocked folds", lambda ci, ri, yi: 0 if ci == 0 else 1, "whole countries held out")
    ax.text(1, 58, "Each square is one region-year; columns are regions, rows are years; red = held out in one fold", fontsize=7, color="#444444", va="bottom")
    def box(x, y, w, h, head, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec="#333333", lw=0.7))
        ax.text(x + w / 2, y + h - 0.6, head, ha="center", va="top", fontsize=7, fontweight="bold")
        ax.text(x + w / 2, y + 0.8, txt, ha="center", va="bottom", fontsize=7, linespacing=1.25)
    box(0.5, 0.6, 31, 17, "Situations (model B vs A)", "no effect / hard null: A and B equally\ngood; real effect: B gets a planted\npredictor (record- or region-level);\nregion label: B gets a random code", "#EEEEEE")
    box(34.5, 0.6, 31, 17, "Tests", "fold level: paired t, Wilcoxon,\nsign, corrected t and 5×2cv F;\nunit level: sign-flip and\nrepeat-augmented tests", "#DCE9F5")
    box(68.5, 0.6, 31, 17, "Reported", "false alarms, power, size-adjusted\npower and true vs estimated\nvariance, across settings and\nin a real-data example", "#E3F1E0")
    for x0 in (31.7, 65.7): ax.annotate("", xy=(x0 + 2.6, 9.1), xytext=(x0, 9.1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#444444"))
    fig.savefig(os.path.join("summary", path)); return fig

def sens_tables():
    T1 = pd.read_csv("summary/sim_summary.csv", keep_default_na=False)
    VR = pd.read_csv("summary/variance_check.csv").set_index("cell")
    S = pd.read_csv("summary/sens_summary.csv")
    SET = [("base", "Baseline (400 regions)"), ("reg100", "100 regions"), ("reg1000", "1,000 regions"), ("k10", "10-fold CV"),
           ("rf", "Random Forest"), ("wheat", "Wheat"), ("country", "Country-blocked"), ("hard", "Hard null"), ("spatial", "Region-level effect")]
    have = lambda v: (S.variant == v).any() if v not in ("hard", "spatial") else ((S.variant == "base") & (S.cell == {"hard": "hardnull", "spatial": "spatial"}[v])).any()
    SET = [s for s in SET if s[0] == "base" or have(s[0])]
    rows = []
    for v, nm in SET:
        for lab, t1lab, col, mk in TESTS:
            if v == "base":
                g0 = T1[(T1.cell == "C_null_b") & (T1.test == t1lab)].iloc[0]; g1 = T1[(T1.cell == "C_power_b") & (T1.test == t1lab) & (T1.beta.astype(float).round(2) == 0.13)].iloc[0]
                rows.append(dict(setting=nm, test=lab, null=float(g0.rate), null_lo=float(g0.lo), null_hi=float(g0.hi), power=float(g1.rate)))
            else:
                vv, c0, c1 = {"hard": ("base", "hardnull", "none"), "spatial": ("base", "none", "spatial")}.get(v, (v, "no_effect", "power"))
                g0 = S[(S.variant == vv) & (S.cell == c0) & (S.test == lab)]; g1 = S[(S.variant == vv) & (S.cell == c1) & (S.test == lab)]
                rows.append(dict(setting=nm, test=lab, null=float(g0.rate.iloc[0]) if len(g0) else np.nan, null_lo=float(g0.lo.iloc[0]) if len(g0) else np.nan,
                                 null_hi=float(g0.hi.iloc[0]) if len(g0) else np.nan, power=float(g1.rate.iloc[0]) if len(g1) else np.nan))
    vr = []
    for v, nm in SET:
        if v == "base": vr.append(dict(setting=nm, naive=VR.loc["C_null_b", "ratio_true_to_naive"], corrected=VR.loc["C_null_b", "ratio_true_to_corrected"]))
        else:
            q = S[(S.variant == "base") & (S.cell == "var_check_hardnull")] if v == "hard" else S[(S.variant == v) & (S.cell == "var_check")]
            vr.append(dict(setting=nm, naive=float(q[q.test == "true/naive"].rate.iloc[0]) if len(q) else np.nan, corrected=float(q[q.test == "true/corrected"].rate.iloc[0]) if len(q) else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(vr), [s[1] for s in SET]

def make_fig3(path="Figure_3_sensitivity.png"):
    R, V, names = sens_tables(); yy = np.arange(len(names))[::-1]
    apply_figure_style(sizes=(9, 8, 7))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.9), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.9], wspace=0.12))
    off = np.linspace(-0.28, 0.28, len(TESTS))
    for k, (lab, _, col, mk) in enumerate(TESTS):
        r = R[R.test == lab].set_index("setting").loc[names]
        axs[0].errorbar(100 * r["null"], yy + off[k], xerr=[np.clip(100 * (r["null"] - r.null_lo), 0, None), np.clip(100 * (r.null_hi - r["null"]), 0, None)],
                        fmt=mk, color=col, ms=3.5, lw=0.7, capsize=0, label=lab if lab != "5x2cv F" else "5×2cv F")
        axs[1].plot(100 * r["power"], yy + off[k], mk, color=col, ms=3.5)
    axs[0].axvline(5, color="#555555", lw=0.7, ls="--"); axs[0].set_xlabel("False alarms (%)"); axs[0].set_title("Calibration")
    axs[1].set_xlabel("Real effects detected, β = 0.13 (%)"); axs[1].set_title("Power"); axs[1].set_xlim(0, 103)
    v = V.set_index("setting").loc[names]
    axs[2].plot(v.naive, yy, "o", mfc="white", mec="#222222", mew=1.0, ms=4.5, ls="none", label="true / naive")
    axs[2].plot(v.corrected, yy, "s", mfc="white", mec="#777777", mew=1.0, ms=4.5, ls="none", label="true / corrected")
    axs[2].axvline(1, color="#555555", lw=0.7, ls="--"); axs[2].set_xlabel("True / estimated variance"); axs[2].set_title("Variance estimate"); axs[2].set_xlim(0, max(1.45, 1.1 * np.nanmax(v.naive.to_numpy(float))))
    axs[0].set_yticks(yy); axs[0].set_yticklabels(names); axs[0].set_ylim(-0.6, len(names) - 0.4)
    extra = [i for i, nm in enumerate(names) if nm in ("Hard null", "Region-level effect")]
    if extra:   # separate the baseline's extra situations from the settings
        for a in axs: a.axhline(yy[extra[0]] + 0.5, color="#BBBBBB", lw=0.6)
    h, l = axs[0].get_legend_handles_labels(); h2, l2 = axs[2].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.56, -0.01), handletextpad=0.2, columnspacing=0.9, fontsize=7)
    for a, lt in zip(axs, "abc"): panel_letter(a, lt, dx=-0.58 if lt == "a" else -0.08)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.9, bottom=0.27); fig.savefig(os.path.join("summary", path)); return fig

# ---------------- Figure 4: false alarms as the compared models become more different (hard null of increasing strength)
def implied_rho(md, sd, k, nboot=2000, seed=1):
    """True/naive variance ratio of the mean fold difference across replicates, the implied correlation, and a
    percentile bootstrap interval over replicates."""
    md, v = np.asarray(md, float), np.asarray(sd, float) ** 2 / k
    def f(i):
        tn = md[i].var(ddof=1) / v[i].mean(); q = (tn - 1) / k; return tn, q / (1 + q)
    tn, rh = f(np.arange(len(md)))
    rng = np.random.default_rng(seed); bs = np.array([f(rng.integers(0, len(md), len(md))) for _ in range(nboot)])
    return dict(true_to_naive=tn, implied_rho=rh, rho_lo=np.quantile(bs[:, 1], 0.025), rho_hi=np.quantile(bs[:, 1], 0.975),
                tn_lo=np.quantile(bs[:, 0], 0.025), tn_hi=np.quantile(bs[:, 0], 0.975))

def gsim_variance():
    """Implied correlation of fold differences in every region-test cell without a real effect (null, hardnull, proxy)."""
    rows = []
    for (v, cell, b), g in G[G.cell.isin(["null", "hardnull", "proxy"])].groupby(["variant", "cell", "beta"]):
        g = g.copy()
        if "sd_diff" not in g or g.sd_diff.isna().any():   # older runs: SD of the fold differences from the naive t statistic
            g["n_diff"] = g["n_diff"].fillna(10) if "n_diff" in g else 10
            tt = stats.t.isf(g.p_naive_t / 2, g.n_diff - 1); g["sd_diff"] = (g.mean_diff.abs() * np.sqrt(g.n_diff) / tt).where(g.sd_diff.isna() if "sd_diff" in g else True, g.get("sd_diff"))
        k = int(g.n_diff.iloc[0]); K = 10 if v in ("k10", "k10r10") else 5
        r = implied_rho(g.mean_diff, g.sd_diff, k)
        r.update(variant=v, cell=cell, beta=b, n=len(g), n_diff=k, true_to_corrected=g.mean_diff.var(ddof=1) / ((1 / k + 1 / (K - 1)) * g.sd_diff ** 2).mean(),
                 assumed_rho=(1 / (K - 1)) / (1 + 1 / (K - 1)) if v != "k10r10" else float("nan"))
        rows.append(r)
    pd.DataFrame(rows).to_csv("summary/gsim_variance.csv", index=False)

def hard_gradient():
    H = G[(G.variant == "base") & ((G.cell == "null") | (G.cell == "hardnull"))].copy()
    H["strength"] = np.where(H.cell == "null", 0.0, H.beta)
    # fold SD: recorded directly where available, else recovered from the naive t-test p-value
    rec = H.mean_diff.abs() * np.sqrt(10) / stats.t.isf(H.p_naive_t.clip(upper=0.999) / 2, 9)
    H["sd"] = H["sd_diff"].where(H["sd_diff"].notna(), rec) if "sd_diff" in H else rec
    rows = []
    for b, g in H.groupby("strength"):
        row = dict(strength=b, n=len(g)); row.update(implied_rho(g.mean_diff, g.sd, 10))
        for t, lab in [("p_naive_t", "Fold paired t"), ("p_sign", "Fold sign test"), ("p_corrected_t", "Fold corrected t"), ("p_perm", "Region sign-flip")]:
            k = int((g[t] < 0.05).sum()); lo, hi = wilson(k, len(g)); row.update({lab: k / len(g), lab + " lo": lo, lab + " hi": hi})
        rows.append(row)
    R = pd.DataFrame(rows); R.to_csv("summary/hardnull_gradient.csv", index=False); return R

def make_fig4(path="Figure_4_hard_null.png"):
    R = hard_gradient()
    apply_figure_style(sizes=(9, 8, 7))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.35))
    sty = {"Fold paired t": ("#C44E52", "o"), "Fold sign test": ("#8C8C8C", "^"), "Fold corrected t": ("#1F4E89", "D"), "Region sign-flip": ("#6A3D9A", "s")}
    for lab, (col, mk) in sty.items():
        axs[0].errorbar(R.strength, 100 * R[lab], yerr=[100 * (R[lab] - R[lab + " lo"]).clip(lower=0), 100 * (R[lab + " hi"] - R[lab]).clip(lower=0)],
                        fmt="-" + mk, color=col, ms=4, lw=1, capsize=0, label=lab.replace("Fold ", "Fold: ").replace("Region sign-flip", "Region: sign-flip"))
    axs[0].axhline(5, color="#555555", lw=0.7, ls="--"); axs[0].set_ylim(bottom=-0.5)
    axs[0].set_xlabel("Effect of each model's own predictor (β)"); axs[0].set_ylabel("False alarms (%)"); axs[0].set_title("Equally good models")
    axs[0].set_xticks(R.strength)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.2)
    axs[1].errorbar(R.strength, R.implied_rho, yerr=[(R.implied_rho - R.rho_lo).clip(lower=0), (R.rho_hi - R.implied_rho).clip(lower=0)],
                    fmt="-o", color="#222222", ms=4, lw=1, capsize=0, label="implied by the data")
    axs[1].axhline(0.20, color="#1F4E89", lw=1, ls="--"); axs[1].text(R.strength.max(), 0.205, "assumed by the corrected t-test", ha="right", va="bottom", fontsize=7, color="#1F4E89")
    axs[1].set_ylim(-0.02, max(0.24, float(R.rho_hi.max()) + 0.02)); axs[1].set_xticks(R.strength); axs[1].set_xlabel("Effect of each model's own predictor (β)")
    axs[1].set_ylabel("Correlation of fold differences"); axs[1].set_title("Implied correlation")
    for a, lt in zip(axs, "ab"): panel_letter(a, lt, dx=-0.2)
    fig.subplots_adjust(bottom=0.27); fig.savefig(os.path.join("summary", path)); return fig

gsim_variance()
for f in (make_fig1, make_fig3, make_fig4): plt.close(f())
print("summaries and figures written to", os.path.join(D0, "summary"))
