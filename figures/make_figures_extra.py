#!/usr/bin/env python3
"""Figures 4, 7 and 9 of the paper (module sensitivity, APP sensitivity, illumination shift) and the
paired tests of the illumination-shift protocol.

Run:  python3 make_figures_extra.py      (reads ../data, writes into this folder)
Uses the style, model colours and save function of make_figures.py.
"""
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
exec((HERE / "make_figures.py").read_text(encoding="utf-8").split("# Methods: fig_architecture.png")[0])   # shared style, colours, save2()
from matplotlib.colors import TwoSlopeNorm
BOXES = []

# ---------------------------------------------------------------- paired tests of the illumination-shift protocol
# robustness_paired_d4geo.csv: per dataset and gamma, paired per-image Dice differences pooled over the 3 splits,
# 95% bootstrap CI (5000 resamples, seed 0) and two-sided Wilcoxon signed-rank test.
rb = pd.read_csv(D + "robustness_d4geo_per_image.csv"); rb = rb[rb.net.isin(["unet", "mlalf", "ahp", "mlalf_ahp"])]
piv = rb.pivot_table(index=["dataset", "gamma", "split", "image"], columns="net", values="dice"); out = []
for (ds, g_), q in piv.groupby(level=[0, 1]):
    for a, b in [("mlalf_ahp", "unet"), ("mlalf_ahp", "ahp"), ("mlalf", "unet"), ("ahp", "unet")]:
        d = (q[a] - q[b]).dropna().values
        rng = np.random.RandomState(0); bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)]
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        out.append(dict(dataset=ds, gamma=g_, comparison=f"{a} vs {b}", n=len(d), mean_diff=round(d.mean(), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), p=float(p), sig=bool((lo > 0 or hi < 0) and p < 0.05)))
pd.DataFrame(out).to_csv(D + "robustness_paired_d4geo.csv", index=False)

# Methods: fig_illumination_robustness.png
# 1. Per-image Dice of M1, M2, M3, M7 (trained without photometric augmentation) on gamma-transformed test images I' = I^gamma (robustness_d4geo_per_image.csv).
# 2. Mean per-image Dice per split and gamma; line = mean of the 3 split means, band = SD over the 3 splits.
# 3. gamma < 1 brightens, gamma > 1 darkens, gamma = 1 is the original image; x axis log-scaled.
rp = pd.read_csv(D + "robustness_d4geo_per_image.csv"); rp = rp[rp.net.isin(["unet", "mlalf", "ahp", "mlalf_ahp"])]
ps = rp.groupby(["dataset", "net", "gamma", "split"]).dice.mean().reset_index(name="m")
rs = ps.groupby(["dataset", "net", "gamma"]).m.agg(["mean", "std"]).reset_index()
gam = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5]; glab = ["0.4", "0.6", "0.8", "1", "1.5", "2", "2.5"]
nets = [("unet", "M1"), ("mlalf", "M2"), ("ahp", "M3"), ("mlalf_ahp", "M7")]
fig, axs = plt.subplots(1, 3, figsize=(TW, 2.75), layout="constrained")
nimg = {"FSD": "581–582", "Pratheepan": "12", "TDSD": "83"}
for ax, ds in zip(axs, ["FSD", "Pratheepan", "TDSD"]):
    ax.axvline(1.0, color="#AAAAAA", lw=0.8, ls=":", zorder=0)
    for net, m in nets:
        x = rs[(rs.dataset == ds) & (rs.net == net)].sort_values("gamma")
        ax.fill_between(x.gamma, x["mean"] - x["std"], x["mean"] + x["std"], color=COLR(m), alpha=0.15, lw=0, zorder=1)
        ax.plot(x.gamma, x["mean"], color=COLR(m), lw=1.3, marker=MRK(m), ms=4, mec=EDGE, mew=EDGE_LW, zorder=3)
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(gam)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FixedFormatter(glab)); ax.set_xlim(0.37, 2.7)
    ax.set_title(f"{ds} (n = {nimg[ds]}/split)", loc="left")
axs[0].set_ylabel("Mean per-image Dice")
axs[1].set_xlabel("Gamma γ  (← brighter  |  original at γ = 1  |  darker →)", labelpad=5)
h = [Line2D([], [], color=COLR(m), marker=MRK(m), ms=4, mec=EDGE, mew=EDGE_LW, lw=1.3, label=m) for _, m in nets] + \
    [Patch(color="#999999", alpha=0.3, label="± SD over 3 splits")]
fig.legend(handles=h, loc="outside lower center", ncol=5, columnspacing=1.8)
for a, l in zip(axs, "abc"): letter2(a, l)
save2(fig, "fig_illumination_robustness.png", TW); plt.close(fig)


# Methods: fig_module_ablation.png
# 1. Mean per-image Dice of each module variant on split 0 (ablation_modules.csv; one training run per variant) at gamma 0.4, 1.0 and 2.5.
# 2. Cell text = Dice; cell colour = difference from the block reference (MLALF block: default M7; AHP-Fusion block: M3 with free sigmoid weights).
# 3. Single run on one split: no error estimate and no significance test.
ab = pd.read_csv(D + "ablation_modules.csv")
rowsM = [("mlalf_ahp_d4geo", "Default M7 (T 0.40/0.70, G 1.5/0.7)"), ("mlalf_ahp_d4geo_thr_30_80", "Thresholds T 0.30/0.80"), ("mlalf_ahp_d4geo_thr_50_60", "Thresholds T 0.50/0.60"),
         ("mlalf_ahp_d4geo_gain_125_085", "Gains G 1.25/0.85"), ("mlalf_ahp_d4geo_gain_200_050", "Gains G 2.0/0.5"),
         ("mlalf_ahp_d4geo_branch_gen", "Global branch only"), ("mlalf_ahp_d4geo_branch_gen_loc", "Global + local branches")]
rowsA = [("ahp_d4geo", "M3: free sigmoid α, β"), ("ahp_d4geo_ahpsum1", "M3: α + β = 1 (softmax)"), ("ahp_d4geo_ahpfixed", "M3: α = β = 0.5 (fixed)")]
cols = [(ds, g) for ds in ["FSD", "Pratheepan", "TDSD"] for g in ["0.4", "1.0", "2.5"]]
def block(rows):
    V = np.array([[ab[(ab.dataset == ds) & (ab.variant == v)][g].iloc[0] for ds, g in cols] for v, _ in rows]); return V, V - V[0]
VM, dM = block(rowsM); VA, dA = block(rowsA); lim = max(abs(dM).max(), abs(dA).max())
norm = TwoSlopeNorm(0, -lim, lim); cmap = plt.get_cmap("PuOr_r")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(TW, 3.35), layout="constrained", gridspec_kw=dict(height_ratios=[len(rowsM), len(rowsA)]))
for ax, V, dV, rows in [(a1, VM, dM, rowsM), (a2, VA, dA, rowsA)]:
    im = ax.imshow(dV, cmap=cmap, norm=norm, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            c = cmap(norm(dV[i, j])); lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            ax.text(j, i, f"{V[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if lum < 0.45 else "black", fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows]); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    for x in (2.5, 5.5): ax.axvline(x, color="white", lw=2.5)
    ax.axhline(0.5, color="white", lw=1.2)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"γ {g}" for _, g in cols])
a1.xaxis.set_ticks_position("top"); a2.set_xticklabels([])
for k, ds in enumerate(["FSD", "Pratheepan", "TDSD"]):
    a1.annotate(ds, xy=(3 * k + 1, 1), xycoords=("data", "axes fraction"), xytext=(0, 13), textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=8)
a1.set_ylabel("MLALF (in M7)"); a2.set_ylabel("AHP-F.\n(in M3)")
cb = fig.colorbar(im, ax=[a1, a2], location="bottom", shrink=0.5, aspect=35, pad=0.01)
cb.set_label("Δ Dice vs first row of block", labelpad=2); cb.ax.axvline(0, color="black", lw=0.8); cb.ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
save2(fig, "fig_module_ablation.png", TW); plt.close(fig)

# Methods: fig_app_sensitivity.png
# 1. Validation Dice of the M7 base network (net 'mlalf_ahp') for every APP setting of the grid (app_grid_validation_sd4_tta.csv), validation subsets only.
# 2. Each point = mean over the 3 splits; panels = tau0 (columns) x dataset (rows); x = min_area; colour = k; solid/dashed = delta 0.1/0.0.
# 3. Star = default setting (tau0 0.5, delta 0.1, k 5, min_area 15).
g = pd.read_csv(D + "app_grid_validation_sd4_tta.csv"); g = g[g.net == "mlalf_ahp"]
gm = g.groupby(["dataset", "tau0", "delta", "k", "min_area"]).val_dice.mean().reset_index(name="mean")
kcol = {3: "#4477AA", 5: "#EE7733", 7: "#228833"}  # k colours (not model colours)
areas = [0, 15, 50, 100]
fig, axs = plt.subplots(3, 3, figsize=(TW, 3.45), sharex=True, layout="constrained")
for i, ds in enumerate(["FSD", "Pratheepan", "TDSD"]):
    sub = gm[gm.dataset == ds]; lo, hi = sub["mean"].min(), sub["mean"].max(); pad = (hi - lo) * 0.12
    for j, t in enumerate([0.4, 0.5, 0.6]):
        ax = axs[i, j]
        for k in [3, 5, 7]:
            for dl, ls in [(0.1, "-"), (0.0, "--")]:
                x = sub[(sub.tau0 == t) & (sub.k == k) & (sub.delta == dl)].sort_values("min_area")
                ax.plot(range(4), x["mean"], color=kcol[k], ls=ls, lw=1.1, marker="o" if dl == 0.1 else "s", ms=3,
                        mfc=kcol[k] if dl == 0.1 else "white", mec=kcol[k], mew=0.8)
        if t == 0.5:
            dv = sub[(sub.tau0 == 0.5) & (sub.k == 5) & (sub.delta == 0.1) & (sub.min_area == 15)]["mean"].iloc[0]
            ax.scatter(1, dv, marker="*", s=90, facecolor="none", edgecolor="black", linewidths=0.9, zorder=5)
        ax.set_ylim(lo - pad, hi + pad); ax.set_xticks(range(4)); ax.set_xticklabels(areas); ax.set_xlim(-0.3, 3.3)
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        if i == 0: ax.set_title(f"τ₀ = {t}", loc="left")
        if j > 0: ax.set_yticklabels([])
        if j == 2: ax.annotate(ds, xy=(1, 0.5), xycoords="axes fraction", xytext=(6, 0), textcoords="offset points", rotation=270, ha="left", va="center", fontsize=9)
        if i < 2: ax.tick_params(axis="x", labelbottom=False)
fig.supylabel("Validation Dice (mean of 3 splits)", fontsize=9)
axs[2, 1].set_xlabel("min_area (pixels)")
h = [Line2D([], [], color=kcol[k], lw=1.1, label=f"k = {k}") for k in [3, 5, 7]] + \
    [Line2D([], [], color="#555555", lw=1.1, ls="-", marker="o", ms=3, label="δ = 0.1"),
     Line2D([], [], color="#555555", lw=1.1, ls="--", marker="s", ms=3, mfc="white", label="δ = 0.0"),
     Line2D([], [], ls="none", marker="*", ms=8, mfc="none", mec="black", mew=0.9, label="default setting")]
fig.legend(handles=h, loc="outside lower center", ncol=6, columnspacing=1.4, handlelength=2.2)
save2(fig, "fig_app_sensitivity.png", TW); plt.close(fig)

