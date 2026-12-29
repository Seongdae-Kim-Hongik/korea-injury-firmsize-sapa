#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figures drawn from the files that analysis.py writes to ./results."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

RES = "results"
FIG = "figures"
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})
NAVY, TEAL, CORAL, AMBER, SLATE = "#1B365D", "#008080", "#C84B31", "#D9822B", "#5B6C7D"

def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG, f"{stem}.png"), dpi=300, bbox_inches="tight", pad_inches=0.20)
    fig.savefig(os.path.join(FIG, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")

# ==============================================================================
# FIGURE 1: 8-Year SAPA Firm-Size Inversion + Cross-Fitted TMLE Forest Plot
# ==============================================================================
yr = pd.read_csv(os.path.join(RES, "table_s1_annual_sapa_trends.csv"))
t2 = pd.read_csv(os.path.join(RES, "table2_tmle_sapa_tenure.csv"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.6), gridspec_kw={"width_ratios": [1.02, 1.08]})
fig.subplots_adjust(wspace=0.58)

ax1.axvspan(2021.6, 2024.4, color="#EEF5F5", alpha=0.75, zorder=0)
ax1.axvline(2021.6, color=TEAL, lw=1.2, ls="--")
ax1.text(2023.0, 2.08, "Post-SAPA Era\n(>=50 Regulated)", ha="center", va="top", fontsize=8.0, color=TEAL, fontweight="bold")

ax1.plot(yr["year"], yr["fatal_micro5"], marker="o", ms=5, lw=2.3, color=CORAL, label="<5 Workers (Micro, SAPA-Exempt)")
ax1.plot(yr["year"], yr["fatal_5_49"], marker="s", ms=4.5, lw=2.0, color=AMBER, label="5–49 Workers (Small)")
ax1.plot(yr["year"], yr["fatal_50_299"], marker="^", ms=4.8, lw=2.0, color=SLATE, ls="--", label="50–299 Workers (Medium)")
ax1.plot(yr["year"], yr["fatal_ge300"], marker="D", ms=4.8, lw=2.3, color=NAVY, label=">=300 Workers (Large)")

ax1.annotate("0.86%", xy=(2024, 0.856), xytext=(2024.12, 0.89), fontsize=8.1, fontweight="bold", color=CORAL)
ax1.annotate("0.77%", xy=(2024, 0.772), xytext=(2024.12, 0.73), fontsize=8.0, fontweight="bold", color=AMBER)
ax1.annotate("0.57%", xy=(2024, 0.570), xytext=(2024.12, 0.56), fontsize=8.0, color=SLATE)
ax1.annotate("0.35%", xy=(2024, 0.354), xytext=(2024.12, 0.32), fontsize=8.1, fontweight="bold", color=NAVY)

ax1.set_xlabel("Calendar Year")
ax1.set_ylabel("Fatal share of traumatic injury claims (%)")
ax1.set_xlim(2016.7, 2025.0)
ax1.set_ylim(0.15, 2.25)
ax1.set_xticks(range(2017, 2025))
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="upper right", bbox_to_anchor=(0.68, 0.99), fontsize=7.9)
ax1.set_title("A. Fatal share of claims by firm size (N = 794,301)", loc="left", pad=10)

# Panel B: Cross-Fitted TMLE Fatality & Severe Contrasts (Fatality rows: 0, 2, 4, 5)
fat_idx = [0, 4, 2, 5]
fat_sub = t2.iloc[fat_idx].reset_index(drop=True)
fat_lbls = [
    "Post-SAPA (2022–2024)\nSmall (<50 vs >=50)\n[N = 335,543]",
    "Post-SAPA Exempt Gap\nMicro (<5 vs >=50)\n[N = 195,619]",
    "Pre-SAPA Benchmark\nSmall (<50 vs >=50)\n[N = 458,758]",
    "Full 8-Year (2017–2024)\nShort Tenure (<6 mo)\n[N = 794,301]",
]
yp = np.arange(len(fat_sub))[::-1]
cols_f = [CORAL, CORAL, SLATE, TEAL]
ax2.axvline(0, color="#555555", lw=1.1, ls="--")
for i, r in fat_sub.iterrows():
    ax2.errorbar(r["ate_tmle_pp"], yp[i],
                 xerr=[[r["ate_tmle_pp"] - r["ci_lo_pp"]], [r["ci_hi_pp"] - r["ate_tmle_pp"]]],
                 fmt="o", color=cols_f[i], ecolor=cols_f[i], elinewidth=2.3, capsize=4.5, ms=7.5, zorder=3)
    txt = f"{r['ate_tmle_pp']:+.3f} pp  (RR {r['rr_tmle']:.2f}, E={r['e_value_pt']:.2f})"
    if r["ate_tmle_pp"] >= 0:
        ax2.text(r["ci_hi_pp"] + 0.025, yp[i], txt, va="center", ha="left", fontsize=8.2, fontweight="bold" if i < 2 else "normal")
    else:
        ax2.text(r["ci_hi_pp"] + 0.025, yp[i], txt, va="center", ha="left", fontsize=8.2)

ax2.text(0.97, 0.05, "Post- vs Pre-SAPA DiD Contrast:\nFatality = +0.373 pp (z = 6.55, P < 0.001)\nSevere/Fatal = +3.42 pp (z = 14.40, P < 0.001)",
         transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.6,
         bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B8C5D6", lw=0.9))
ax2.set_yticks(yp)
ax2.set_yticklabels(fat_lbls, fontsize=8.2)
ax2.set_xlim(-0.56, 0.74)
ax2.set_ylim(-1.15, 3.55)
ax2.set_xlabel("Adjusted difference in fatal share (percentage points)")
ax2.grid(axis="x", ls=":", alpha=0.45)
ax2.set_title("B. Adjusted differences in fatal share (TMLE)", loc="left", pad=10)

save_fig(fig, "Figure1_SAPA_Trends_and_TMLE_Fatality")

# ==============================================================================
# FIGURE 2: Honest Causal Forest GATES, TOC/AUTOC, and Subgroup CATEs (Post-SAPA)
# ==============================================================================
clan = pd.read_csv(os.path.join(RES, "table3_gates_clan_smallfirm_sapa.csv"))
toc = pd.read_csv(os.path.join(RES, "toc_curve_severe.csv"))
sub = pd.read_csv(os.path.join(RES, "table_s2_subgroup_cates.csv"))

fig = plt.figure(figsize=(16.2, 5.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.46)
axA, axB, axC = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

qx = np.arange(5)
bcols = [SLATE, "#6D8EB0", "#3D6C9A", AMBER, CORAL]
axA.axhline(0, color="#555555", lw=1.0, ls="--")
axA.bar(qx, clan["dr_gate_sev_pp"], width=0.58, color=bcols, zorder=2)
axA.errorbar(qx, clan["dr_gate_sev_pp"],
             yerr=[clan["dr_gate_sev_pp"] - clan["ci_lo_pp"], clan["ci_hi_pp"] - clan["dr_gate_sev_pp"]],
             fmt="none", ecolor="#222222", elinewidth=1.4, capsize=3.5, zorder=3)
for i, r in clan.iterrows():
    if r["dr_gate_sev_pp"] >= 0:
        axA.text(i, r["ci_hi_pp"] + 0.16, f"{r['dr_gate_sev_pp']:+.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=CORAL if i == 4 else NAVY)
    else:
        axA.text(i, r["ci_lo_pp"] - 0.16, f"{r['dr_gate_sev_pp']:+.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color=SLATE)

axA.set_xticks(qx)
axA.set_xticklabels(["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"])
axA.set_ylabel("Small-Firm (<50) severe/fatal difference, DR-GATE (pp)")
axA.set_ylim(-2.3, 5.2)
axA.grid(axis="y", ls=":", alpha=0.45)
axA.text(0.03, 0.96, "BLP β₂ = 1.77 (P < 10⁻²²)\nQ5 − Q1 = +4.27 pp\nQ5 fatal difference = +0.38 pp",
         transform=axA.transAxes, ha="left", va="top", fontsize=7.8,
         bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B8C5D6", lw=0.9))
axA.set_title("A. Causal forest quintiles (2022–2024)", loc="left", pad=10)

axB.axhline(0, color="#777777", lw=1.0, ls="--", label="Uniform Inspection (TOC = 0)")
axB.plot(toc["q"] * 100, toc["toc"], marker="o", ms=4.5, lw=2.3, color=TEAL, label="Causal Forest Priority Rule")
axB.fill_between(toc["q"] * 100, toc["ci_lo"], toc["ci_hi"], color=TEAL, alpha=0.18)
axB.set_xlabel("Top Priority Fraction Inspected, q (%)")
axB.set_ylabel("Targeting Operator Characteristic, TOC(q) (pp)")
axB.set_xlim(3, 102)
axB.set_ylim(-0.5, 4.5)
axB.grid(True, ls=":", alpha=0.45)
toc10_val = float(toc.loc[np.isclose(toc["q"], 0.10), "toc"].iloc[0])
axB.text(0.32, 0.92, f"AUTOC = +1.32 pp\n(95% CI: +1.10 to +1.55)\nP < 0.001\nTop 10% TOC = +{toc10_val:.2f} pp",
         transform=axB.transAxes, ha="left", va="top", fontsize=7.9,
         bbox=dict(boxstyle="round,pad=0.35", fc="#F2FAF9", ec=TEAL, lw=0.9))
axB.legend(loc="lower left", fontsize=8.0)
axB.set_title("B. Inspection Targeting (TOC & AUTOC)", loc="left", pad=10)

# Panel C: Subgroup DR-CATEs on Fatality (Post-SAPA <50 vs >=50)
sub_ord = sub.sort_values("cate_fat_pp", ascending=False).reset_index(drop=True)
yc = np.arange(len(sub_ord))[::-1]
axC.axvline(0.149, color=CORAL, lw=1.3, ls="--", alpha=0.85, label="Post-SAPA Overall TMLE (+0.15 pp)")
axC.axvline(0, color="#777777", lw=0.9, ls=":")
for i, r in sub_ord.iterrows():
    yp = yc[i]
    cd = CORAL if r["cate_fat_pp"] >= 0.25 else (TEAL if r["cate_fat_pp"] >= 0.12 else SLATE)
    axC.errorbar(r["cate_fat_pp"], yp,
                 xerr=[[r["cate_fat_pp"] - r["fat_lo"]], [r["fat_hi"] - r["cate_fat_pp"]]],
                 fmt="o", color=cd, ecolor=cd, elinewidth=1.5, capsize=2.6, ms=5.0)
    axC.text(r["fat_hi"] + 0.025, yp, f"{r['cate_fat_pp']:+.2f}", va="center", ha="left", fontsize=7.5)

axC.set_yticks(yc)
axC.set_yticklabels(sub_ord["subgroup"], fontsize=7.8)
axC.set_xlim(-0.25, 1.05)
axC.set_xlabel("Small-firm (<50) difference in fatal share (pp)")
axC.grid(axis="x", ls=":", alpha=0.45)
axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.0)
axC.set_title("C. Subgroup differences in fatal share", loc="left", pad=10)

save_fig(fig, "Figure2_CausalForest_GATES_TOC_Subgroups")

# ==============================================================================
# FIGURE 3: Interventional SHAP, Temporal Calibration, and Decision Curve
# ==============================================================================
shap_s = pd.read_csv(os.path.join(RES, "shap_global_importance.csv")).head(10).copy()
cal_h = pd.read_csv(os.path.join(RES, "cal_curve_hgb_temporal.csv"))
dca = pd.read_csv(os.path.join(RES, "decision_curve_temporal.csv"))

fmap = {
    "mech_slip": "Slip/Trip Same Level", "male": "Male Sex", "mech_cut": "Cut/Puncture Mechanism",
    "age_ord": "Worker Age Band", "ind_constr": "Construction Sector", "mech_caught": "Caught-in / Machinery",
    "mech_ergo": "Ergonomic / Overexertion", "mech_obj": "Struck by Falling Object",
    "ind_serv": "Services / Other Sector", "mech_fall": "Fall from Height",
}
shap_s["label"] = shap_s["feature"].map(lambda x: fmap.get(x, x))

fig = plt.figure(figsize=(15.4, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.0], wspace=0.35)
ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

ys = np.arange(len(shap_s))[::-1]
cs = [CORAL if c >= 0 else TEAL for c in shap_s["corr_with_feature"]]
ax1.barh(ys, shap_s["mean_abs_shap"] * 100.0, height=0.64, color=cs, alpha=0.90)
for i, r in shap_s.iterrows():
    sg = "(+)" if r["corr_with_feature"] >= 0 else "(−)"
    ax1.text(r["mean_abs_shap"] * 100.0 + 0.012, ys[i], f"{r['mean_abs_shap']*100:.2f} pp {sg}", va="center", ha="left", fontsize=7.8)
ax1.set_yticks(ys)
ax1.set_yticklabels(shap_s["label"], fontsize=8.2)
ax1.set_xlim(0, 0.65)
ax1.set_xlabel("Mean |Interventional SHAP| on P(Fatality) (pp)")
ax1.grid(axis="x", ls=":", alpha=0.45)
ax1.legend(handles=[
    mpatches.Patch(color=CORAL, label="Higher value → higher predicted fatality"),
    mpatches.Patch(color=TEAL, label="Higher value → lower predicted fatality"),
], loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=1, fontsize=7.8)
ax1.set_title("A. Interventional SHAP Attribution (n = 4,000)", loc="left", pad=10)

ax2.plot([0, 0.045], [0, 0.045], ls="--", color="#666666", lw=1.2, label="Perfect Calibration (45°)")
ax2.plot(cal_h["pred"], cal_h["obs"], marker="o", ms=5.5, lw=2.2, color=NAVY, label="HistGB ML (AUC 0.829, ECE 0.0009)")
ax2.set_xlabel("Predicted Probability of Traumatic Fatality")
ax2.set_ylabel("Observed Traumatic Fatality Rate")
ax2.set_xlim(-0.001, 0.045)
ax2.set_ylim(-0.001, 0.056)
ax2.grid(True, ls=":", alpha=0.45)
ax2.text(0.03, 0.97,
         "Temporal Holdout (2023–2024, N = 228,639)\n"
         "• HistGB ML:     AUC 0.829 | O/E 0.90 | ECE 0.0009\n"
         "• Super Learner: AUC 0.828 | O/E 0.90 | ECE 0.0008\n"
         "• Random Forest: AUC 0.819 | O/E 0.88 | ECE 0.0010\n"
         "• Logistic Reg.: AUC 0.807 | O/E 0.97 | ECE 0.0006",
         transform=ax2.transAxes, ha="left", va="top", fontsize=7.2, family="monospace",
         bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B8C5D6", lw=0.9))
ax2.legend(loc="lower right", fontsize=7.6)
ax2.set_title("B. Temporal Calibration (2017–22 → 2023–24)", loc="left", pad=10)

ax3.plot(dca["threshold"] * 100, dca["nb_model"] * 1000, lw=2.3, color=TEAL, label="HistGB ML Model")
ax3.plot(dca["threshold"] * 100, dca["nb_logit"] * 1000, lw=1.9, ls="-.", color=AMBER, label="Logistic Regression")
ax3.plot(dca["threshold"] * 100, dca["nb_all"] * 1000, lw=1.4, ls="--", color=SLATE, label="Inspect All")
ax3.axhline(0, lw=1.2, ls=":", color="#444444", label="Inspect None")
ax3.set_xlabel("Decision Threshold Probability (%)")
ax3.set_ylabel("Net Benefit (per 1,000 injured workers)")
ax3.set_xlim(0.2, 6.0)
ax3.set_ylim(-0.6, 6.0)
ax3.grid(True, ls=":", alpha=0.45)
ax3.legend(loc="upper right", fontsize=8.0)
ax3.set_title("C. Decision curve analysis", loc="left", pad=10)

save_fig(fig, "Figure3_ExplainableML_SHAP_Calibration_DCA")

# ==============================================================================
# FIGURE 4: 16-Region Spatial LORO Calibration & Subgroup Algorithmic Fairness
# ==============================================================================
loro = pd.read_csv(os.path.join(RES, "table_s3_loro_16regions.csv")).sort_values("oe_ratio", ascending=True).reset_index(drop=True)
fair = pd.read_csv(os.path.join(RES, "table4b_subgroup_algorithmic_fairness.csv"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.6), gridspec_kw={"width_ratios": [1.06, 1.08]})
fig.subplots_adjust(wspace=0.42)

yp = np.arange(len(loro))
ax1.axvline(1.0, color="#444444", lw=1.2, ls="--")
for i, r in loro.iterrows():
    col = CORAL if r["oe_ratio"] >= 1.0 else TEAL
    ax1.hlines(i, 1.0, r["oe_ratio"], color=col, lw=2.4, alpha=0.88)
    ax1.scatter(r["oe_ratio"], i, color=col, s=55, zorder=3)
    if r["oe_ratio"] >= 1.0:
        ax1.text(r["oe_ratio"] + 0.018, i, f"{r['oe_ratio']:.2f} (AUC {r['auroc']:.3f})", va="center", ha="left", fontsize=7.6)
    else:
        ax1.text(r["oe_ratio"] - 0.018, i, f"{r['oe_ratio']:.2f} (AUC {r['auroc']:.3f})", va="center", ha="right", fontsize=7.6)

ax1.set_yticks(yp)
ax1.set_yticklabels(loro["region"], fontsize=8.5)
ax1.set_xlim(0.42, 1.78)
ax1.set_xlabel("Leave-One-Region-Out Observed / Expected (O/E) Fatality Ratio")
ax1.grid(axis="x", ls=":", alpha=0.45)
ax1.legend(handles=[
    mpatches.Patch(color=CORAL, label="Observed above expected (O/E > 1.0)"),
    mpatches.Patch(color=TEAL, label="Observed below expected (O/E < 1.0)"),
], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8.1)
ax1.set_title("A. 16-Region Spatial LORO Fatality Calibration", loc="left", pad=10)

fair_order = [
    ("Firm Size", "<5 (Micro)"), ("Firm Size", "5-49 (Small)"), ("Firm Size", "50-299 (Medium)"), ("Firm Size", ">=300 (Large)"),
    ("Industry", "Construction"), ("Industry", "Transport"), ("Industry", "Services/Other"), ("Industry", "Manufacturing"),
    ("Age Band", ">=60"), ("Age Band", "50-59"), ("Age Band", "35-49"), ("Age Band", "<35"),
    ("Sex", "Male"), ("Sex", "Female"),
    ("Job Tenure", "<6 Months"), ("Job Tenure", ">=6 Months"),
]
f_rows = [fair[(fair["axis"] == ax_n) & (fair["subgroup"] == sg)].iloc[0] for ax_n, sg in fair_order]
fdf = pd.DataFrame(f_rows).reset_index(drop=True)
yf = np.arange(len(fdf))[::-1]
ax_cols = {"Firm Size": CORAL, "Industry": NAVY, "Age Band": AMBER, "Sex": TEAL, "Job Tenure": SLATE}
ax2.barh(yf, fdf["tpr"] * 100.0, height=0.64, color=[ax_cols[a] for a in fdf["axis"]], alpha=0.88)
for i, r in fdf.iterrows():
    val = r["tpr"] * 100.0
    ax2.text(val + 1.4, yf[i], f"{val:.1f}%  (AUC {r['auroc']:.2f}, O/E {r['oe_ratio']:.2f})", va="center", ha="left", fontsize=7.5)

for sep in [1.5, 3.5, 7.5, 11.5]:
    ax2.axhline(sep, color="#CCCCCC", lw=0.8, ls=":")

ax2.set_yticks(yf)
ax2.set_yticklabels(fdf["subgroup"], fontsize=8.1)
ax2.set_xlim(0, 140)
ax2.set_xlabel("Sensitivity / True Positive Rate at p ≥ 1.5% Alert Threshold (%)")
ax2.grid(axis="x", ls=":", alpha=0.45)
ax2.legend(handles=[mpatches.Patch(color=c, label=k) for k, c in ax_cols.items()],
           loc="upper center", bbox_to_anchor=(0.48, -0.12), fontsize=8.0, ncol=3)
ax2.set_title("B. Subgroup Algorithmic Fairness (2023–2024 Holdout)", loc="left", pad=10)

save_fig(fig, "Figure4_Spatial_LORO_16Regions_AlgorithmicFairness")
print("ALL 4 P7-2 FIGURES GENERATED.")
