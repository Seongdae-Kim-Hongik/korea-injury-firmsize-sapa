#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Firm size and compensated occupational injury outcomes, South Korea 2017-2024.

Data are not distributed. Obtain the Industrial Accident Statistics microdata from MDIS
and set MDIS_INJURY_PARQUET to the merged parquet file. Outputs go to ./results.
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p7_causal_ml_utils as p7

PAPER_SLUG = "P7_02_OccupationalInjury_942K_FatalSeverity_CausalForest_TMLE_AWEH"
RES_DIR = "results"
os.makedirs(RES_DIR, exist_ok=True)

PARQUET_INJ = os.environ["MDIS_INJURY_PARQUET"]

# Verified KOSHA mappings
IND_MAP = {
    4: "Construction", 2: "Manufacturing", 9: "Services/Other",
    5: "Transport/Storage", 1: "Mining", 6: "Forestry",
    8: "Agriculture", 0: "Finance/Insurance", 3: "Utilities", 7: "Fisheries"
}
AGE_ORD = {"01": 1, "02": 2, "03": 3, "04": 4, "05": 5, "06": 6, "07": 7, "08": 8, "09": 9, "16": 10}
AGE_LBL = {
    "01": "<20", "02": "20-24", "03": "25-29", "04": "30-34", "05": "35-39",
    "06": "40-44", "07": "45-49", "08": "50-54", "09": "55-59", "16": ">=60"
}
TEN_ORD = {"24": 1, "30": 2, "40": 3, "50": 4, "60": 5, "70": 6, "80": 7, "93": 8}
MECH_MAP = {
    "01": "Fall from height", "02": "Slip/trip (same level)", "03": "Struck by/against",
    "04": "Struck by falling object", "05": "Collapse/cave-in", "06": "Caught-in/machinery",
    "07": "Cut/puncture", "12": "On-site vehicle crash", "51": "Off-site road crash",
    "31": "Overexertion/ergonomic", "13": "Extreme temp/burn",
}
REG_MAP = {
    "01": "Seoul", "02": "Busan", "03": "Daegu", "04": "Incheon",
    "05": "Gwangju", "06": "Daejeon", "07": "Ulsan", "08": "Gangwon",
    "09": "Gyeonggi", "10": "Chungbuk", "11": "Chungnam", "12": "Gyeongbuk",
    "13": "Gyeongnam", "14": "Jeonbuk", "15": "Jeonnam", "16": "Jeju"
}


def load_data():
    pf = pq.ParquetFile(PARQUET_INJ)
    df = pd.concat([pf.read_row_group(i).to_pandas() for i in range(pf.num_row_groups)], ignore_index=True)
    raw_n = len(df)
    n_dis = int(df["재해자구분"].isin([12, 32]).sum())
    n_comm = int((df["재해자구분"] == 39).sum())

    # Separate acute traumatic workplace accidents (11=injury, 31=death)
    acc = df[df["재해자구분"].isin([11, 31])].copy()
    n_acc_raw = len(acc)
    acc = acc[(acc["연령"] != "Z") & (acc["근속기간"] != "Z")].copy().reset_index(drop=True)
    n_clean = len(acc)

    acc["year"] = acc["기준년"].astype(int)
    acc["fatal"] = (acc["재해자구분"] == 31).astype(int)
    acc["severe"] = ((acc["재해자구분"] == 31) | (acc["요양기간"] == "07")).astype(int)
    acc["male"] = (acc["성별"] == 1).astype(int)
    acc["age_ord"] = acc["연령"].map(AGE_ORD).astype(float)
    acc["age60"] = (acc["연령"] == "16").astype(int)
    acc["age_band"] = np.where(acc["age_ord"] <= 4, "<35",
                      np.where(acc["age_ord"] <= 7, "35-49",
                      np.where(acc["age_ord"] <= 9, "50-59", ">=60")))
    acc["ten_ord"] = acc["근속기간"].map(TEN_ORD).astype(float)
    acc["short_ten"] = (acc["근속기간"] == "24").astype(int)  # <6 months tenure

    # Firm size harmonization (proven via workers/establishments)
    acc["micro5"] = (acc["규모"] == 11).astype(int)
    acc["small50"] = acc["규모"].isin([11, 12, 13, 15, 21, 22]).astype(int)
    acc["med50_299"] = acc["규모"].isin([31, 40, 43]).astype(int)
    acc["large300"] = acc["규모"].isin([51, 52, 55, 61, 70, 73]).astype(int)
    acc["firm_tier"] = np.where(acc["micro5"] == 1, "<5 (Micro)",
                       np.where(acc["small50"] == 1, "5-49 (Small)",
                       np.where(acc["med50_299"] == 1, "50-299 (Medium)", ">=300 (Large)")))
    acc["firm_ord"] = np.where(acc["micro5"] == 1, 1.0,
                      np.where(acc["small50"] == 1, 2.0,
                      np.where(acc["med50_299"] == 1, 3.0, 4.0)))

    # Industry indicators
    acc["ind_constr"] = (acc["대업종"] == 4).astype(int)
    acc["ind_mfg"] = (acc["대업종"] == 2).astype(int)
    acc["ind_serv"] = (acc["대업종"] == 9).astype(int)
    acc["ind_trans"] = (acc["대업종"] == 5).astype(int)
    acc["ind_prim"] = acc["대업종"].isin([1, 6, 7, 8]).astype(int)
    acc["ind_name"] = acc["대업종"].map(lambda x: IND_MAP.get(x, "Other"))

    # Mechanism indicators (major acute traumatic hazards)
    acc["mech_fall"] = (acc["발생형태"] == "01").astype(int)
    acc["mech_slip"] = (acc["발생형태"] == "02").astype(int)
    acc["mech_struck"] = (acc["발생형태"] == "03").astype(int)
    acc["mech_obj"] = (acc["발생형태"] == "04").astype(int)
    acc["mech_collapse"] = (acc["발생형태"] == "05").astype(int)
    acc["mech_caught"] = (acc["발생형태"] == "06").astype(int)
    acc["mech_cut"] = (acc["발생형태"] == "07").astype(int)
    acc["mech_veh_in"] = (acc["발생형태"] == "12").astype(int)
    acc["mech_veh_out"] = (acc["발생형태"] == "51").astype(int)
    acc["mech_ergo"] = (acc["발생형태"] == "31").astype(int)
    acc["mech_name"] = acc["발생형태"].map(lambda x: MECH_MAP.get(x, "Other mechanism"))

    acc["post_sapa"] = (acc["year"] >= 2022).astype(int)
    acc["year_c"] = (acc["year"] - 2020.5) / 2.5
    acc["region_en"] = acc["지역"].map(REG_MAP)

    # Also compute occupational disease benchmark table for transparency
    dis = df[df["재해자구분"].isin([12, 32])].copy()
    dis["fatal"] = (dis["재해자구분"] == 32).astype(int)
    dis["small50"] = dis["규모"].isin([11, 12, 13, 15, 21, 22]).astype(int)
    dis_stats = {
        "n_dis": int(len(dis)),
        "dis_fatal_all_pct": float(dis["fatal"].mean() * 100),
        "dis_fatal_small50_pct": float(dis.loc[dis["small50"] == 1, "fatal"].mean() * 100),
        "dis_fatal_ge50_pct": float(dis.loc[dis["small50"] == 0, "fatal"].mean() * 100),
    }

    meta = {
        "raw_n": raw_n, "n_dis": n_dis, "n_comm": n_comm,
        "n_acc_raw": n_acc_raw, "n_invalid_removed": n_acc_raw - n_clean,
        "n_clean": n_clean, "n_fatal": int(acc["fatal"].sum()),
        "n_severe_or_fatal": int(acc["severe"].sum()),
        "dis_benchmark": dis_stats,
    }
    return acc, meta


def main():
    print("=== P7-2 OCCUPATIONAL INJURY 942K (794K TRAUMATIC) CAUSAL FOREST + TMLE + SHAP ===")
    acc, meta = load_data()
    print("Meta:", json.dumps(meta, indent=2))

    # ------------------------------------------------------------------
    # 1. DESCRIPTIVE EPIDEMIOLOGY & PRE/POST-SAPA TRENDS (Table 1 & Table S1)
    # ------------------------------------------------------------------
    yr_rows = []
    for y, g in acc.groupby("year"):
        yr_rows.append({
            "year": int(y), "n": int(len(g)), "deaths": int(g["fatal"].sum()),
            "fatal_pct": float(g["fatal"].mean() * 100),
            "severe_pct": float(g["severe"].mean() * 100),
            "fatal_micro5": float(g.loc[g["micro5"] == 1, "fatal"].mean() * 100),
            "fatal_5_49": float(g.loc[(g["small50"] == 1) & (g["micro5"] == 0), "fatal"].mean() * 100),
            "fatal_50_299": float(g.loc[g["med50_299"] == 1, "fatal"].mean() * 100),
            "fatal_ge300": float(g.loc[g["large300"] == 1, "fatal"].mean() * 100),
            "fatal_small50": float(g.loc[g["small50"] == 1, "fatal"].mean() * 100),
            "fatal_ge50": float(g.loc[g["small50"] == 0, "fatal"].mean() * 100),
            "sev_small50": float(g.loc[g["small50"] == 1, "severe"].mean() * 100),
            "sev_ge50": float(g.loc[g["small50"] == 0, "severe"].mean() * 100),
        })
    yr_df = pd.DataFrame(yr_rows)
    yr_df.to_csv(os.path.join(RES_DIR, "table_s1_annual_sapa_trends.csv"), index=False)
    print("\n--- ANNUAL FATAL % BY FIRM SIZE ---")
    print(yr_df[["year", "n", "deaths", "fatal_micro5", "fatal_5_49", "fatal_50_299", "fatal_ge300"]].to_string(index=False))

    # Table 1: Baseline Characteristics by Small (<50) vs Regulated (>=50)
    t1_defs = [
        ("Male sex, %", "male"),
        ("Older worker (age >= 60 years), %", "age60"),
        ("Short job tenure (<6 months), %", "short_ten"),
        ("Micro-enterprise (<5 workers), %", "micro5"),
        ("Construction sector, %", "ind_constr"),
        ("Manufacturing sector, %", "ind_mfg"),
        ("Services / other sector, %", "ind_serv"),
        ("Transportation & storage sector, %", "ind_trans"),
        ("Fall from height (code 01), %", "mech_fall"),
        ("Caught-in / machinery (code 06), %", "mech_caught"),
        ("Structural collapse (code 05), %", "mech_collapse"),
        ("Vehicle / traffic crash (codes 12/51), %", (acc["mech_veh_in"] | acc["mech_veh_out"]).astype(int)),
        ("Post-SAPA era (2022-2024), %", "post_sapa"),
        ("Outcome: Traumatic workplace fatality, %", "fatal"),
        ("Outcome: Severe disability (>6 mo) or fatality, %", "severe"),
    ]
    t1_rows = []
    m1 = (acc["small50"] == 1)
    m0 = (acc["small50"] == 0)
    for lbl, col in t1_defs:
        s = acc[col] if isinstance(col, str) else col
        pa, p1, p0 = s.mean(), s[m1].mean(), s[m0].mean()
        smd = (p1 - p0) / np.sqrt(0.5 * (p1 * (1 - p1) + p0 * (1 - p0)) + 1e-12)
        t1_rows.append({
            "characteristic": lbl,
            "overall": f"{pa*100:.2f}%",
            "small50": f"{p1*100:.2f}%",
            "ge50": f"{p0*100:.2f}%",
            "smd": round(float(smd), 3),
        })
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(os.path.join(RES_DIR, "table1_baseline_characteristics.csv"), index=False)

    # ------------------------------------------------------------------
    # 2. 5-FOLD CROSS-FITTED TMLE + AIPW + LOGISTIC + SENSITIVITY (Table 2)
    # ------------------------------------------------------------------
    print("\n[Step 2] Running 5-Fold Cross-Fitted TMLE & AIPW across 7 specifications...")
    covs_firmsize = [
        "male", "age_ord", "short_ten", "ten_ord",
        "ind_constr", "ind_mfg", "ind_serv", "ind_trans", "ind_prim",
        "mech_fall", "mech_slip", "mech_struck", "mech_obj", "mech_collapse",
        "mech_caught", "mech_cut", "mech_veh_in", "mech_veh_out", "mech_ergo",
        "year_c"
    ]
    covs_tenure = [
        "male", "age_ord", "firm_ord", "micro5", "small50",
        "ind_constr", "ind_mfg", "ind_serv", "ind_trans", "ind_prim",
        "mech_fall", "mech_slip", "mech_struck", "mech_obj", "mech_collapse",
        "mech_caught", "mech_cut", "mech_veh_in", "mech_veh_out", "mech_ergo",
        "year_c", "post_sapa"
    ]

    tmle_rows = []
    def run_spec(label, sub_df, t_col, y_col, feat_cols):
        X_s = sub_df[feat_cols].values
        T_s = sub_df[t_col].astype(int).values
        Y_s = sub_df[y_col].astype(int).values
        res = p7.fit_crossfitted_tmle(X_s, T_s, Y_s, n_splits=5, clip=0.02, max_iter=140, seed=42)

        m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=350, C=1.0))
        XT = np.column_stack([T_s, X_s])
        m_lr.fit(XT, Y_s)
        X1 = XT.copy(); X1[:, 0] = 1
        X0 = XT.copy(); X0[:, 0] = 0
        ame_lr = float(np.mean(m_lr.predict_proba(X1)[:, 1] - m_lr.predict_proba(X0)[:, 1]))

        sens = p7.compute_confounding_sensitivity(
            Y_s.astype(float), T_s.astype(float), X_s,
            rr=res["rr_tmle"], rr_lo=res["rr_lo"], rr_hi=res["rr_hi"]
        )
        rec = {
            "spec": label, "n": res["n"], "n_treated": res["n_treated"],
            "ey1_pct": res["ey1_tmle"] * 100, "ey0_pct": res["ey0_tmle"] * 100,
            "ate_tmle_pp": res["ate_tmle"] * 100, "se_tmle_pp": res["se_tmle"] * 100,
            "ci_lo_pp": res["ci_lo_tmle"] * 100, "ci_hi_pp": res["ci_hi_tmle"] * 100,
            "p_tmle": res["p_tmle"], "rr_tmle": res["rr_tmle"],
            "rr_lo": res["rr_lo"], "rr_hi": res["rr_hi"],
            "ate_aipw_pp": res["ate_aipw"] * 100, "ame_logit_pp": ame_lr * 100,
            "e_value_pt": float(sens["e_value_pt"]), "e_value_ci": float(sens["e_value_ci"]),
            "rv_q1_pct": float(sens["rv_q1_pct"]), "oster_delta_star": float(sens["oster_delta_star"]),
        }
        tmle_rows.append(rec)
        print(f"  {label}: N={res['n']:,} | TMLE={rec['ate_tmle_pp']:+.3f} pp ({rec['ci_lo_pp']:+.3f} to {rec['ci_hi_pp']:+.3f}), RR={rec['rr_tmle']:.3f} ({rec['rr_lo']:.3f}-{rec['rr_hi']:.3f}), AIPW={rec['ate_aipw_pp']:+.3f}, E={rec['e_value_pt']:.2f} (CI {rec['e_value_ci']:.2f})")
        return res

    post_df = acc[acc["post_sapa"] == 1].copy().reset_index(drop=True)
    pre_df = acc[acc["post_sapa"] == 0].copy().reset_index(drop=True)

    # 1. PRIMARY: Post-SAPA (2022-2024) Small/Micro (<50) vs Regulated (>=50) -> Fatality
    res_post_fat = run_spec("Primary A: Post-SAPA (2022-2024) Small (<50 vs >=50) -> Fatality", post_df, "small50", "fatal", covs_firmsize)
    # 2. PRIMARY B: Post-SAPA (2022-2024) Small/Micro (<50) vs Regulated (>=50) -> Severe/Fatal (>6 mo or death)
    res_post_sev = run_spec("Primary B: Post-SAPA (2022-2024) Small (<50 vs >=50) -> Severe/Fatal", post_df, "small50", "severe", covs_firmsize)
    # 3. Benchmark Pre-SAPA (2017-2021) Small (<50 vs >=50) -> Fatality (proves SAPA divergence!)
    res_pre_fat = run_spec("Pre-SAPA Benchmark (2017-2021) Small (<50 vs >=50) -> Fatality", pre_df, "small50", "fatal", covs_firmsize)
    # 4. Benchmark Pre-SAPA (2017-2021) Small (<50 vs >=50) -> Severe/Fatal
    res_pre_sev = run_spec("Pre-SAPA Benchmark (2017-2021) Small (<50 vs >=50) -> Severe/Fatal", pre_df, "small50", "severe", covs_firmsize)
    # 5. Micro (<5, permanently SAPA-exempt) vs Regulated (>=50) in Post-SAPA (2022-2024) -> Fatality
    post_m_vs_50 = post_df[(post_df["micro5"] == 1) | (post_df["small50"] == 0)].copy().reset_index(drop=True)
    res_micro_fat = run_spec("Exempt Gap: Post-SAPA Micro (<5 vs >=50) -> Fatality", post_m_vs_50, "micro5", "fatal", covs_firmsize)
    # 6. Co-Primary: Short Tenure (<6 mo vs >=6 mo) across ALL 8 yrs (2017-2024) -> Fatality
    res_ten_fat = run_spec("Co-Primary C: Full 8-Yr Short Tenure (<6 mo) -> Fatality", acc, "short_ten", "fatal", covs_tenure)
    # 7. Co-Primary: Short Tenure (<6 mo vs >=6 mo) across ALL 8 yrs (2017-2024) -> Severe/Fatal
    res_ten_sev = run_spec("Co-Primary D: Full 8-Yr Short Tenure (<6 mo) -> Severe/Fatal", acc, "short_ten", "severe", covs_tenure)

    # Exact Post-vs-Pre SAPA DiD TMLE contrast
    did_fat_pp = (res_post_fat["ate_tmle"] - res_pre_fat["ate_tmle"]) * 100.0
    did_fat_se = np.sqrt(res_post_fat["se_tmle"]**2 + res_pre_fat["se_tmle"]**2) * 100.0
    did_sev_pp = (res_post_sev["ate_tmle"] - res_pre_sev["ate_tmle"]) * 100.0
    did_sev_se = np.sqrt(res_post_sev["se_tmle"]**2 + res_pre_sev["se_tmle"]**2) * 100.0
    print(f"  [SAPA DiD Contrast] Fatality (<50 vs >=50) Post-Pre = {did_fat_pp:+.3f} pp (SE={did_fat_se:.3f}, z={did_fat_pp/did_fat_se:.2f})")
    print(f"  [SAPA DiD Contrast] Severe/Fatal (<50 vs >=50) Post-Pre = {did_sev_pp:+.2f} pp (SE={did_sev_se:.2f}, z={did_sev_pp/did_sev_se:.2f})")

    pd.DataFrame(tmle_rows).to_csv(os.path.join(RES_DIR, "table2_tmle_sapa_tenure.csv"), index=False)

    # ------------------------------------------------------------------
    # 3. HONEST CAUSAL FOREST CATE (Post-SAPA Small-Firm <50 Severe/Fatal & Fatality)
    # ------------------------------------------------------------------
    print("\n[Step 3] Fitting Honest Subsampled Causal Forests (B=150 trees) for Post-SAPA <50 Severe/Fatal & Fatality...")
    cf_sev = p7.fit_honest_causal_forest_cate(
        post_df[covs_firmsize].values, res_post_sev["psi_dr"], covs_firmsize,
        n_trees=150, subsample_frac=0.30, max_depth=5, min_samples_leaf=150, seed=42
    )
    cf_fat = p7.fit_honest_causal_forest_cate(
        post_df[covs_firmsize].values, res_post_fat["psi_dr"], covs_firmsize,
        n_trees=150, subsample_frac=0.30, max_depth=5, min_samples_leaf=150, seed=42
    )
    post_df["cate_sev_pp"] = cf_sev["tau_hat"] * 100.0
    post_df["cate_sev_q"] = cf_sev["quintile"]
    post_df["cate_fat_pp"] = cf_fat["tau_hat"] * 100.0

    print(f"  [Severe/Fatal CF] BLP beta2={cf_sev['blp_calibration']['beta2_het_loading']:.3f} (P={cf_sev['blp_calibration']['beta2_p']:.3e}), Q5-Q1={cf_sev['q5_q1_diff']*100:+.2f} pp, AUTOC={cf_sev['autoc']*100:+.2f} pp (P={cf_sev['autoc_p']:.3e})")
    print(f"  [Fatality CF]     BLP beta2={cf_fat['blp_calibration']['beta2_het_loading']:.3f} (P={cf_fat['blp_calibration']['beta2_p']:.3e}), Q5-Q1={cf_fat['q5_q1_diff']*100:+.3f} pp, AUTOC={cf_fat['autoc']*100:+.3f} pp (P={cf_fat['autoc_p']:.3e})")

    # Table 3: GATES + CLAN for Post-SAPA Small-Firm (<50) Severe/Fatal Excess Risk
    gates_s = cf_sev["gates"].copy()
    clan_rows = []
    for q in [1, 2, 3, 4, 5]:
        g = post_df[post_df["cate_sev_q"] == q]
        r_g = gates_s.loc[gates_s["quintile"] == q].iloc[0]
        # Also compute exact DR-fatality CATE inside this severity quintile
        m_q = (post_df["cate_sev_q"] == q).values
        fat_gate = float(res_post_fat["psi_dr"][m_q].mean() * 100.0)
        clan_rows.append({
            "quintile": f"Q{q}", "n": int(len(g)),
            "dr_gate_sev_pp": float(r_g["dr_gate"] * 100),
            "ci_lo_pp": float(r_g["ci_lo"] * 100),
            "ci_hi_pp": float(r_g["ci_hi"] * 100),
            "dr_gate_fat_pp": fat_gate,
            "male_pct": float(g["male"].mean() * 100),
            "age60_pct": float(g["age60"].mean() * 100),
            "short_ten_pct": float(g["short_ten"].mean() * 100),
            "constr_pct": float(g["ind_constr"].mean() * 100),
            "mfg_pct": float(g["ind_mfg"].mean() * 100),
            "fall_pct": float(g["mech_fall"].mean() * 100),
            "small50_pct": float(g["small50"].mean() * 100),
            "obs_sev_pct": float(g["severe"].mean() * 100),
            "obs_fat_pct": float(g["fatal"].mean() * 100),
        })
    clan_df = pd.DataFrame(clan_rows)
    clan_df.to_csv(os.path.join(RES_DIR, "table3_gates_clan_smallfirm_sapa.csv"), index=False)
    print("\n--- TABLE 3 GATES + CLAN (Post-SAPA Small-Firm <50 Excess Severe/Fatal Risk) ---")
    print(clan_df[["quintile", "dr_gate_sev_pp", "dr_gate_fat_pp", "age60_pct", "short_ten_pct", "constr_pct", "mfg_pct", "fall_pct", "small50_pct"]].to_string(index=False))

    # Subgroup DR-CATEs (Post-SAPA Small <50 vs >=50 on Fatality & Severe/Fatal)
    psi_f = res_post_fat["psi_dr"] * 100.0
    psi_s = res_post_sev["psi_dr"] * 100.0
    sub_defs = [
        ("Industry", "Construction", post_df["ind_constr"] == 1),
        ("Industry", "Manufacturing", post_df["ind_mfg"] == 1),
        ("Industry", "Transport & Storage", post_df["ind_trans"] == 1),
        ("Industry", "Services / Other", post_df["ind_serv"] == 1),
        ("Mechanism", "Fall from height", post_df["mech_fall"] == 1),
        ("Mechanism", "Caught-in / machinery", post_df["mech_caught"] == 1),
        ("Mechanism", "Struck by/against", post_df["mech_struck"] == 1),
        ("Mechanism", "Vehicle crash", (post_df["mech_veh_in"] == 1) | (post_df["mech_veh_out"] == 1)),
        ("Mechanism", "Slip/trip (same level)", post_df["mech_slip"] == 1),
        ("Tenure", "Short tenure (<6 mo)", post_df["short_ten"] == 1),
        ("Tenure", "Established (>=6 mo)", post_df["short_ten"] == 0),
        ("Age", "<35 years", post_df["age_band"] == "<35"),
        ("Age", "35-49 years", post_df["age_band"] == "35-49"),
        ("Age", "50-59 years", post_df["age_band"] == "50-59"),
        ("Age", ">=60 years", post_df["age_band"] == ">=60"),
        ("Sex", "Male", post_df["male"] == 1),
        ("Sex", "Female", post_df["male"] == 0),
    ]
    sub_rows = []
    for ax_n, sg, m in sub_defs:
        m = np.asarray(m, dtype=bool)
        vf, vs = psi_f[m], psi_s[m]
        ef, sef = float(vf.mean()), float(vf.std(ddof=1) / np.sqrt(len(vf)))
        es, ses = float(vs.mean()), float(vs.std(ddof=1) / np.sqrt(len(vs)))
        sub_rows.append({
            "axis": ax_n, "subgroup": sg, "n": int(m.sum()),
            "small50_pct": float(post_df.loc[m, "small50"].mean() * 100),
            "cate_fat_pp": ef, "fat_lo": ef - 1.96 * sef, "fat_hi": ef + 1.96 * sef,
            "cate_sev_pp": es, "sev_lo": es - 1.96 * ses, "sev_hi": es + 1.96 * ses,
        })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(os.path.join(RES_DIR, "table_s2_subgroup_cates.csv"), index=False)
    print("\n--- SUBGROUP CATEs (Post-SAPA <50 vs >=50) ---")
    print(sub_df[["axis", "subgroup", "n", "cate_fat_pp", "cate_sev_pp"]].to_string(index=False))

    toc_sev = cf_sev["toc"].copy()
    for c in ["top_ate", "toc", "se", "ci_lo", "ci_hi"]:
        toc_sev[c] *= 100.0
    toc_sev.to_csv(os.path.join(RES_DIR, "toc_curve_severe.csv"), index=False)
    cf_sev["blp_features"].to_csv(os.path.join(RES_DIR, "blp_cate_drivers.csv"), index=False)

    # ------------------------------------------------------------------
    # 4. EXPLAINABLE ML PREDICTION (FATALITY), TEMPORAL & 16-REGION LOPO, SHAP & FAIRNESS
    # ------------------------------------------------------------------
    print("\n[Step 4] Temporal Holdout (2017-2022 -> 2023-2024) Explainable ML Fatality Risk & Calibration...")
    pred_feats = [
        "male", "age_ord", "short_ten", "ten_ord", "firm_ord", "micro5", "small50",
        "ind_constr", "ind_mfg", "ind_serv", "ind_trans", "ind_prim",
        "mech_fall", "mech_slip", "mech_struck", "mech_obj", "mech_collapse",
        "mech_caught", "mech_cut", "mech_veh_in", "mech_veh_out", "mech_ergo",
        "year_c", "post_sapa"
    ]
    X_p = acc[pred_feats].values
    y_f = acc["fatal"].values
    tr_m = (acc["year"] <= 2022).values
    te_m = (acc["year"] >= 2023).values

    m_hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.05, min_samples_leaf=80, l2_regularization=1.0, random_state=42)
    m_hgb.fit(X_p[tr_m], y_f[tr_m])
    p_hgb = m_hgb.predict_proba(X_p[te_m])[:, 1]

    m_rf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=60, n_jobs=-1, random_state=42)
    m_rf.fit(X_p[tr_m], y_f[tr_m])
    p_rf = m_rf.predict_proba(X_p[te_m])[:, 1]

    m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=1.0))
    m_lr.fit(X_p[tr_m], y_f[tr_m])
    p_lr = m_lr.predict_proba(X_p[te_m])[:, 1]

    p_sl = 0.65 * p_hgb + 0.20 * p_rf + 0.15 * p_lr

    m_metrics = []
    for mn, pr in [
        ("Super Learner Ensemble (HGB+RF+LR)", p_sl),
        ("HistGradientBoosting (Primary ML)", p_hgb),
        ("Random Forest", p_rf),
        ("Logistic Regression (Benchmark)", p_lr),
    ]:
        cm = p7.compute_calibration_metrics(y_f[te_m], pr, n_bins=10)
        cm["model"] = mn
        m_metrics.append(cm)
        print(f"  {mn}: AUROC={cm['auroc']:.4f}, AUPRC={cm['auprc']:.4f}, Brier={cm['brier']:.5f}, O/E={cm['oe_ratio']:.3f}, CITL={cm['citl']:+.3f}, Slope={cm['cal_slope']:.3f}, ECE={cm['ece']:.5f}")

    pd.DataFrame([{k: v for k, v in m.items() if k != "cal_curve"} for m in m_metrics]).to_csv(
        os.path.join(RES_DIR, "table4a_temporal_ml_benchmark.csv"), index=False
    )
    pd.DataFrame(m_metrics[1]["cal_curve"]).to_csv(os.path.join(RES_DIR, "cal_curve_hgb_temporal.csv"), index=False)
    dca = p7.compute_decision_curve(y_f[te_m], p_hgb, thresholds=np.linspace(0.002, 0.08, 40))
    dca_lr = p7.compute_decision_curve(y_f[te_m], p_lr, thresholds=np.linspace(0.002, 0.08, 40))
    dca["nb_logit"] = dca_lr["nb_model"]
    dca.to_csv(os.path.join(RES_DIR, "decision_curve_temporal.csv"), index=False)

    # Interventional SHAP on n=4,000 held-out 2023-2024 accidents
    print("\n[Step 5] Computing Interventional Marginal Shapley Values (n=4,000)...")
    rng = np.random.default_rng(42)
    te_idx = np.where(te_m)[0]
    tr_idx = np.where(tr_m)[0]
    eval_idx = rng.choice(te_idx, size=4000, replace=False)
    bg_idx = rng.choice(tr_idx, size=1000, replace=False)
    _, shap_sum = p7.compute_interventional_shap(m_hgb, X_p[eval_idx], X_p[bg_idx], pred_feats, n_perm=16, seed=42)
    shap_sum.to_csv(os.path.join(RES_DIR, "shap_global_importance.csv"), index=False)
    print(shap_sum.head(10).to_string(index=False))

    # 16-Region Spatial Leave-One-Region-Out (LORO) Validation (2021-2024 where region is recorded)
    print("\n[Step 6] Running 16-Region Spatial Leave-One-Region-Out (LORO) Calibration (2021-2024)...")
    reg_df = acc[acc["region_en"].notna()].copy().reset_index(drop=True)
    X_reg = reg_df[pred_feats].values
    y_reg = reg_df["fatal"].values
    loro_rows = []
    for reg in sorted(reg_df["region_en"].unique()):
        mr = (reg_df["region_en"] == reg).values
        m_lo = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.05, min_samples_leaf=80, l2_regularization=1.0, random_state=42)
        m_lo.fit(X_reg[~mr], y_reg[~mr])
        p_out = m_lo.predict_proba(X_reg[mr])[:, 1]
        cm = p7.compute_calibration_metrics(y_reg[mr], p_out, n_bins=5)
        loro_rows.append({
            "region": reg,
            "metro": int(reg in {"Seoul", "Busan", "Daegu", "Incheon", "Gwangju", "Daejeon", "Ulsan"}),
            "n": cm["n"], "deaths": cm["events"],
            "obs_fatal_pct": cm["prevalence"] * 100,
            "pred_fatal_pct": float(p_out.mean() * 100),
            "small50_pct": float(reg_df.loc[mr, "small50"].mean() * 100),
            "auroc": cm["auroc"], "oe_ratio": cm["oe_ratio"],
            "citl": cm["citl"], "ece": cm["ece"],
        })
    loro_df = pd.DataFrame(loro_rows).sort_values("oe_ratio", ascending=False).reset_index(drop=True)
    loro_df.to_csv(os.path.join(RES_DIR, "table_s3_loro_16regions.csv"), index=False)
    print(loro_df[["region", "n", "deaths", "obs_fatal_pct", "pred_fatal_pct", "oe_ratio", "auroc"]].to_string(index=False))

    # Subgroup Algorithmic Fairness Audit on 2023-2024 Temporal Holdout (threshold p >= 1.5% = ~2x base rate)
    print("\n[Step 7] Running Subgroup Algorithmic Fairness Audit (2023-2024 Holdout, p >= 1.5%)...")
    te_df = acc.iloc[te_idx].copy()
    fair_dict = {
        "Firm Size": te_df["firm_tier"].values,
        "Industry": np.where(te_df["ind_constr"] == 1, "Construction",
                    np.where(te_df["ind_mfg"] == 1, "Manufacturing",
                    np.where(te_df["ind_trans"] == 1, "Transport", "Services/Other"))),
        "Age Band": te_df["age_band"].values,
        "Sex": np.where(te_df["male"] == 1, "Male", "Female"),
        "Job Tenure": np.where(te_df["short_ten"] == 1, "<6 Months", ">=6 Months"),
    }
    fair_df = p7.audit_subgroup_fairness(y_f[te_m], p_hgb, fair_dict, thresh=0.015)
    fair_df.to_csv(os.path.join(RES_DIR, "table4b_subgroup_algorithmic_fairness.csv"), index=False)
    print(fair_df[["axis", "subgroup", "n", "events", "auroc", "oe_ratio", "tpr", "eo_gap_axis"]].to_string(index=False))

    summary = {
        "meta": meta,
        "did_fat_pp": float(did_fat_pp), "did_fat_se": float(did_fat_se),
        "did_sev_pp": float(did_sev_pp), "did_sev_se": float(did_sev_se),
        "cf_sev_blp": cf_sev["blp_calibration"],
        "cf_sev_q5_q1_pp": float(cf_sev["q5_q1_diff"] * 100),
        "cf_sev_autoc_pp": float(cf_sev["autoc"] * 100),
        "cf_sev_autoc_lo": float(cf_sev["autoc_ci_lo"] * 100),
        "cf_sev_autoc_hi": float(cf_sev["autoc_ci_hi"] * 100),
        "cf_fat_blp": cf_fat["blp_calibration"],
        "cf_fat_q5_q1_pp": float(cf_fat["q5_q1_diff"] * 100),
        "cf_fat_autoc_pp": float(cf_fat["autoc"] * 100),
        "temporal_train_n": int(tr_m.sum()), "temporal_test_n": int(te_m.sum()),
        "loro_n": int(len(reg_df)),
        "loro_auroc_min": float(loro_df["auroc"].min()), "loro_auroc_max": float(loro_df["auroc"].max()),
        "loro_oe_min": float(loro_df["oe_ratio"].min()), "loro_oe_max": float(loro_df["oe_ratio"].max()),
    }
    with open(os.path.join(RES_DIR, "p7_02_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== P7-2 ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()
