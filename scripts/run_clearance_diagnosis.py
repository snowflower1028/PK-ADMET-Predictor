"""Clearance 과소예측 원인 규명 (Propranolol & Metoprolol).

  python scripts/run_clearance_diagnosis.py

네 가지 층위로 간 청소율(CL) 과소예측의 원인을 정량 분해한다.
1. TDC `Clearance_Microsome_AZ` 분포·절단(censoring) 감사
   - 하한 3.0 (26.0%), 상한 150.0 (7.6%), 극심한 우편향(중앙값 12.7 vs 평균 34.2)
2. 테스트셋 보정(calibration) 감사: RF (MSE) vs GIN+desc (Huber loss)
   - GIN+desc가 Spearman 순위상관은 높지만(0.562 vs 0.506), 우편향 데이터에서
     Huber loss가 조건부 중앙값 쪽으로 수축시켜 고청소율 구간의 절대 크기를
     RF보다 더 크게 과소예측함을 검증한다.
3. 인체 IV 관측치에서 역산한 필요 CLint,u vs 데이터셋 상한 비교
   - Propranolol: 필요 HLM 환산 CLint,u ≈ 198 uL/min/mg -> 데이터셋 상한(150) 초과
   - Metoprolol : 필요 HLM 환산 CLint,u ≈ 52 uL/min/mg  -> 범위 안이지만
     최근접 유사체(Tanimoto 0.68, Y=3.0) + PPBR 저결합 실패 + HLM IVIVE 과소예측이 중첩
4. 단계별 요인 분해(waterfall):
   RF a priori -> GIN+desc -> +fu_inc -> +B/P -> +문헌 fu_p -> +경험적 IVIVE 스케일링(SF)
   각 단계의 CL, t1/2, IV AUC GMFE, 정상상태 PO AUC GMFE 변화를 표·그림으로 저장한다.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pbpk.model import (  # noqa: E402
    PHYS,
    fu_inc_hallifax,
    params_from_admet,
    simulate,
)
from pbpk.observed import load_curves as load_propranolol, select as select_prop  # noqa: E402
from pbpk.observed_metoprolol import (  # noqa: E402
    load_curves as load_metoprolol,
    select as select_meto,
)
from scripts.run_pbpk_models import compare_iv, compare_po, summarize_table  # noqa: E402
from src.baseline import make_model as make_tree_model  # noqa: E402
from src.config import RESULTS_DIR, SEEDS  # noqa: E402
from src.data import get_group, load_task, xy  # noqa: E402
from src.features import featurize  # noqa: E402
from src.train import TrainConfig, train_one_seed  # noqa: E402
from src.utils import set_seed  # noqa: E402

# 문헌 참조값 (출처: Obach 1999 DMD 27:1350; Riley et al. 2005; Hallifax et al. 2010;
# Wood et al. 2017 DMD 45:1178; Regardh & Johnsson 1980; TDC PPBR_AZ 라벨)
LIT_REF = {
    "Propranolol": {
        "ppbr_pct": 82.51,     # TDC PPBR_AZ 자체 라벨 4건 평균 (문헌 85~90%, fu 0.10~0.18)
        "bp_ratio": 0.89,      # 혈액/혈장비 (Obach 1999)
        "hlm_clint_app": 35.0, # 전형적 HLM CLint,app (uL/min/mg, 문헌 범위 25~50)
        "iv_cl_obs_median": 61.0,
        "iv_cl_obs_range": (37.2, 66.6),
        "primary_dose_mg": 80.0,
    },
    "Metoprolol": {
        "ppbr_pct": 11.0,      # 문헌 혈장단백결합 ~10~12% (fu ≈ 0.89)
        "bp_ratio": 1.10,      # 혈액/혈장비 (Regardh 1980 / Obach 1999)
        "hlm_clint_app": 18.0, # 전형적 HLM CLint,app (uL/min/mg, 문헌 범위 12~30)
        "iv_cl_obs_median": 62.6,
        "iv_cl_obs_range": (42.9, 80.6),
        "primary_dose_mg": 78.125,
    },
}

# 간 스케일업 환산 계수: 1 uL/min/mg -> L/h (MPPGL 45 x 1800 g x 60 / 1e6)
IVIVE_FACTOR = PHYS.mppgl_mg_g * PHYS.liver_weight_g * 60.0 / 1e6  # 4.86


def audit_clearance_calibration(seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clearance_Microsome_AZ 공식 test set에서 RF vs GIN+desc의 보정 편향을 측정한다."""
    group = get_group()
    task = "Clearance_Microsome_AZ"

    # test set은 모든 seed에서 동일
    sp0 = load_task(group, task, seed=seeds[0])
    te_smiles, te_y_s = xy(sp0["test"])
    te_y = te_y_s.to_numpy(dtype=np.float64)

    rf_preds, gin_preds = [], []
    x_te_rf = featurize(list(te_smiles), "desc+fp")

    for seed in seeds:
        # 1) RF (1주차와 동일: train+valid)
        set_seed(seed)
        sp = load_task(group, task, seed)
        tr_s, tr_y = xy(sp["train"])
        va_s, va_y = xy(sp["valid"])
        x_tv = featurize(list(tr_s) + list(va_s), "desc+fp")
        y_tv = np.concatenate([tr_y.to_numpy(), va_y.to_numpy()])
        rf = make_tree_model("rf", seed)
        rf.fit(x_tv, y_tv)
        rf_preds.append(rf.predict(x_te_rf))

        # 2) GIN+desc (2주차와 동일)
        _, pred_gin, _, _, _, _ = train_one_seed(
            group, task, "gin+desc", seed, cfg=TrainConfig(), verbose=False
        )
        gin_preds.append(pred_gin)

    rf_mean = np.mean(rf_preds, axis=0)
    gin_mean = np.mean(gin_preds, axis=0)

    # 구간별 요약
    bins = [
        ("all", np.ones_like(te_y, dtype=bool)),
        ("low (Y<=5)", te_y <= 5.0),
        ("mid (5<Y<50)", (te_y > 5.0) & (te_y < 50.0)),
        ("high (Y>=50)", te_y >= 50.0),
        ("very_high (Y>=100)", te_y >= 100.0),
    ]
    rows = []
    for model_name, pred in (("rf (MSE)", rf_mean), ("gin+desc (Huber)", gin_mean)):
        rho = float(spearmanr(te_y, pred).correlation)
        for bname, mask in bins:
            yt, yp = te_y[mask], pred[mask]
            rows.append({
                "model": model_name,
                "bin": bname,
                "n": int(mask.sum()),
                "spearman_all": round(rho, 4),
                "true_mean": round(float(yt.mean()), 2),
                "pred_mean": round(float(yp.mean()), 2),
                "pred_to_true_mean_ratio": round(float(yp.mean() / yt.mean()), 3),
                "true_median": round(float(np.median(yt)), 2),
                "pred_median": round(float(np.median(yp)), 2),
                "mae": round(float(np.mean(np.abs(yp - yt))), 2),
                "mean_signed_error": round(float(np.mean(yp - yt)), 2),
            })

    per_mol = pd.DataFrame({
        "y_true": te_y,
        "pred_rf": rf_mean,
        "pred_gin_desc": gin_mean,
    })
    return pd.DataFrame(rows), per_mol


def required_hlm_clint(cl_obs_L_h: float, fu_p: float, bp: float = 1.0) -> dict:
    """well-stirred 식을 역산해 관측 IV CL을 만드는 데 필요한 HLM CLint,u를 구한다."""
    qh = PHYS.q_hepatic_L_h
    e_h = cl_obs_L_h / qh
    fu_b = fu_p / bp
    fub_clint = qh * cl_obs_L_h / (qh - cl_obs_L_h)
    clint_liver = fub_clint / fu_b
    clint_hlm = clint_liver / IVIVE_FACTOR
    return {
        "E_h_obs": round(e_h, 3),
        "fub_CLint_req_L_h": round(fub_clint, 1),
        "CLint_u_liver_req_L_h": round(clint_liver, 1),
        "CLint_u_hlm_req_uL_min_mg": round(clint_hlm, 1),
    }


def run_decomposition(pred_data: dict) -> pd.DataFrame:
    """단계별 보정 요인을 하나씩 적용하며 IV/PO 지표 변화를 기록한다."""
    df_prop = load_propranolol()
    df_meto = load_metoprolol()

    rows = []
    for drug_name, df_obs, sel in (
        ("Propranolol", df_prop, select_prop),
        ("Metoprolol", df_meto, select_meto),
    ):
        lit = LIT_REF[drug_name]
        logp = pred_data[drug_name]["logp_rdkit"]
        rf_m = {t: pred_data[drug_name]["models"]["rf"][t]["value"] for t in ("Caco2_Wang", "PPBR_AZ", "Clearance_Microsome_AZ")}
        gin_m = {t: pred_data[drug_name]["models"]["gin+desc"][t]["value"] for t in ("Caco2_Wang", "PPBR_AZ", "Clearance_Microsome_AZ")}

        iv_df = sel(df_obs, "iv")
        po_ss = sel(df_obs, "po_ss")

        fu_inc_05 = fu_inc_hallifax(logp, c_mic_mg_mL=0.5)
        fu_inc_10 = fu_inc_hallifax(logp, c_mic_mg_mL=1.0)

        # 인체 IV 관측치 역산
        req_lit = required_hlm_clint(
            lit["iv_cl_obs_median"], 1.0 - lit["ppbr_pct"] / 100.0, lit["bp_ratio"]
        )
        # 문헌 HLM CLint,app + fu_inc(0.5) 대비 필요 IVIVE 경험 배수
        hlm_u_lit = lit["hlm_clint_app"] / fu_inc_05
        sf_emp = req_lit["CLint_u_hlm_req_uL_min_mg"] / hlm_u_lit

        scenarios = [
            ("0_rf_a_priori", rf_m["Caco2_Wang"], rf_m["PPBR_AZ"], rf_m["Clearance_Microsome_AZ"], 1.0, 1.0, "1주차 RF a priori (fu_inc=1, B/P=1)"),
            ("1_gin_desc_a_priori", gin_m["Caco2_Wang"], gin_m["PPBR_AZ"], gin_m["Clearance_Microsome_AZ"], 1.0, 1.0, "2주차 GIN+desc a priori (Huber 수축)"),
            ("2_rf_plus_fu_inc_0.5", rf_m["Caco2_Wang"], rf_m["PPBR_AZ"], rf_m["Clearance_Microsome_AZ"], fu_inc_05, 1.0, f"RF + Hallifax fu_inc({fu_inc_05:.2f} @ 0.5mg/mL)"),
            ("3_rf_plus_fu_inc_1.0", rf_m["Caco2_Wang"], rf_m["PPBR_AZ"], rf_m["Clearance_Microsome_AZ"], fu_inc_10, 1.0, f"RF + Hallifax fu_inc({fu_inc_10:.2f} @ 1.0mg/mL)"),
            ("4_rf_plus_fu_inc_BP", rf_m["Caco2_Wang"], rf_m["PPBR_AZ"], rf_m["Clearance_Microsome_AZ"], fu_inc_05, lit["bp_ratio"], f"RF + fu_inc(0.5) + 문헌 B/P({lit['bp_ratio']})"),
            ("5_rf_clint_plus_lit_fu", rf_m["Caco2_Wang"], lit["ppbr_pct"], rf_m["Clearance_Microsome_AZ"], fu_inc_05, lit["bp_ratio"], f"RF CLint + 문헌 fu({1-lit['ppbr_pct']/100:.2f}) + fu_inc + B/P"),
            ("6_lit_invitro_standard_ivive", rf_m["Caco2_Wang"], lit["ppbr_pct"], lit["hlm_clint_app"], fu_inc_05, lit["bp_ratio"], f"문헌 HLM CLint({lit['hlm_clint_app']}) + 문헌 fu + fu_inc + B/P"),
            ("7_rf_plus_emp_ivive_3.5x", rf_m["Caco2_Wang"], rf_m["PPBR_AZ"], rf_m["Clearance_Microsome_AZ"] * 3.5, fu_inc_05, lit["bp_ratio"], "RF + fu_inc + B/P + 경험적 HLM IVIVE 보정(3.5x, Wood 2017)"),
            ("8_lit_plus_emp_ivive_sf", rf_m["Caco2_Wang"], lit["ppbr_pct"], lit["hlm_clint_app"] * sf_emp, fu_inc_05, lit["bp_ratio"], f"문헌 HLM x {sf_emp:.1f}x (관측 IV CL 정합점)"),
        ]

        for sname, caco2, ppbr, clint_hlm, f_inc, bp, desc in scenarios:
            phys = replace(PHYS, blood_plasma_ratio=bp)
            par = params_from_admet(
                caco2, ppbr, clint_hlm, logp, phys=phys, fu_inc=f_inc
            )
            # IV 평가
            iv_comp = compare_iv_with_phys(par, phys, iv_df, sname)
            iv_sum = summarize_table(iv_comp)
            # PO steady-state 평가 (Propranolol 절편 -1.5544 조건에서 축적 왜곡 해소 여부 확인)
            par_po = params_from_admet(
                caco2, ppbr, clint_hlm, logp, phys=phys,
                fu_inc=f_inc, peff_intercept=-1.5544,
            )
            ss_comp = compare_po_with_phys(par_po, phys, po_ss, sname, "po_ss")
            ss_sum = summarize_table(ss_comp)

            rows.append({
                "drug": drug_name,
                "scenario": sname,
                "description": desc,
                "ppbr_pct": round(ppbr, 2),
                "fu_p": round(par.fu, 4),
                "bp_ratio": bp,
                "fu_b": round(par.fu / bp, 4),
                "fu_inc": round(f_inc, 3),
                "clint_hlm_input": round(clint_hlm, 2),
                "clint_u_liver_L_h": round(par.clint_L_h, 1),
                "fub_clint_L_h": round((par.fu / bp) * par.clint_L_h, 1),
                "E_h": round(par.hepatic_extraction(phys), 3),
                "CL_sim_L_h": round(par.clearance_L_h(phys), 1),
                "CL_obs_median_L_h": lit["iv_cl_obs_median"],
                "CL_ratio_sim_to_obs": round(par.clearance_L_h(phys) / lit["iv_cl_obs_median"], 3),
                "thalf_sim_h": iv_sum["thalf_sim_h"],
                "thalf_obs_median_h": iv_sum["thalf_obs_median_h"],
                "iv_auc_gmfe": iv_sum["auc_gmfe"],
                "po_ss_auc_gmfe_at_cal": ss_sum["auc_gmfe"],
                "po_ss_auc_bias_at_cal": ss_sum["auc_bias"],
                "req_hlm_clint_u": req_lit["CLint_u_hlm_req_uL_min_mg"],
            })

    return pd.DataFrame(rows)


def compare_iv_with_phys(par, phys, df: pd.DataFrame, mode: str) -> pd.DataFrame:
    from scripts.run_pbpk_models import curve_meta, observed_metrics, quantifiable, terminal_half_life, window_auc
    ref = simulate(par, 10.0, "IV", t_end_h=72.0, n_points=1200, phys=phys)
    tail = ref["time_h"] >= 24.0
    thalf_sim = terminal_half_life(ref["time_h"][tail], ref["conc_ug_L"][tail], n_tail=200)
    cl_sim = par.clearance_L_h(phys)
    rows = []
    for _, d in df.groupby("curve_id", sort=False):
        meta = curve_meta(d)
        obs = observed_metrics(d)
        sim = simulate(par, float(meta["dose_mg"]), "IV", obs["t_last"], 1200,
                       phys=phys, infusion_h=float(meta["infusion_h"]))
        auc_sim = window_auc(sim["time_h"], sim["conc_ug_L"], obs["t_first"], obs["t_last"])
        dq = quantifiable(d)
        t_obs, c_obs = dq["time_h"].to_numpy(), dq["conc_ug_L"].to_numpy()
        thalf_obs = terminal_half_life(t_obs, c_obs, n_tail=4)
        ke = np.log(2.0) / thalf_obs if np.isfinite(thalf_obs) and thalf_obs > 0 else np.nan
        tail_auc = (c_obs[-1] / ke) if np.isfinite(ke) else np.nan
        pre_auc = 0.5 * t_obs[0] * c_obs[0] if meta["infusion_h"] > 0 and t_obs[0] <= meta["infusion_h"] else 0.0
        auc_inf_obs = obs["auc_obs"] + pre_auc + tail_auc
        cl_obs = (float(meta["dose_mg"]) * 1000.0 / auc_inf_obs) if np.isfinite(auc_inf_obs) else np.nan
        rows.append({
            "mode": mode, "dataset": "iv", "curve_id": meta["curve_id"],
            "study": meta["study"], "auc_fold": auc_sim / obs["auc_obs"],
            "thalf_obs_h": thalf_obs, "thalf_sim_h": thalf_sim,
            "cl_obs_L_h": cl_obs, "cl_sim_L_h": cl_sim,
        })
    return pd.DataFrame(rows)


def compare_po_with_phys(par, phys, df: pd.DataFrame, mode: str, dataset: str) -> pd.DataFrame:
    from pbpk.model import simulate_steady_state
    from scripts.run_pbpk_models import curve_meta, observed_metrics, window_auc
    rows = []
    for _, d in df.groupby("curve_id", sort=False):
        meta = curve_meta(d)
        obs = observed_metrics(d)
        sim = simulate_steady_state(par, float(meta["dose_mg"]), float(meta["tau_h"]),
                                    obs["t_last"], 1200, phys=phys)
        auc_sim = window_auc(sim["time_h"], sim["conc_ug_L"], obs["t_first"], obs["t_last"])
        rows.append({
            "mode": mode, "dataset": dataset, "curve_id": meta["curve_id"],
            "study": meta["study"], "cmax_fold": sim["cmax_ug_L"] / obs["cmax_obs"],
            "tmax_obs": obs["tmax_obs"], "tmax_sim": sim["tmax_h"],
            "auc_fold": auc_sim / obs["auc_obs"],
        })
    return pd.DataFrame(rows)


def make_figure(
    per_mol: pd.DataFrame,
    decomp: pd.DataFrame,
    pred_data: dict,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    group = get_group()
    sp = load_task(group, "Clearance_Microsome_AZ", seed=1)
    y_all = pd.concat([sp["train"], sp["valid"], sp["test"]])["Y"].to_numpy()

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # --- Panel A: TDC Clearance_Microsome_AZ distribution & censoring ---
    ax = axes[0]
    ax.hist(y_all, bins=30, range=(0, 155), color="#B0C4DE", edgecolor="#4C72B0", alpha=0.85)
    ax.axvline(np.median(y_all), color="#222222", ls="--", lw=1.4, label=f"Median ({np.median(y_all):.1f})")
    ax.axvline(np.mean(y_all), color="#4C72B0", ls=":", lw=1.6, label=f"Mean ({np.mean(y_all):.1f})")
    ax.axvline(150.0, color="#C44E52", ls="-", lw=1.8, label="Assay ceiling (150)")
    # Mark RF / GIN predictions & required in vivo HLM CLint
    prop_rf = pred_data["Propranolol"]["models"]["rf"]["Clearance_Microsome_AZ"]["value"]
    prop_gin = pred_data["Propranolol"]["models"]["gin+desc"]["Clearance_Microsome_AZ"]["value"]
    meto_rf = pred_data["Metoprolol"]["models"]["rf"]["Clearance_Microsome_AZ"]["value"]
    meto_gin = pred_data["Metoprolol"]["models"]["gin+desc"]["Clearance_Microsome_AZ"]["value"]
    ax.annotate("Prop RF (33.8)", xy=(prop_rf, 160), xytext=(45, 220),
                arrowprops=dict(arrowstyle="->", color="#4C72B0"), fontsize=8, color="#4C72B0")
    ax.annotate("Prop GIN (14.2)\nMeto GIN (8.7)", xy=(prop_gin, 120), xytext=(45, 160),
                arrowprops=dict(arrowstyle="->", color="#DD8452"), fontsize=8, color="#DD8452")
    ax.annotate("Prop in vivo req\n(198 > ceiling!)", xy=(150, 90), xytext=(88, 255),
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.5), fontsize=8.5,
                color="#C44E52", fontweight="bold")
    ax.annotate("Meto in vivo req (52)", xy=(52.3, 60), xytext=(62, 110),
                arrowprops=dict(arrowstyle="->", color="#55A868", lw=1.3), fontsize=8, color="#2E7D32")
    ax.set_xlim(0, 162)
    ax.set_xlabel("Clearance_Microsome_AZ (uL/min/mg)")
    ax.set_ylabel("Count (n = 1,102)")
    ax.set_title("A. TDC Censoring (26% @ 3, 7.6% @ 150)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.2)

    # --- Panel B: Test-set calibration (RF vs GIN+desc by observed quartile/bin) ---
    ax = axes[1]
    edges = [0, 5, 20, 50, 100, 160]
    labels_b = ["<=5", "5-20", "20-50", "50-100", ">=100"]
    x_pos = np.arange(len(labels_b))
    true_m, rf_m, gin_m = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (per_mol["y_true"] > lo) & (per_mol["y_true"] <= hi)
        true_m.append(per_mol.loc[m, "y_true"].mean())
        rf_m.append(per_mol.loc[m, "pred_rf"].mean())
        gin_m.append(per_mol.loc[m, "pred_gin_desc"].mean())
    w = 0.26
    ax.bar(x_pos - w, true_m, width=w, label="Observed test mean", color="#888888")
    ax.bar(x_pos, rf_m, width=w, label="RF (MSE loss)", color="#4C72B0")
    ax.bar(x_pos + w, gin_m, width=w, label="GIN+desc (Huber loss)", color="#DD8452")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_xlabel("Observed CLint_HLM bin (uL/min/mg)")
    ax.set_ylabel("Mean CLint (uL/min/mg)")
    ax.set_title("B. Test Calibration: High-CLint Compression & Low-End Shift")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Step-by-step CL decomposition (Propranolol vs Metoprolol) ---
    ax = axes[2]
    pick = [
        ("1_gin_desc_a_priori", "GIN+desc\na priori"),
        ("0_rf_a_priori", "RF\na priori"),
        ("4_rf_plus_fu_inc_BP", "RF + fu_inc\n+ B/P"),
        ("5_rf_clint_plus_lit_fu", "+ lit fu_p"),
        ("6_lit_invitro_standard_ivive", "Lit HLM\nstd IVIVE"),
        ("7_rf_plus_emp_ivive_3.5x", "RF + 3.5x\nemp IVIVE"),
    ]
    xp = np.arange(len(pick))
    prop_cl = [decomp.loc[(decomp["drug"] == "Propranolol") & (decomp["scenario"] == k), "CL_sim_L_h"].iloc[0] for k, _ in pick]
    meto_cl = [decomp.loc[(decomp["drug"] == "Metoprolol") & (decomp["scenario"] == k), "CL_sim_L_h"].iloc[0] for k, _ in pick]
    bw = 0.35
    ax.bar(xp - bw / 2, prop_cl, width=bw, label="Propranolol (sim)", color="#4C72B0")
    ax.bar(xp + bw / 2, meto_cl, width=bw, label="Metoprolol (sim)", color="#55A868")
    ax.axhspan(37.2, 66.6, color="#4C72B0", alpha=0.10)
    ax.axhline(61.0, color="#4C72B0", ls="--", lw=1.3, label="Prop IV obs median (61 L/h)")
    ax.axhline(62.6, color="#2E7D32", ls=":", lw=1.6, label="Meto IV obs median (62.6 L/h)")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in pick], fontsize=7.5)
    ax.set_ylabel("Hepatic Clearance CL (L/h)")
    ax.set_title("C. Clearance Gap Decomposition (IV Cross-Check)")
    ax.set_ylim(0, 80)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"그림 저장: {out_path}", flush=True)


def main() -> None:
    pred_path = RESULTS_DIR / "admet_predictions_by_model.json"
    if not pred_path.exists():
        raise FileNotFoundError(
            f"{pred_path}가 없다. 먼저 python scripts/run_pbpk_models.py 를 실행하세요."
        )
    with open(pred_path, encoding="utf-8") as f:
        pred_data = json.load(f)

    print("=== 1. Clearance_Microsome_AZ 테스트셋 보정 감사 (RF vs GIN+desc, 5 seeds) ===", flush=True)
    calib_df, per_mol = audit_clearance_calibration(SEEDS)
    calib_df.to_csv(RESULTS_DIR / "clearance_calibration_audit.csv", index=False)
    print(calib_df.to_string(index=False), flush=True)

    print("\n=== 2. 인체 IV 관측치 역산 (필요 HLM CLint,u) ===", flush=True)
    for drug_name, lit in LIT_REF.items():
        req = required_hlm_clint(lit["iv_cl_obs_median"], 1.0 - lit["ppbr_pct"] / 100.0, lit["bp_ratio"])
        print(f"  {drug_name}: IV CL_obs={lit['iv_cl_obs_median']} L/h, fu_p={1-lit['ppbr_pct']/100:.3f}, "
              f"B/P={lit['bp_ratio']} -> {req}", flush=True)

    print("\n=== 3. 단계별 Clearance 과소예측 요인 분해 ===", flush=True)
    decomp_df = run_decomposition(pred_data)
    decomp_df.to_csv(RESULTS_DIR / "clearance_decomposition.csv", index=False)
    cols = ["drug", "scenario", "fu_b", "fu_inc", "clint_hlm_input",
            "CL_sim_L_h", "CL_obs_median_L_h", "CL_ratio_sim_to_obs",
            "thalf_sim_h", "thalf_obs_median_h", "iv_auc_gmfe", "po_ss_auc_gmfe_at_cal"]
    print(decomp_df[cols].to_string(index=False), flush=True)

    make_figure(per_mol, decomp_df, pred_data, RESULTS_DIR / "clearance_diagnosis.png")


if __name__ == "__main__":
    main()
