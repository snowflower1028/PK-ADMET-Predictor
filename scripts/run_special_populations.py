"""특수군(간경변·비만) PBPK 외삽 검증 (Propranolol).

  python scripts/run_special_populations.py

PBPK 모델의 핵심 장점인 "약물 고유 파라미터는 고정하고, 문헌 기반 병태생리 상수만
바꿔 특수 환자군 PK를 예측"하는 외삽 능력을 두 임상 대조 연구로 검증한다.

1. 간경변 (Taegtmeyer et al., 2014, PLoS One — 시트 23, PO 40 mg & IV 1 mg)
   - Johnson et al. (2010) Simcyp Child-Pugh A/B/C 생리 프리셋 적용
   - 관측 비율(간경변/건강): IV CL 0.50x, IV AUCinf 2.02x, IV t1/2 3.98x,
     PO Cmax 2.17x, PO AUC 4.67x (AUCinf 4.79x)
2. 비만 (Bowman et al., 1986, Br J Clin Pharmacol — 시트 131, IV 10 mg 10분 주입)
   - Ghobadi et al. (2011) / Bowman (1986) 기반 비만(115 kg) 생리 프리셋 적용
   - 관측 비율(비만/건강): IV Cmax 0.50x, AUC(0-8h) 0.77x, AUCinf 1.04x,
     CL 0.96x (유지), t1/2 1.62x (증가)

두 가지 약물 기준선에서 외삽 결과를 나란히 비교한다:
- `rf_cal`: 1주차 RF ADMET 예측 + 3주차 보정 절편(-1.5544), 건강 E_h = 0.274
- `ivive_aligned`: 6주차 진단(fu_inc + B/P=0.89 + 경험적 IVIVE 3.5x, 건강 E_h = 0.633,
  PO Fa ≈ 0.90) — 고추출 약물의 생리적 기전이 복원됐을 때 간경변의 PO/IV 괴리가
  자연스럽게 재현되는지 확인한다.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pbpk.model import (  # noqa: E402
    PHYS,
    Physiology,
    fu_inc_hallifax,
    params_from_admet,
    phys_cirrhosis,
    phys_obese,
    simulate,
)
from pbpk.observed import load_curves as load_propranolol  # noqa: E402
from scripts.run_pbpk_models import (  # noqa: E402
    curve_meta,
    observed_metrics,
    quantifiable,
    terminal_half_life,
    window_auc,
)
from src.config import RESULTS_DIR  # noqa: E402


def obs_summary(d: pd.DataFrame) -> dict:
    meta = curve_meta(d)
    obs = observed_metrics(d)
    dq = quantifiable(d)
    t_arr, c_arr = dq["time_h"].to_numpy(), dq["conc_ug_L"].to_numpy()
    thalf = terminal_half_life(t_arr, c_arr, n_tail=4)
    ke = np.log(2.0) / thalf if np.isfinite(thalf) and thalf > 0 else np.nan
    tail_auc = (c_arr[-1] / ke) if np.isfinite(ke) else np.nan
    pre_auc = (
        0.5 * t_arr[0] * c_arr[0]
        if meta["route"] == "IV" and meta["infusion_h"] > 0 and t_arr[0] <= meta["infusion_h"]
        else 0.0
    )
    auc_inf = obs["auc_obs"] + pre_auc + tail_auc
    dose = float(meta["dose_mg"])
    cl_or_clf = (dose * 1000.0 / auc_inf) if np.isfinite(auc_inf) else np.nan
    return {
        **obs,
        "dose_mg": dose,
        "route": meta["route"],
        "infusion_h": float(meta["infusion_h"]),
        "auc_inf_obs": float(auc_inf),
        "thalf_obs_h": float(thalf),
        "cl_or_clf_obs_L_h": float(cl_or_clf),
    }


def sim_summary(par, phys: Physiology, obs: dict, n_transit: int = 0, mtt_h: float = 1.0) -> dict:
    t_end = max(obs["t_last"], 72.0)
    sim = simulate(
        par, obs["dose_mg"], obs["route"], t_end_h=t_end, n_points=2400,
        phys=phys, infusion_h=obs["infusion_h"], n_transit=n_transit, mtt_h=mtt_h,
    )
    t, c = sim["time_h"], sim["conc_ug_L"]
    auc_win = window_auc(t, c, obs["t_first"], obs["t_last"])
    # 관측 창 내 Cmax (IV 볼루스 t=0 첨두를 피하고 첫 채혈 이후 기준)
    in_win = (t >= obs["t_first"]) & (t <= obs["t_last"])
    cmax_win = float(np.max(c[in_win])) if in_win.any() else sim["cmax_ug_L"]
    tmax_win = float(t[in_win][int(np.argmax(c[in_win]))]) if in_win.any() else sim["tmax_h"]

    # 말단 반감기 (t >= 24h)
    tail = t >= 24.0
    thalf_sim = terminal_half_life(t[tail], c[tail], n_tail=200)
    cl_sim = par.clearance_L_h(phys)
    f_sim = par.bioavailability(phys)
    auc_inf_sim = (
        obs["dose_mg"] * 1000.0 * (f_sim if obs["route"] == "PO" else 1.0) / cl_sim
    )
    return {
        "cmax_sim": cmax_win,
        "tmax_sim": tmax_win,
        "auc_sim": auc_win,
        "auc_inf_sim": float(auc_inf_sim),
        "thalf_sim_h": float(thalf_sim),
        "cl_sim_L_h": float(cl_sim),
        "F_sim": float(f_sim),
        "E_h_sim": float(par.hepatic_extraction(phys)),
        "Vss_sim_L": float(par.vss_L(phys)),
        "time_h": t,
        "conc_ug_L": c,
    }


def build_drug_params(
    baseline: str,
    rf_vals: dict,
    logp: float,
    phys: Physiology,
    fu_scale: float = 1.0,
):
    """건강/환자 생리 조건에 맞는 DrugParams를 만든다. 약물 고유 입력은 고정."""
    base_fu = 1.0 - rf_vals["PPBR_AZ"] / 100.0
    eff_fu = float(np.clip(base_fu * fu_scale, 1e-4, 1.0))
    eff_ppbr = 100.0 * (1.0 - eff_fu)

    if baseline == "rf_cal":
        return params_from_admet(
            rf_vals["Caco2_Wang"], eff_ppbr, rf_vals["Clearance_Microsome_AZ"],
            logp, phys=phys, peff_intercept=-1.5544, fu_inc=1.0,
        ), phys
    if baseline == "ivive_aligned":
        # 6주차 진단에서 규명된 생리적 고추출 기준:
        # fu_inc(0.5 mg/mL) + 문헌 B/P=0.89 + 경험적 HLM IVIVE 3.5x (건강 E_h=0.633),
        # 그리고 고투과성 약물의 실제 흡수분율(Fa ≈ 0.90 -> intercept -1.05) 반영.
        f_inc = fu_inc_hallifax(logp, c_mic_mg_mL=0.5)
        phys_bp = replace(phys, blood_plasma_ratio=0.89)
        return params_from_admet(
            rf_vals["Caco2_Wang"], eff_ppbr, rf_vals["Clearance_Microsome_AZ"] * 3.5,
            logp, phys=phys_bp, peff_intercept=-1.05, fu_inc=f_inc,
        ), phys_bp
    raise ValueError(baseline)


def main() -> None:
    pred_path = RESULTS_DIR / "admet_predictions_by_model.json"
    with open(pred_path, encoding="utf-8") as f:
        pred_data = json.load(f)
    rf_vals = {
        t: pred_data["Propranolol"]["models"]["rf"][t]["value"]
        for t in ("Caco2_Wang", "PPBR_AZ", "Clearance_Microsome_AZ")
    }
    logp = pred_data["Propranolol"]["logp_rdkit"]

    df = load_propranolol()
    obs_map = {
        cid: obs_summary(df[df["curve_id"] == cid])
        for cid in ("23-IV1", "23-IV1-cirrhosis", "23-PO40", "23-PO40-cirrhosis", "131-IV", "131-IV-obese")
    }

    rows = []
    plot_cache: dict = {}

    for baseline in ("rf_cal", "ivive_aligned"):
        # 1) 건강 대조 시뮬레이션
        par_h, phys_h = build_drug_params(baseline, rf_vals, logp, PHYS, fu_scale=1.0)
        sim_h_iv1 = sim_summary(par_h, phys_h, obs_map["23-IV1"])
        sim_h_po40 = sim_summary(par_h, phys_h, obs_map["23-PO40"])
        sim_h_iv10 = sim_summary(par_h, phys_h, obs_map["131-IV"])

        # 2) 간경변 Child-Pugh A / B / C 외삽
        for cp in ("A", "B", "C"):
            p_cirr, fu_s = phys_cirrhosis(cp)
            par_c, phys_c = build_drug_params(baseline, rf_vals, logp, p_cirr, fu_scale=fu_s)

            for route_key, h_cid, p_cid, sim_h in (
                ("IV_1mg", "23-IV1", "23-IV1-cirrhosis", sim_h_iv1),
                ("PO_40mg", "23-PO40", "23-PO40-cirrhosis", sim_h_po40),
            ):
                sim_p = sim_summary(par_c, phys_c, obs_map[p_cid])
                oh, op = obs_map[h_cid], obs_map[p_cid]
                if cp == "B":
                    plot_cache[(baseline, f"cirrhosis_{route_key}")] = (sim_h, sim_p)
                if cp == "C":
                    plot_cache[(baseline, f"cirrhosisC_{route_key}")] = (sim_h, sim_p)

                rows.append({
                    "baseline": baseline,
                    "population": f"cirrhosis_CP-{cp}",
                    "study": "Taegtmeyer 2014",
                    "route_dose": route_key,
                    "E_h_healthy": round(sim_h["E_h_sim"], 3),
                    "E_h_patient": round(sim_p["E_h_sim"], 3),
                    "F_healthy": round(sim_h["F_sim"], 3),
                    "F_patient": round(sim_p["F_sim"], 3),
                    "CL_healthy_sim": round(sim_h["cl_sim_L_h"], 1),
                    "CL_patient_sim": round(sim_p["cl_sim_L_h"], 1),
                    "Vss_healthy_sim": round(sim_h["Vss_sim_L"], 1),
                    "Vss_patient_sim": round(sim_p["Vss_sim_L"], 1),
                    # 관측 vs 예측의 환자/건강 비율 (외삽의 핵심 지표)
                    "obs_cmax_ratio": round(op["cmax_obs"] / oh["cmax_obs"], 2),
                    "sim_cmax_ratio": round(sim_p["cmax_sim"] / sim_h["cmax_sim"], 2),
                    "obs_auc_ratio": round(op["auc_obs"] / oh["auc_obs"], 2),
                    "sim_auc_ratio": round(sim_p["auc_sim"] / sim_h["auc_sim"], 2),
                    "obs_aucinf_ratio": round(op["auc_inf_obs"] / oh["auc_inf_obs"], 2),
                    "sim_aucinf_ratio": round(sim_p["auc_inf_sim"] / sim_h["auc_inf_sim"], 2),
                    "obs_thalf_ratio": round(op["thalf_obs_h"] / oh["thalf_obs_h"], 2),
                    "sim_thalf_ratio": round(sim_p["thalf_sim_h"] / sim_h["thalf_sim_h"], 2),
                    "obs_cl_ratio": round(op["cl_or_clf_obs_L_h"] / oh["cl_or_clf_obs_L_h"], 2),
                    "sim_cl_ratio": round(
                        (sim_p["cl_sim_L_h"] / (sim_p["F_sim"] if "PO" in route_key else 1.0))
                        / (sim_h["cl_sim_L_h"] / (sim_h["F_sim"] if "PO" in route_key else 1.0)),
                        2,
                    ),
                    # 절대 오차 (환자군)
                    "patient_cmax_fold": round(sim_p["cmax_sim"] / op["cmax_obs"], 3),
                    "patient_auc_fold": round(sim_p["auc_sim"] / op["auc_obs"], 3),
                })

        # 3) 비만 (115 kg) 외삽
        p_ob = phys_obese(bw_kg=115.0)
        par_o, phys_o = build_drug_params(baseline, rf_vals, logp, p_ob, fu_scale=1.0)
        sim_o = sim_summary(par_o, phys_o, obs_map["131-IV-obese"])
        plot_cache[(baseline, "obese_IV_10mg")] = (sim_h_iv10, sim_o)
        oh, op = obs_map["131-IV"], obs_map["131-IV-obese"]
        rows.append({
            "baseline": baseline,
            "population": "obese_115kg",
            "study": "Bowman 1986",
            "route_dose": "IV_10mg",
            "E_h_healthy": round(sim_h_iv10["E_h_sim"], 3),
            "E_h_patient": round(sim_o["E_h_sim"], 3),
            "F_healthy": round(sim_h_iv10["F_sim"], 3),
            "F_patient": round(sim_o["F_sim"], 3),
            "CL_healthy_sim": round(sim_h_iv10["cl_sim_L_h"], 1),
            "CL_patient_sim": round(sim_o["cl_sim_L_h"], 1),
            "Vss_healthy_sim": round(sim_h_iv10["Vss_sim_L"], 1),
            "Vss_patient_sim": round(sim_o["Vss_sim_L"], 1),
            "obs_cmax_ratio": round(op["cmax_obs"] / oh["cmax_obs"], 2),
            "sim_cmax_ratio": round(sim_o["cmax_sim"] / sim_h_iv10["cmax_sim"], 2),
            "obs_auc_ratio": round(op["auc_obs"] / oh["auc_obs"], 2),
            "sim_auc_ratio": round(sim_o["auc_sim"] / sim_h_iv10["auc_sim"], 2),
            "obs_aucinf_ratio": round(op["auc_inf_obs"] / oh["auc_inf_obs"], 2),
            "sim_aucinf_ratio": round(sim_o["auc_inf_sim"] / sim_h_iv10["auc_inf_sim"], 2),
            "obs_thalf_ratio": round(op["thalf_obs_h"] / oh["thalf_obs_h"], 2),
            "sim_thalf_ratio": round(sim_o["thalf_sim_h"] / sim_h_iv10["thalf_sim_h"], 2),
            "obs_cl_ratio": round(op["cl_or_clf_obs_L_h"] / oh["cl_or_clf_obs_L_h"], 2),
            "sim_cl_ratio": round(sim_o["cl_sim_L_h"] / sim_h_iv10["cl_sim_L_h"], 2),
            "patient_cmax_fold": round(sim_o["cmax_sim"] / op["cmax_obs"], 3),
            "patient_auc_fold": round(sim_o["auc_sim"] / op["auc_obs"], 3),
        })

    out_df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "special_populations.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"저장: {out_csv}\n")
    show_cols = [
        "baseline", "population", "route_dose", "E_h_healthy", "F_healthy", "F_patient",
        "obs_cmax_ratio", "sim_cmax_ratio", "obs_aucinf_ratio", "sim_aucinf_ratio",
        "obs_thalf_ratio", "sim_thalf_ratio", "patient_auc_fold",
    ]
    print(out_df[show_cols].to_string(index=False))

    # --- 2x2 시각화 ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

    # Panel A: Cirrhosis IV 1 mg (Taegtmeyer 2014)
    ax = axes[0, 0]
    for cid, lbl, col, mk in (
        ("23-IV1", "Obs Healthy", "#4C72B0", "o"),
        ("23-IV1-cirrhosis", "Obs Cirrhosis", "#C44E52", "^"),
    ):
        dq = quantifiable(df[df["curve_id"] == cid])
        ax.scatter(dq["time_h"], dq["conc_ug_L"], s=28, color=col, marker=mk, alpha=0.85, label=lbl, zorder=4)
    sh_rf, sp_rf = plot_cache[("rf_cal", "cirrhosis_IV_1mg")]
    sh_iv, sp_iv = plot_cache[("ivive_aligned", "cirrhosis_IV_1mg")]
    ax.plot(sh_rf["time_h"], sh_rf["conc_ug_L"], color="#4C72B0", ls="--", lw=1.6, label="RF Healthy")
    ax.plot(sp_rf["time_h"], sp_rf["conc_ug_L"], color="#C44E52", ls="--", lw=1.6, label="RF Cirrhosis (CP-B)")
    ax.plot(sh_iv["time_h"], sh_iv["conc_ug_L"], color="#4C72B0", ls="-", lw=2.0, label="IVIVE-aligned Healthy")
    ax.plot(sp_iv["time_h"], sp_iv["conc_ug_L"], color="#C44E52", ls="-", lw=2.0, label="IVIVE-aligned CP-B")
    ax.set_yscale("log")
    ax.set_xlim(0, 48)
    ax.set_ylim(0.05, 25)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Plasma Conc. (ug/L)")
    ax.set_title("A. Liver Cirrhosis — IV 1 mg (Taegtmeyer 2014)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)

    # Panel B: Cirrhosis PO 40 mg (Taegtmeyer 2014)
    ax = axes[0, 1]
    for cid, lbl, col, mk in (
        ("23-PO40", "Obs Healthy", "#4C72B0", "o"),
        ("23-PO40-cirrhosis", "Obs Cirrhosis", "#C44E52", "^"),
    ):
        dq = quantifiable(df[df["curve_id"] == cid])
        ax.scatter(dq["time_h"], dq["conc_ug_L"], s=28, color=col, marker=mk, alpha=0.85, label=lbl, zorder=4)
    sh_rf, sp_rf = plot_cache[("rf_cal", "cirrhosis_PO_40mg")]
    sh_iv, sp_iv = plot_cache[("ivive_aligned", "cirrhosis_PO_40mg")]
    ax.plot(sh_rf["time_h"], sh_rf["conc_ug_L"], color="#4C72B0", ls="--", lw=1.6, label="RF-cal Healthy")
    ax.plot(sp_rf["time_h"], sp_rf["conc_ug_L"], color="#C44E52", ls="--", lw=1.6, label="RF-cal CP-B")
    ax.plot(sh_iv["time_h"], sh_iv["conc_ug_L"], color="#4C72B0", ls="-", lw=2.0, label="IVIVE-aligned Healthy")
    ax.plot(sp_iv["time_h"], sp_iv["conc_ug_L"], color="#C44E52", ls="-", lw=2.0, label="IVIVE-aligned CP-B")
    ax.set_xlim(0, 48)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Plasma Conc. (ug/L)")
    ax.set_title("B. Liver Cirrhosis — PO 40 mg (Taegtmeyer 2014)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)

    # Panel C: Obesity IV 10 mg (Bowman 1986)
    ax = axes[1, 0]
    for cid, lbl, col, mk in (
        ("131-IV", "Obs Normal (67 kg)", "#4C72B0", "o"),
        ("131-IV-obese", "Obs Obese", "#55A868", "s"),
    ):
        dq = quantifiable(df[df["curve_id"] == cid])
        ax.scatter(dq["time_h"], dq["conc_ug_L"], s=32, color=col, marker=mk, alpha=0.85, label=lbl, zorder=4)
    sh_rf, so_rf = plot_cache[("rf_cal", "obese_IV_10mg")]
    sh_iv, so_iv = plot_cache[("ivive_aligned", "obese_IV_10mg")]
    ax.plot(sh_rf["time_h"], sh_rf["conc_ug_L"], color="#4C72B0", ls="--", lw=1.6, label="RF Normal (70 kg)")
    ax.plot(so_rf["time_h"], so_rf["conc_ug_L"], color="#55A868", ls="--", lw=1.6, label="RF Obese (115 kg)")
    ax.plot(sh_iv["time_h"], sh_iv["conc_ug_L"], color="#4C72B0", ls="-", lw=2.0, label="IVIVE-aligned Normal")
    ax.plot(so_iv["time_h"], so_iv["conc_ug_L"], color="#55A868", ls="-", lw=2.0, label="IVIVE-aligned Obese")
    ax.set_yscale("log")
    ax.set_xlim(0, 8.5)
    ax.set_ylim(5, 250)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Plasma Conc. (ug/L)")
    ax.set_title("C. Obesity — IV 10 mg 10-min Infusion (Bowman 1986)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)

    # Panel D: Patient / Healthy Fold-Ratio Comparison
    ax = axes[1, 1]
    def get_val(base, pop, rd, col):
        return out_df.loc[
            (out_df["baseline"] == base) & (out_df["population"] == pop) & (out_df["route_dose"] == rd), col
        ].iloc[0]

    labels = [
        "Cirr IV\nAUCinf", "Cirr PO\nAUCinf", "Cirr PO\nCmax",
        "Obese IV\nCmax", "Obese IV\nAUC(0-8h)", "Obese IV\nt1/2",
    ]
    obs_r = [
        get_val("rf_cal", "cirrhosis_CP-B", "IV_1mg", "obs_aucinf_ratio"),
        get_val("rf_cal", "cirrhosis_CP-B", "PO_40mg", "obs_aucinf_ratio"),
        get_val("rf_cal", "cirrhosis_CP-B", "PO_40mg", "obs_cmax_ratio"),
        get_val("rf_cal", "obese_115kg", "IV_10mg", "obs_cmax_ratio"),
        get_val("rf_cal", "obese_115kg", "IV_10mg", "obs_auc_ratio"),
        get_val("rf_cal", "obese_115kg", "IV_10mg", "obs_thalf_ratio"),
    ]
    rf_r = [
        get_val("rf_cal", "cirrhosis_CP-B", "IV_1mg", "sim_aucinf_ratio"),
        get_val("rf_cal", "cirrhosis_CP-B", "PO_40mg", "sim_aucinf_ratio"),
        get_val("rf_cal", "cirrhosis_CP-B", "PO_40mg", "sim_cmax_ratio"),
        get_val("rf_cal", "obese_115kg", "IV_10mg", "sim_cmax_ratio"),
        get_val("rf_cal", "obese_115kg", "IV_10mg", "sim_auc_ratio"),
        get_val("rf_cal", "obese_115kg", "IV_10mg", "sim_thalf_ratio"),
    ]
    iv_r = [
        get_val("ivive_aligned", "cirrhosis_CP-B", "IV_1mg", "sim_aucinf_ratio"),
        get_val("ivive_aligned", "cirrhosis_CP-B", "PO_40mg", "sim_aucinf_ratio"),
        get_val("ivive_aligned", "cirrhosis_CP-B", "PO_40mg", "sim_cmax_ratio"),
        get_val("ivive_aligned", "obese_115kg", "IV_10mg", "sim_cmax_ratio"),
        get_val("ivive_aligned", "obese_115kg", "IV_10mg", "sim_auc_ratio"),
        get_val("ivive_aligned", "obese_115kg", "IV_10mg", "sim_thalf_ratio"),
    ]
    x = np.arange(len(labels))
    w = 0.26
    ax.bar(x - w, obs_r, width=w, label="Observed ratio", color="#444444")
    ax.bar(x, rf_r, width=w, label="RF-cal (CP-B / 115 kg)", color="#DD8452")
    ax.bar(x + w, iv_r, width=w, label="IVIVE-aligned (CP-B / 115 kg)", color="#4C72B0")
    ax.axhline(1.0, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Patient / Healthy Ratio")
    ax.set_title("D. Special-Population Fold-Ratio Extrapolation (Zero Patient Fitting)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Propranolol Special-Population PBPK Extrapolation (Cirrhosis & Obesity)",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_png = RESULTS_DIR / "special_populations.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"그림 저장: {out_png}")


if __name__ == "__main__":
    main()
