"""Gut Transit Compartment 흡수 모델 검증 (Propranolol & Metoprolol).

  python scripts/run_transit_absorption.py

3~6주차에서 확인된 구조적 한계(`Tmax` 과소예측: Propranolol 관측 1.5–3.0 h vs
1차 흡수 보정 0.78 h, Metoprolol 관측 1.0–1.5 h vs 보정 0.56 h)를 Savic et al.
(2007) N-구획 transit chain(`pbpk/model.py`)으로 해결할 수 있는지 검증한다.

1. 질량 보존(AUC(0-inf) 불변성) 수치 검증: n_transit = 0, 3, 5에서 AUC(0-inf) 일치 확인.
2. 생리적 기본값(n_transit=3, MTT=0.75 h 또는 1.0 h — 공복 성인 위배출·붕해 통과시간)을
   고정해 두고 기존 1-parameter 절편 보정(곡선 1개만 사용, 나머지 holdout 검증)을
   동일 절차로 반복 비교한다.
3. Propranolol 보정 절편을 Metoprolol에 외부 적용했을 때의 Cmax·Tmax·AUC 변화도 비교한다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pbpk.model import PEFF_INTERCEPT, params_from_admet, simulate  # noqa: E402
from pbpk.observed import load_curves as load_propranolol, select as select_prop  # noqa: E402
from pbpk.observed_metoprolol import (  # noqa: E402
    load_curves as load_metoprolol,
    select as select_meto,
)
from scripts.run_pbpk_models import (  # noqa: E402
    DRUGS,
    curve_meta,
    observed_metrics,
    quantifiable,
    summarize_table,
    window_auc,
)
from src.config import RESULTS_DIR  # noqa: E402


def compare_po_transit(
    par, df: pd.DataFrame, mode: str, dataset: str, n_transit: int, mtt_h: float
) -> pd.DataFrame:
    rows = []
    for _, d in df.groupby("curve_id", sort=False):
        meta = curve_meta(d)
        obs = observed_metrics(d)
        sim = simulate(
            par, float(meta["dose_mg"]), "PO", t_end_h=obs["t_last"],
            n_points=1200, n_transit=n_transit, mtt_h=mtt_h,
        )
        auc_sim = window_auc(sim["time_h"], sim["conc_ug_L"], obs["t_first"], obs["t_last"])
        rows.append({
            "mode": mode, "dataset": dataset,
            "curve_id": meta["curve_id"], "study": meta["study"],
            "cmax_obs": obs["cmax_obs"], "cmax_sim": sim["cmax_ug_L"],
            "cmax_fold": sim["cmax_ug_L"] / obs["cmax_obs"],
            "tmax_obs": obs["tmax_obs"], "tmax_sim": sim["tmax_h"],
            "tmax_abs_err_h": abs(sim["tmax_h"] - obs["tmax_obs"]),
            "auc_obs": obs["auc_obs"], "auc_sim": auc_sim,
            "auc_fold": auc_sim / obs["auc_obs"],
        })
    return pd.DataFrame(rows)


def calibrate_intercept_transit(
    admet_vals: dict, logp: float, cal_df: pd.DataFrame, n_transit: int, mtt_h: float
) -> float:
    obs = observed_metrics(cal_df)
    meta = curve_meta(cal_df)

    def obj(intercept: float) -> float:
        par = params_from_admet(
            admet_vals["Caco2_Wang"], admet_vals["PPBR_AZ"],
            admet_vals["Clearance_Microsome_AZ"], logp, peff_intercept=intercept,
        )
        sim = simulate(
            par, float(meta["dose_mg"]), "PO", t_end_h=obs["t_last"],
            n_points=800, n_transit=n_transit, mtt_h=mtt_h,
        )
        return (np.log(sim["cmax_ug_L"]) - np.log(obs["cmax_obs"])) ** 2

    res = minimize_scalar(obj, bounds=(-3.0, -0.5), method="bounded")
    return float(res.x)


def main() -> None:
    with open(RESULTS_DIR / "admet_predictions_by_model.json", encoding="utf-8") as f:
        pred_data = json.load(f)

    # 1. 질량 보존 검증 (AUC(0-inf) 불변성)
    prop_rf = {t: pred_data["Propranolol"]["models"]["rf"][t]["value"] for t in ("Caco2_Wang", "PPBR_AZ", "Clearance_Microsome_AZ")}
    prop_lp = pred_data["Propranolol"]["logp_rdkit"]
    par_check = params_from_admet(prop_rf["Caco2_Wang"], prop_rf["PPBR_AZ"], prop_rf["Clearance_Microsome_AZ"], prop_lp, peff_intercept=-1.5544)
    auc_th = 80.0 * 1000.0 * par_check.bioavailability() / par_check.clearance_L_h()
    print("=== 1. 질량 보존(AUC_inf 불변성) 검증 ===")
    for nt, mtt in ((0, 0.0), (3, 1.0), (5, 1.2)):
        s = simulate(par_check, 80.0, "PO", t_end_h=400.0, n_points=8000, n_transit=nt, mtt_h=max(mtt, 0.1))
        rel_err = abs(s["auc_ug_h_L"] - auc_th) / auc_th * 100.0
        print(f"  n_transit={nt}, MTT={mtt:.1f}h -> AUC(0-400h)={s['auc_ug_h_L']:.2f} vs theory={auc_th:.2f} (diff={rel_err:.3f}%), Tmax={s['tmax_h']:.2f}h, Cmax={s['cmax_ug_L']:.1f}")
        assert rel_err < 0.2, f"질량 보존 오차 초과: {rel_err}%"

    df_prop = load_propranolol()
    df_meto = load_metoprolol()

    configs = [
        ("1st_order (N=0)", 0, 0.0),
        ("transit (N=3, MTT=0.75h)", 3, 0.75),
        ("transit (N=3, MTT=1.00h)", 3, 1.00),
        ("transit (N=5, MTT=1.00h)", 5, 1.00),
        ("transit (N=3, MTT=1.25h)", 3, 1.25),
    ]

    rows = []
    prop_cal_ints: dict[str, float] = {}
    plot_curves: dict = {}

    for drug_name, df_obs, sel in (
        ("Propranolol", df_prop, select_prop),
        ("Metoprolol", df_meto, select_meto),
    ):
        info = DRUGS[drug_name]
        rf_vals = {t: pred_data[drug_name]["models"]["rf"][t]["value"] for t in ("Caco2_Wang", "PPBR_AZ", "Clearance_Microsome_AZ")}
        logp = pred_data[drug_name]["logp_rdkit"]
        po_primary = sel(df_obs, "po_single", dose_mg=info["primary_dose_mg"])
        cal_df = po_primary[po_primary["curve_id"] == info["cal_curve_id"]]
        holdout_df = po_primary[po_primary["curve_id"] != info["cal_curve_id"]]

        for label, nt, mtt in configs:
            # 1) 자체 1곡선 절편 보정 -> 나머지 holdout 검증
            cal_int = calibrate_intercept_transit(rf_vals, logp, cal_df, nt, max(mtt, 0.1))
            if drug_name == "Propranolol":
                prop_cal_ints[label] = cal_int
            par_cal = params_from_admet(
                rf_vals["Caco2_Wang"], rf_vals["PPBR_AZ"],
                rf_vals["Clearance_Microsome_AZ"], logp, peff_intercept=cal_int,
            )
            comp = compare_po_transit(par_cal, holdout_df, f"{label}_holdout", info["primary_label"], nt, max(mtt, 0.1))
            s = summarize_table(comp)
            rows.append({
                "drug": drug_name, "absorption_model": label,
                "n_transit": nt, "mtt_h": mtt, "mode": "self_cal_holdout",
                "peff_intercept": round(cal_int, 4),
                "ka_h": round(par_cal.ka_h, 3), "fa": round(par_cal.fa, 3),
                "tmax_mae_h": round(float(comp["tmax_abs_err_h"].mean()), 2),
                **s,
            })
            if label in ("1st_order (N=0)", "transit (N=3, MTT=0.75h)", "transit (N=3, MTT=1.00h)", "transit (N=5, MTT=1.00h)"):
                plot_curves[(drug_name, label)] = simulate(
                    par_cal, info["primary_dose_mg"], "PO", t_end_h=24.0,
                    n_points=1200, n_transit=nt, mtt_h=max(mtt, 0.1),
                )

            # 2) Metoprolol에 Propranolol 절편 외부 적용 (추가 보정 0)
            if drug_name == "Metoprolol":
                ext_int = prop_cal_ints[label]
                par_ext = params_from_admet(
                    rf_vals["Caco2_Wang"], rf_vals["PPBR_AZ"],
                    rf_vals["Clearance_Microsome_AZ"], logp, peff_intercept=ext_int,
                )
                comp_e = compare_po_transit(par_ext, po_primary, f"{label}_ext", info["primary_label"], nt, max(mtt, 0.1))
                se = summarize_table(comp_e)
                rows.append({
                    "drug": drug_name, "absorption_model": label,
                    "n_transit": nt, "mtt_h": mtt, "mode": "propranolol_cal_external",
                    "peff_intercept": round(ext_int, 4),
                    "ka_h": round(par_ext.ka_h, 3), "fa": round(par_ext.fa, 3),
                    "tmax_mae_h": round(float(comp_e["tmax_abs_err_h"].mean()), 2),
                    **se,
                })

    out_df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "transit_absorption.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\n저장: {out_csv}\n")
    cols = [
        "drug", "mode", "absorption_model", "peff_intercept", "fa",
        "cmax_gmfe", "cmax_within_2fold_pct", "auc_gmfe", "auc_within_2fold_pct",
        "tmax_median_obs", "tmax_sim", "tmax_mae_h",
    ]
    print(out_df[cols].to_string(index=False))

    # --- 2x2 시각화 (전체 0-24h + 흡수 피크 확대 0-6h) ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))

    styles = [
        ("1st_order (N=0)", "#888888", "--", 2.0),
        ("transit (N=3, MTT=0.75h)", "#4C72B0", "-", 2.2),
        ("transit (N=3, MTT=1.00h)", "#C44E52", "-", 2.3),
        ("transit (N=5, MTT=1.00h)", "#55A868", "-.", 1.9),
    ]

    for r_i, (drug_name, df_obs, sel, dose, title_tag, ylim) in enumerate((
        ("Propranolol", df_prop, select_prop, 80.0, "PO 80 mg single (6 holdout + 1 cal)", 220),
        ("Metoprolol", df_meto, select_meto, 78.125, "PO 100 mg tartrate (14 holdout + 1 cal)", 240),
    )):
        po_df = sel(df_obs, "po_single", dose_mg=dose)
        for c_i, (xmax, sub_t) in enumerate(((24.0, "0–24 h"), (6.0, "0–6 h Peak Zoom"))):
            ax = axes[r_i, c_i]
            for _, d in po_df.groupby("curve_id", sort=False):
                dq = quantifiable(d)
                ax.scatter(dq["time_h"], dq["conc_ug_L"], s=18, color="#444444", alpha=0.35, zorder=2)
            # 관측 Tmax 범위 음영
            tmax_vals = [observed_metrics(d)["tmax_obs"] for _, d in po_df.groupby("curve_id", sort=False)]
            t_q25, t_q75 = np.percentile(tmax_vals, [25, 75])
            ax.axvspan(t_q25, t_q75, color="#F0C808", alpha=0.18,
                       label=f"Obs Tmax IQR ({t_q25:.1f}–{t_q75:.1f} h)" if c_i == 1 else None)
            for lbl, col, ls, lw in styles:
                sim = plot_curves[(drug_name, lbl)]
                ax.plot(
                    sim["time_h"], sim["conc_ug_L"],
                    color=col, ls=ls, lw=lw,
                    label=f"{lbl} (Tmax={sim['tmax_h']:.2f}h)" if c_i == 1 else lbl,
                    zorder=4,
                )
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, ylim)
            ax.set_xlabel("Time (h)")
            ax.set_ylabel("Plasma Conc. (ug/L)")
            ax.set_title(f"{drug_name} — {title_tag} [{sub_t}]", fontsize=10.5)
            ax.legend(fontsize=7.8, loc="upper right")
            ax.grid(alpha=0.25)

    fig.suptitle(
        "Gut Transit Compartment Model (Savic 2007): Resolving Structural Tmax Error",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_png = RESULTS_DIR / "transit_absorption.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"그림 저장: {out_png}")


if __name__ == "__main__":
    main()
