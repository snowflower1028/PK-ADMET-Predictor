"""1~2주차 ADMET 모델(RF, GIN+desc, best_week2) -> mPBPK 직접 연계 및
Propranolol + Metoprolol 교차 검증.

  python scripts/run_pbpk_models.py

수행 내용:
1. 대상 약물 2종(Propranolol, Metoprolol)에 대해 누출 제외 5-seed 학습으로
   - `rf`         (1주차 기준선: 전 과제 RF desc+fp)
   - `gin+desc`   (2주차 GNN 최고 모델: 전 과제 GIN+desc)
   - `best_week2` (1~2주차 과제별 최고: Caco2=RF, PPBR/Clearance=GIN+desc)
   의 ADMET 예측값을 생성·저장한다(`results/admet_predictions_by_model.json`).
2. 두 약물의 임상 PK(PO 단회 주 세트, 타 용량, 정상상태, IV)를 동일 mPBPK
   파이프라인으로 비교한다.
3. Propranolol에서 보정한 절편(`PEFF_INTERCEPT = -1.56`)을 Metoprolol에
   **추가 보정 없이 그대로 적용**해 외부 타당성(external validity)을 검증한다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors  # noqa: E402

from pbpk.model import (  # noqa: E402
    PEFF_INTERCEPT,
    PHYS,
    DrugParams,
    params_from_admet,
    simulate,
    simulate_steady_state,
)
from pbpk.observed import load_curves as load_propranolol, select as select_prop  # noqa: E402
from pbpk.observed_metoprolol import (  # noqa: E402
    load_curves as load_metoprolol,
    select as select_meto,
)
from pbpk.predict_admet import BEST_WEEK2_BY_TASK, predict_all  # noqa: E402
from src.config import RESULTS_DIR, SEEDS, TASKS  # noqa: E402
from src.data import get_group  # noqa: E402
from src.utils import save_json  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DRUGS = {
    "Propranolol": {
        "smiles": "CC(C)NCC(O)COc1cccc2ccccc12",
        "primary_dose_mg": 80.0,
        "primary_label": "po_single_80mg",
        "cal_curve_id": "64-PO80",
    },
    "Metoprolol": {
        "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1",
        "primary_dose_mg": 78.125,   # 100 mg metoprolol tartrate / 1.28
        "primary_label": "po_single_100mg_tartrate",
        "cal_curve_id": "26-PO100",  # n=30 healthy White men (단독군)
    },
}

META = ["curve_id", "study", "sheet", "arm", "population", "route",
        "dose_mg", "regimen", "tau_h", "infusion_h"]


def curve_meta(d: pd.DataFrame) -> dict:
    return {k: d[k].iloc[0] for k in META}


def quantifiable(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("time_h")
    # 디지타이저의 t≈0 기저점(0.01~0.02 ng/mL, t<0.02h)이 단회 곡선에 섞인 경우
    # 정량점 AUC 창에는 영향이 미미하지만, 0 이하 점은 반드시 제외한다.
    return d[d["conc_ug_L"] > 0]


def observed_metrics(d: pd.DataFrame) -> dict:
    d = quantifiable(d)
    i = d["conc_ug_L"].idxmax()
    return {
        "cmax_obs": float(d.loc[i, "conc_ug_L"]),
        "tmax_obs": float(d.loc[i, "time_h"]),
        "auc_obs": float(np.trapz(d["conc_ug_L"], d["time_h"])),
        "t_first": float(d["time_h"].min()),
        "t_last": float(d["time_h"].max()),
        "n_points": int(len(d)),
    }


def simulate_curve(par: DrugParams, meta: dict, t_end_h: float, n_points: int = 1200) -> dict:
    dose = float(meta["dose_mg"])
    if meta["route"] == "IV":
        return simulate(par, dose, "IV", t_end_h, n_points,
                        infusion_h=float(meta["infusion_h"]))
    if meta["regimen"] == "steady_state":
        return simulate_steady_state(par, dose, float(meta["tau_h"]),
                                     t_end_h, n_points)
    return simulate(par, dose, "PO", t_end_h, n_points)


def window_auc(t: np.ndarray, c: np.ndarray, t0: float, t1: float) -> float:
    inside = (t > t0) & (t < t1)
    tt = np.concatenate([[t0], t[inside], [t1]])
    cc = np.concatenate([[np.interp(t0, t, c)], c[inside], [np.interp(t1, t, c)]])
    return float(np.trapz(cc, tt))


def terminal_half_life(t: np.ndarray, c: np.ndarray, n_tail: int = 4) -> float:
    pos = c > 0
    t, c = t[pos], c[pos]
    k = min(n_tail, len(t))
    if k < 2:
        return float("nan")
    # Cmax 이후 하강 구간만 사용
    imax = int(np.argmax(c))
    t_post, c_post = t[imax:], c[imax:]
    if len(t_post) < 2:
        return float("nan")
    k = min(n_tail, len(t_post))
    slope = float(np.polyfit(t_post[-k:], np.log(c_post[-k:]), 1)[0])
    return float(-np.log(2.0) / slope) if slope < 0 else float("nan")


def compare_po(par: DrugParams, df: pd.DataFrame, mode: str, dataset: str) -> pd.DataFrame:
    rows = []
    for _, d in df.groupby("curve_id", sort=False):
        meta = curve_meta(d)
        obs = observed_metrics(d)
        sim = simulate_curve(par, meta, obs["t_last"])
        auc_sim = window_auc(sim["time_h"], sim["conc_ug_L"], obs["t_first"], obs["t_last"])
        rows.append({
            "mode": mode, "dataset": dataset,
            "curve_id": meta["curve_id"], "study": meta["study"],
            "arm": meta["arm"], "dose_mg": round(float(meta["dose_mg"]), 4),
            "regimen": meta["regimen"], "n_points": obs["n_points"],
            "t_first_h": round(obs["t_first"], 2), "t_last_h": round(obs["t_last"], 1),
            "cmax_obs": round(obs["cmax_obs"], 1), "cmax_sim": round(sim["cmax_ug_L"], 1),
            "cmax_fold": round(sim["cmax_ug_L"] / obs["cmax_obs"], 3),
            "tmax_obs": round(obs["tmax_obs"], 2), "tmax_sim": round(sim["tmax_h"], 2),
            "auc_obs": round(obs["auc_obs"], 1), "auc_sim": round(auc_sim, 1),
            "auc_fold": round(auc_sim / obs["auc_obs"], 3),
        })
    return pd.DataFrame(rows)


def compare_iv(par: DrugParams, df: pd.DataFrame, mode: str) -> pd.DataFrame:
    # 모델 말단 반감기: 24~72 h 구간에서 추출
    ref = simulate(par, 10.0, "IV", t_end_h=72.0, n_points=1200)
    tail = ref["time_h"] >= 24.0
    thalf_sim = terminal_half_life(ref["time_h"][tail], ref["conc_ug_L"][tail], n_tail=200)
    cl_sim = par.clearance_L_h()

    rows = []
    for _, d in df.groupby("curve_id", sort=False):
        meta = curve_meta(d)
        obs = observed_metrics(d)
        sim = simulate_curve(par, meta, obs["t_last"])
        auc_sim = window_auc(sim["time_h"], sim["conc_ug_L"], obs["t_first"], obs["t_last"])

        dq = quantifiable(d)
        t_obs, c_obs = dq["time_h"].to_numpy(), dq["conc_ug_L"].to_numpy()
        thalf_obs = terminal_half_life(t_obs, c_obs, n_tail=4)
        # AUC(0-inf) 근사: 첫 채혈 이전 구간 + 관측 구간 + 말단 외삽
        # (주입 곡선은 0->t_first 삼각형, 볼루스는 t_first->t_last + tail)
        ke = np.log(2.0) / thalf_obs if np.isfinite(thalf_obs) and thalf_obs > 0 else np.nan
        tail_auc = (c_obs[-1] / ke) if np.isfinite(ke) else np.nan
        pre_auc = 0.5 * t_obs[0] * c_obs[0] if meta["infusion_h"] > 0 and t_obs[0] <= meta["infusion_h"] else 0.0
        auc_inf_obs = obs["auc_obs"] + pre_auc + tail_auc
        cl_obs = (float(meta["dose_mg"]) * 1000.0 / auc_inf_obs) if np.isfinite(auc_inf_obs) else np.nan

        rows.append({
            "mode": mode, "dataset": "iv",
            "curve_id": meta["curve_id"], "study": meta["study"],
            "arm": meta["arm"], "dose_mg": round(float(meta["dose_mg"]), 4),
            "regimen": meta["regimen"], "n_points": obs["n_points"],
            "t_first_h": round(obs["t_first"], 2), "t_last_h": round(obs["t_last"], 1),
            "auc_obs": round(obs["auc_obs"], 1), "auc_sim": round(auc_sim, 1),
            "auc_fold": round(auc_sim / obs["auc_obs"], 3),
            "thalf_obs_h": round(thalf_obs, 2) if np.isfinite(thalf_obs) else np.nan,
            "thalf_sim_h": round(thalf_sim, 2),
            "cl_obs_L_h": round(cl_obs, 1) if np.isfinite(cl_obs) else np.nan,
            "cl_sim_L_h": round(cl_sim, 1),
        })
    return pd.DataFrame(rows)


def summarize_table(df: pd.DataFrame) -> dict:
    def gmfe(col):
        vals = df[col].dropna().to_numpy()
        return float(np.exp(np.mean(np.abs(np.log(vals)))))

    def bias(col):
        vals = df[col].dropna().to_numpy()
        return float(np.exp(np.mean(np.log(vals))))

    def w2(col):
        vals = df[col].dropna().to_numpy()
        return float(np.mean((vals >= 0.5) & (vals <= 2.0)) * 100.0)

    out = {
        "n_curves": int(len(df)),
        "n_studies": int(df["study"].nunique()),
        "auc_gmfe": round(gmfe("auc_fold"), 3),
        "auc_bias": round(bias("auc_fold"), 3),
        "auc_within_2fold_pct": round(w2("auc_fold"), 1),
    }
    if "cmax_fold" in df.columns and df["cmax_fold"].notna().any():
        out.update({
            "cmax_gmfe": round(gmfe("cmax_fold"), 3),
            "cmax_bias": round(bias("cmax_fold"), 3),
            "cmax_within_2fold_pct": round(w2("cmax_fold"), 1),
            "tmax_median_obs": round(float(df["tmax_obs"].median()), 2),
            "tmax_sim": round(float(df["tmax_sim"].median()), 2),
        })
    if "cl_obs_L_h" in df.columns and df["cl_obs_L_h"].notna().any():
        out.update({
            "cl_obs_median_L_h": round(float(df["cl_obs_L_h"].median()), 1),
            "cl_sim_L_h": round(float(df["cl_sim_L_h"].iloc[0]), 1),
            "thalf_obs_median_h": round(float(df["thalf_obs_h"].median()), 2),
            "thalf_sim_h": round(float(df["thalf_sim_h"].iloc[0]), 2),
        })
    return out


def calibrate_intercept(admet_vals: dict, logp: float, cal_df: pd.DataFrame) -> float:
    obs = observed_metrics(cal_df)
    meta = curve_meta(cal_df)

    def obj(intercept: float) -> float:
        par = params_from_admet(
            admet_vals["Caco2_Wang"], admet_vals["PPBR_AZ"],
            admet_vals["Clearance_Microsome_AZ"], logp,
            peff_intercept=intercept,
        )
        sim = simulate_curve(par, meta, obs["t_last"])
        return (np.log(sim["cmax_ug_L"]) - np.log(obs["cmax_obs"])) ** 2

    res = minimize_scalar(obj, bounds=(-3.0, -0.5), method="bounded")
    return float(res.x)


def get_or_compute_predictions(cache_path: Path, seeds: list[int], recompute: bool) -> dict:
    if cache_path.exists() and not recompute:
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    group = get_group()
    data: dict = {}
    for drug_name, info in DRUGS.items():
        smi = info["smiles"]
        logp = float(Descriptors.MolLogP(Chem.MolFromSmiles(smi)))
        print(f"\n=== {drug_name} (MolLogP={logp:.3f}) ADMET 예측 ===", flush=True)
        models_out: dict = {}
        for mk in ("rf", "gin+desc"):
            print(f"  [model={mk}] 학습 및 예측 (seeds={seeds})...", flush=True)
            preds = predict_all(group, smi, seeds=seeds, model_kind=mk)
            models_out[mk] = {
                t: {
                    "value": p.value, "std": p.std, "model_kind": p.model_kind,
                    "leaked": p.leaked, "excluded_n": p.excluded_n,
                    "train_values": p.train_values, "n_seeds": p.n_seeds,
                }
                for t, p in preds.items()
            }
            for t, p in preds.items():
                print(f"    {p}", flush=True)
        # best_week2는 rf(Caco2) + gin+desc(PPBR, Clearance)의 정확한 조합
        models_out["best_week2"] = {
            t: models_out[BEST_WEEK2_BY_TASK[t]][t] for t in TASKS
        }
        data[drug_name] = {"smiles": smi, "logp_rdkit": logp, "models": models_out}

    save_json(data, cache_path)
    print(f"\n저장: {cache_path}", flush=True)
    return data


def plot_metoprolol(
    df_meto: pd.DataFrame,
    params_by_model: dict[str, DrugParams],
    par_ext_cal: DrugParams,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    po100 = select_meto(df_meto, "po_single", dose_mg=78.125)
    iv_df = select_meto(df_meto, "iv")

    # 시뮬레이션 곡선들 (PO 100 mg tartrate = 78.125 mg base)
    curves_spec = [
        ("rf (a priori)", params_by_model["rf"], "#4C72B0", "--", 2.0),
        ("gin+desc (a priori)", params_by_model["gin+desc"], "#DD8452", "-.", 2.0),
        ("best_week2 (a priori)", params_by_model["best_week2"], "#55A868", ":", 2.2),
        ("rf + Propranolol cal (-1.56)", par_ext_cal, "#C44E52", "-", 2.3),
    ]

    for ax_i, yscale in enumerate(("linear", "log")):
        ax = axes[ax_i]
        for cid, d in po100.groupby("curve_id", sort=False):
            dq = quantifiable(d)
            ax.scatter(dq["time_h"], dq["conc_ug_L"], s=14, alpha=0.35, color="#555555", zorder=2)
        for label, par, color, ls, lw in curves_spec:
            sim = simulate(par, 78.125, "PO", t_end_h=24.0, n_points=800)
            ax.plot(sim["time_h"], sim["conc_ug_L"], label=label, color=color, ls=ls, lw=lw, zorder=4)
        ax.set_xlim(0, 24)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Plasma Conc. (ug/L)")
        ax.set_yscale(yscale)
        if yscale == "log":
            ax.set_ylim(0.5, 500)
            ax.set_title("Metoprolol PO 100 mg tartrate (log)")
        else:
            ax.set_ylim(0, 260)
            ax.set_title("Metoprolol PO 100 mg tartrate (linear, n=15 studies)")
            ax.legend(fontsize=8, frameon=True)
        ax.grid(alpha=0.25)

    # Panel 3: Dose-normalized IV (per 1 mg base, 10-min infusion reference)
    ax = axes[2]
    for cid, d in iv_df.groupby("curve_id", sort=False):
        dq = quantifiable(d)
        dose = float(d["dose_mg"].iloc[0])
        is_long = float(d["infusion_h"].iloc[0]) > 0.5
        ax.scatter(
            dq["time_h"], dq["conc_ug_L"] / dose,
            s=18, alpha=0.65,
            marker="^" if is_long else "o",
            label=f"{cid} ({'150m' if is_long else '10m'})" if is_long else None,
            color="#8172B3" if is_long else "#555555",
            zorder=3,
        )
    for label, par, color, ls, lw in curves_spec[:3]:
        sim = simulate(par, 1.0, "IV", t_end_h=12.0, n_points=600, infusion_h=10.0 / 60.0)
        ax.plot(sim["time_h"], sim["conc_ug_L"], label=label.replace(" (a priori)", ""), color=color, ls=ls, lw=lw, zorder=4)
    ax.set_yscale("log")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0.1, 20)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Conc. / Dose (ug/L per mg base)")
    ax.set_title("Metoprolol IV (dose-normalized, 7 curves)")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"그림 저장: {out_path}", flush=True)


def plot_two_drugs_comparison(
    df_prop: pd.DataFrame,
    df_meto: pd.DataFrame,
    prop_params: dict[str, DrugParams],
    prop_cal: DrugParams,
    meto_params: dict[str, DrugParams],
    meto_ext_cal: DrugParams,
    meto_self_cal: DrugParams,
    prop_int: float,
    meto_int: float,
    out_path: Path,
) -> None:
    """Propranolol과 Metoprolol의 관측값 vs 예측값 농도-시간 곡선을 2x3으로 나란히 비교한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))

    row_specs = [
        (
            "Propranolol",
            select_prop(df_prop, "po_single", dose_mg=80.0),
            select_prop(df_prop, "iv"),
            80.0,
            "64-PO80",
            "PO 80 mg single (7 curves, 6 studies)",
            "IV dose-normalized (5 curves)",
            225,
            (1.0, 350),
            (0.1, 25),
            14.5,
            [
                ("RF (a priori)", prop_params["rf"], "#4C72B0", "--", 2.0),
                ("GIN+desc (a priori)", prop_params["gin+desc"], "#DD8452", "-.", 2.0),
                ("best_week2 (a priori)", prop_params["best_week2"], "#55A868", ":", 2.1),
                (f"RF + 1-param cal ({prop_int:.2f})", prop_cal, "#C44E52", "-", 2.3),
            ],
            0.0,
        ),
        (
            "Metoprolol",
            select_meto(df_meto, "po_single", dose_mg=78.125),
            select_meto(df_meto, "iv"),
            78.125,
            "26-PO100",
            "PO 100 mg tartrate / 78.1 mg base (15 studies)",
            "IV dose-normalized (7 curves, 4 studies)",
            260,
            (0.5, 450),
            (0.1, 20),
            12.5,
            [
                ("RF (a priori)", meto_params["rf"], "#4C72B0", "--", 2.0),
                ("GIN+desc (a priori)", meto_params["gin+desc"], "#DD8452", "-.", 2.0),
                ("best_week2 (a priori)", meto_params["best_week2"], "#55A868", ":", 2.1),
                (f"RF + Prop cal ({prop_int:.2f}, external)", meto_ext_cal, "#C44E52", "-", 2.3),
                (f"RF + self-cal ({meto_int:.2f}, holdout)", meto_self_cal, "#8172B3", "-", 1.9),
            ],
            10.0 / 60.0,
        ),
    ]

    for r_i, (
        drug, po_df, iv_df, dose_mg, cal_id, po_title, iv_title,
        ylim_lin, ylim_log, ylim_iv, xlim_iv, curves, iv_inf_h,
    ) in enumerate(row_specs):
        # Col 0 & 1: PO linear & log
        for c_i, yscale in enumerate(("linear", "log")):
            ax = axes[r_i, c_i]
            first_obs, first_cal = True, True
            for cid, d in po_df.groupby("curve_id", sort=False):
                dq = quantifiable(d)
                if cid == cal_id:
                    ax.scatter(
                        dq["time_h"], dq["conc_ug_L"], s=20, marker="^",
                        color="#D62728", alpha=0.8, zorder=3,
                        label="Observed (cal curve)" if first_cal and c_i == 0 else None,
                    )
                    first_cal = False
                else:
                    ax.scatter(
                        dq["time_h"], dq["conc_ug_L"], s=14, color="#555555",
                        alpha=0.38, zorder=2,
                        label="Observed (holdout/val)" if first_obs and c_i == 0 else None,
                    )
                    first_obs = False
            for label, par, color, ls, lw in curves:
                sim = simulate(par, dose_mg, "PO", t_end_h=24.0, n_points=800)
                ax.plot(
                    sim["time_h"], sim["conc_ug_L"],
                    label=label if c_i == 0 else None,
                    color=color, ls=ls, lw=lw, zorder=4,
                )
            ax.set_xlim(0, 24.5)
            ax.set_xlabel("Time (h)")
            ax.set_ylabel("Plasma Conc. (ug/L)")
            ax.set_yscale(yscale)
            if yscale == "linear":
                ax.set_ylim(0, ylim_lin)
                ax.set_title(f"{drug} — {po_title}")
                ax.legend(fontsize=7.5, loc="upper right", frameon=True)
            else:
                ax.set_ylim(*ylim_log)
                ax.set_title(f"{drug} — PO (log scale)")
            ax.grid(alpha=0.25)

        # Col 2: Dose-normalized IV
        ax = axes[r_i, 2]
        first_iv_pt = True
        for cid, d in iv_df.groupby("curve_id", sort=False):
            dq = quantifiable(d)
            dose = float(d["dose_mg"].iloc[0])
            is_long = float(d["infusion_h"].iloc[0]) > 0.5
            ax.scatter(
                dq["time_h"], dq["conc_ug_L"] / dose,
                s=20, alpha=0.65,
                marker="^" if is_long else "o",
                color="#8172B3" if is_long else "#444444",
                label=("Observed IV (150m inf.)" if is_long else ("Observed IV" if first_iv_pt else None)),
                zorder=3,
            )
            if not is_long:
                first_iv_pt = False
        for label, par, color, ls, lw in curves[:3]:
            sim = simulate(par, 1.0, "IV", t_end_h=xlim_iv, n_points=600, infusion_h=iv_inf_h)
            ax.plot(
                sim["time_h"], sim["conc_ug_L"],
                label=label.replace(" (a priori)", ""),
                color=color, ls=ls, lw=lw, zorder=4,
            )
        ax.set_yscale("log")
        ax.set_xlim(0, xlim_iv)
        ax.set_ylim(*ylim_iv)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Conc. / Dose (ug/L per mg)")
        ax.set_title(f"{drug} — {iv_title}")
        ax.legend(fontsize=7.5, loc="upper right", frameon=True)
        ax.grid(alpha=0.25)

    fig.suptitle(
        "Observed vs. Predicted Plasma Concentration-Time Profiles (Propranolol & Metoprolol)",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"그림 저장: {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    cache_path = RESULTS_DIR / "admet_predictions_by_model.json"
    pred_data = get_or_compute_predictions(cache_path, args.seeds, args.recompute)

    # 관측 데이터 로드
    df_prop = load_propranolol()
    df_meto = load_metoprolol()

    # Propranolol RF 보정 절편 계산 (기존 -1.56 재확인)
    prop_rf_vals = {t: pred_data["Propranolol"]["models"]["rf"][t]["value"] for t in TASKS}
    prop_logp = pred_data["Propranolol"]["logp_rdkit"]
    prop_cal_df = df_prop[df_prop["curve_id"] == DRUGS["Propranolol"]["cal_curve_id"]]
    prop_cal_intercept = calibrate_intercept(prop_rf_vals, prop_logp, prop_cal_df)
    print(f"\nPropranolol RF calibrated intercept = {prop_cal_intercept:.4f}", flush=True)

    summary_rows = []
    meto_comp_frames = []
    meto_sum_rows = []
    prop_params_by_model: dict[str, DrugParams] = {}
    meto_params_by_model: dict[str, DrugParams] = {}
    meto_self_cal_par = None
    meto_self_cal_int = None

    prop_rf_cal = params_from_admet(
        prop_rf_vals["Caco2_Wang"], prop_rf_vals["PPBR_AZ"],
        prop_rf_vals["Clearance_Microsome_AZ"], prop_logp,
        peff_intercept=prop_cal_intercept,
    )

    for drug_name, df_obs in (("Propranolol", df_prop), ("Metoprolol", df_meto)):
        info = DRUGS[drug_name]
        logp = pred_data[drug_name]["logp_rdkit"]
        sel = select_prop if drug_name == "Propranolol" else select_meto

        po_primary = sel(df_obs, "po_single", dose_mg=info["primary_dose_mg"])
        po_all_single = sel(df_obs, "po_single")
        po_other = po_all_single[(po_all_single["dose_mg"] - info["primary_dose_mg"]).abs() >= 1e-3]
        po_ss = sel(df_obs, "po_ss")
        iv_df = sel(df_obs, "iv")

        for mk in ("rf", "gin+desc", "best_week2"):
            mvals = {t: pred_data[drug_name]["models"][mk][t]["value"] for t in TASKS}
            par = params_from_admet(
                mvals["Caco2_Wang"], mvals["PPBR_AZ"],
                mvals["Clearance_Microsome_AZ"], logp,
            )
            if drug_name == "Propranolol":
                prop_params_by_model[mk] = par
            else:
                meto_params_by_model[mk] = par

            # 1) a priori 평가
            for ds_label, sub_df, is_iv in (
                (info["primary_label"], po_primary, False),
                ("po_single_other", po_other, False),
                ("po_ss", po_ss, False),
                ("iv", iv_df, True),
            ):
                comp = compare_iv(par, sub_df, f"{mk}_a_priori") if is_iv else compare_po(par, sub_df, f"{mk}_a_priori", ds_label)
                if drug_name == "Metoprolol":
                    meto_comp_frames.append(comp)
                s = summarize_table(comp)
                row = {
                    "drug": drug_name, "admet_model": mk, "mode": "a_priori",
                    "peff_intercept": PEFF_INTERCEPT, "dataset": ds_label,
                    "caco2": round(mvals["Caco2_Wang"], 3),
                    "ppbr": round(mvals["PPBR_AZ"], 2),
                    "clint_hlm": round(mvals["Clearance_Microsome_AZ"], 2),
                    "fu": round(par.fu, 4),
                    "clint_L_h": round(par.clint_L_h, 1),
                    "fa": round(par.fa, 3),
                    "E_h": round(par.hepatic_extraction(), 3),
                    "F": round(par.bioavailability(), 3),
                    "CL_L_h": round(par.clearance_L_h(), 1),
                    "Vss_L": round(par.vss_L(), 1),
                    **s,
                }
                summary_rows.append(row)
                if drug_name == "Metoprolol":
                    meto_sum_rows.append(row)

            # 2) Propranolol 절편(-1.56)을 Metoprolol에 외부 검증 적용
            if drug_name == "Metoprolol":
                par_ext = params_from_admet(
                    mvals["Caco2_Wang"], mvals["PPBR_AZ"],
                    mvals["Clearance_Microsome_AZ"], logp,
                    peff_intercept=prop_cal_intercept,
                )
                if mk == "rf":
                    meto_rf_ext_cal = par_ext
                for ds_label, sub_df in (
                    (info["primary_label"], po_primary),
                    ("po_single_other", po_other),
                    ("po_ss", po_ss),
                ):
                    comp = compare_po(par_ext, sub_df, f"{mk}_prop_cal", ds_label)
                    meto_comp_frames.append(comp)
                    s = summarize_table(comp)
                    row = {
                        "drug": drug_name, "admet_model": mk, "mode": "propranolol_cal_external",
                        "peff_intercept": round(prop_cal_intercept, 4), "dataset": ds_label,
                        "caco2": round(mvals["Caco2_Wang"], 3),
                        "ppbr": round(mvals["PPBR_AZ"], 2),
                        "clint_hlm": round(mvals["Clearance_Microsome_AZ"], 2),
                        "fu": round(par_ext.fu, 4),
                        "clint_L_h": round(par_ext.clint_L_h, 1),
                        "fa": round(par_ext.fa, 3),
                        "E_h": round(par_ext.hepatic_extraction(), 3),
                        "F": round(par_ext.bioavailability(), 3),
                        "CL_L_h": round(par_ext.clearance_L_h(), 1),
                        "Vss_L": round(par_ext.vss_L(), 1),
                        **s,
                    }
                    summary_rows.append(row)
                    meto_sum_rows.append(row)

                # 3) Metoprolol 자체 1-곡선 보정 (26-PO100에 맞추고 나머지 14곡선 holdout 검증)
                if mk == "rf":
                    cal_df = po_primary[po_primary["curve_id"] == info["cal_curve_id"]]
                    holdout_df = po_primary[po_primary["curve_id"] != info["cal_curve_id"]]
                    meto_int = calibrate_intercept(mvals, logp, cal_df)
                    par_mcal = params_from_admet(
                        mvals["Caco2_Wang"], mvals["PPBR_AZ"],
                        mvals["Clearance_Microsome_AZ"], logp,
                        peff_intercept=meto_int,
                    )
                    meto_self_cal_par = par_mcal
                    meto_self_cal_int = meto_int
                    comp = compare_po(par_mcal, holdout_df, "rf_self_cal_holdout", info["primary_label"])
                    meto_comp_frames.append(comp)
                    s = summarize_table(comp)
                    row = {
                        "drug": drug_name, "admet_model": mk, "mode": "self_cal_holdout",
                        "peff_intercept": round(meto_int, 4), "dataset": info["primary_label"],
                        "caco2": round(mvals["Caco2_Wang"], 3),
                        "ppbr": round(mvals["PPBR_AZ"], 2),
                        "clint_hlm": round(mvals["Clearance_Microsome_AZ"], 2),
                        "fu": round(par_mcal.fu, 4),
                        "clint_L_h": round(par_mcal.clint_L_h, 1),
                        "fa": round(par_mcal.fa, 3),
                        "E_h": round(par_mcal.hepatic_extraction(), 3),
                        "F": round(par_mcal.bioavailability(), 3),
                        "CL_L_h": round(par_mcal.clearance_L_h(), 1),
                        "Vss_L": round(par_mcal.vss_L(), 1),
                        **s,
                    }
                    summary_rows.append(row)
                    meto_sum_rows.append(row)

    df_all = pd.DataFrame(summary_rows)
    df_all.to_csv(RESULTS_DIR / "pbpk_model_comparison.csv", index=False)
    pd.DataFrame(meto_sum_rows).to_csv(RESULTS_DIR / "pk_metoprolol_summary.csv", index=False)
    pd.concat(meto_comp_frames, ignore_index=True).to_csv(
        RESULTS_DIR / "pk_metoprolol_comparison.csv", index=False
    )

    plot_metoprolol(
        df_meto, meto_params_by_model, meto_rf_ext_cal,
        RESULTS_DIR / "pk_metoprolol_po_iv.png",
    )
    plot_two_drugs_comparison(
        df_prop, df_meto,
        prop_params_by_model, prop_rf_cal,
        meto_params_by_model, meto_rf_ext_cal, meto_self_cal_par,
        prop_cal_intercept, meto_self_cal_int,
        RESULTS_DIR / "pk_propranolol_metoprolol_comparison.png",
    )

    # 콘솔 요약 출력
    cols = ["drug", "admet_model", "mode", "dataset", "fu", "clint_hlm", "CL_L_h",
            "F", "cmax_gmfe", "cmax_within_2fold_pct", "auc_gmfe", "auc_within_2fold_pct"]
    print("\n=== PBPK 모델 비교 요약 (Primary PO & IV) ===")
    mask = df_all["dataset"].isin(["po_single_80mg", "po_single_100mg_tartrate", "iv"])
    print(df_all.loc[mask, cols].to_string(index=False))


if __name__ == "__main__":
    main()
