"""비-베타차단제 포함 8종 약물 다계열 PBPK 일반화 검증 (RF vs GIN+desc).

  python scripts/run_multidrug_pbpk.py

Propranolol·Metoprolol(고추출 염기성 베타차단제)에 한정됐던 검증을
`run_sanity.py`의 8개 약물(5개 약리·BCS·추출률 계열)로 확장한다:
- 고추출 염기성 베타차단제: Propranolol, Metoprolol
- 고추출 염기성 CCB:       Verapamil
- 저추출 중성 잔틴(저PPBR): Caffeine, Theophylline
- 저추출 친유성 벤조디아제핀: Diazepam
- 초저추출 산성 항응고제:   Warfarin (PPBR >98%, 음이온)
- 신장 배설 음성 대조군:    Atenolol (~85% 신장 배설 -> 간 전용 mPBPK의 구조적 한계 확인)

관측 임상 PK 기준:
- `Vss_obs_L`:   로컬 TDC `VDss_Lombardo` 공식 라벨(L/kg) × 70 kg (8/8 전부 존재)
- `thalf_obs_h`: 로컬 TDC `Half_Life_Obach` 공식 라벨(h) (8/8 전부 존재)
- `CL_obs_L_h`, `F_obs`: Propranolol/Metoprolol IV 중앙값 + Obach et al. (2008, DMD 36:1385) 문헌값

누출 차단: 8종 약물의 비카이랄 InChIKey 골격을 train/valid에서 모두 제외(leave-set-out)하고
`RF (desc+fp)`와 `GIN+desc`를 5 seeds로 학습해 동일 4-구획 mPBPK에 입력한다.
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pbpk.model import PEFF_INTERCEPT, PHYS, params_from_admet, simulate  # noqa: E402
from scripts.run_pbpk_models import terminal_half_life  # noqa: E402
from src.config import RESULTS_DIR, SEEDS, TASKS  # noqa: E402
from src.data import get_group, load_task, xy  # noqa: E402
from src.features import featurize  # noqa: E402
from src.stereo import skeleton_key  # noqa: E402
from src.train import TrainConfig, _predict, build_loaders, build_model, fit_model  # noqa: E402
from src.utils import save_json, set_seed  # noqa: E402

RDLogger.DisableLog("rdApp.*")

# (이름, SMILES, 계열, 주 소실경로, 문헌 CL [L/h, 70 kg], 문헌 F, 출처)
DRUG_PANEL = [
    ("Propranolol", "CC(C)NCC(O)COc1cccc2ccccc12", "High-CL basic (BB)", "hepatic", 61.0, 0.26, "Observed IV median (5 studies)"),
    ("Metoprolol", "COCCc1ccc(OCC(O)CNC(C)C)cc1", "High-CL basic (BB)", "hepatic", 62.6, 0.45, "Observed IV median (7 curves)"),
    ("Verapamil", "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC", "High-CL basic (CCB)", "hepatic", 63.0, 0.22, "Obach 2008 DMD 36:1385"),
    ("Caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "Low-CL xanthine", "hepatic", 5.6, 0.99, "Blanchard 1983 / Obach 2008"),
    ("Theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O", "Low-CL xanthine", "hepatic", 2.8, 0.96, "Ogilvie 1978 / Obach 2008"),
    ("Diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", "Low-CL lipophilic", "hepatic", 1.6, 0.98, "Kaplan 1973 / Obach 2008"),
    ("Warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "Ultra-low-CL acidic", "hepatic", 0.25, 0.99, "Obach 2008 DMD 36:1385"),
    ("Atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "Renal control (BB)", "renal", 9.5, 0.50, "Obach 2008 (~85% renal)"),
]

PROP_CAL_INTERCEPT = -1.5544


def load_tdc_clinical_refs(group) -> dict[str, dict]:
    """로컬 TDC VDss_Lombardo, Half_Life_Obach에서 8종 약물의 공식 임상 라벨을 읽는다."""
    keys = {row[0]: skeleton_key(row[1]) for row in DRUG_PANEL}
    refs: dict[str, dict] = {name: {} for name in keys}
    for task, col_key in (("VDss_Lombardo", "vdss_L_kg"), ("Half_Life_Obach", "thalf_h")):
        sp = load_task(group, task, seed=1)
        df = pd.concat([sp["train"], sp["valid"], sp["test"]], ignore_index=True)
        df["key"] = [skeleton_key(s) for s in df["Drug"]]
        for name, k in keys.items():
            vals = df.loc[df["key"] == k, "Y"].to_numpy(dtype=float)
            refs[name][col_key] = float(np.mean(vals)) if len(vals) else float("nan")
    return refs


def predict_panel(group, seeds: list[int], cache_path: Path, recompute: bool) -> dict:
    """8종 약물을 한 번에 train/valid에서 제외하고 RF와 GIN+desc로 5-seed 예측한다."""
    if cache_path.exists() and not recompute:
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    import torch

    names = [r[0] for r in DRUG_PANEL]
    smiles_list = [r[1] for r in DRUG_PANEL]
    target_keys = {skeleton_key(s) for s in smiles_list}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TrainConfig()

    out = {
        name: {
            "smiles": smi,
            "logp_rdkit": float(Descriptors.MolLogP(Chem.MolFromSmiles(smi))),
            "rf": {},
            "gin+desc": {},
        }
        for name, smi, *_ in DRUG_PANEL
    }

    x_target_rf = featurize(smiles_list, "desc+fp")

    for task in TASKS:
        metric = TASKS[task]["metric"]
        rf_mat = []
        gin_mat = []
        print(f"\n=== {task} (leave-8-out, seeds={seeds}) ===", flush=True)
        for seed in seeds:
            # --- RF (train+valid, target_keys 제외) ---
            set_seed(seed)
            sp = load_task(group, task, seed)
            tr_s, tr_y = xy(sp["train"])
            va_s, va_y = xy(sp["valid"])
            tv_s = list(tr_s) + list(va_s)
            tv_y = np.concatenate([tr_y.to_numpy(), va_y.to_numpy()])
            keep_tv = [i for i, s in enumerate(tv_s) if skeleton_key(s) not in target_keys]
            x_tv = featurize([tv_s[i] for i in keep_tv], "desc+fp")
            rf = RandomForestRegressor(
                n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed
            )
            rf.fit(x_tv, tv_y[keep_tv])
            rf_mat.append(rf.predict(x_target_rf))

            # --- GIN+desc (train 학습, valid early stopping, 양쪽에서 target_keys 제외) ---
            set_seed(seed)
            tr_s_l, tr_y_a = list(tr_s), tr_y.to_numpy(dtype=np.float64)
            va_s_l, va_y_a = list(va_s), va_y.to_numpy(dtype=np.float64)
            ktr = [i for i, s in enumerate(tr_s_l) if skeleton_key(s) not in target_keys]
            kva = [i for i, s in enumerate(va_s_l) if skeleton_key(s) not in target_keys]
            loaders, scaler, n_feat, meta = build_loaders(
                task, "gin+desc", seed, cfg,
                [tr_s_l[i] for i in ktr], tr_y_a[ktr],
                [va_s_l[i] for i in kva], va_y_a[kva],
                smiles_list, verbose=False,
            )
            model = build_model("gin+desc", cfg, n_feat, meta, device)
            fit_model(model, "gin+desc", loaders, scaler, va_y_a[kva], metric, cfg, device, verbose=False)
            g_pred = scaler.inverse(_predict(model, loaders["test"], "gin+desc", device))
            gin_mat.append(g_pred)

        rf_arr = np.asarray(rf_mat)   # (n_seeds, 8)
        gin_arr = np.asarray(gin_mat)
        for i, name in enumerate(names):
            out[name]["rf"][task] = {"mean": float(rf_arr[:, i].mean()), "std": float(rf_arr[:, i].std())}
            out[name]["gin+desc"][task] = {"mean": float(gin_arr[:, i].mean()), "std": float(gin_arr[:, i].std())}
            print(f"  {name:13s} | RF={rf_arr[:,i].mean():7.2f} +/- {rf_arr[:,i].std():4.2f} | "
                  f"GIN+desc={gin_arr[:,i].mean():7.2f} +/- {gin_arr[:,i].std():4.2f}", flush=True)

    save_json(out, cache_path)
    print(f"\n저장: {cache_path}", flush=True)
    return out


def sim_thalf(par) -> float:
    # t1/2가 긴 약물(Diazepam/Warfarin)도 정확히 말단 기울기를 잡도록 Vss/CL 기반 창 설정
    est_t = max(24.0, 6.0 * np.log(2.0) * par.vss_L() / max(par.clearance_L_h(), 1e-3))
    t_end = min(max(72.0, est_t), 2000.0)
    s = simulate(par, 10.0, "IV", t_end_h=t_end, n_points=1200)
    tail = s["time_h"] >= 0.4 * t_end
    return terminal_half_life(s["time_h"][tail], s["conc_ug_L"][tail], n_tail=200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    group = get_group()
    tdc_refs = load_tdc_clinical_refs(group)
    pred_data = predict_panel(
        group, args.seeds, RESULTS_DIR / "admet_multidrug_8.json", args.recompute
    )

    rows = []
    for name, smi, dclass, elim_route, cl_obs, f_obs, src in DRUG_PANEL:
        logp = pred_data[name]["logp_rdkit"]
        vss_obs = tdc_refs[name]["vdss_L_kg"] * PHYS.bw_kg
        thalf_obs = tdc_refs[name]["thalf_h"]

        for mk in ("rf", "gin+desc"):
            caco2 = pred_data[name][mk]["Caco2_Wang"]["mean"]
            ppbr = pred_data[name][mk]["PPBR_AZ"]["mean"]
            clint = max(0.5, pred_data[name][mk]["Clearance_Microsome_AZ"]["mean"])

            par_ap = params_from_admet(caco2, ppbr, clint, logp)
            par_cal = params_from_admet(caco2, ppbr, clint, logp, peff_intercept=PROP_CAL_INTERCEPT)

            cl_sim = par_ap.clearance_L_h()
            vss_sim = par_ap.vss_L()
            thalf_sim = sim_thalf(par_ap)
            f_ap = par_ap.bioavailability()
            f_cal = par_cal.bioavailability()

            rows.append({
                "drug": name,
                "drug_class": dclass,
                "elim_route": elim_route,
                "admet_model": mk,
                "logp_rdkit": round(logp, 2),
                "caco2_pred": round(caco2, 3),
                "ppbr_pred": round(ppbr, 2),
                "clint_hlm_pred": round(clint, 2),
                "fu_pred": round(par_ap.fu, 4),
                "CL_obs_L_h": cl_obs,
                "CL_sim_L_h": round(cl_sim, 2),
                "CL_fold": round(cl_sim / cl_obs, 3),
                "Vss_obs_L": round(vss_obs, 1),
                "Vss_sim_L": round(vss_sim, 1),
                "Vss_fold": round(vss_sim / vss_obs, 3),
                "thalf_obs_h": round(thalf_obs, 2),
                "thalf_sim_h": round(thalf_sim, 2),
                "thalf_fold": round(thalf_sim / thalf_obs, 3),
                "F_obs": f_obs,
                "F_sim_apriori": round(f_ap, 3),
                "F_sim_prop_cal": round(f_cal, 3),
                "F_fold_prop_cal": round(f_cal / f_obs, 3),
                "ref_source": src,
            })

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "multidrug_pbpk_validation.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n저장: {out_csv}\n")

    show = [
        "drug", "drug_class", "admet_model", "ppbr_pred", "clint_hlm_pred",
        "CL_obs_L_h", "CL_sim_L_h", "CL_fold", "Vss_obs_L", "Vss_sim_L", "Vss_fold",
        "thalf_obs_h", "thalf_sim_h", "thalf_fold",
    ]
    print(df[show].to_string(index=False))

    # 요약 지표 (간 소실 7종 기준)
    print("\n=== 간 소실 7종 요약 (Atenolol 신장 대조군 제외) ===")
    hep = df[df["elim_route"] == "hepatic"]
    for mk in ("rf", "gin+desc"):
        sub = hep[hep["admet_model"] == mk]
        for metric, col in (("CL", "CL_fold"), ("Vss", "Vss_fold"), ("t1/2", "thalf_fold"), ("F (prop-cal)", "F_fold_prop_cal")):
            vals = sub[col].to_numpy()
            gmfe = float(np.exp(np.mean(np.abs(np.log(vals)))))
            w2 = float(np.mean((vals >= 0.5) & (vals <= 2.0)) * 100.0)
            w3 = float(np.mean((vals >= 1.0 / 3.0) & (vals <= 3.0)) * 100.0)
            print(f"  [{mk:8s}] {metric:12s}: GMFE={gmfe:5.2f} | <=2x: {w2:5.1f}% | <=3x: {w3:5.1f}%")

    # --- 2x2 산점도 비교 (CL, Vss, t1/2, F) ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.2))

    panels = [
        (axes[0, 0], "CL_obs_L_h", "CL_sim_L_h", "A. Systemic Clearance CL (L/h)", (0.15, 120), True, "lower right"),
        (axes[0, 1], "Vss_obs_L", "Vss_sim_L", "B. Volume of Distribution Vss (L)", (5, 700), True, "lower right"),
        (axes[1, 0], "thalf_obs_h", "thalf_sim_h", "C. Terminal Half-Life t1/2 (h)", (1.5, 130), True, "lower right"),
        (axes[1, 1], "F_obs", "F_sim_prop_cal", "D. Oral Bioavailability F (Prop-cal -1.55)", (0.05, 1.15), False, "upper left"),
    ]

    label_offsets = {
        "Caffeine": (5, -10),
        "Theophylline": (-42, 6),
        "Propranolol": (5, -10),
        "Metoprolol": (5, 4),
        "Verapamil": (5, 4),
        "Diazepam": (5, 4),
        "Warfarin": (6, -4),
        "Atenolol": (5, 4),
    }

    for ax, xcol, ycol, title, lims, is_log, leg_loc in panels:
        grid = np.geomspace(lims[0], lims[1], 100) if is_log else np.linspace(lims[0], lims[1], 100)
        ax.plot(grid, grid, "k-", lw=1.2, alpha=0.7, label="Identity (1:1)")
        ax.fill_between(grid, grid / 2.0, grid * 2.0, color="#4C72B0", alpha=0.10, label="2-fold band")
        ax.plot(grid, grid * 3.0, color="#888888", ls=":", lw=0.9)
        ax.plot(grid, grid / 3.0, color="#888888", ls=":", lw=0.9, label="3-fold lines")

        for mk, col, mkr in (("rf", "#4C72B0", "o"), ("gin+desc", "#DD8452", "s")):
            sub = df[df["admet_model"] == mk]
            hep_s = sub[sub["elim_route"] == "hepatic"]
            ren_s = sub[sub["elim_route"] == "renal"]
            ax.scatter(hep_s[xcol], hep_s[ycol], s=58, color=col, marker=mkr, alpha=0.9,
                       edgecolor="white", linewidth=0.6, label=f"{mk} (hepatic)", zorder=4)
            ax.scatter(ren_s[xcol], ren_s[ycol], s=68, facecolors="none", edgecolors=col,
                       marker="^", linewidth=1.8, label=f"{mk} (renal ctrl)" if mk == "rf" else None, zorder=5)

        # 약물 이름 라벨 (RF 점 기준)
        rf_sub = df[df["admet_model"] == "rf"]
        for _, r in rf_sub.iterrows():
            dx, dy = label_offsets.get(r["drug"], (5, 4))
            ax.annotate(
                r["drug"], (r[xcol], r[ycol]),
                textcoords="offset points", xytext=(dx, dy), fontsize=7.8, color="#222222",
            )
        if is_log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.set_xlabel(f"Observed ({xcol.replace('_obs_', ' ').replace('_obs', '')})")
        ax.set_ylabel(f"Predicted ({ycol.replace('_sim_', ' ').replace('_sim', '')})")
        ax.set_title(title)
        ax.legend(fontsize=7.3, loc=leg_loc)
        ax.grid(alpha=0.25)

    fig.suptitle(
        "Multi-Class 8-Drug PBPK Generalization: Observed vs. ML-Predicted PK (RF vs. GIN+desc)",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_png = RESULTS_DIR / "multidrug_pbpk.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"그림 저장: {out_png}")


if __name__ == "__main__":
    main()
