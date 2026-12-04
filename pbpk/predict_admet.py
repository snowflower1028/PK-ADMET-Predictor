"""한 분자의 세 ADMET 물성을 예측한다. PBPK 입력을 만들기 위한 단계다.

**누출 처리가 이 파일의 요점이다.**

프로프라놀롤·메토프롤롤 등 대상 분자가 TDC 데이터셋에 들어 있는지
InChIKey 골격 비교(입체화학 무시)로 확인하고, train/valid에 있으면
**해당 분자를 빼고 다시 학습해서** 예측한다.

지원 모델(`model_kind`):
- `"rf"` (기본값, 1주차 기준선): RandomForest (`desc+fp`, train+valid 학습)
- `"gin+desc"` (2주차 GNN 최고 모델): `src/train.py`의 `build_loaders` /
  `build_model` / `fit_model`과 동일한 결정적 학습 루프 사용 (train 학습,
  valid early stopping, 누출 분자는 train·valid 양쪽에서 제외)
- `"best_week2"` (1~2주차 과제별 최고 조합):
  - `Caco2_Wang`: `rf` (MAE 0.279 vs GIN+desc 0.343)
  - `PPBR_AZ`: `gin+desc` (MAE 7.982 vs RF 8.657)
  - `Clearance_Microsome_AZ`: `gin+desc` (Spearman 0.562 vs RF 0.506)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# torch import 전에 cuBLAS 결정적 작업공간을 확보한다
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.config import SEEDS, TASKS
from src.data import load_task, xy
from src.features import featurize
from src.stereo import skeleton_key
from src.utils import set_seed

# 1주차 격자에서 세 과제 모두 가장 좋았던 조합 (기존 기본값 유지)
BEST_MODEL = "rf"
BEST_FEATURES = "desc+fp"

# 1~2주차 과제별 최고 모델 매핑 (results/baseline.csv, results/models.csv 기준)
BEST_WEEK2_BY_TASK: dict[str, str] = {
    "Caco2_Wang": "rf",
    "PPBR_AZ": "gin+desc",
    "Clearance_Microsome_AZ": "gin+desc",
}


@dataclass
class Prediction:
    task: str
    value: float
    std: float
    leaked: bool          # 원래 train/valid에 있었는지
    excluded_n: int       # 학습에서 뺀 행 수
    train_values: list    # 뺐다면 그 값들 (보고용)
    n_seeds: int
    model_kind: str = BEST_MODEL

    def __repr__(self) -> str:
        tag = f", train/valid에서 {self.excluded_n}건 제외" if self.leaked else ""
        return (
            f"{self.task} [{self.model_kind}]: {self.value:.3f} +/- {self.std:.3f} "
            f"(seed {self.n_seeds}개{tag})"
        )


def resolve_model_kind(task_name: str, model_kind: str) -> str:
    """`best_week2` 별칭을 과제별 실제 모델 이름으로 푼다."""
    if model_kind == "best_week2":
        return BEST_WEEK2_BY_TASK[task_name]
    if model_kind not in ("rf", "gin+desc", "gin", "mlp"):
        raise ValueError(f"지원하지 않는 model_kind: {model_kind}")
    return model_kind


def find_in_task(group, task_name: str, target_smiles: str) -> dict:
    """한 과제의 세 split에서 해당 분자를 찾는다."""
    key = skeleton_key(target_smiles)
    split = load_task(group, task_name, seed=SEEDS[0])
    hits = {"train": [], "valid": [], "test": []}
    for name in hits:
        for smi, y in zip(split[name]["Drug"], split[name]["Y"]):
            if skeleton_key(smi) == key:
                hits[name].append((smi, float(y)))
    return hits


def _predict_rf(
    group,
    task_name: str,
    target_smiles: str,
    key: str,
    seeds: list[int],
    exclude_target: bool,
) -> tuple[list[float], int]:
    x_target = featurize([target_smiles], BEST_FEATURES)
    preds, excluded_n = [], 0
    for seed in seeds:
        set_seed(seed)
        split = load_task(group, task_name, seed)
        smiles, ys = [], []
        for part in ("train", "valid"):
            s, y = xy(split[part])
            smiles += list(s)
            ys += list(y.to_numpy())

        if exclude_target:
            keep = [i for i, s in enumerate(smiles) if skeleton_key(s) != key]
            excluded_n = len(smiles) - len(keep)
            smiles = [smiles[i] for i in keep]
            ys = [ys[i] for i in keep]

        x = featurize(smiles, BEST_FEATURES)
        model = RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
        model.fit(x, np.asarray(ys, dtype=np.float64))
        preds.append(float(model.predict(x_target)[0]))
    return preds, excluded_n


def _predict_torch(
    group,
    task_name: str,
    target_smiles: str,
    key: str,
    seeds: list[int],
    model_kind: str,
    exclude_target: bool,
    device: str | None = None,
) -> tuple[list[float], int]:
    """2주차 PyTorch 모델(gin+desc 등)로 대상 분자를 예측한다.

    `src/train.py`의 `build_loaders`, `build_model`, `fit_model`을 그대로 써서
    2주차 리더보드(`results/models.csv`)와 동일한 전처리·하이퍼파라미터·early stopping
    경로를 보장한다. 누출 분자는 train과 valid 양쪽에서 모두 제외한다.
    """
    import torch
    from src.train import TrainConfig, _predict, build_loaders, build_model, fit_model

    cfg = TrainConfig()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    metric = TASKS[task_name]["metric"]

    preds, excluded_n = [], 0
    for seed in seeds:
        set_seed(seed)
        split = load_task(group, task_name, seed)
        tr_s, tr_y = xy(split["train"])
        va_s, va_y = xy(split["valid"])
        tr_s, tr_y = list(tr_s), list(tr_y.to_numpy())
        va_s, va_y = list(va_s), list(va_y.to_numpy())

        if exclude_target:
            tr_keep = [i for i, s in enumerate(tr_s) if skeleton_key(s) != key]
            va_keep = [i for i, s in enumerate(va_s) if skeleton_key(s) != key]
            excluded_n = (len(tr_s) - len(tr_keep)) + (len(va_s) - len(va_keep))
            tr_s = [tr_s[i] for i in tr_keep]
            tr_y = [tr_y[i] for i in tr_keep]
            va_s = [va_s[i] for i in va_keep]
            va_y = [va_y[i] for i in va_keep]

        loaders, scaler, n_features, meta = build_loaders(
            task_name, model_kind, seed, cfg,
            tr_s, np.asarray(tr_y, dtype=np.float64),
            va_s, np.asarray(va_y, dtype=np.float64),
            [target_smiles], verbose=False,
        )
        model = build_model(model_kind, cfg, n_features, meta, dev)
        fit_model(
            model, model_kind, loaders, scaler,
            np.asarray(va_y, dtype=np.float64), metric, cfg, dev, verbose=False,
        )
        pred_val = scaler.inverse(_predict(model, loaders["test"], model_kind, dev))
        preds.append(float(pred_val[0]))
    return preds, excluded_n


def predict_one(
    group,
    task_name: str,
    target_smiles: str,
    seeds=None,
    exclude_target: bool = True,
    model_kind: str = BEST_MODEL,
    device: str | None = None,
) -> Prediction:
    """대상 분자의 물성을 예측한다.

    exclude_target=True면 학습 전에 대상 분자(입체이성질체 포함)를
    train/valid에서 빼낸다. train/valid에 없으면 아무 일도 일어나지 않는다.
    """
    seeds = list(seeds or SEEDS)
    key = skeleton_key(target_smiles)
    if key is None:
        raise ValueError(f"SMILES를 파싱할 수 없다: {target_smiles}")

    resolved = resolve_model_kind(task_name, model_kind)
    hits = find_in_task(group, task_name, target_smiles)
    leaked = bool(hits["train"] or hits["valid"])
    train_values = [v for _, v in hits["train"] + hits["valid"]]

    if resolved == "rf":
        preds, excluded_n = _predict_rf(
            group, task_name, target_smiles, key, seeds, exclude_target
        )
    else:
        preds, excluded_n = _predict_torch(
            group, task_name, target_smiles, key, seeds, resolved, exclude_target, device
        )

    return Prediction(
        task=task_name,
        value=float(np.mean(preds)),
        std=float(np.std(preds)),
        leaked=leaked,
        excluded_n=excluded_n,
        train_values=train_values,
        n_seeds=len(seeds),
        model_kind=resolved,
    )


def predict_all(
    group,
    target_smiles: str,
    seeds=None,
    model_kind: str = BEST_MODEL,
    device: str | None = None,
) -> dict[str, Prediction]:
    """세 과제를 모두 예측한다. 누출된 과제는 자동으로 제외 학습이 된다."""
    return {
        task: predict_one(
            group, task, target_smiles, seeds,
            exclude_target=True, model_kind=model_kind, device=device,
        )
        for task in TASKS
    }
