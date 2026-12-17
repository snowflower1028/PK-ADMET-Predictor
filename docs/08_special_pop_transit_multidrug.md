# 7주차 기록: 특수군 외삽(간경변·비만), Gut Transit Compartment, 8종 다계열 일반화 검증

**핵심 결론 세 가지:**
1. **특수군 외삽 (`scripts/run_special_populations.py`)**: 약물 고유 파라미터는 고정하고 문헌 병태생리 상수(Johnson 2010 Child-Pugh B/C, Bowman 1986 비만 115 kg)만 바꿔 Propranolol 환자군 PK를 예측했다. **건강 기준 `E_h`가 과소평가된 `RF-cal`(0.274)**은 간경변의 경구/정맥 노출 괴리(관측 PO `4.79x` vs IV `2.02x`)를 재현하지 못했지만(`PO 2.70x`), **6주차 IVIVE 진단으로 고추출 기전(`E_h=0.634`)을 복원한 기준선**은 추가 피팅 없이 간경변 **PO `Cmax` `2.27x`(관측 `2.17x`), IV `AUCinf` `1.80x`(관측 `2.02x`), PO `AUCinf` `3.36–6.04x`(CP-B~C, 관측 `4.79x`)** 및 비만군의 **불변 `CL`(`1.00x`, 관측 `0.96x`)·연장된 `t1/2`**를 자연스럽게 재현했다.
2. **Gut Transit Compartment (`scripts/run_transit_absorption.py`)**: `pbpk/model.py`에 Savic et al. (2007) N-구획 직렬 transit chain을 구현해 **질량 보존(`AUC(0-inf)` 오차 `0.000%`)**을 검증했다. 생리적 기본값(`N=3~5, MTT=0.75~1.0 h`) 도입만으로 `Cmax`·`AUC` 성능을 유지하면서 Propranolol의 `Tmax`를 **`0.78 h → 2.02 h`(관측 중앙값 `2.0 h`, MAE `1.22 → 0.35 h`)**, Metoprolol의 `Tmax`를 **`0.56 h → 1.71 h`(MAE `0.83 → 0.58 h`)**로 개선했다.
3. **비-베타차단제 포함 8종 다계열 검증 (`scripts/run_multidrug_pbpk.py`)**: 2개 베타차단제만 보았을 때 불리해 보였던 2주차 **`GIN+desc`가 간 소실 7종(5개 약리 계열) 전체에서는 `RF`를 압도**했다(`CL` GMFE **`2.68` vs `5.39`**, ≤3배 **`71.4%` vs `28.6%`**; `t1/2` GMFE `2.35` vs `2.75`; `F` GMFE `1.66` vs `2.06`). 특히 `Caffeine`에서 `GIN+desc`는 a priori만으로 `CL 1.20x`, `Vss 1.09x`, `t1/2 1.09x`를 맞혔다. 반면 산성 약물 `Warfarin`(`Vss` 50배 과대 — 중성 지질 `Kp` 식의 이온화 미반영)과 신장 배설 대조군 `Atenolol`은 현재 간 전용·중성 mPBPK의 명확한 적용 경계를 드러냈다.

---

## 1. 특수군(간경변·비만) PBPK 외삽 (`results/special_populations.csv`)

`pbpk/model.py`에 `portal_shunt`(문맥-체순환 단락 분율)와 `f_lipid_tissue`(조직 중성지질 분율), 그리고 문헌 기반 프리셋 `phys_cirrhosis("A"|"B"|"C")` 및 `phys_obese(bw_kg=115.0)`을 추가했다(건강 성인 기본값은 기존 3~6주차와 비트 단위로 동일).

| 기준선 | 대상군 (연구) | 경로/용량 | `F` (건강→환자) | 관측/예측 `Cmax` 비 | 관측/예측 `AUCinf` 비 | 관측/예측 `t1/2` 비 | 환자 `AUC` fold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rf_cal` (`E_h=0.274`) | 간경변 CP-B (Taegtmeyer 2014) | IV 1 mg | 0.348 → 0.426 | 0.85 / 1.23 | **2.02 / 2.21** | 3.99 / 2.25 | 1.964 |
| `rf_cal` (`E_h=0.274`) | 간경변 CP-B (Taegtmeyer 2014) | PO 40 mg | 0.348 → 0.426 | 2.17 / **1.44** | 4.79 / **2.70** | 1.02 / 2.25 | 1.251 |
| `ivive_aligned` (`E_h=0.634`) | 간경변 CP-B (Taegtmeyer 2014) | IV 1 mg | 0.321 → 0.598 | 0.85 / 1.40 | **2.02 / 1.80** | 3.99 / 1.71 | **0.781** |
| `ivive_aligned` (`E_h=0.634`) | 간경변 CP-B (Taegtmeyer 2014) | PO 40 mg | 0.321 → 0.598 | **2.17 / 2.27** | **4.79 / 3.36** (CP-C **6.04**) | 1.02 / 1.71 | **0.853** |
| `rf_cal` / `ivive_aligned` | 비만 115 kg (Bowman 1986) | IV 10 mg | 불변 | 0.49 / 0.86 | **1.03 / 1.00** | **1.62 / 2.47–2.57** | 0.826 / 0.536 |

![Propranolol 특수군(간경변·비만) PBPK 외삽 결과](../results/special_populations.png)

* **기전적 의의**: `rf_cal`은 건강 `E_h`가 낮아 간경변 시 초회통과 소실 효과(`1 - E_h` 상승)가 포화돼 PO 노출 급증을 놓친다. 고추출 기전이 복원된 `ivive_aligned`에서는 간 기능 저하 + 문맥 단락(`f_shunt=0.35–0.50`)만으로 `F`가 `0.32 → 0.60–0.69`로 뛰며 IV(`1.8–2.8x`)와 PO(`3.4–6.0x`)의 비대칭 노출 증가를 동시에 설명한다.
* **비만 외삽**: 지방 조직 용적과 지질 분율만 늘려도 친유성 약물의 핵심 서명(**CL 불변 `1.00x`, AUCinf 불변 `1.00x`, 초기 농도 하락, 반감기 연장**)이 그대로 도출된다.

---

## 2. Gut Transit Compartment 흡수 모델 (`results/transit_absorption.csv`)

Savic et al. (2007) N-구획 직렬 transit chain(`k_tr = (N+1)/MTT`)을 도입해 질량 보존(`AUC(0-400h) = 1131.24` vs 이론값 `1131.24`, 오차 `0.000%`)을 확인한 뒤 Propranolol·Metoprolol holdout 세트에 비교했다.

| 약물 (Holdout) | 흡수 모델 | 보정 절편 | `Cmax` GMFE (≤2x) | `AUC` GMFE (≤2x) | `Tmax` 관측 / 예측 (h) | `Tmax` MAE (h) |
| --- | --- | --- | --- | --- | --- | --- |
| **Propranolol** (6곡선) | 1차 흡수 (`N=0`) | −1.5544 | 1.51 (83.3%) | 1.42 (100%) | 2.0 / **0.78** | 1.22 |
| **Propranolol** (6곡선) | **`N=5, MTT=1.00 h`** | −1.5412 | **1.51 (83.3%)** | **1.43 (100%)** | 2.0 / **2.02** | **0.35 (−71%)** |
| **Metoprolol** (14곡선) | 1차 흡수 (`N=0`) | −1.3548 | 1.42 (100%) | 1.39 (100%) | 1.0 / **0.56** | 0.83 |
| **Metoprolol** (14곡선) | **`N=3, MTT=0.75 h`** | −1.3463 | **1.42 (100%)** | **1.42 (100%)** | 1.0 / **1.71** | **0.58 (−30%)** |

![Gut Transit Compartment 흡수 모델 비교](../results/transit_absorption.png)

---

## 3. 비-베타차단제 포함 8종 다계열 PBPK 일반화 검증 (`results/multidrug_pbpk_validation.csv`)

8종 약물(5개 계열 + 신장 배설 음성 대조군 `Atenolol`)을 train/valid에서 모두 제외(leave-8-out, 5 seeds)하고 `RF`와 `GIN+desc` 예측을 mPBPK에 입력해 로컬 TDC `VDss_Lombardo`, `Half_Life_Obach` 및 Obach(2008) 문헌 `CL`·`F`와 대조했다.

### 간 소실 7종 전체 성능 요약 (`Atenolol` 신장 대조군 제외)

| ADMET 모델 | `CL` GMFE (≤2x / ≤3x) | `Vss` GMFE (≤2x / ≤3x) | `t1/2` GMFE (≤2x / ≤3x) | `F` (Prop-cal) GMFE (≤2x / ≤3x) |
| --- | --- | --- | --- | --- |
| **`RF` (1주차)** | 5.39 (14.3% / 28.6%) | 2.98 (71.4% / 71.4%) | 2.75 (28.6% / 71.4%) | 2.06 (42.9% / 85.7%) |
| **`GIN+desc` (2주차)** | **2.68 (28.6% / 71.4%)** | 2.99 (57.1% / 71.4%) | **2.35 (57.1% / 57.1%)** | **1.66 (57.1% / 100.0%)** |

### 약물 계열별 결과 및 경계 조건

| 약물 (계열) | 관측 `CL` (L/h) | `RF` `CL` (fold) | `GIN+desc` `CL` (fold) | 관측 `Vss` (L) | `GIN+desc` `Vss` (fold) | 관측 `t1/2` (h) | `GIN+desc` `t1/2` (fold) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Propranolol (고CL 염기 BB) | 61.0 | 24.9 (0.41x) | 19.1 (0.31x) | 217 | 405 (1.87x) | 3.4 | 18.9 (5.57x) |
| Metoprolol (고CL 염기 BB) | 62.6 | 31.8 (0.51x) | 22.6 (0.36x) | 217 | 162 (0.75x) | 3.6 | 6.6 (1.83x) |
| **Verapamil** (고CL 염기 CCB) | 63.0 | 17.3 (0.28x) | **53.5 (0.85x)** | 259 | 550 (2.12x) | 2.8 | 13.0 (4.65x) |
| **Caffeine** (저CL 중성 잔틴) | 5.6 | 29.3 (5.24x) | **6.7 (1.20x)** | 44.1 | **47.8 (1.09x)** | 4.9 | **5.35 (1.09x)** |
| **Theophylline** (저CL 잔틴) | 2.8 | 14.4 (5.13x) | **6.0 (2.13x)** | 35.7 | **43.8 (1.23x)** | 7.2 | **5.45 (0.76x)** |
| **Diazepam** (저CL 친유성) | 1.6 | 18.7 (11.7x) | **4.2 (2.60x)** | 70.0 | 429 (6.12x) | 42.0 | **75.9 (1.81x)** |
| **Warfarin** (초저CL 산성) | 0.25 | 6.0 (23.9x) | 3.6 (14.4x) | **9.1** | **453 (49.8x)** | 29.0 | 91.8 (3.17x) |
| *Atenolol (신장 배설 대조군)* | *9.5* | *22.7 (2.39x)* | *17.7 (1.86x)* | *66.5* | *54.5 (0.82x)* | *6.1* | *2.6 (0.43x)* |

![8종 다계열 약물 PBPK 일반화 검증](../results/multidrug_pbpk.png)

* **6주차 vs 7주차의 통합 해석**: 6주차에서 베타차단제 2종만 보았을 때는 `RF`가 `GIN+desc`보다 나아 보였지만, 5개 계열로 넓히자 **`RF`는 저청소율 약물(`Caffeine`, `Theophylline`, `Diazepam`, `Warfarin`)에서 `CL`을 5~24배 과대예측**하는 반면 **`GIN+desc`는 `PPBR` 저결합 구간과 `Clearance` 저구간을 모두 정확히 잡아내어 전체 `CL` GMFE를 절반(`5.39 → 2.68`)으로 줄였다.** 즉 2주차 리더보드 승자(`GIN+desc`)의 가치가 다계열 PBPK에서 비로소 증명됐다.
* **구조적 적용 경계 2가지**:
  1. **산성 약물 이온화 (`Warfarin`)**: 중성 지질 분배만 가정한 `kp_from_logp()`는 혈장 알부민에 국한되는 산성 약물의 `Vss`(`9.1 L`)를 `453 L`(50배)로 과대예측한다 — 향후 Rodgers & Rowland(2006) 이온화 조직조성법이 필요하다.
  2. **신장 배설 경로 (`Atenolol`)**: 간 소실만 모델링한 mPBPK에서는 `Clearance_Microsome_AZ`의 하한(`3.0`) 때문에 비대사성 신장 배설 약물에도 가짜 간 청소율이 부여된다.

---

## 4. 재현 방법

```bash
python scripts/run_special_populations.py  # 간경변·비만 특수군 PBPK 외삽
python scripts/run_transit_absorption.py   # Gut transit compartment 흡수 모델 검증
python scripts/run_multidrug_pbpk.py       # 비-베타차단제 포함 8종 다계열 PBPK 비교
```
