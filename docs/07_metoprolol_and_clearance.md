# 6주차 기록: Metoprolol 외부 검증, 2주차 모델(`GIN+desc`)→PBPK 직접 연계, Clearance 과소예측 원인 규명

**한 줄 결론:**
1. **Metoprolol human PK(35곡선, 21편 논문) 외부 검증**에서도 Propranolol과 동일한 패턴(a priori PO 과소예측 + IV 청소율 ~2배 과소예측)이 재현됐다. Propranolol에서 보정한 `Caco-2 → Peff` 절편(`-1.5544`)을 추가 보정 없이 Metoprolol에 적용하면 15편 단회 PO 100 mg 연구의 **AUC GMFE가 `3.27 → 1.37`(2배 안쪽 93.3%)**로 크게 개선된다.
2. **2주차 최고 모델(`GIN+desc`, `best_week2`)을 PBPK에 직접 연결**한 결과, 리더보드(`Clearance` Spearman `0.562` vs RF `0.506`, `PPBR` MAE `7.982` vs RF `8.657`)에서 우세했던 `GIN+desc`가 두 약물의 **IV 청소율 예측은 오히려 악화**시켰다(Propranolol `24.6 → 20.0 L/h`, Metoprolol `31.0 → 22.5 L/h`).
3. **Clearance 과소예측의 주원인은 단일 요인이 아니라 3개 층위의 중첩**이며, 두 베타차단제에서 지배적 원인이 갈린다:
   * **Propranolol**: 인체 IV 관측치(`61.0 L/h`) 역산 시 필요한 HLM 환산 고유청소율이 **`198.2 uL/min/mg`**로 TDC 데이터셋 상한(`150.0`)을 초과한다. 문헌 실험값(`35 uL/min/mg`)·문헌 `fu_p`·`fu_inc`·`B/P`를 모두 넣어도 표준 IVIVE는 `27.2 L/h`(0.45배)에 그친다 — **NADPH 마이크로솜의 UGT 포합 대사 누락 + 보편적 HLM 경험적 IVIVE 과소예측(~4~5배)**이 지배적이다.
   * **Metoprolol**: 필요 HLM 환산 고유청소율은 **`52.3 uL/min/mg`**로 데이터셋 범위 안에 있지만, (a) `Clearance_Microsome_AZ`의 최근접 유사체(Tanimoto `0.68`)가 하한 절단값 `Y=3.0`에 걸린 국소 편향, (b) 4주차에서 발견한 `PPBR_AZ` 저결합 실패(`fu_p` 관측 `0.89` vs RF `0.626`), (c) HLM 경험적 IVIVE 과소예측(~2.7배)이 동시에 작용한다.

---

## 1. Metoprolol Human PK 데이터셋 추가 (`pbpk/observed_metoprolol.py`)

사용자 정리 다종 Metoprolol PK 시트에서 Human 블록 **35곡선(21편 논문, 367개 관측점)**을 감사·추출해 `data/metoprolol_human_tidy.csv`로 저장하고, `pbpk/observed.py`와 동일한 명시적 매니페스트(`CURVES`, `EXCLUDED`, 점 개수 검증) 구조를 `pbpk/observed_metoprolol.py`에 구현했다.

* **염(salt) 환산 확인**: Metoprolol tartrate : free base = `1.28 : 1`. 혈중 농도(`ng/mL = ug/L`)가 free base 기준이므로 투여량 `dose_mg`도 free base 환산값(`100 mg tartrate = 78.125 mg base`, `5 mg tartrate = 3.90625 mg base`)으로 통일했다. Regårdh 1974 IV 곡선(`23-IV5`)의 `Dose_base / AUC_inf = 60.6 L/h (1010 mL/min)`이 원표의 `989.9 mL/min`과 일치함을 확인했다.
* **주입 시간 기준 보정**: 10분 정맥주입 후 5분 채혈부터 단조 감소하는 2곡선(`23-IV5`, `48-IV50`)은 원표 시간이 주입 종료 기준이므로 `time_offset_h = 10/60`을 더해 투여 시작 기준으로 맞췄다(150분 주입 `39-IV89`는 2.5 h에 Cmax 도달하므로 `offset = 0`).

| 세트 (`dataset`) | 곡선 | 연구 | 점 | 용도 |
| --- | --- | --- | --- | --- |
| 경구 단회 100 mg tartrate (`78.125 mg base`) | 15 | 15 | 156 | 주 검증 |
| 경구 단회, 타 용량 (5–200 mg tartrate) | 7 | 5 | 76 | 보조 |
| 경구 정상상태 100 mg tartrate q12h | 4 | 3 | 47 | 보조 (축적 확인) |
| 정맥 주입 (5–88.7 mg tartrate, 10/150 min) | 7 | 4 | 64 | 소실 교차검증 |
| 보조 분리 (`aux`: 5약물 cocktail, 2회 투여) | 2 | 2 | 24 | 정리본에만 수록 |

* Metoprolol IV 관측 소실 기준(7곡선, 4연구): **청소율 `42.9–80.6 L/h`(중앙값 `62.6 L/h`)**, **말단 반감기 `2.54–3.89 h`(중앙값 `2.71 h`)**.

---

## 2. 2주차 최고 모델(`GIN+desc`, `best_week2`) → PBPK 직접 연계

`pbpk/predict_admet.py`에 `model_kind="gin+desc"`와 `"best_week2"`(`Caco2=RF`, `PPBR/Clearance=GIN+desc`)를 추가했다. 대상 분자의 비카이랄 InChIKey 골격을 `train`·`valid` 양쪽에서 제외하고 5-seed 결정적 학습(`src/train.py` 동일 경로)을 수행했다(`scripts/run_pbpk_models.py`, `results/admet_predictions_by_model.json`).

### ADMET 예측값 비교 (5 seeds, 누출 제외)

| 약물 | 모델 | `Caco2_Wang` (log Papp) | `PPBR_AZ` (%) | `Clearance_Microsome_AZ` (uL/min/mg) | 누출 제외 |
| --- | --- | --- | --- | --- | --- |
| **Propranolol** | `rf` (1주차) | −4.537 ± 0.006 | **79.36 ± 1.37** (정답 82.51) | **33.81 ± 2.36** | PPBR 4건 |
| **Propranolol** | `gin+desc` (2주차) | −4.649 ± 0.081 | 62.57 ± 7.53 | 14.17 ± 6.82 | PPBR 4건 |
| **Metoprolol** | `rf` (1주차) | −4.664 ± 0.003 (정답 −4.349) | 37.43 ± 0.55 (문헌 ~11) | **15.55 ± 1.08** | Caco2 1건 |
| **Metoprolol** | `gin+desc` (2주차) | −4.712 ± 0.155 | **28.85 ± 6.69** (문헌 ~11) | 8.65 ± 8.09 | Caco2 1건 |

* 5주차 `gin+stack-plain`에서 관찰됐던 Propranolol PPBR 하락(`62.5%`)이 **순수 2주차 `GIN+desc`(`62.6%`)에서 동일하게 발생**했다. 스태킹 때문이 아니라 `GIN+desc` 자체의 특성이다.
* Metoprolol PPBR에서는 `GIN+desc`(`28.9%`)가 `RF`(`37.4%`)보다 문헌값(`~11%`)에 더 가까웠지만, `Clearance`는 두 약물 모두 `GIN+desc`가 `RF`의 절반 수준(`14.2`, `8.65`)으로 크게 떨어지고 seed 분산(`±6.8`, `±8.1`)도 매우 컸다.

### PBPK 임상 PK 비교 (`results/pbpk_model_comparison.csv`, `results/pk_metoprolol_summary.csv`)

| 약물 | 모델 / 모드 | 데이터셋 | `CL` (L/h) | `t1/2` (h) | `Cmax` GMFE (≤2x) | `AUC` GMFE (≤2x) |
| --- | --- | --- | --- | --- | --- | --- |
| **Propranolol** | `rf` (a priori) | PO 80 mg (7) | 24.6 | — | 4.51 (0%) | 1.97 (57%) |
| **Propranolol** | `gin+desc` (a priori) | PO 80 mg (7) | **20.0** | — | 5.15 (0%) | 2.15 (57%) |
| **Propranolol** | `best_week2` (a priori) | PO 80 mg (7) | **20.0** | — | 4.06 (14%) | 1.74 (71%) |
| **Propranolol** | `rf` / `gin+desc` | IV (5) | **24.6 / 20.0** (관측 61.0) | **13.9 / 18.4** (관측 3.66) | — | 1.22 / 1.25 (100%) |
| **Metoprolol** | `rf` (a priori) | PO 100 mg (15) | 31.0 | — | 8.27 (0%) | 3.27 (13%) |
| **Metoprolol** | `gin+desc` (a priori) | PO 100 mg (15) | **22.5** | — | 6.61 (0%) | 2.55 (20%) |
| **Metoprolol** | `best_week2` (a priori) | PO 100 mg (15) | **22.5** | — | 5.99 (0%) | 2.33 (40%) |
| **Metoprolol** | `rf` + **Prop 보정(`-1.5544`)** | PO 100 mg (15) | 31.0 | — | 2.60 (13%) | **1.37 (93%)** |
| **Metoprolol** | `best_week2` + **Prop 보정(`-1.5544`)** | PO 100 mg (15) | 22.5 | — | **1.98 (53%)** | **1.40 (87%)** |
| **Metoprolol** | `rf` + 자체 1곡선 보정(`-1.3548`) | PO 100 mg holdout (14) | 31.0 | — | **1.42 (100%)** | **1.39 (100%)** |
| **Metoprolol** | `rf` / `gin+desc` | IV (7) | **31.0 / 22.5** (관측 62.6) | **4.85 / 6.42** (관측 2.71) | — | 1.18 / 1.53 (100%) |

![Metoprolol PO 100 mg tartrate와 dose-normalized IV 비교](../results/pk_metoprolol_po_iv.png)

* **외부 타당성 검증 결과**: Propranolol 1곡선으로 보정한 절편(`-1.5544`)을 Metoprolol에 그대로 적용하자 단회 100 mg AUC GMFE가 `3.27 → 1.37`(**93.3% 2배 이내**), 타 용량(5–200 mg) AUC GMFE도 `3.90 → 1.48`(**85.7% 2배 이내**)로 개선됐다. 즉 기본 절편(`-1.9`)이 두 약물 공통으로 흡수를 과소평가하고 있었다는 사실이 외부 약물에서도 확인됐다.
* **그러나 `GIN+desc` 연계 시 PO가 조금 나아 보이는 이유도 오류 상쇄다**: Metoprolol `best_week2`의 PO Cmax/AUC가 `rf`보다 좋아 보이는 것은, `CL`이 더 낮아지면서(`31.0 → 22.5 L/h`) `E_h`가 더 작아져(`0.344 → 0.250`) 낮은 `Fa`를 상쇄했기 때문이다. IV 패널(오른쪽)에서 `gin+desc` 곡선이 관측점 위로 더 크게 떠 있는 것이 그 증거다.

---

## 3. Clearance 과소예측 원인 규명 (`scripts/run_clearance_diagnosis.py`)

![Clearance 과소예측 3단계 진단](../results/clearance_diagnosis.png)

### 원인 1: `Clearance_Microsome_AZ` 데이터셋의 양측 절단(censoring)과 극단적 우편향
* 전체 1,102개 분자 중 **26.0%(287개)가 하한 `3.0 uL/min/mg`에 절단**, **7.6%(84개)가 상한 `150.0 uL/min/mg`에 절단**돼 있다. 중앙값은 **`12.73`**, 평균은 `34.22`다.
* 인체 IV 관측치에서 well-stirred 식을 역산해 필요한 HLM 환산 `CLint,u`를 구하면:
  * **Propranolol** (`CL_obs=61.0 L/h`, `fu_p=0.175`, `B/P=0.89`): **`198.2 uL/min/mg`** → **데이터셋 상한(`150.0`) 자체를 초과한다.**
  * **Metoprolol** (`CL_obs=62.6 L/h`, `fu_p=0.89`, `B/P=1.10`): **`52.3 uL/min/mg`** → 데이터셋 범위 안이지만, 학습셋 내 최근접 유사체(Tanimoto `0.68`, `0.36`)가 모두 하한 **`Y=3.0`**에 있어 예측이 아래로 끌린다.

### 원인 2: 공식 테스트셋 보정 감사 — `RF(MSE)` vs `GIN+desc(Huber)` (`results/clearance_calibration_audit.csv`)

| 모델 | 구간 | n | Spearman (전체) | 관측 평균 | 예측 평균 | 예측/관측 비 | 관측 중앙값 | 예측 중앙값 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rf (MSE)` | 전체 | 221 | 0.5085 | 28.85 | 30.86 | 1.070 | 8.00 | 25.67 |
| `rf (MSE)` | `Y <= 5` | 92 | 0.5085 | 3.19 | 21.67 | 6.798 | 3.00 | 16.07 |
| `rf (MSE)` | `Y >= 50` | 42 | 0.5085 | 108.35 | **49.14** | **0.453** | 114.75 | 47.04 |
| `rf (MSE)` | `Y >= 100` | 24 | 0.5085 | 139.24 | **50.94** | **0.366** | 150.00 | 47.04 |
| `gin+desc (Huber)` | 전체 | 221 | **0.5880** | 28.85 | **25.73** | **0.892** | 8.00 | **17.88** |
| `gin+desc (Huber)` | `Y <= 5` | 92 | 0.5880 | 3.19 | **11.88** | 3.727 | 3.00 | **7.02** |
| `gin+desc (Huber)` | `Y >= 50` | 42 | 0.5880 | 108.35 | **52.77** | **0.487** | 114.75 | 40.67 |
| `gin+desc (Huber)` | `Y >= 100` | 24 | 0.5880 | 139.24 | **59.44** | **0.427** | 150.00 | 51.45 |

* **고청소율 구간(`Y >= 50`)에서는 RF(0.45배)와 GIN+desc(0.49배) 모두 평균으로 심하게 압축**된다.
* **`GIN+desc`가 리더보드 Spearman(`0.588` vs `0.509`)과 MAE(`22.9` vs `26.5`)를 이긴 주원인은 저청소율 구간(`Y <= 5`, 전체의 42%)을 RF보다 훨씬 낮고 날카롭게 맞췄기 때문**이다(Huber loss가 우편향 분포에서 조건부 중앙값 쪽으로 수축).
* 그 결과, 학습셋의 베타차단제 유사체들이 하한(`Y=3.0`)에 놓여 있는 Propranolol·Metoprolol에서는 `GIN+desc`가 그 국소 그래프 패턴을 강하게 따라가며 RF보다 더 낮은 `CLint`(`14.2`, `8.65`)를 출력했다. 즉 **Spearman 순위 최적화 ≠ PBPK 입력에 필요한 절대 크기 보정**임이 확인됐다.

### 원인 3: 단계별 요인 분해 (`results/clearance_decomposition.csv`)

| 단계 | Propranolol `CL` (관측 61.0) | Propranolol `t1/2` (관측 3.66) | Metoprolol `CL` (관측 62.6) | Metoprolol `t1/2` (관측 2.71) |
| --- | --- | --- | --- | --- |
| 0. `RF` a priori (`fu_inc=1`, `B/P=1`) | 24.6 (0.40x) | 13.89 h | 31.0 (0.50x) | 4.85 h |
| 1. `GIN+desc` a priori | 20.0 (0.33x) | 18.44 h | 22.5 (0.36x) | 6.42 h |
| 2. + Hallifax `fu_inc` (`0.5 mg/mL`) | 27.5 (0.45x) | 12.84 h | 32.5 (0.52x) | 4.70 h |
| 4. + `fu_inc` + 문헌 `B/P` (0.89 / 1.10) | 29.8 (0.49x) | 12.16 h | 30.5 (0.49x) | 4.90 h |
| 5. + 문헌 `fu_p` (0.175 / 0.89) | 26.6 (0.44x) | 12.82 h | **38.0 (0.61x)** | 4.92 h |
| 6. **문헌 HLM `CLint` + 문헌 `fu_p` + `fu_inc` + `B/P`** | **27.2 (0.45x)** | 12.60 h | **41.2 (0.66x)** | 4.68 h |
| 7. `RF` + `fu_inc` + `B/P` + 경험적 IVIVE `3.5x` | **57.0 (0.94x)** | 8.21 h | **57.8 (0.92x)** | 3.33 h |

* **`fu_inc`와 `B/P` 누락만으로는 과소예측을 설명할 수 없다**: 둘을 모두 보정해도 Propranolol은 `24.6 → 29.8 L/h`, Metoprolol은 `31.0 → 30.5 L/h`로 격차의 일부만 메운다.
* **문헌 실험값 HLM `CLint`를 직접 넣어도(6번)** Propranolol `27.2 L/h`(0.45배), Metoprolol `41.2 L/h`(0.66배)로 여전히 부족하다. 즉 마이크로솜 IVIVE 자체의 구조적 과소예측(Wood et al. 2017의 평균 3~5배 경험적 IVIVE 격차 + Propranolol의 NADPH 마이크로솜 미포착 UGT 포합 대사)이 핵심 병목이다.
* **두 약물의 차이**: Metoprolol은 문헌 `fu_p`(0.89)만 복원해도 `CL`이 `30.5 → 38.0 L/h`(+25%)로 올라가며, 4주차에서 진단한 `PPBR_AZ` 저결합 구간 실패가 실제 PBPK 오차로 직결됨을 입증한다.
* **부수 발견(구조적 결합)**: `CL`만 경험적 IVIVE 배수(`3.5x`)로 올리면(7번), `E_h`가 올라가 `1 - E_h`가 크게 줄어드는데 `Fa`가 여전히 낮아(`0.42–0.48`, 실제 `~0.95`) 경구 정상상태 AUC가 반대로 과소예측된다. 또한 Propranolol은 `CL`을 `61.0 L/h`로 맞춰도 말단 `t1/2`가 `7.73 h`(관측 `3.66 h`)로 남는데, 이는 `Vss`(`360 L` vs 문헌 `~280 L`)와 말초 관류 `Q_p`(`60 L/h`) 제한에 따른 분포 구획 한계 때문이다.

---

## 4. 재현 방법

```bash
python scripts/run_pbpk_models.py          # RF / GIN+desc / best_week2 -> Propranolol & Metoprolol PBPK 비교
python scripts/run_clearance_diagnosis.py  # 테스트셋 보정 감사 + 단계별 Clearance 요인 분해
```
