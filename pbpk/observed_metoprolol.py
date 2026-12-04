"""관측 Metoprolol human PK 데이터 읽기.

사용자가 정리한 다종 Metoprolol PK 시트 중 Human 블록(35곡선, 21편 논문)을
`data/metoprolol_human_tidy.csv`로 정리해 두고, `pbpk/observed.py`와 같은
원칙으로 곡선 목록(`CURVES`)과 제외 사유(`EXCLUDED`)를 코드에 명시한다.

중요한 단위·염(salt) 확인:
- Metoprolol tartrate : free base 질량비 = 1.28 : 1 (MW 342.4 vs 267.36).
- 혈중 농도(`conc_ug_L`)는 free base 기준 ng/mL(= ug/L)이며, `dose_mg`도
  **free base 환산 용량**(`tartrate / 1.28`)으로 통일했다.
  예: 경구 100 mg tartrate -> `dose_mg = 78.125`, IV 5 mg tartrate -> `3.90625`.
- 실제로 `23-IV5`(Regårdh 1974, 3.90625 mg base IV)의 `Dose / AUC_inf`가
  `60.6 L/h (1010 mL/min)`으로 원표의 `989.9 mL/min`과 일치함을 확인했다.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR

DEFAULT_CSV = DATA_DIR / "metoprolol_human_tidy.csv"
TARTRATE_TO_BASE = 1.28


@dataclass(frozen=True)
class MetoprololCurveSpec:
    """Metoprolol human 곡선 명세."""

    curve_id: str
    col_idx: int             # 원본 Human 블록 CSV 열 번호 (0부터, 2..36)
    study: str
    n_points: int            # 기대 관측점 개수
    dataset: str             # po_single / po_ss / iv / aux
    route: str               # PO / IV
    dose_tartrate_mg: float  # 원표 투여량 (tartrate mg)
    dose_mg: float           # free base 환산 투여량 (mg)
    arm: str
    population: str = "healthy"
    regimen: str = "single"  # single / steady_state / two_dose
    tau_h: float | None = None
    infusion_h: float = 0.0
    time_offset_h: float = 0.0
    note: str = ""


def _base(tartrate_mg: float) -> float:
    return round(tartrate_mg / TARTRATE_TO_BASE, 6)


# 데이터셋 분류 (pbpk/observed.py와 동일한 체계):
#   po_single  건강 성인 속방형 경구 단회 (100 mg tartrate = 78.125 mg base가 주 세트)
#   po_ss      건강 성인 경구 반복투여 정상상태 (100 mg tartrate q12h)
#   iv         건강 성인 정맥 주입 (소실 검증용)
#   aux        정리본에는 싣되 주/보조 검증에서는 분리 (cocktail 병용, 2회 투여)
CURVES: list[MetoprololCurveSpec] = [
    # ---- 정맥 주입 (IV, 7곡선 / 4연구) ------------------------------------
    MetoprololCurveSpec(
        "23-IV5", 2, "Regårdh 1974", 19, "iv", "IV", 5.0, _base(5.0),
        "5 mg tartrate, 10 min infusion (n=5)",
        infusion_h=10.0 / 60.0, time_offset_h=10.0 / 60.0,
        note="첫 채혈(5 min) 이후 단조감소 -> 원표 시간은 주입 종료 기준, 10 min 보정",
    ),
    MetoprololCurveSpec(
        "39-IV89", 10, "Godbillon 1985", 15, "iv", "IV", 88.7, _base(88.7),
        "88.7 mg tartrate, 150 min infusion",
        infusion_h=150.0 / 60.0, time_offset_h=0.0,
        note="2.5 h(150 min)에 정확히 Cmax 도달 -> 원표 시간은 주입 시작 기준",
    ),
    MetoprololCurveSpec(
        "47-IV5", 21, "Johnsson 1975", 5, "iv", "IV", 5.0, _base(5.0),
        "5 mg tartrate, 10 min infusion", infusion_h=10.0 / 60.0,
    ),
    MetoprololCurveSpec(
        "47-IV10", 22, "Johnsson 1975", 5, "iv", "IV", 10.0, _base(10.0),
        "10 mg tartrate, 10 min infusion", infusion_h=10.0 / 60.0,
    ),
    MetoprololCurveSpec(
        "47-IV15", 23, "Johnsson 1975", 5, "iv", "IV", 15.0, _base(15.0),
        "15 mg tartrate, 10 min infusion", infusion_h=10.0 / 60.0,
    ),
    MetoprololCurveSpec(
        "47-IV20", 24, "Johnsson 1975", 5, "iv", "IV", 20.0, _base(20.0),
        "20 mg tartrate, 10 min infusion", infusion_h=10.0 / 60.0,
    ),
    MetoprololCurveSpec(
        "48-IV50", 26, "Kelly 1985", 10, "iv", "IV", 50.0, _base(50.0),
        "50 mg tartrate, 10 min infusion (Study 1, pre-ranitidine)",
        infusion_h=10.0 / 60.0, time_offset_h=10.0 / 60.0,
        note="첫 채혈(5 min) 이후 단조감소 -> 원표 시간은 주입 종료 기준, 10 min 보정",
    ),

    # ---- 경구 단회 100 mg tartrate = 78.125 mg base (주 검증 세트, 15곡선 / 15연구)
    MetoprololCurveSpec(
        "26-PO100", 4, "Turpault 2009", 11, "po_single", "PO", 100.0, _base(100.0),
        "100 mg alone (n=30, White men)",
    ),
    MetoprololCurveSpec(
        "35-PO100", 6, "Bae 2014", 12, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (Korean male)",
    ),
    MetoprololCurveSpec(
        "36-PO100", 7, "Bennett 1982", 10, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (male)",
    ),
    MetoprololCurveSpec(
        "37-PO100-SD", 8, "Chellingsworth 1988", 9, "po_single", "PO", 100.0, _base(100.0),
        "100 mg single with placebo (6F, 6M)",
    ),
    MetoprololCurveSpec(
        "41-PO100", 11, "Hemeryck 2000", 7, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (White male)",
    ),
    MetoprololCurveSpec(
        "42-PO100", 12, "Houtzagers 1982", 11, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (male & female)",
    ),
    MetoprololCurveSpec(
        "43-PO100", 13, "Huang 2001", 13, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (male)",
    ),
    MetoprololCurveSpec(
        "44-PO100", 14, "Jack 1982", 11, "po_single", "PO", 100.0, _base(100.0),
        "100 mg",
    ),
    MetoprololCurveSpec(
        "45-PO100", 15, "Jin 2008", 10, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (Korean, M & F)",
    ),
    MetoprololCurveSpec(
        "47-PO100", 20, "Johnsson 1975", 9, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (male)",
    ),
    MetoprololCurveSpec(
        "48-PO100-SD", 25, "Kelly 1985", 9, "po_single", "PO", 100.0, _base(100.0),
        "100 mg single (Study 1, pre-ranitidine)",
    ),
    MetoprololCurveSpec(
        "49-PO100", 28, "Krauwinkel 2014", 12, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (male)",
    ),
    MetoprololCurveSpec(
        "50-PO100", 29, "Krösser 2006", 13, "po_single", "PO", 100.0, _base(100.0),
        "100 mg single with placebo (day 4)",
    ),
    MetoprololCurveSpec(
        "54-PO100", 33, "Seeringer 2008", 5, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (5 points, t>=2h)",
    ),
    MetoprololCurveSpec(
        "59-PO100", 36, "Qian 2024", 14, "po_single", "PO", 100.0, _base(100.0),
        "100 mg (F & M)",
    ),

    # ---- 경구 단회, 다른 용량 (7곡선 / 5연구) ------------------------------
    MetoprololCurveSpec(
        "23-PO5", 3, "Regårdh 1974", 16, "po_single", "PO", 5.0, _base(5.0),
        "5 mg tartrate (n=5)",
    ),
    MetoprololCurveSpec(
        "46-PO200-B", 16, "Johnson & Burlew 1996", 10, "po_single", "PO", 200.0, _base(200.0),
        "200 mg (Black male)",
    ),
    MetoprololCurveSpec(
        "46-PO200-W", 17, "Johnson & Burlew 1996", 10, "po_single", "PO", 200.0, _base(200.0),
        "200 mg (White male)",
    ),
    MetoprololCurveSpec(
        "47-PO20", 18, "Johnsson 1975", 9, "po_single", "PO", 20.0, _base(20.0),
        "20 mg (male)",
    ),
    MetoprololCurveSpec(
        "47-PO50", 19, "Johnsson 1975", 11, "po_single", "PO", 50.0, _base(50.0),
        "50 mg (male)",
    ),
    MetoprololCurveSpec(
        "56-PO50", 34, "Stout 2011", 12, "po_single", "PO", 50.0, _base(50.0),
        "50 mg (male)",
        note="50 mg 대비 AUC 높음(982 ug*h/L) — 원표 용량 그대로 유지",
    ),
    MetoprololCurveSpec(
        "57-PO50", 35, "Werner 2003", 8, "po_single", "PO", 50.0, _base(50.0),
        "50 mg (male)",
    ),

    # ---- 경구 정상상태 100 mg tartrate q12h (4곡선 / 3연구) ---------------
    MetoprololCurveSpec(
        "37-PO100-SS", 9, "Chellingsworth 1988", 13, "po_ss", "PO", 100.0, _base(100.0),
        "100 mg bid x 8d", regimen="steady_state", tau_h=12.0,
    ),
    MetoprololCurveSpec(
        "48-PO100-SS", 27, "Kelly 1985", 12, "po_ss", "PO", 100.0, _base(100.0),
        "100 mg bid x 7d + day 8 AM (Study 2, placebo)",
        regimen="steady_state", tau_h=12.0,
    ),
    MetoprololCurveSpec(
        "51-PO100-SS-M", 30, "Luzier 1999", 11, "po_ss", "PO", 100.0, _base(100.0),
        "100 mg q12h x 9 doses (male)", regimen="steady_state", tau_h=12.0,
    ),
    MetoprololCurveSpec(
        "51-PO100-SS-F", 31, "Luzier 1999", 11, "po_ss", "PO", 100.0, _base(100.0),
        "100 mg q12h x 9 doses (female)", regimen="steady_state", tau_h=12.0,
    ),

    # ---- 보조/분리 (aux, 2곡선) -------------------------------------------
    MetoprololCurveSpec(
        "26-PO100-cocktail", 5, "Turpault 2009", 13, "aux", "PO", 100.0, _base(100.0),
        "100 mg 5-drug cocktail (n=30, White men)",
        note="5약물 병용 cocktail 투여군 — 단독군(26-PO100)과 분리",
    ),
    MetoprololCurveSpec(
        "52-PO100-2dose", 32, "Parker & Soberman 2011", 11, "aux", "PO", 100.0, _base(100.0),
        "100 mg IR q12h x 2 doses", regimen="two_dose", tau_h=12.0,
        note="총 2회 투여로 단회도 완전 정상상태도 아님",
    ),
]

EXCLUDED: dict[str, str] = {
    "53": "Review 논문 — 원시 PK 곡선 없음 (원표 메모)",
    "55, 58": "Digitize 곤란으로 원표에서 제외됨",
    "10 (Sandberg 1991)": "요약표에 IV CL/Vss만 존재, 시간-농도 곡선 미수집",
    "25 (Wieselgren 1990)": "목록에만 존재, Human 블록 시간-농도 곡선 미수집",
    "Non-human sheets (Mouse/Rat/Dog/Minipig/Monkey/Marmoset/Horse/Rabbit/Cat)":
        "사람 PBPK 검증 대상 외 (동물 데이터)",
}


def load_curves(path: Path | str | None = None) -> pd.DataFrame:
    """정리된 Metoprolol human tidy CSV를 읽고 CURVES 명세와 점 개수를 검증한다."""
    csv_path = Path(path or DEFAULT_CSV)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Metoprolol 관측 데이터가 없다: {csv_path}"
        )
    df = pd.read_csv(csv_path)
    expected = {c.curve_id: c.n_points for c in CURVES}
    counts = df.groupby("curve_id").size().to_dict()
    if set(counts) != set(expected):
        missing = sorted(set(expected) - set(counts))
        extra = sorted(set(counts) - set(expected))
        raise ValueError(f"curve_id 불일치: missing={missing}, extra={extra}")
    for cid, n in expected.items():
        if counts[cid] != n:
            raise ValueError(f"곡선 {cid}: {n}점 기대, {counts[cid]}점 읽힘")
    return df


def select(df: pd.DataFrame, dataset: str, dose_mg: float | None = None) -> pd.DataFrame:
    """데이터셋 하나를 고른다. dose_mg를 주면 그 free-base 용량(허용오차 1e-3)만."""
    out = df[df["dataset"] == dataset]
    if dose_mg is not None:
        out = out[(out["dose_mg"] - float(dose_mg)).abs() < 1e-3]
    return out.copy()
