"""
제주 태양광 발전량 + SMP(전력 가격) 데이터 전처리

두 공공데이터를 시간 단위 표 하나(data/jeju_hourly.csv)로 합친다.
이 표가 강화학습 환경(배터리 충방전 시뮬레이터)의 입력이 된다.

사용 데이터 (공공데이터포털)
  1. 한국수력원자력 기상정보 융합 태양광 시계열 발전정보 - 제주
     (2023-01-01 ~ 2026-01-01, 매시간, 발전소 18곳)
  2. 한국전력거래소 제주 일별 시간별 SMP (원/kWh)

실행 예시
  python preprocess.py --solar "raw/제주_1_기상정보_융합_태양광_발전_시계열_데이터.csv" --smp "raw/SMP.csv"
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # 화면 없이 그림 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. 파일 불러오기
# ---------------------------------------------------------------------------
def read_csv_korean(path):
    """한글 CSV를 읽는다. 공공데이터 파일은 받는 경로에 따라 인코딩이 다를 수 있어서
    UTF-8(BOM 포함)을 먼저 시도하고, 안 되면 한글 윈도우 인코딩(cp949)으로 읽는다."""
    for enc in ["utf-8-sig", "cp949"]:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[load] {os.path.basename(path)} -> 인코딩 {enc}")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없는 파일: {path}")


def load_raw(solar_path, smp_path):
    solar = read_csv_korean(solar_path)
    smp = read_csv_korean(smp_path)
    print(f"[load] solar {solar.shape}, smp {smp.shape}")
    return solar, smp


# ---------------------------------------------------------------------------
# 2. 태양광 데이터 점검
# ---------------------------------------------------------------------------
def check_solar(solar):
    """태양광 데이터에 빠진 값, 빠진 시간, 중복 시간이 없는지 확인한다.

    문제가 없으면 True, 하나라도 있으면 False를 돌려준다.
    """
    ok = True

    # 1) 비어 있는 칸(결측치)
    n_missing = int(solar.isna().sum().sum())
    print(f"[check] 결측치 개수: {n_missing}")
    if n_missing > 0:
        ok = False

    # 2) 발전소별 요약: 발전기코드 하나로만 묶는다
    #    (설비용량까지 묶으면, 용량이 바뀐 발전소가 두 줄로 쪼개질 수 있음)
    plants = (solar.groupby("발전기코드")
              .agg(name=("발전기명", "first"),
                   capacity=("설비용량", "first"),
                   n_capacity=("설비용량", "nunique"),
                   rows=("시간", "size"),
                   start=("거래일", "min"),
                   end=("거래일", "max"))
              .reset_index())
    print(f"[check] 발전소 수: {len(plants)}, 총 설비용량: {plants['capacity'].sum():.1f} kW")

    changed = plants[plants["n_capacity"] > 1]
    if len(changed) > 0:
        print("[warn] 설비용량이 중간에 바뀐 발전소:")
        print(changed[["발전기코드", "name", "n_capacity"]])

    # 3) 개수 검사: (끝 날짜 - 시작 날짜 + 1) x 24 = 있어야 할 행 수
    #    +1은 양 끝 날짜를 모두 포함하기 위해서다 (1일~3일은 3 - 1 + 1 = 3일)
    n_days = (pd.to_datetime(plants["end"]) - pd.to_datetime(plants["start"])).dt.days + 1
    plants["expected"] = n_days * 24
    wrong_count = plants[plants["rows"] != plants["expected"]]
    print(f"[check] 행 수가 기대값과 다른 발전소: {len(wrong_count)}곳")
    if len(wrong_count) > 0:
        print(wrong_count[["발전기코드", "name", "rows", "expected"]])
        ok = False

    # 4) 중복 검사: 같은 발전소, 같은 날짜, 같은 시간이 두 번 이상 있는가
    dup_mask = solar.duplicated(["발전기코드", "거래일", "시간"], keep=False)
    n_dup = int(solar.duplicated(["발전기코드", "거래일", "시간"]).sum())
    print(f"[check] 중복 행 수: {n_dup}")
    if n_dup > 0:
        print(solar.loc[dup_mask, ["발전기코드", "거래일", "시간"]].head(10))
        ok = False

    # 개수가 맞고 중복이 없으면 -> 모든 시간이 정확히 한 번씩 있다
    print("[check] 결과:", "문제 없음" if ok else "문제 있음 (위 내용 확인)")
    return ok


# ---------------------------------------------------------------------------
# 3. SMP를 긴 형태(날짜, 시간, 가격)로 바꾸기
#    원본은 한 행이 하루, '01시'~'24시'가 열로 펼쳐진 넓은 형태다.
#    시간 표기는 그 시간이 '끝나는' 시점 (06 = 05:00~06:00). 태양광 파일도 같다.
# ---------------------------------------------------------------------------
def smp_to_long(smp):
    smp = smp.copy()
    smp["date"] = pd.to_datetime(smp["기간"])
    hour_cols = [f"{h:02d}시" for h in range(1, 25)]

    smp_long = smp.melt(id_vars="date", value_vars=hour_cols,
                        var_name="hour_str", value_name="smp")
    smp_long["hour"] = smp_long["hour_str"].str[:2].astype(int)  # '13시' -> 13
    smp_long = smp_long[["date", "hour", "smp"]].sort_values(["date", "hour"])

    all_days = pd.date_range(smp["date"].min(), smp["date"].max())
    missing = sorted(set(all_days) - set(smp["date"]))
    print(f"[smp] 기간 {smp['date'].min().date()} ~ {smp['date'].max().date()}, "
          f"중복 {smp['date'].duplicated().sum()}일, 빠진 날짜 {[d.date() for d in missing]}")
    return smp_long.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. 두 데이터 합치기 + 빠진 날 채우기
#    태양광 파일의 '단가' 열은 대부분 SMP와 같다.
#    가격은 공식 SMP 파일을 기준으로 쓰고, SMP 파일에 빠진 날만 '단가'로 채운다.
#    가격은 공식 SMP를 기준으로 하고, SMP가 없는 하루(2024-03-21)만 태양광 파일의 단가로 보완
# ---------------------------------------------------------------------------
def merge_price(solar, smp_long):
    solar = solar.copy()
    solar["date"] = pd.to_datetime(solar["거래일"])
    solar = solar.rename(columns={"시간": "hour"})

    merged = solar.merge(smp_long, on=["date", "hour"], how="left")
    same = (merged["단가"] - merged["smp"]).abs() < 0.01
    print(f"[merge] SMP 빈 행: {merged['smp'].isna().sum()}, "
          f"단가==SMP 비율: {same.mean():.1%}")

    merged["price_source"] = np.where(merged["smp"].isna(), "solar_단가", "smp_file")
    merged["smp"] = merged["smp"].fillna(merged["단가"])
    assert merged["smp"].isna().sum() == 0, "가격이 비어 있는 행이 남아 있음"
    return merged


# ---------------------------------------------------------------------------
# 5. 발전소 18곳을 하나의 '가상 발전소'로 합산
#    발전량은 합계, 기상은 평균. 같은 시간의 SMP는 모든 발전소가 같다.
# ---------------------------------------------------------------------------
def aggregate_plants(merged, end_date="2026-01-01"):
    hourly = (merged.groupby(["date", "hour"])
              .agg(gen_kwh=("계량전력량", "sum"),
                   cap_kw=("설비용량", "sum"),
                   smp=("smp", "first"),
                   price_source=("price_source", "first"),
                   temp=("기온", "mean"),
                   rain=("강수량", "mean"),
                   humidity=("습도", "mean"),
                   sunshine=("일조", "mean"),
                   irradiance=("일사", "mean"))
              .reset_index())

    # 마지막 날(2026-01-01)은 하루짜리라 버리고 2023~2025 3년치만 쓴다
    hourly = hourly[hourly["date"] < end_date].reset_index(drop=True)

    per_day = hourly.groupby("date").size()
    assert (per_day == 24).all(), "24시간이 아닌 날이 있음"
    print(f"[aggregate] {len(per_day)}일, {len(hourly)}시간")
    return hourly


# ---------------------------------------------------------------------------
# 6. 학습/테스트 나누기
#    시계열이라 무작위로 섞으면 미래 정보가 학습에 새어 들어간다.
#    -> 2023~2024: train, 2025: test
# ---------------------------------------------------------------------------
def add_split(hourly, last_train_year=2024):
    hourly = hourly.copy()
    hourly["split"] = np.where(hourly["date"].dt.year <= last_train_year, "train", "test")
    print(f"[split] {hourly['split'].value_counts().to_dict()}")
    return hourly


# ---------------------------------------------------------------------------
# 7. 탐색적 분석(EDA) - 보고서용 그림 저장
#    (그림 글자는 한글 폰트 문제를 피하려고 영어로 쓴다)
# ---------------------------------------------------------------------------
def make_figures(hourly, smp_long, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    smp_long = smp_long.copy()
    smp_long["year"] = smp_long["date"].dt.year

    # (1) 연도별 시간대 평균 가격, (2) 시간대 평균 발전량(설비 대비)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for y, g in smp_long.groupby("year"):
        ax[0].plot(g.groupby("hour")["smp"].mean(), marker="o", ms=3, label=str(y))
    ax[0].set(title="Mean SMP by hour (Jeju)", xlabel="hour", ylabel="KRW/kWh")
    ax[0].legend()
    cf = (hourly["gen_kwh"] / hourly["cap_kw"]).groupby(hourly["hour"]).mean()
    ax[1].bar(cf.index, cf.values)
    ax[1].set(title="Mean solar output / capacity by hour", xlabel="hour",
              ylabel="capacity factor")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "price_and_solar_by_hour.png"), dpi=150)
    plt.close(fig)

    # (3) 0원 이하 가격이 나온 시간대
    nonpos = smp_long[smp_long["smp"] <= 0]
    counts = nonpos.groupby("hour").size().reindex(range(1, 25), fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(counts.index, counts.values)
    ax.set(title="Count of hours with SMP <= 0", xlabel="hour", ylabel="count")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "nonpositive_price_hours.png"), dpi=150)
    plt.close(fig)

    # (4) 하루 가격 차이(최고-최저): 배터리로 벌 수 있는 여지
    spread = smp_long.groupby("date")["smp"].agg(lambda x: x.max() - x.min())
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(spread.rolling(30).mean())
    ax.set(title="Daily SMP spread (max-min), 30-day rolling mean", ylabel="KRW/kWh")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "daily_price_spread.png"), dpi=150)
    plt.close(fig)

    # 숫자 요약 (보고서에 인용)
    print("[eda] 연도별 0원 이하 가격 비율:")
    print(smp_long.groupby("year")["smp"].apply(lambda x: f"{(x <= 0).mean():.2%}").to_string())
    print(f"[eda] 마이너스 가격 횟수: {(smp_long['smp'] < 0).sum()}")
    print("[eda] 연도별 평균 일간 가격 차이 (원/kWh):")
    print(spread.groupby(spread.index.year).mean().round(1).to_string())
    print(f"[eda] 그림 저장: {fig_dir}/")


def main():
    parser = argparse.ArgumentParser(description="제주 태양광 + SMP 전처리")
    parser.add_argument("--solar", required=True, help="한수원 제주 태양광 CSV 경로")
    parser.add_argument("--smp", required=True, help="제주 시간별 SMP CSV 경로")
    parser.add_argument("--out", default="data/jeju_hourly.csv", help="결과 CSV 경로")
    parser.add_argument("--fig_dir", default="figures", help="EDA 그림 저장 폴더")
    args = parser.parse_args()

    solar, smp = load_raw(args.solar, args.smp)
    check_solar(solar)
    smp_long = smp_to_long(smp)
    merged = merge_price(solar, smp_long)
    hourly = add_split(aggregate_plants(merged))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = hourly.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.round(3).to_csv(args.out, index=False)
    print(f"[save] {args.out} {out.shape}")

    make_figures(hourly, smp_long, args.fig_dir)


if __name__ == "__main__":
    main()