"""
공통 평가 함수 + 기준선(baseline) 3개

  - evaluate()     : 어떤 정책이든 같은 방식으로 평가하는 함수 (DQN, PPO도 이걸로 평가)
  - random_policy  : 5개 행동 중 무작위
  - rule_policy    : 고정 규칙 (11~15시 충전, 18~22시 방전, 나머지 그냥 판매)
  - oracle_day()   : 그날 가격과 발전량을 미리 다 안다고 할 때의 최댓값 (이론상 상한)

실행 예시
  python baselines.py                    # test(2025년), 수명 비용 0/20/50원
  python baselines.py --split train
"""

import argparse
import os

import numpy as np
import pandas as pd

from env import load_env


# ---------------------------------------------------------------------------
# 공통 평가 함수
# ---------------------------------------------------------------------------
def evaluate(env, policy, days=None):
    """정책을 지정한 날들에서 하루씩 돌려서 성적을 낸다.

    policy : policy(obs, env) -> 행동 번호 인 함수
    days   : 평가할 날 번호 목록. 없으면 env.valid_days 전체 (테스트면 2025년 365일)

    돌려주는 값 (딕셔너리)
      extra_won   : 배터리 덕분에 더 번 돈 합계 (원) = 보상 합계 x reward_scale
      base_won    : 배터리 없이 그냥 팔았을 때 수익 합계 (원)
      extra_pct   : extra_won / base_won x 100 (%)
      daily_extra : 날마다 더 번 돈 (원) - 신뢰구간, 계절별 분석에 사용
      dates       : daily_extra에 대응하는 날짜
    """
    if days is None:
        days = env.valid_days

    daily_extra, daily_base = [], []
    for d in days:
        obs, _ = env.reset(options={"day": int(d)})
        extra = base = 0.0
        done = False
        while not done:
            action = policy(obs, env)
            obs, reward, done, _, info = env.step(action)
            extra += reward * env.reward_scale
            base += info["base_revenue"]
        daily_extra.append(extra)
        daily_base.append(base)

    daily_extra = np.array(daily_extra)
    base_won = float(np.sum(daily_base))
    return {
        "extra_won": float(daily_extra.sum()),
        "base_won": base_won,
        "extra_pct": float(daily_extra.sum() / base_won * 100),
        "daily_extra": daily_extra,
        "dates": env.dates[np.asarray(days)],
    }


# ---------------------------------------------------------------------------
# 기준선 1: 무작위
# ---------------------------------------------------------------------------
def make_random_policy(seed=0):
    rng = np.random.default_rng(seed)

    def policy(obs, env):
        return int(rng.integers(env.action_space.n))
    return policy


# ---------------------------------------------------------------------------
# 기준선 2: 고정 규칙 - "낮에 담고 저녁에 판다"
#   env.t는 0부터 세므로 hour = env.t + 1
# ---------------------------------------------------------------------------
def rule_policy(obs, env):
    hour = env.t + 1
    if 11 <= hour <= 15:
        return 0        # 발전량 전부 충전
    if 18 <= hour <= 22:
        return 4        # 최대 출력 방전
    return 2            # 그냥 판매


# ---------------------------------------------------------------------------
# 기준선 3: 이론상 최댓값 (오라클)
#   그날 24시간의 가격과 발전량을 미리 다 안다고 가정하고,
#   가능한 행동 순서 중 가장 많이 버는 것을 찾는다.
#
#   5개 행동을 24번 고르는 경우의 수는 5^24로 너무 많다.
#   그래서 시간마다 "배터리 잔량이 비슷한(50kWh 단위) 경우들 중 지금까지 가장 많이 번 것"만
#   남기고 나머지는 버린다 (동적 계획법). 그래서 정확한 최댓값에 아주 가까운 근삿값이다.
#   현실에서는 미래를 모르므로 어떤 정책도 이 값을 넘기 어렵다 = 상한선.
#   우리의 강화확습한 에이전트가 이 상한선에 얼만큼 가깝게 가는지를 평가하면 된다.
# ---------------------------------------------------------------------------
def oracle_day(env, day, bucket_kwh=50.0):
    states = {0.0: 0.0}                 # {배터리 잔량: 지금까지 더 번 돈}
    for t in range(24):
        best = {}                       # {잔량 구간: (잔량, 더 번 돈)}
        for soc, value in states.items():
            for a in range(env.action_space.n):
                # 환경을 그 시점, 그 잔량으로 맞춘 뒤 한 스텝만 실행해 본다
                env.reset(options={"day": int(day)})
                env.t, env.soc = t, soc
                _, reward, _, _, _ = env.step(a)
                new_value = value + reward * env.reward_scale
                # 전력 잔량이 계속 변해서 이걸 모두 반영하면 처리해야 할 데이터의 수가 너무 많이 늘어남.
                # 이를 방지하기 위해서 배터리 잔량을 bucket_kwh 단위로 묶어서 가장 많이 번 것만 남긴다.
                key = round(env.soc / bucket_kwh) 
                if key not in best or new_value > best[key][1]:
                    best[key] = (env.soc, new_value)
        states = {soc: v for soc, v in best.values()}
    return max(states.values())


def evaluate_oracle(env, days=None):
    """evaluate()와 같은 모양의 결과를 돌려준다."""
    if days is None:
        days = env.valid_days
    daily_extra = np.array([oracle_day(env, d) for d in days])
    base_won = float(sum((env.gen[d] * env.price[d]).sum() for d in days))
    return {
        "extra_won": float(daily_extra.sum()),
        "base_won": base_won,
        "extra_pct": float(daily_extra.sum() / base_won * 100),
        "daily_extra": daily_extra,
        "dates": env.dates[np.asarray(days)],
    }


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="기준선 평가")
    parser.add_argument("--csv", default="data/jeju_hourly.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--deg", type=float, nargs="+", default=[0, 20, 50],
                        help="배터리 수명 비용 (원/kWh), 여러 개 가능")
    parser.add_argument("--out", default="results/baselines.csv")
    args = parser.parse_args()

    rows = []
    for deg in args.deg:
        env = load_env(args.csv, split=args.split, degradation_cost=deg)
        results = {
            "random": evaluate(env, make_random_policy(seed=0)),
            "rule": evaluate(env, rule_policy),
            "oracle": evaluate_oracle(env),
        }
        for name, r in results.items():
            rows.append({"split": args.split, "deg_cost": deg, "method": name,
                         "extra_won": round(r["extra_won"]),
                         "base_won": round(r["base_won"]),
                         "extra_pct": round(r["extra_pct"], 2)})
            print(f"[{args.split} | 수명 비용 {deg:>4.0f}원] {name:>6}: "
                  f"{r['extra_pct']:+6.2f}%  ({r['extra_won'] / 1e6:+8.1f}백만 원)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
