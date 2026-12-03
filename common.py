"""
DQN, PPO 학습 스크립트가 함께 쓰는 부분

  - make_envs()    : 학습/검증/테스트 환경 3개를 같은 설정으로 만든다
  - save_results() : 학습 곡선, 테스트 결과, 요약을 같은 형식으로 저장한다

날짜 나누기
  학습용 날짜(2023~2024) 중 5일에 하루를 검증용으로 떼어 둔다 (학습에는 안 씀).
  '언제 모델을 저장할지', '어떤 하이퍼파라미터가 좋은지'는 검증 성적으로만 정한다.
  테스트(2025년)는 마지막에 한 번만 평가한다.
"""

import json
import os

import numpy as np
import pandas as pd

from env import SolarESSEnv


def split_train_val(env, every=5):
    days = env.valid_days
    val_days = days[::every]                      # 0, 5, 10, ...번째 날
    train_days = np.setdiff1d(days, val_days)     # 나머지
    return train_days, val_days


def make_envs(csv_path, deg_cost):
    """같은 설정의 환경 3개 + 검증 날짜를 돌려준다."""
    data = pd.read_csv(csv_path)
    train_env = SolarESSEnv(data, split="train", degradation_cost=deg_cost)
    train_days, val_days = split_train_val(train_env)
    train_env.valid_days = train_days             # 학습 중에는 검증 날짜가 뽑히지 않게
    val_env = SolarESSEnv(data, split="train", degradation_cost=deg_cost)
    test_env = SolarESSEnv(data, split="test", degradation_cost=deg_cost)
    print(f"[days] 학습 {len(train_days)}일, 검증 {len(val_days)}일, "
          f"테스트 {len(test_env.valid_days)}일")
    return train_env, val_env, val_days, test_env


def save_results(out_dir, val_history, episode_rewards, test, summary):
    """
    val_history     : [(스텝, 검증 성적 %)]           -> val_curve.csv
    episode_rewards : [(스텝, 그날 보상 합계)]         -> train_curve.csv
    test            : evaluate()의 결과               -> test_daily.csv
    summary         : 설정과 최종 성적 딕셔너리        -> summary.json
    """
    pd.DataFrame(val_history, columns=["step", "val_pct"]).to_csv(
        os.path.join(out_dir, "val_curve.csv"), index=False)
    pd.DataFrame(episode_rewards, columns=["step", "episode_reward"]).to_csv(
        os.path.join(out_dir, "train_curve.csv"), index=False)
    pd.DataFrame({"date": test["dates"], "extra_won": test["daily_extra"]}).to_csv(
        os.path.join(out_dir, "test_daily.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[save] {out_dir}/")
