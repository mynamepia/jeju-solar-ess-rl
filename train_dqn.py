"""
DQN 학습 - 직접 구현한 dqn.py 사용

흐름
  1. 학습 날짜에서 하루를 무작위로 뽑아 24스텝 진행 -> 경험을 저장하고 학습 (반복)
  2. eval_every 스텝마다 검증 날짜에서 성적(탐험 없이)을 재고, 가장 좋은 모델을 저장
  3. 가장 좋은 모델로 테스트(2025년 365일)를 한 번만 평가

실행 예시
  python train_dqn.py --seed 0
  python train_dqn.py --seed 1 --lr 1e-4 --double
"""

import argparse
import os
import time

import numpy as np

from baselines import evaluate
from common import make_envs, save_results
from dqn import DQNAgent


def make_policy(agent):
    """에이전트를 evaluate()가 받는 policy(obs, env) 형태로 바꾼다."""
    def policy(obs, env):
        return agent.greedy_action(obs)       # 평가할 때는 탐험하지 않음
    return policy


def main():
    p = argparse.ArgumentParser(description="DQN 학습 (직접 구현)")
    p.add_argument("--csv", default="data/jeju_hourly.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=200_000)   # 24스텝 x 약 8,300일
    p.add_argument("--deg", type=float, default=20.0)          # 배터리 수명 비용 (원/kWh)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--double", action="store_true", help="Double DQN 사용")
    p.add_argument("--eval_every", type=int, default=10_000)
    p.add_argument("--out_dir", default="results/dqn")
    args = p.parse_args()

    algo = "ddqn" if args.double else "dqn"
    run_name = f"{algo}_deg{args.deg:g}_lr{args.lr:g}_g{args.gamma:g}_seed{args.seed}"
    out_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[run] {run_name}")

    train_env, val_env, val_days, test_env = make_envs(args.csv, args.deg)

    agent = DQNAgent(
        obs_dim=train_env.observation_space.shape[0],
        n_actions=train_env.action_space.n,
        lr=args.lr, gamma=args.gamma, total_steps=args.timesteps,
        double_dqn=args.double, seed=args.seed)

    best_val, best_path = -np.inf, os.path.join(out_dir, "best_model.pt")
    val_history, episode_rewards = [], []

    start = time.time()
    obs, _ = train_env.reset(seed=args.seed)
    ep_reward = 0.0
    for step in range(1, args.timesteps + 1):
        # 1) 행동하고, 결과를 에이전트에게 알려 준다 (저장 + 학습)
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, _ = train_env.step(action)
        agent.observe(obs, action, reward, next_obs, terminated)
        ep_reward += reward
        obs = next_obs

        # 2) 하루가 끝나면 기록하고 새 날로
        if terminated or truncated:
            episode_rewards.append((step, ep_reward))
            obs, _ = train_env.reset()
            ep_reward = 0.0

        # 3) 주기적으로 검증
        if step % args.eval_every == 0:
            val = evaluate(val_env, make_policy(agent), days=val_days)
            val_history.append((step, val["extra_pct"]))
            if val["extra_pct"] > best_val:
                best_val = val["extra_pct"]
                agent.save(best_path)
            print(f"  step {step:>7}: 검증 {val['extra_pct']:+.2f}% (최고 {best_val:+.2f}%), "
                  f"ε={agent.epsilon():.2f}")

    train_sec = time.time() - start
    print(f"[train] {train_sec:.0f}초")

    # 검증 성적이 가장 좋았던 모델로 테스트 (한 번만)
    agent.load(best_path)
    test = evaluate(test_env, make_policy(agent))
    print(f"[test] 2025년: {test['extra_pct']:+.2f}%  ({test['extra_won'] / 1e6:+.1f}백만 원)")

    summary = {**vars(args), "algo": algo, "run": run_name, "best_val_pct": best_val,
               "test_pct": test["extra_pct"], "test_extra_won": test["extra_won"],
               "test_base_won": test["base_won"], "train_sec": round(train_sec)}
    save_results(out_dir, val_history, episode_rewards, test, summary)


if __name__ == "__main__":
    main()