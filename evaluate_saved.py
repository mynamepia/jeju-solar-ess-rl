"""
저장된(학습이 끝난) 모델을 불러와서 테스트(2025년)를 다시 평가한다.
학습을 다시 하지 않아도 보고서의 숫자를 재현할 수 있다.

  - DQN (직접 구현): best_model.pt  (PyTorch 가중치)
  - PPO (stable-baselines3): best_model.zip

실행 예시
  python evaluate_saved.py --model models/dqn_seed0.pt
  python evaluate_saved.py --model models/ppo_seed0.zip
  python evaluate_saved.py --model results/dqn/dqn_deg20_lr0.0005_g0.99_seed0/best_model.pt
"""

import argparse

from baselines import evaluate
from env import load_env


def load_policy(model_path, env):
    """파일 확장자를 보고 DQN(.pt)인지 PPO(.zip)인지 구분해서 불러온다."""
    if model_path.endswith(".pt"):
        from dqn import DQNAgent
        agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
        agent.load(model_path)
        return lambda obs, e: agent.greedy_action(obs)
    if model_path.endswith(".zip"):
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        return lambda obs, e: int(model.predict(obs, deterministic=True)[0])
    raise ValueError("모델 파일은 .pt(DQN) 또는 .zip(PPO)이어야 합니다.")


def main():
    p = argparse.ArgumentParser(description="저장된 모델 평가")
    p.add_argument("--model", required=True, help="모델 파일 경로 (.pt 또는 .zip)")
    p.add_argument("--csv", default="data/jeju_hourly.csv")
    p.add_argument("--deg", type=float, default=20.0, help="학습할 때와 같은 수명 비용")
    args = p.parse_args()

    env = load_env(args.csv, split="test", degradation_cost=args.deg)
    policy = load_policy(args.model, env)
    r = evaluate(env, policy)
    print(f"[test] {args.model}")
    print(f"       2025년 {len(r['daily_extra'])}일: 배터리 없을 때 대비 {r['extra_pct']:+.2f}% "
          f"({r['extra_won'] / 1e6:+.1f}백만 원)")


if __name__ == "__main__":
    main()
