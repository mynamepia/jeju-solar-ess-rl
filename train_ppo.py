"""
PPO 학습 - stable-baselines3 라이브러리 사용

DQN과 똑같은 날짜 나누기, 검증 방식, 결과 파일 형식을 쓴다 (common.py).
그래야 두 알고리즘을 공정하게 비교할 수 있다.

PPO 한 줄 설명
  DQN은 '행동의 가치 Q(s,a)'를 배우고 가장 큰 행동을 고른다.
  PPO는 '이 상태에서 각 행동을 고를 확률(정책)'을 직접 배운다.
  한 번에 정책을 너무 크게 바꾸지 않도록 변화 폭을 제한(clip)하는 것이 특징이다.

두 단계 학습 (커리큘럼)
  배터리 수명 비용(20원)이 있는 환경에서 처음부터 PPO를 학습하면,
  초반의 무작위 충방전이 대부분 손해라서 "배터리를 아예 안 쓴다"로 굳어 버린다 (실험으로 확인).
  그래서 1단계에서 수명 비용 0원인 쉬운 환경으로 먼저 배우게 한 뒤(--warmup_steps),
  2단계에서 원래 환경(--deg)으로 이어서 학습한다. 검증과 모델 저장은 2단계에서만 한다.
  --warmup_steps 0 으로 주면 1단계 없이 바로 학습한다 (굳어 버리는 현상을 재현할 때).

실행 예시
  python train_ppo.py --seed 0
  python train_ppo.py --seed 0 --warmup_steps 0      # 커리큘럼 없이
"""

import argparse
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from baselines import evaluate
from common import make_envs, save_results


def make_policy(model):
    """SB3 모델을 evaluate()가 받는 policy(obs, env) 형태로 바꾼다."""
    def policy(obs, env):
        action, _ = model.predict(obs, deterministic=True)   # 확률이 가장 큰 행동 (탐험 없음)
        return int(action)
    return policy


class ValCallback(BaseCallback):
    """학습 도중 eval_every 스텝마다 검증 성적을 재고, 가장 좋은 모델을 저장한다.
    (콜백: 학습 중 SB3가 매 스텝마다 대신 불러 주는 함수)"""

    def __init__(self, val_env, val_days, eval_every, save_path):
        super().__init__()
        self.val_env, self.val_days = val_env, val_days
        self.eval_every, self.save_path = eval_every, save_path
        self.best = -np.inf
        self.history = []             # [(스텝, 검증 성적 %)]

    def _on_step(self):
        if self.num_timesteps % self.eval_every == 0:
            r = evaluate(self.val_env, make_policy(self.model), days=self.val_days)
            self.history.append((self.num_timesteps, r["extra_pct"]))
            if r["extra_pct"] > self.best:
                self.best = r["extra_pct"]
                self.model.save(self.save_path)
            print(f"  step {self.num_timesteps:>7}: 검증 {r['extra_pct']:+.2f}% "
                  f"(최고 {self.best:+.2f}%)")
        return True                   # False를 돌려주면 학습이 멈춤


def main():
    p = argparse.ArgumentParser(description="PPO 학습 (stable-baselines3)")
    p.add_argument("--csv", default="data/jeju_hourly.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup_steps", type=int, default=400_000, help="1단계(수명 비용 0원) 스텝 수")
    p.add_argument("--timesteps", type=int, default=400_000, help="2단계(원래 환경) 스텝 수")
    p.add_argument("--deg", type=float, default=20.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--ent", type=float, default=0.01, help="엔트로피 계수: 클수록 탐험을 더 함")
    p.add_argument("--n_steps", type=int, default=2400, help="업데이트 한 번에 모으는 경험 수")
    p.add_argument("--batch", type=int, default=240)
    p.add_argument("--eval_every", type=int, default=10_000)
    p.add_argument("--out_dir", default="results/ppo")
    args = p.parse_args()

    run_name = (f"ppo_deg{args.deg:g}_lr{args.lr:g}_g{args.gamma:g}_ent{args.ent:g}"
                f"_warm{args.warmup_steps // 1000}k_seed{args.seed}")
    out_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[run] {run_name}")

    train_env, val_env, val_days, test_env = make_envs(args.csv, args.deg)
    warm_env, _, _, _ = make_envs(args.csv, 0.0)        # 1단계용: 수명 비용 0원
    warm_monitored = Monitor(warm_env)  # 하루(에피소드)마다 보상 합계를 기록
    monitored = Monitor(train_env)

    model = PPO(
        "MlpPolicy", warm_monitored if args.warmup_steps > 0 else monitored,
        learning_rate=args.lr,
        gamma=args.gamma,
        n_steps=args.n_steps,         # 경험을 이만큼 모은 뒤 정책을 업데이트 (2400 = 100일치)
        batch_size=args.batch,        # 업데이트할 때 한 번에 쓰는 경험 수
        n_epochs=10,                  # 모은 경험으로 몇 번 반복 학습할지
        gae_lambda=0.95,              # 이점(advantage) 추정에 쓰는 λ (TD(λ)와 같은 아이디어)
        clip_range=0.2,               # 정책을 한 번에 바꿀 수 있는 폭 (±20%)
        ent_coef=args.ent,
        policy_kwargs=dict(net_arch=[64, 64]),
        seed=args.seed,
        device="cpu",                 # 작은 신경망이라 CPU가 보통 더 빠름
        verbose=0,
    )

    best_path = os.path.join(out_dir, "best_model")
    callback = ValCallback(val_env, val_days, args.eval_every, best_path)

    start = time.time()
    # 초기 쉬운 단계로 PPO가 적절한 action을 더 빨리 배우도록, 수명 비용 0원 환경에서 먼저 학습 (커리큘럼)
    if args.warmup_steps > 0:
        print(f"[1단계] 수명 비용 0원으로 {args.warmup_steps}스텝")
        model.learn(total_timesteps=args.warmup_steps)
        model.set_env(monitored)                       # 2단계: 원래 환경으로 바꿔서 이어서 학습
    print(f"[2단계] 수명 비용 {args.deg:g}원으로 {args.timesteps}스텝")
    model.learn(total_timesteps=args.timesteps, callback=callback,
                reset_num_timesteps=False)             # 스텝 수를 1단계에서 이어서 셈
    train_sec = time.time() - start
    print(f"[train] {train_sec:.0f}초")

    # 검증 성적이 가장 좋았던 모델로 테스트 (한 번만)
    best_model = PPO.load(best_path, device="cpu")
    test = evaluate(test_env, make_policy(best_model))
    print(f"[test] 2025년: {test['extra_pct']:+.2f}%  ({test['extra_won'] / 1e6:+.1f}백만 원)")

    # Monitor가 기록한 하루별 보상 합계 -> (누적 스텝, 보상). 2단계는 1단계 스텝 뒤에 이어 붙임
    episode_rewards = []
    offset = 0
    for mon in ([warm_monitored] if args.warmup_steps > 0 else []) + [monitored]:
        steps = offset + np.cumsum(mon.get_episode_lengths())
        episode_rewards += list(zip(steps.tolist(), mon.get_episode_rewards()))
        offset = int(steps[-1]) if len(steps) else offset

    summary = {**vars(args), "algo": "ppo", "run": run_name, "best_val_pct": callback.best,
               "test_pct": test["extra_pct"], "test_extra_won": test["extra_won"],
               "test_base_won": test["base_won"], "train_sec": round(train_sec)}
    save_results(out_dir, callback.history, episode_rewards, test, summary)


if __name__ == "__main__":
    main()
