"""
env.py가 제대로 동작하는지 확인하는 간단한 테스트

실행: python test_env.py
"""
import numpy as np
from gymnasium.utils.env_checker import check_env

from env import load_env, ACTION_NAMES

env = load_env("data/jeju_hourly.csv", split="train")

# 1) gymnasium 형식을 지키는지 (reset/step의 입출력 모양 등)
check_env(env, skip_render_check=True)
print("[ok] gymnasium 형식 확인")
print(f"     학습용 날짜 {len(env.valid_days)}일, 행동 {ACTION_NAMES}")

# 2) 배터리를 전혀 안 쓰면(idle) 보상은 항상 0이어야 한다
#    (보상 = 배터리 썼을 때 수익 - 그냥 팔았을 때 수익)
env.reset(seed=0)
total = sum(env.step(2)[1] for _ in range(24))
assert abs(total) < 1e-9, total
print("[ok] idle만 하면 보상 합계 0")

# 3) 무작위 행동을 해도
#    - 배터리 잔량이 0 ~ 용량 사이를 벗어나지 않고
#    - (충전한 양 x 충전 효율) - 방전한 양 = 남은 잔량 이어야 한다 (에너지 보존)
rng = np.random.default_rng(0)
for ep in range(200):
    env.reset(seed=ep)
    total_in = total_out = 0.0
    for _ in range(24):
        _, _, done, _, info = env.step(rng.integers(5))
        assert -1e-6 <= info["soc"] <= env.capacity + 1e-6
        total_in += info["charge_in"]
        total_out += info["discharge_out"]
    assert done
    assert abs(total_in * env.eff_c - total_out - env.soc) < 1e-6
print("[ok] 배터리 잔량 범위, 에너지 보존 (무작위 200일)")
