"""
태양광 + 배터리(ESS) 충방전 환경 (gymnasium 형식)

상황
  제주 태양광 발전소 18곳(합계 약 14MW)에 배터리 하나가 붙어 있다.
  에이전트는 매시간 "발전한 전기를 배터리에 담을지, 그냥 팔지, 배터리에서 꺼내 팔지"를 고른다.
  가격은 그 시간의 SMP(원/kWh)다.

설계 (버전 A)
  - 에피소드: 하루 = 24스텝 (1시 ~ 24시). 매 에피소드마다 하루를 무작위로 뽑는다.
  - 배터리는 매일 0%에서 시작하고, 자정에 남은 전기는 가치 0으로 사라진다.
  - 충전은 태양광으로만 한다 (전력망에서 사 오지 않음).
  - 현재 시간의 발전량과 가격은 안다고 가정한다. 미래 가격은 모른다.

데이터
  preprocess.py가 만든 data/jeju_hourly.csv
  (열: date, hour, gen_kwh, cap_kw, smp, ..., split)
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


# 행동 번호 -> (종류, 비율)
#   charge    : 이번 시간 발전량의 몇 %를 배터리에 담을지
#   discharge : 배터리 최대 출력의 몇 %로 꺼내 팔지
ACTIONS = {
    0: ("charge", 1.0),     # 발전량 전부 충전
    1: ("charge", 0.5),     # 발전량 절반 충전
    2: ("idle", 0.0),       # 배터리 안 쓰고 발전량 그대로 판매
    3: ("discharge", 0.5),  # 최대 출력의 절반으로 방전
    4: ("discharge", 1.0),  # 최대 출력으로 방전
}
ACTION_NAMES = ["charge_100", "charge_50", "idle", "discharge_50", "discharge_100"]


class SolarESSEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self,
                 data,                       # jeju_hourly.csv를 읽은 DataFrame
                 split="train",              # 'train' 또는 'test'에서 날짜를 뽑음
                 capacity_kwh=14000.0,       # 배터리 용량 (물탱크 크기)
                 power_kw=7000.0,            # 시간당 최대 충/방전량 (파이프 굵기)
                 round_trip_eff=0.85,        # 왕복 효율: 100 넣으면 85 돌아옴
                 degradation_cost=20.0,      # 방전 1kWh당 배터리 수명 비용 (원)
                 price_window_days=7,        # 가격 정규화 기준: 직전 며칠 평균
                 reward_scale=1e5):          # 보상 단위: 10만 원
        super().__init__()

        df = data.sort_values(["date", "hour"]).reset_index(drop=True)
        n_days = len(df) // 24
        assert len(df) == n_days * 24, "하루가 24시간이 아닌 날이 있음"

        # (날짜 수, 24) 모양의 배열로 바꿔 두면 '몇 번째 날, 몇 시'로 바로 꺼낼 수 있다
        self.dates = df["date"].values.reshape(n_days, 24)[:, 0]
        self.gen = df["gen_kwh"].values.reshape(n_days, 24).astype(np.float64)
        self.price = df["smp"].values.reshape(n_days, 24).astype(np.float64)
        self.plant_cap_kw = float(df["cap_kw"].iloc[0])
        day_split = df["split"].values.reshape(n_days, 24)[:, 0]

        # 가격 기준값: 그날 이전 price_window_days일 동안의 평균 가격
        # (그날 이후 정보는 쓰지 않는다 = 미래를 엿보지 않음)
        w = price_window_days
        daily_mean = self.price.mean(axis=1)
        self.ref_price = np.full(n_days, np.nan)
        for d in range(w, n_days):
            self.ref_price[d] = daily_mean[d - w:d].mean()

        # 에피소드로 쓸 수 있는 날: split이 맞고, 과거 w일 기록이 있는 날
        self.valid_days = np.where((day_split == split) & ~np.isnan(self.ref_price))[0]

        self.capacity = capacity_kwh
        self.power = power_kw
        self.eff_c = np.sqrt(round_trip_eff)   # 충전 효율 (약 0.922) -> 넣고 빼는 과정을 반영하기 위해사 sqrt 사용
        self.eff_d = np.sqrt(round_trip_eff)   # 방전 효율 (약 0.922) -> 넣고 빼는 과정을 반영하기 위해사 sqrt 사용
        self.deg_cost = degradation_cost
        self.reward_scale = reward_scale

        self.action_space = spaces.Discrete(len(ACTIONS))
        # 상태 9개 (자세한 내용은 _obs 참고)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # options={'day': 번호}로 특정 날을 고를 수 있다 (테스트 때 모든 날을 차례로 평가하려고)
        # 그 외에는 train 때 사용할 수 있는 valid_days 중 무작위로 뽑는다
        if options is not None and "day" in options:
            self.day = int(options["day"])
        else:
            self.day = int(self.np_random.choice(self.valid_days))
        assert self.day in self.valid_days, f"{self.day}번째 날은 쓸 수 없음" # 빈 값이 들어가는 날이 생기면 error 뜨게 함.
        self.t = 0          # 0 = 1시, 23 = 24시
        self.soc = 0.0      # 배터리에 든 전기 (kWh)
        return self._obs(), {}

    # ------------------------------------------------------------------
    def _price_at(self, day, t):
        """day의 t번째 시간 가격. t가 음수면 전날로 넘어간다."""
        while t < 0:
            day, t = day - 1, t + 24
        return self.price[day, t]

    def _obs(self):
        d, t = self.day, self.t
        ref = self.ref_price[d]
        hour = t + 1
        gen_prev = self.gen[d, t - 1] if t > 0 else self.gen[d - 1, 23]
        return np.array([
            np.sin(2 * np.pi * hour / 24),          # 시각 (24시와 1시가 가깝도록 원 위의 좌표로)
            np.cos(2 * np.pi * hour / 24),
            self.soc / self.capacity,               # 배터리 잔량 (0~1)
            self.gen[d, t] / self.plant_cap_kw,     # 지금 발전량 (설비 대비, 0~1)
            gen_prev / self.plant_cap_kw,           # 1시간 전 발전량
            self.price[d, t] / ref,                 # 지금 가격 (최근 평균 대비, 1 = 평소)
            self._price_at(d, t - 1) / ref,         # 1시간 전 가격
            self._price_at(d, t - 2) / ref,         # 2시간 전 가격
            self._price_at(d, t - 24) / ref,        # 어제 같은 시각 가격
        ], dtype=np.float32)

    # ------------------------------------------------------------------
    def step(self, action):
        kind, frac = ACTIONS[int(action)]
        gen = self.gen[self.day, self.t]
        price = self.price[self.day, self.t]

        charge_in = 0.0      # 발전량 중 배터리로 보낸 양 (kWh)
        discharge_out = 0.0  # 배터리에서 꺼낸 양 (kWh, 배터리 쪽 기준)

        if kind == "charge":
            room = (self.capacity - self.soc) / self.eff_c    # 남은 자리를 채우려면 넣어야 할 양
            charge_in = min(frac * gen, self.power, room)
            self.soc += charge_in * self.eff_c                # 넣는 동안 일부 손실
        elif kind == "discharge":
            discharge_out = min(frac * self.power, self.soc)
            self.soc -= discharge_out

        sold = (gen - charge_in) + discharge_out * self.eff_d  # 꺼내는 동안 일부 손실
        revenue = sold * price
        deg = discharge_out * self.deg_cost # 배터리 수명 비용 (방전 1kWh당 deg_cost 원)

        # 보상 = 배터리를 썼을 때 수익 - 배터리 없이 그냥 팔았을 때 수익 - 배터리 수명 비용
        #   '그냥 팔았을 때 수익(gen * price)'은 행동과 상관없이 정해지는 값이라
        #   빼도 최적 전략은 바뀌지 않는다. 대신 보상의 흔들림이 크게 줄어 학습이 쉬워진다.
        base_revenue = gen * price
        reward = (revenue - deg - base_revenue) / self.reward_scale

        info = {"gen": gen, "price": price, "charge_in": charge_in,
                "discharge_out": discharge_out, "sold": sold, "soc": self.soc,
                "revenue": revenue, "base_revenue": base_revenue, "deg_cost": deg}

        self.t += 1
        terminated = self.t >= 24          # 하루가 끝나면 종료 (남은 전기는 버려짐)
        obs = self._obs() if not terminated else np.zeros(9, dtype=np.float32)
        return obs, float(reward), terminated, False, info


def load_env(csv_path="data/jeju_hourly.csv", split="train", **kwargs):
    """CSV를 읽어서 환경을 만든다."""
    data = pd.read_csv(csv_path)
    return SolarESSEnv(data, split=split, **kwargs)
