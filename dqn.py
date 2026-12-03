"""
DQN (Deep Q-Network) 직접 구현 - PyTorch

구성 요소 3개
  1. QNetwork     : 상태(숫자 9개)를 넣으면 행동 5개 각각의 가치 Q(s, a)를 내놓는 신경망
  2. ReplayBuffer : 겪은 경험 (s, a, r, s', done)을 저장해 두는 창고
  3. DQNAgent     : 행동 고르기(epsilon-greedy) + 창고에서 꺼낸 경험으로 신경망 학습

DQN의 핵심 아이디어 (Q-learning을 신경망으로)
  Q-learning 업데이트:  Q(s,a) <- Q(s,a) + α [ r + γ max_a' Q(s',a') - Q(s,a) ]
  DQN은 Q를 표 대신 신경망으로 표현하고, 아래 두 가지로 학습을 안정시킨다.
    - 경험 재생(replay buffer): 연속된 경험은 서로 비슷해서 그대로 학습하면 불안정하다.
                                창고에 모아 두고 무작위로 섞어 꺼내 학습한다.
    - 목표 신경망(target network): 정답(목표값)을 만드는 신경망을 따로 두고 가끔만 갱신한다.
                                   학습 중인 신경망으로 목표값까지 만들면 목표가 계속 흔들린다.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Q 신경망
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    """입력: 상태 (obs_dim개)  ->  출력: 행동별 Q값 (n_actions개)"""

    def __init__(self, obs_dim, n_actions, hidden=(64, 64)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))   # 마지막 층은 활성화 함수 없음 (Q값은 아무 실수)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# 2. 경험 저장소
#    크기가 정해진 원형 창고: 가득 차면 가장 오래된 경험부터 덮어쓴다.
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity, obs_dim, rng):
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0          # 다음에 쓸 자리
        self.size = 0         # 지금 들어 있는 개수

    def add(self, obs, action, reward, next_obs, done):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, float(done)
        self.pos = (self.pos + 1) % self.capacity      # 끝까지 가면 0으로 돌아감
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)   # 무작위로 섞어서 꺼냄
        return (torch.as_tensor(self.obs[idx]),
                torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]),
                torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.dones[idx]))


# ---------------------------------------------------------------------------
# 3. DQN 에이전트
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self, obs_dim, n_actions,
                 lr=5e-4,                    # 학습률
                 gamma=0.99,                 # 할인율: 미래 보상을 얼마나 중요하게 볼지
                 buffer_size=100_000,
                 batch_size=64,
                 learning_starts=5_000,      # 이만큼 경험이 쌓이기 전에는 학습하지 않음
                 train_freq=4,               # 몇 스텝마다 한 번 학습할지
                 target_update=1_000,        # 몇 스텝마다 목표 신경망을 갱신할지
                 eps_start=1.0,              # 처음 탐험 비율 (100% 무작위)
                 eps_end=0.05,               # 마지막 탐험 비율
                 eps_fraction=0.3,           # 전체 학습의 몇 % 동안 탐험 비율을 줄일지
                 total_steps=200_000,
                 hidden=(64, 64),
                 double_dqn=False,           # True면 Double DQN 방식으로 목표값 계산
                 max_grad_norm=10.0,         # 기울기가 너무 커지는 것을 막는 상한
                 seed=0):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.target_update = target_update
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_decay_steps = int(eps_fraction * total_steps)
        self.double_dqn = double_dqn
        self.max_grad_norm = max_grad_norm

        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        # 학습하는 신경망(q)과 목표값을 만드는 신경망(q_target). 처음엔 똑같이 복사.
        self.q = QNetwork(obs_dim, n_actions, hidden)
        self.q_target = QNetwork(obs_dim, n_actions, hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)

        self.buffer = ReplayBuffer(buffer_size, obs_dim, self.rng)
        self.steps = 0          # 지금까지 환경에서 진행한 스텝 수

    # ---------------- 행동 고르기 ----------------
    def epsilon(self):
        """탐험 비율: eps_start에서 eps_end까지 직선으로 줄어든 뒤 그대로 유지"""
        frac = min(self.steps / max(self.eps_decay_steps, 1), 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def greedy_action(self, obs):
        """Q값이 가장 큰 행동 (탐험 없음) - 평가할 때 사용"""
        with torch.no_grad():                         # 기울기 계산 불필요 -> 빠르고 메모리 절약
            q_values = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q_values.argmax(dim=1).item())

    def act(self, obs):
        """ε-greedy: 확률 ε로 무작위 행동(탐험), 나머지는 가장 좋은 행동(활용)"""
        if self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(obs)

    # ---------------- 학습 ----------------
    def observe(self, obs, action, reward, next_obs, done):
        """환경에서 한 스텝 진행할 때마다 부른다. 경험을 저장하고, 때가 되면 학습한다."""
        self.buffer.add(obs, action, reward, next_obs, done)
        self.steps += 1

        loss = None
        if self.steps >= self.learning_starts and self.steps % self.train_freq == 0:
            loss = self._train_step()
        if self.steps % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())   # 목표 신경망 갱신
        return loss

    def _train_step(self):
        obs, actions, rewards, next_obs, dones = self.buffer.sample(self.batch_size)

        # 지금 신경망이 예측한 Q(s, a): 행동 5개의 Q값 중 실제로 한 행동의 값만 꺼냄
        q_pred = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 목표값 y = r + γ max_a' Q_target(s', a')   (하루가 끝났으면 미래가 없으므로 y = r)
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: 행동 '선택'은 학습 신경망, 그 행동의 '가치'는 목표 신경망으로
                #   -> max가 Q값을 과대평가하는 경향을 줄인다
                best_next = self.q(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.q_target(next_obs).gather(1, best_next).squeeze(1)
            else:
                next_q = self.q_target(next_obs).max(dim=1).values
            # 1.0 - dones: 하루가 끝나면 미래가 없으므로 max_a' Q_target(s', a')를 0으로 만들어야 한다
            target = rewards + self.gamma * (1.0 - dones) * next_q

        # 예측과 목표의 차이를 줄이도록 신경망을 조정 (Huber 손실: 큰 오차에 덜 민감)
        loss = F.smooth_l1_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        # 기울기가 너무 커지는 것을 막기 위해 상한을 둔다 (gradient clipping)
        nn.utils.clip_grad_norm_(self.q.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    # ---------------- 저장/불러오기 ----------------
    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path))
        self.q_target.load_state_dict(self.q.state_dict())
