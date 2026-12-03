# 제주 태양광 + 배터리(ESS) 충방전 강화학습 - 장원제 (20200909)

제주 태양광 발전소에 배터리를 붙였을 때, 매시간의 행동을 결정해야 합니다. 
결정은 다음과 같습니다: "충전할지 / 그냥 팔지 / 방전해서 팔지".
에이전트가 행동을 강화학습을 통해서 학습하고, 행동을 결정해 수익을 높이는 프로젝트입니다. 
실제 공공데이터(한국수력원자력 태양광 발전량, 한국전력거래소 제주 SMP)로 시뮬레이터를 만들고, 알고리즘은 DQN과 PPO를 사용하여 비교했습니다.

# 실행 방법

## 1. (선택) conda 가상환경
  ```
  conda create -n rl python=3.11 -y
  conda activate rl
  ```

## 2. CPU 전용 PyTorch를 먼저 설치합니다. (GPU 버전은 용량이 크고, 이 프로젝트는 CPU로 충분)
신경망이 작아서(은닉층 64 x 2) GPU가 필요 없습니다. 모든 학습은 CPU로 실행됩니다.
  ```
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```

## 3. 나머지 패키지를 설치합니다.
  ```
  pip install -r requirements.txt
  ```

## 4.  빠르게 확인하기 (학습 없이, 약 1분)
저장소에 전처리된 데이터와 학습된 모델이 들어 있어서, 내려받자마자 결과를 재현할 수 있습니다.
학습된 모델: [DQN (best_model.pt)](results/dqn/dqn_deg20_lr0.0005_g0.99_seed0/best_model.pt), [PPO (best_model.zip)](results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm400k_seed0/best_model.zip), [전체 모델 폴더](results/)
```
# 환경이 제대로 동작하는지 검사 ([ok] 세 줄이 나오면 정상)
python test_env.py

# 학습된 DQN 모델로 2025년 테스트 평가
python evaluate_saved.py --model results/dqn/dqn_deg20_lr0.0005_g0.99_seed0/best_model.pt

# 학습된 PPO 모델로 평가
python evaluate_saved.py --model results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm400k_seed0/best_model.zip
```

## 5. 처음부터 전부 실행하기
   ### 5.1. 데이터 준비 및 전처리를 진행합니다.
   원본 데이터 두 개는 저장소에 함께 올려 두었습니다. 따라서 추가로 데이터를 다운받지 않고, 위 깃헙의 내용만으로도 충분합니다. (데이터 출처: 공공데이터포털)
   - `제주#1_기상정보 융합 태양광 발전 시계열 데이터.csv`: 한국수력원자력 기상정보 융합 태양광 시계열 발전정보. 제주 발전소 18곳의 2023~2025년 매시간 발전량과 기상 (https://www.data.go.kr/data/15165984/fileData.do)
   - `HOME_전력거래_계통한계가격_시간별SMP.csv`: 한국전력거래소 제주 일별 시간별 SMP(전력 가격, 원/kWh) (https://www.data.go.kr/data/15150712/fileData.do)

   아래 명령어는 두 데이터를 시간 단위 표 하나로 합쳐 `data/jeju_hourly.csv`로 저장합니다. 2023~2024년은 학습용, 2025년은 테스트용으로 나누고, 데이터 탐색 그래프 3개를 `figures/`에 저장합니다.
   ```
     python preprocess.py \
    --solar "제주#1_기상정보 융합 태양광 발전 시계열 데이터.csv" \
    --smp "HOME_전력거래_계통한계가격_시간별SMP.csv"
   ```
   ### 5.2. 기준선을 계산합니다. (약 3분)
   강화학습 결과가 좋은지 판단하기 위한 비교 대상(기준선) 세 가지를 계산합니다.
   - 무작위 (random): 매시간 5개 행동 중 하나를 무작위로 고릅니다. 아무것도 배우지 않았을 때의 성적입니다.
   - 고정 규칙 (rule): 매일 11-15시에 발전량을 전부 충전하고, 18-22시에 최대 출력으로 방전합니다. "낮에 담고 저녁에 판다"는 단순한 전략입니다.
   - 이론상 최댓값 (oracle): 그날 24시간의 가격과 발전량을 미리 다 안다고 가정하고, 가장 많이 버는 행동 순서를 동적 계획법으로 계산합니다. 어떤 정책도 넘을 수 없는 상한선입니다.

   성적은 모두 "배터리 없이 발전량을 그대로 팔았을 때보다 수익이 몇 % 늘었는지"로 나타내며, 배터리 수명 비용 0원, 20원, 50원 각각에 대해 계산해 `results/baselines.csv`에 저장합니다.
   ```
     python baselines.py
   ```
   ### 5.3. 학습 돌리기 (1회 기준 DQN 약 1~2분, PPO 약 7분)
  결과는 results/dqn/<실행이름>/ 또는 results/ppo/<실행이름>/에 저장됩니다.
  마지막 줄의 코드만 돌려도, 전체 실험이 진행됩니다. 그 외의 코드는 다양한 옵션을 돌릴 수 있는 예시 코드입니다.
   ```
     # DQN PPO, 주 실험 설정. seed는 --seed 숫자만 바꾸면 됩니다 (주 실험은 seed 0~4)
     python train_dqn.py --seed 0

     # DQN 하이퍼파라미터 비교 실험 (seed 0~2)
     python train_dqn.py --seed 0 --lr 1e-4
     python train_dqn.py --seed 0 --lr 1e-3
     python train_dqn.py --seed 0 --double
     python train_dqn.py --seed 0 --deg 0
     python train_dqn.py --seed 0 --deg 50

     # PPO (stable-baselines3), 커리큘럼 학습: 수명 비용 0원으로 40만 스텝 -> 원래 환경(20원)으로 40만 스텝 (seed 0~4)
     python train_ppo.py --seed 0

     # PPO, 커리큘럼 없이 원래 환경에서 바로 40만 스텝 (seed 0~4)
     python train_ppo.py --seed 0 --warmup_steps 0

     # 위 실험 30개(위 설정 x seed)를 한 번에 실행 (약 1시간 30분 이상, 끝난 실험은 건너뜀)
     python run_experiments.py
   ```
  스크립트 옵션
  - `--seed` (기본값 0): 난수 seed. 같은 컴퓨터에서 같은 명령어로 실행하면 같은 결과가 나옵니다. (CPU나 라이브러리 버전이 다르면 조금 달라질 수 있습니다.)
  - `--deg` (기본값 20): 배터리 수명 비용 (방전 1kWh당 원)
  - `--lr` (기본값 DQN 5e-4, PPO 3e-4): 학습률
  - `--gamma` (기본값 0.99): 할인율
  - `--eval_every` (기본값 10000): 몇 스텝마다 검증 성적을 재고 가장 좋은 모델을 저장할지
  - `--timesteps` (기본값 DQN 200000, PPO 400000): 학습 스텝 수 (PPO는 2단계 스텝 수)
  - `--double` (train_dqn.py만): 붙이면 Double DQN
  - `--warmup_steps` (train_ppo.py만, 기본값 400000): 1단계(수명 비용 0원) 스텝 수. 0이면 커리큘럼 없음
  - `--ent` (train_ppo.py만, 기본값 0.01): 엔트로피 계수. 클수록 탐험을 더 합니다.

  학습 중에는 2023~2024년 중 5일에 하루를 검증용으로 떼어 두고, 1만 스텝마다 검증 성적이 가장 좋았던 모델을 `best_model.pt`(DQN) 또는 `best_model.zip`(PPO)으로 저장합니다. 테스트(2025년 365일)는 그 모델로 마지막에 한 번만 평가합니다.

   ### 5.4. 결과를 정리 및 요약하고, 시각화를 진행합니다.
   ```
     python analyze.py
   ```
  figures/에 다음 파일이 만들어집니다.

  파일	내용
  - summary_table.csv	방법별 평균, 95% 신뢰구간, seed별 값
  - fig1_main.png	주 결과 (기준선 vs DQN vs PPO vs 이론상 최댓값)
  - fig2_learning_curves.png	학습 곡선 (검증 성적, 하루 보상)
  - fig3_hyperparams.png	DQN 학습률, Double DQN 비교
  - fig4_deg_cost.png	배터리 수명 비용별 비교
  - fig5_monthly.png	월별 수익 증가
  - fig6_example_day.png	마이너스 가격 날(2025-04-13)의 충방전 예시
