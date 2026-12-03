제주 태양광 + 배터리(ESS) 충방전 강화학습 - 장원제 (20200909)

제주 태양광 발전소에 배터리를 붙였을 때, 매시간의 행동을 결정해야 합니다. 결정은 다음과 같습니다: "충전할지 / 그냥 팔지 / 방전해서 팔지". 에이전트가 행동을 강화학습을 통해서 학습하고, 행동을 결정해 수익을 높이는 프로젝트입니다. 실제 공공데이터(한국수력원자력 태양광 발전량, 한국전력거래소 제주 SMP)로 시뮬레이터를 만들고, 알고리즘은 DQN과 PPO를 사용하여 비교했습니다.

학습된 모델

모든 실험의 학습된 모델은 results/ 폴더에 있습니다. 각 실험 폴더의 summary.json에 설정과 테스트 성적이 기록돼 있습니다.

알고리즘	모델 파일 (seed 0)	같은 설정의 다른 seed
DQN (직접 구현)	best_model.pt	results/dqn/dqn_deg20_lr0.0005_g0.99_seed1~4/
PPO (커리큘럼)	best_model.zip	results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm400k_seed1~4/
PPO (커리큘럼 없이)	best_model.zip	results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm0k_seed1~4/
Double DQN	best_model.pt	results/dqn/ddqn_deg20_lr0.0005_g0.99_seed1~2/
DQN 모델(.pt)은 PyTorch 가중치, PPO 모델(.zip)은 stable-baselines3 형식입니다.
저장된 모델을 불러와 평가하는 방법은 아래 4번을 참고해 주세요.
실행 방법
1. (선택) conda 가상환경
bash
conda create -n rl python=3.11 -y
conda activate rl
2. CPU 전용 PyTorch를 먼저 설치합니다. (GPU 버전은 용량이 크고, 이 프로젝트는 CPU로 충분)

신경망이 작아서(은닉층 64 x 2) GPU가 필요 없습니다. 모든 학습은 CPU로 실행됩니다.

bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
3. 나머지 패키지를 설치합니다.
bash
pip install -r requirements.txt
4. 빠르게 확인하기 (학습 없이, 약 1분)

저장소에 전처리된 데이터와 학습된 모델이 들어 있어서, 내려받자마자 결과를 재현할 수 있습니다.

bash
# 환경이 제대로 동작하는지 검사 ([ok] 세 줄이 나오면 정상)
python test_env.py

# 학습된 DQN 모델로 2025년 테스트 평가
python evaluate_saved.py --model results/dqn/dqn_deg20_lr0.0005_g0.99_seed0/best_model.pt

# 학습된 PPO 모델로 평가
python evaluate_saved.py --model results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm400k_seed0/best_model.zip

# 배터리 수명 비용을 다르게 해서 학습한 모델은 --deg를 학습 때와 같게 맞춰야 합니다
python evaluate_saved.py --model results/dqn/dqn_deg50_lr0.0005_g0.99_seed0/best_model.pt --deg 50
5. 처음부터 전부 실행하기
5.1. 데이터 준비 및 전처리를 진행합니다. (약 1분)

원본 데이터 두 개가 저장소에 함께 들어 있습니다. 출처는 아래와 같습니다.

데이터	파일	출처
한국수력원자력 기상정보 융합 태양광 시계열 발전정보 (제주, 2023~2025년 매시간, 발전소 18곳)	제주#1_기상정보 융합 태양광 발전 시계열 데이터.csv	공공데이터포털
한국전력거래소 제주 일별 시간별 SMP (원/kWh)	HOME_전력거래_계통한계가격_시간별SMP.csv	공공데이터포털
bash
python preprocess.py --solar "제주#1_기상정보 융합 태양광 발전 시계열 데이터.csv" --smp "HOME_전력거래_계통한계가격_시간별SMP.csv"
두 데이터를 시간 단위 표 하나로 합쳐 data/jeju_hourly.csv로 저장합니다. 2023~2024년은 학습용, 2025년은 테스트용으로 나눕니다.
데이터 탐색 그래프 3개(price_and_solar_by_hour.png, nonpositive_price_hours.png, daily_price_spread.png)를 figures/에 저장합니다.
UTF-8과 CP949 인코딩을 모두 자동으로 처리합니다.
data/jeju_hourly.csv는 저장소에 이미 들어 있으므로 이 단계는 건너뛰어도 됩니다.
5.2. 기준선을 계산합니다. (약 3분)
bash
python baselines.py

강화학습 결과가 좋은지 나쁜지 판단하려면 비교 대상이 필요합니다. 다음 세 가지 기준선을 계산합니다.

기준선	설명	의미
무작위 (random)	매시간 5개 행동 중 하나를 무작위로 선택	아무것도 배우지 않았을 때
고정 규칙 (rule)	매일 11~15시에 발전량 전부 충전, 18~22시에 최대 출력으로 방전	"낮에 담고 저녁에 판다"는 단순한 사람의 전략
이론상 최댓값 (oracle)	그날 24시간의 가격과 발전량을 미리 다 안다고 가정하고, 가장 많이 버는 행동 순서를 동적 계획법으로 계산	어떤 정책도 넘을 수 없는 상한선
성적은 모두 배터리 없이 발전량을 그대로 팔았을 때보다 수익이 몇 % 늘었는지로 나타냅니다. 따라서 "배터리를 전혀 쓰지 않는 정책"은 0%입니다.
배터리 수명 비용 0원, 20원, 50원(방전 1kWh당) 각각에 대해 계산해 results/baselines.csv에 저장합니다.
5.3. 학습 돌리기 (DQN 약 1~2분, PPO 약 7분 / 1회 기준)

결과는 results/dqn/<실행이름>/ 또는 results/ppo/<실행이름>/에 저장됩니다.

DQN 학습 (직접 구현)

bash
# 기본 설정 (이 프로젝트의 주 실험 설정)
python train_dqn.py --seed 0

# seed만 바꿔서 반복 (주 실험은 seed 0~4)
python train_dqn.py --seed 1

# 하이퍼파라미터를 바꾼 예시
python train_dqn.py --seed 0 --lr 1e-4        # 학습률 변경
python train_dqn.py --seed 0 --double         # Double DQN
python train_dqn.py --seed 0 --deg 50         # 배터리 수명 비용 50원

PPO 학습 (stable-baselines3)

bash
# 기본 설정: 커리큘럼 학습 (수명 비용 0원으로 40만 스텝 -> 원래 환경 20원으로 40만 스텝)
python train_ppo.py --seed 0

# 커리큘럼 없이 원래 환경에서 바로 40만 스텝
python train_ppo.py --seed 0 --warmup_steps 0

스크립트 옵션

스크립트	옵션	기본값	설명
공통	--seed	0	난수 seed. 같은 seed면 같은 결과가 나옵니다
공통	--deg	20	배터리 수명 비용 (원/kWh)
공통	--gamma	0.99	할인율
공통	--eval_every	10,000	몇 스텝마다 검증 성적을 잴지
train_dqn.py	--lr	5e-4	학습률
train_dqn.py	--timesteps	200,000	학습 스텝 수
train_dqn.py	--double	사용 안 함	붙이면 Double DQN
train_ppo.py	--lr	3e-4	학습률
train_ppo.py	--warmup_steps	400,000	1단계(수명 비용 0원) 스텝 수. 0이면 커리큘럼 없음
train_ppo.py	--timesteps	400,000	2단계(원래 환경) 스텝 수
train_ppo.py	--ent	0.01	엔트로피 계수 (클수록 탐험을 더 함)

이 프로젝트에서 돌린 실험 (총 30회)

그룹	설정	seed	명령어 예시
1	DQN 기본 설정	0~4	python train_dqn.py --seed 0
2	PPO 커리큘럼	0~4	python train_ppo.py --seed 0
3	PPO 커리큘럼 없이	0~4	python train_ppo.py --seed 0 --warmup_steps 0
4	DQN 학습률 1e-4, 1e-3	0~2	python train_dqn.py --seed 0 --lr 1e-3
5	Double DQN	0~2	python train_dqn.py --seed 0 --double
6	DQN 수명 비용 0원, 50원	0~2	python train_dqn.py --seed 0 --deg 0

위 30개 실험을 한 번에 돌리려면 (약 1시간 30분 이상):

bash
python run_experiments.py --dry_run    # 무엇을 돌릴지 목록만 확인
python run_experiments.py              # 전부 실행
python run_experiments.py --only core  # 그룹 1~3만 실행
이미 끝난 실험은 건너뛰므로, 중간에 멈춰도 다시 실행하면 이어서 돕니다.
실험별 출력은 logs/ 폴더에 저장됩니다.

학습 방식 공통 사항

2023~2024년 중 5일에 하루는 검증용으로 떼어 두고 학습에는 쓰지 않습니다.
학습 중 1만 스텝마다 검증 성적을 재고, 가장 좋았던 시점의 모델을 best_model로 저장합니다.
테스트(2025년 365일)는 그 모델로 마지막에 한 번만 평가합니다.
5.4. 결과를 정리 및 요약하고, 시각화를 진행합니다. (약 3분)
bash
python analyze.py

results/의 모든 실험을 모아 figures/에 다음 파일을 만듭니다.

파일	내용
summary_table.csv	방법별 평균, 95% 신뢰구간, seed별 값
fig1_main.png	주 결과 (기준선 vs DQN vs PPO vs 이론상 최댓값)
fig2_learning_curves.png	학습 곡선 (검증 성적, 하루 보상)
fig3_hyperparams.png	DQN 학습률, Double DQN 비교
fig4_deg_cost.png	배터리 수명 비용별 비교
fig5_monthly.png	월별 수익 증가
fig6_example_day.png	마이너스 가격 날(2025-04-13)의 충방전 예시
폴더 구조
.
├── preprocess.py         # 원본 데이터 -> data/jeju_hourly.csv
├── env.py                # 배터리 환경 (gymnasium)
├── test_env.py           # 환경 동작 검사
├── baselines.py          # 평가 함수 + 기준선
├── dqn.py                # DQN 직접 구현 (PyTorch)
├── train_dqn.py          # DQN 학습
├── train_ppo.py          # PPO 학습 (stable-baselines3)
├── common.py             # 학습 스크립트 공통 (날짜 나누기, 결과 저장)
├── run_experiments.py    # 전체 실험 일괄 실행
├── analyze.py            # 결과 표와 그래프 생성
├── evaluate_saved.py     # 저장된 모델 불러와서 평가
├── requirements.txt
├── 제주#1_기상정보 융합 태양광 발전 시계열 데이터.csv   # 원본 데이터
├── HOME_전력거래_계통한계가격_시간별SMP.csv              # 원본 데이터
├── data/jeju_hourly.csv  # 전처리 완료 데이터
├── results/              # 실험 결과 + 학습된 모델
└── figures/              # 그래프와 표