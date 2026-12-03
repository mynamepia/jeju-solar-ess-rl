제주 태양광 + 배터리(ESS) 충방전 강화학습

제주 태양광 발전소에 배터리를 붙였을 때, **매시간 "충전할지 / 그냥 팔지 / 방전해서 팔지"**를 강화학습으로 결정해 수익을 높이는 프로젝트입니다. 실제 공공데이터(한국수력원자력 태양광 발전량, 한국전력거래소 제주 SMP)로 시뮬레이터를 만들고, **DQN(직접 구현)**과 **PPO(stable-baselines3)**를 비교했습니다.

강화학습개론 기말 프로젝트
작성자: 이름 (학번) <!-- 수정 -->
보고서: report.pdf <!-- 보고서 파일 이름에 맞게 수정 -->
1. 결과 요약

2025년 1년(365일)을 테스트 기간으로, 배터리 없이 발전량을 그대로 팔았을 때보다 수익이 몇 % 늘었는지로 평가했습니다. (배터리 수명 비용 20원/kWh, 왕복 효율 85%)

방법	수익 증가	비고
무작위 행동	−8.19%	
고정 규칙 (11~15시 충전, 18~22시 방전)	−6.92%	배터리를 매일 기계적으로 쓰면 손해
PPO (커리큘럼 없이)	+0.59%	seed 5개 중 1개만 배터리 활용에 성공
PPO (커리큘럼)	+1.33%	seed 5개 중 3개 성공
DQN (직접 구현)	+3.23%	seed 5개 모두 성공, 이론상 최댓값의 약 81%
Double DQN	+3.20%	seed 3개
이론상 최댓값 (그날 가격·발전량을 미리 다 안다고 가정)	+3.98%	상한선

주 결과

핵심 발견

단순 규칙은 효율 손실(15%)과 배터리 수명 비용 때문에 오히려 손해입니다. **"언제 쓰지 말아야 하는지"**까지 판단해야 하는 문제입니다.
DQN은 seed와 상관없이 안정적으로 이론상 최댓값의 약 81%를 달성했습니다.
PPO는 초반의 무작위 충방전이 손해라서 "배터리를 아예 안 쓰는" 정책으로 굳어 버리는 경우가 많았습니다. 수명 비용 0원 환경에서 먼저 학습하는 커리큘럼이 성공률을 높였지만(1/5 → 3/5) 완전히 해결하지는 못했습니다. on-policy(PPO)와 off-policy(DQN)의 차이로 해석됩니다.
배터리로 벌 기회는 봄(3~5월)에 집중되고 여름에는 거의 없습니다. DQN은 기회가 없는 여름에는 배터리를 쓰지 않는 법을 배웠습니다.

자세한 분석은 보고서와 figures/ 폴더를 참고해 주세요.

2. 폴더 구조
.
├── preprocess.py         # 1. 원본 데이터 -> data/jeju_hourly.csv
├── env.py                # 2. 배터리 환경 (gymnasium)
├── test_env.py           #    환경 동작 검사
├── baselines.py          # 3. 평가 함수 + 기준선 (무작위, 고정 규칙, 이론상 최댓값)
├── dqn.py                # 4. DQN 직접 구현 (PyTorch)
├── train_dqn.py          #    DQN 학습
├── train_ppo.py          #    PPO 학습 (stable-baselines3, 커리큘럼)
├── common.py             #    학습 스크립트 공통 (날짜 나누기, 결과 저장)
├── run_experiments.py    # 5. 전체 실험 일괄 실행
├── analyze.py            # 6. 결과 표와 그래프 생성
├── evaluate_saved.py     # 7. 저장된 모델 불러와서 평가
├── requirements.txt
├── data/
│   └── jeju_hourly.csv   # 전처리 완료 데이터 (저장소에 포함)
├── results/              # 실험 결과 + 학습된 모델
│   ├── baselines.csv
│   ├── dqn/<실행이름>/   # best_model.pt, summary.json, val_curve.csv, ...
│   └── ppo/<실행이름>/   # best_model.zip, summary.json, val_curve.csv, ...
└── figures/              # 보고서용 그래프와 표
3. 설치

Python 3.10 이상을 권장합니다 (개발 환경: Python 3.11).

bash
# (선택) conda 가상환경
conda create -n rl python=3.11 -y
conda activate rl

# CPU 전용 PyTorch를 먼저 설치 (GPU 버전은 용량이 크고, 이 프로젝트는 CPU로 충분)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 나머지 패키지
pip install -r requirements.txt

신경망이 작아서(은닉층 64 x 2) GPU가 필요 없습니다. 모든 학습은 CPU로 실행됩니다.

4. 빠르게 확인하기 (학습 없이, 약 1분)

저장소에 전처리된 데이터와 학습된 모델이 들어 있어서, 내려받자마자 결과를 재현할 수 있습니다.

bash
# 환경이 제대로 동작하는지 검사 ([ok] 세 줄이 나오면 정상)
python test_env.py

# 학습된 DQN 모델로 2025년 테스트 평가
python evaluate_saved.py --model results/dqn/dqn_deg20_lr0.0005_g0.99_seed0/best_model.pt

# 학습된 PPO 모델로 평가
python evaluate_saved.py --model results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm400k_seed0/best_model.zip
5. 처음부터 전부 실행하기
5-1. 데이터 준비 (선택: data/jeju_hourly.csv가 이미 있으면 건너뛰어도 됨)

공공데이터포털에서 아래 두 파일을 내려받아 이 폴더에 둡니다 (로그인 필요).

데이터	링크	받을 파일
한국수력원자력 기상정보 융합 태양광 시계열 발전정보	https://www.data.go.kr/data/15165984/fileData.do	제주 파일
한국전력거래소 제주 일별 시간별 SMP	https://www.data.go.kr/data/15150712/fileData.do	
bash
python preprocess.py \
  --solar "제주#1_기상정보 융합 태양광 발전 시계열 데이터.csv" \
  --smp "HOME_전력거래_계통한계가격_시간별SMP.csv"
파일 이름은 내려받은 실제 이름에 맞게 바꿔 주세요.
UTF-8과 CP949 인코딩을 모두 자동으로 처리합니다.
결과: data/jeju_hourly.csv + 데이터 탐색 그래프(figures/)
5-2. 기준선 계산 (약 3분)
bash
python baselines.py

무작위, 고정 규칙, 이론상 최댓값을 배터리 수명 비용 0/20/50원에서 계산해 results/baselines.csv에 저장합니다.

5-3. 학습 한 번 돌려 보기
bash
# DQN (약 1~2분)
python train_dqn.py --seed 0

# PPO, 커리큘럼 포함 (약 7분)
python train_ppo.py --seed 0

자주 쓰는 옵션:

스크립트	옵션	기본값	설명
공통	--seed	0	난수 seed
공통	--deg	20	배터리 수명 비용 (원/kWh)
공통	--lr	DQN 5e-4 / PPO 3e-4	학습률
공통	--gamma	0.99	할인율
train_dqn.py	--double	끔	Double DQN 사용
train_dqn.py	--timesteps	200,000	학습 스텝 수
train_ppo.py	--warmup_steps	400,000	1단계(수명 비용 0원) 스텝 수. 0이면 커리큘럼 없음
train_ppo.py	--timesteps	400,000	2단계(원래 환경) 스텝 수
train_ppo.py	--ent	0.01	엔트로피 계수 (탐험 장려)

결과는 results/dqn/<실행이름>/ 또는 results/ppo/<실행이름>/에 저장됩니다.

5-4. 전체 실험 (30회, 약 1시간 30분 이상)
bash
python run_experiments.py --dry_run    # 무엇을 돌릴지 목록만 확인
python run_experiments.py              # 전부 실행
python run_experiments.py --only core  # 핵심 실험 15개만
이미 끝난 실험은 건너뛰므로, 중간에 멈춰도 다시 실행하면 이어서 돕니다.
실험별 출력은 logs/에 저장됩니다.
그룹	내용	seed
1	DQN (기본 설정)	0~4
2	PPO (커리큘럼)	0~4
3	PPO (커리큘럼 없이)	0~4
4	DQN 학습률 1e-4, 1e-3	0~2
5	Double DQN	0~2
6	DQN, 배터리 수명 비용 0원, 50원	0~2
5-5. 결과 정리
bash
python analyze.py

figures/에 다음 파일이 만들어집니다.

파일	내용
summary_table.csv	방법별 평균, 95% 신뢰구간, seed별 값
fig1_main.png	주 결과 (기준선 vs DQN vs PPO vs 이론상 최댓값)
fig2_learning_curves.png	학습 곡선 (검증 성적, 하루 보상)
fig3_hyperparams.png	DQN 학습률, Double DQN 비교
fig4_deg_cost.png	배터리 수명 비용별 비교
fig5_monthly.png	월별 수익 증가
fig6_example_day.png	마이너스 가격 날(2025-04-13)의 충방전 예시
6. 학습된 모델

모든 실험의 학습된 모델이 results/ 폴더에 들어 있습니다. 각 폴더의 summary.json에 설정과 테스트 성적이 기록돼 있습니다.

알고리즘	모델 파일	형식
DQN (직접 구현), seed 0~4	results/dqn/dqn_deg20_lr0.0005_g0.99_seed0/best_model.pt 외 seed1~4	PyTorch 가중치 (state_dict)
PPO (커리큘럼), seed 0~4	results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm400k_seed0/best_model.zip 외 seed1~4	stable-baselines3
전체 결과 폴더	results/	

불러오기

bash
python evaluate_saved.py --model <모델 파일 경로>
python evaluate_saved.py --model <모델 파일 경로> --deg 50   # 수명 비용 50원으로 학습한 모델

--deg는 모델을 학습할 때와 같은 값이어야 합니다.

코드에서 직접 불러오려면:

python
from env import load_env
from dqn import DQNAgent
from stable_baselines3 import PPO

env = load_env("data/jeju_hourly.csv", split="test")
obs, _ = env.reset(options={"day": int(env.valid_days[0])})   # 2025-01-01의 첫 상태

agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
agent.load("results/dqn/dqn_deg20_lr0.0005_g0.99_seed0/best_model.pt")
action = agent.greedy_action(obs)

ppo = PPO.load("results/ppo/ppo_deg20_lr0.0003_g0.99_ent0.01_warm400k_seed0/best_model.zip")
action, _ = ppo.predict(obs, deterministic=True)
7. 문제 설정
데이터
제주 태양광 발전소 18곳(합계 약 14MW)의 2023~2025년 매시간 발전량과 기상
제주 시간별 SMP(계통한계가격, 원/kWh). SMP 파일에 빠진 하루(2024-03-21)는 태양광 파일의 단가로 보완
학습: 2023~2024년 (그중 5일에 하루는 검증용), 테스트: 2025년
환경 (env.py)
항목	설정
에피소드	하루 24스텝 (1시~24시), 매일 빈 배터리로 시작
배터리	용량 14MWh, 시간당 최대 7MW, 왕복 효율 85% (충전·방전 각 약 92.2%)
충전	태양광으로만 충전 (전력망에서 사지 않음)
행동 (5개)	발전량 100% 충전 / 50% 충전 / 그냥 판매 / 최대 출력 50% 방전 / 100% 방전
상태 (9개)	시각(sin, cos), 배터리 잔량, 현재·1시간 전 발전량, 현재·1·2시간 전·어제 같은 시각 가격 (가격은 직전 7일 평균으로 정규화)
보상	(배터리를 쓴 수익 − 배터리 없이 그냥 판 수익 − 수명 비용) / 10만 원

보상에서 "배터리 없이 그냥 판 수익"을 빼는 이유: 이 값은 행동과 무관해 최적 정책을 바꾸지 않으면서, 날씨에 따른 보상의 흔들림을 없애 학습을 쉽게 합니다.

알고리즘
DQN (dqn.py, 직접 구현): 경험 재생, 목표 신경망, ε-greedy, Huber 손실, Double DQN 옵션
PPO (train_ppo.py, stable-baselines3): 수명 비용 0원 환경에서 40만 스텝 학습 후 원래 환경으로 40만 스텝 (커리큘럼)
학습 중 1만 스텝마다 검증 성적을 재고, 가장 좋았던 모델로 테스트를 한 번만 평가
기준선
무작위, 고정 규칙
이론상 최댓값: 그날의 가격과 발전량을 미리 안다고 가정하고 동적 계획법으로 계산 (배터리 잔량 50kWh 단위 근사)
8. 한계
매일 빈 배터리로 시작하고 자정에 남은 전기는 버려지는 것으로 단순화했습니다.
실제 제주 시장의 하루 전 가격과 실시간 가격의 이중 정산을 하루 전 SMP 하나로 단순화했습니다.
현재 시간의 발전량을 안다고 가정했습니다 (실제로는 예측 오차가 있음).
seed 수(5개, 추가 실험 3개)가 적어 일부 비교는 신뢰구간이 겹칩니다.
9. 데이터 출처
한국수력원자력, 기상정보 융합 태양광 시계열 발전정보, 공공데이터포털: https://www.data.go.kr/data/15165984/fileData.do
한국전력거래소, 제주 일별 시간별 SMP 정보, 공공데이터포털: https://www.data.go.kr/data/15150712/fileData.do
10. AI 활용
<!-- 실제 활용 내용에 맞게 수정해 주세요 -->

코드 작성에 AI 코딩 도구(Claude)의 도움을 받았으며, 모든 코드는 직접 검토하고 실행해 결과를 확인했습니다.