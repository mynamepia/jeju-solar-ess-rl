"""
모든 실험을 한 번에 차례로 돌리는 스크립트

  - 이미 끝난 실험(summary.json이 있는 것)은 건너뛴다.
    -> 중간에 꺼져도 다시 실행하면 남은 것부터 이어서 돈다.
  - 실험마다 화면 출력을 logs/ 폴더에 따로 저장한다.

실행 예시
  python run_experiments.py --dry_run        # 무엇을 돌릴지 목록만 보기
  python run_experiments.py                  # 전부 (핵심 -> 추가 순서)
  python run_experiments.py --only core      # 핵심 실험(1~3번)만
"""

import argparse
import os
import subprocess
import sys
import time

SEEDS_MAIN = [0, 1, 2, 3, 4]      # 주 결과: seed 5개
SEEDS_SUB = [0, 1, 2]             # 추가 실험: seed 3개


# ---------------------------------------------------------------------------
# 실험 이름 규칙: train_dqn.py, train_ppo.py가 만드는 폴더 이름과 똑같이 맞춘다
# ---------------------------------------------------------------------------
def dqn_run(seed, lr=5e-4, deg=20.0, gamma=0.99, double=False):
    algo = "ddqn" if double else "dqn"
    name = f"{algo}_deg{deg:g}_lr{lr:g}_g{gamma:g}_seed{seed}"
    args = ["train_dqn.py", "--seed", str(seed), "--lr", str(lr), "--deg", str(deg),
            "--gamma", str(gamma)] + (["--double"] if double else [])
    return os.path.join("results", "dqn", name), args


def ppo_run(seed, warmup=400_000, lr=3e-4, deg=20.0, gamma=0.99, ent=0.01):
    name = f"ppo_deg{deg:g}_lr{lr:g}_g{gamma:g}_ent{ent:g}_warm{warmup // 1000}k_seed{seed}"
    args = ["train_ppo.py", "--seed", str(seed), "--warmup_steps", str(warmup),
            "--lr", str(lr), "--deg", str(deg), "--gamma", str(gamma), "--ent", str(ent)]
    return os.path.join("results", "ppo", name), args


# ---------------------------------------------------------------------------
# 실험 목록 (그룹 이름, 결과 폴더, 실행 인자)
#   같은 설정이 여러 그룹에 나오면 한 번만 돌린다 (예: DQN lr 5e-4, seed 0~2)
# ---------------------------------------------------------------------------
def experiment_list():
    exps = []
    # --- 핵심 ---
    exps += [("1_dqn_main", *dqn_run(s)) for s in SEEDS_MAIN]
    exps += [("2_ppo_curriculum", *ppo_run(s)) for s in SEEDS_MAIN]
    exps += [("3_ppo_no_curriculum", *ppo_run(s, warmup=0)) for s in SEEDS_MAIN]
    # --- 추가 ---
    exps += [("4_dqn_lr", *dqn_run(s, lr=lr)) for lr in [1e-4, 1e-3] for s in SEEDS_SUB]
    exps += [("5_double_dqn", *dqn_run(s, double=True)) for s in SEEDS_SUB]
    exps += [("6_deg_cost", *dqn_run(s, deg=deg)) for deg in [0.0, 50.0] for s in SEEDS_SUB]
    return exps


def main():
    p = argparse.ArgumentParser(description="실험 일괄 실행")
    p.add_argument("--only", choices=["core", "extra"], help="core: 1~3번, extra: 4~6번")
    p.add_argument("--dry_run", action="store_true", help="목록만 보여 주고 실행하지 않음")
    args = p.parse_args()

    exps = experiment_list()
    if args.only == "core":
        exps = [e for e in exps if e[0][0] in "123"]
    elif args.only == "extra":
        exps = [e for e in exps if e[0][0] in "456"]

    # 기준선 결과가 없으면 먼저 만든다 (analyze.py에서 사용)
    if not os.path.exists("results/baselines.csv"):
        exps.insert(0, ("0_baselines", "results/baselines.csv", ["baselines.py"]))

    os.makedirs("logs", exist_ok=True)
    total = len(exps)
    for i, (group, out_path, cmd) in enumerate(exps, 1):
        done_file = out_path if out_path.endswith(".csv") else os.path.join(out_path, "summary.json")
        tag = f"[{i}/{total}] {group:<20} {os.path.basename(out_path)}"
        if os.path.exists(done_file):
            print(f"{tag}  -> 이미 있음, 건너뜀")
            continue
        if args.dry_run:
            print(f"{tag}  -> 실행 예정: python {' '.join(cmd)}")
            continue

        print(f"{tag}  -> 실행 중...", flush=True)
        log_path = os.path.join("logs", os.path.basename(out_path).replace(".csv", "") + ".log")
        start = time.time()
        with open(log_path, "w") as log:
            # sys.executable: 지금 이 스크립트를 실행한 파이썬 (가상환경 그대로 사용)
            result = subprocess.run([sys.executable] + cmd, stdout=log, stderr=subprocess.STDOUT)
        status = "완료" if result.returncode == 0 else f"실패 (로그: {log_path})"
        print(f"{' ' * len(tag)}     {status}, {time.time() - start:.0f}초", flush=True)


if __name__ == "__main__":
    main()
