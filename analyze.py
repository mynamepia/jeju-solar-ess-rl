"""
실험 결과를 모아서 보고서용 표와 그래프를 만든다

입력
  results/baselines.csv          (baselines.py)
  results/dqn/*/, results/ppo/*/ (train_dqn.py, train_ppo.py)

출력 (figures/ 폴더)
  summary_table.csv          방법별 평균, 95% 신뢰구간, seed별 값
  fig1_main.png              주 결과: 기준선 vs DQN vs PPO vs 이론상 최댓값
  fig2_learning_curves.png   학습 곡선 (검증 성적, 하루 보상)
  fig3_hyperparams.png       DQN 학습률, Double DQN 비교
  fig4_deg_cost.png          배터리 수명 비용별 비교
  fig5_monthly.png           월별로 더 번 돈
  fig6_example_day.png       하루 예시: 에이전트가 언제 충전/방전했나

실행
  python analyze.py
"""

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import evaluate, evaluate_oracle, rule_policy
from dqn import DQNAgent
from env import load_env

FIG_DIR = "figures"
CSV = "data/jeju_hourly.csv"
SUB_SEEDS = [0, 1, 2]        # 하이퍼파라미터 비교는 seed 0~2로 맞춰서 공정하게
SUCCESS_PCT = 0.1            # 테스트 성적이 이보다 크면 "배터리를 활용하는 데 성공"으로 봄

# t분포 값 (95% 신뢰구간, 자유도 1~10). seed가 적을 때는 정규분포의 1.96보다 커야 정확하다.
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


def ci95(values):
    """평균과 95% 신뢰구간의 반폭(±)을 돌려준다."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    half = T95.get(len(v) - 1, 1.96) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


# ---------------------------------------------------------------------------
# 결과 불러오기
# ---------------------------------------------------------------------------
def load_runs():
    rows = []
    for path in glob.glob("results/*/*/summary.json"):
        with open(path) as f:
            s = json.load(f)
        s["dir"] = os.path.dirname(path)
        rows.append(s)
    df = pd.DataFrame(rows)
    if "warmup_steps" not in df:
        df["warmup_steps"] = np.nan
    return df


def pick(df, algo, deg=20.0, lr=None, warmup=None, seeds=None):
    """조건에 맞는 실험만 고른다."""
    m = (df["algo"] == algo) & (df["deg"] == deg)
    if lr is not None:
        m &= np.isclose(df["lr"], lr)
    if warmup is not None:
        m &= df["warmup_steps"] == warmup
    if seeds is not None:
        m &= df["seed"].isin(seeds)
    return df[m].sort_values("seed")


def method_groups(df):
    """보고서에 쓸 방법 이름 -> 해당 실험들"""
    return {
        "DQN": pick(df, "dqn", lr=5e-4),
        "Double DQN": pick(df, "ddqn", lr=5e-4),
        "DQN lr=1e-4": pick(df, "dqn", lr=1e-4),
        "DQN lr=1e-3": pick(df, "dqn", lr=1e-3),
        "PPO (curriculum)": pick(df, "ppo", warmup=400_000),
        "PPO (no curriculum)": pick(df, "ppo", warmup=0),
        "DQN deg=0": pick(df, "dqn", deg=0.0, lr=5e-4),
        "DQN deg=50": pick(df, "dqn", deg=50.0, lr=5e-4),
    }


def baseline_value(bl, method, deg=20.0):
    row = bl[(bl["method"] == method) & (bl["deg_cost"] == deg)]
    return float(row["extra_pct"].iloc[0]) if len(row) else np.nan


# ---------------------------------------------------------------------------
# 표
# ---------------------------------------------------------------------------
def make_table(groups, bl):
    rows = []
    for name in ["random", "rule", "oracle"]:
        for deg in sorted(bl["deg_cost"].unique()):
            rows.append({"method": f"{name} (baseline)", "deg": deg, "n": 1,
                         "mean_pct": baseline_value(bl, name, deg)})
    for name, g in groups.items():
        if len(g) == 0:
            continue
        mean, half = ci95(g["test_pct"])
        rows.append({
            "method": name, "deg": float(g["deg"].iloc[0]), "n": len(g),
            "mean_pct": round(mean, 3), "ci95_pct": round(half, 3),
            "std_pct": round(float(g["test_pct"].std(ddof=1)) if len(g) > 1 else 0.0, 3),
            "min_pct": round(float(g["test_pct"].min()), 3),
            "max_pct": round(float(g["test_pct"].max()), 3),
            "n_success": int((g["test_pct"] > SUCCESS_PCT).sum()),
            "mean_extra_million_won": round(float(g["test_extra_won"].mean()) / 1e6, 1),
            "seeds": " ".join(f"{v:+.2f}" for v in g["test_pct"]),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(FIG_DIR, "summary_table.csv"), index=False)
    print(table.to_string(index=False))
    return table


# ---------------------------------------------------------------------------
# 그림 1: 주 결과
# ---------------------------------------------------------------------------
def fig_main(groups, bl):
    names = ["Random", "Rule", "PPO (no curriculum)", "PPO (curriculum)", "DQN", "Double DQN", "Oracle"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, name in enumerate(names):
        if name in ("Random", "Rule", "Oracle"):
            val = baseline_value(bl, name.lower())
            ax.bar(i, val, color="#bbbbbb" if name != "Oracle" else "#7a9cc6")
            ax.text(i, val, f"{val:+.2f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=9)
            continue
        g = groups.get(name)
        if g is None or len(g) == 0:
            continue
        mean, half = ci95(g["test_pct"])
        ax.bar(i, mean, yerr=half, capsize=5, color="#e39b54" if "PPO" in name else "#4c9a6a")
        ax.scatter(np.full(len(g), i) + np.linspace(-0.15, 0.15, len(g)), g["test_pct"],
                   color="black", s=12, zorder=3)
        n_ok = int((g["test_pct"] > SUCCESS_PCT).sum())
        ax.text(i + 0.25, mean, f"{mean:+.2f}%\n(n={len(g)}, used battery: {n_ok}/{len(g)})",
                va="center", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(names)), names, rotation=15)
    ax.set_ylabel("Extra revenue vs. no battery (%)")
    ax.set_title("Test year 2025, degradation cost 20 KRW/kWh (bars: mean, error: 95% CI, dots: seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_main.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 그림 2: 학습 곡선
# ---------------------------------------------------------------------------
def load_curve(d, file, col, bin_size=None):
    """한 실험의 곡선. 하루 보상은 잡음이 커서 bin_size 스텝 구간마다 평균을 낸다."""
    c = pd.read_csv(os.path.join(d, file))
    if bin_size:
        c = c.groupby((c["step"] - 1) // bin_size * bin_size + bin_size)[col].mean()
    else:
        c = c.set_index("step")[col]
    return c


def fig_learning(groups):
    """seed마다 얇은 선 하나. DQN은 seed 평균을 굵은 선으로 추가한다.
    PPO는 성공한 seed와 실패한 seed가 섞여 있어서 평균선이 오히려 오해를 부르므로 그리지 않는다."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    panels = [("val_curve.csv", "val_pct", None), ("train_curve.csv", "episode_reward", 20_000)]
    for name, color in [("DQN", "#4c9a6a"), ("PPO (curriculum)", "#e39b54"),
                        ("PPO (no curriculum)", "#b04a4a")]:
        g = groups.get(name)
        if g is None or len(g) == 0:
            continue
        for ax, (file, col, bins) in zip(axes, panels):
            curves = [load_curve(d, file, col, bins) for d in g["dir"]]
            for k, c in enumerate(curves):
                label = f"{name} (each line = 1 seed, n={len(g)})" if k == 0 and name != "DQN" else None
                ax.plot(c.index, c.values, color=color, lw=0.8, alpha=0.5, label=label)
            if name == "DQN":
                mean = pd.concat(curves, axis=1).mean(axis=1)
                ax.plot(mean.index, mean.values, color=color, lw=2.2, label=f"DQN mean (n={len(g)})")
    axes[0].set(title="Validation score during training", xlabel="environment steps",
                ylabel="Extra revenue on validation days (%)")
    axes[1].set(title="Training episode reward (20k-step average)", xlabel="environment steps",
                ylabel="Reward per day (x 100k KRW)")
    for ax in axes:
        ax.axvline(400_000, color="gray", ls="--", lw=0.8)
        ax.axhline(0, color="black", lw=0.6)
        ax.legend(fontsize=7)
    axes[1].text(400_000, axes[1].get_ylim()[0], " PPO curriculum: deg 0 -> 20",
                 fontsize=7, va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_learning_curves.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 그림 3: 하이퍼파라미터
# ---------------------------------------------------------------------------
def fig_hyper(df):
    items = [("lr=1e-4", pick(df, "dqn", lr=1e-4, seeds=SUB_SEEDS)),
             ("lr=5e-4", pick(df, "dqn", lr=5e-4, seeds=SUB_SEEDS)),
             ("lr=1e-3", pick(df, "dqn", lr=1e-3, seeds=SUB_SEEDS)),
             ("Double DQN\nlr=5e-4", pick(df, "ddqn", lr=5e-4, seeds=SUB_SEEDS))]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (label, g) in enumerate(items):
        if len(g) == 0:
            continue
        mean, half = ci95(g["test_pct"])
        ax.bar(i, mean, yerr=half, capsize=5, color="#4c9a6a" if i < 3 else "#2f6b8f")
        ax.scatter(np.full(len(g), i), g["test_pct"], color="black", s=12, zorder=3)
        ax.text(i + 0.2, mean, f"{mean:+.2f}%", va="center", fontsize=8)
    ax.set_xticks(range(len(items)), [l for l, _ in items])
    ax.set_ylabel("Extra revenue vs. no battery (%)")
    ax.set_title(f"DQN variants (test 2025, seeds {SUB_SEEDS}, 95% CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_hyperparams.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 그림 4: 배터리 수명 비용
# ---------------------------------------------------------------------------
def fig_deg(df, bl):
    degs = [0.0, 20.0, 50.0]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, color in [("rule", "#999999"), ("oracle", "#7a9cc6")]:
        ax.plot(degs, [baseline_value(bl, name, d) for d in degs], "o--", color=color, label=name.capitalize())
    means, halves = [], []
    for d in degs:
        g = pick(df, "dqn", deg=d, lr=5e-4, seeds=SUB_SEEDS)
        m, h = ci95(g["test_pct"]) if len(g) else (np.nan, 0)
        means.append(m)
        halves.append(h)
    ax.errorbar(degs, means, yerr=halves, fmt="o-", color="#4c9a6a", capsize=5, label="DQN")
    for d, m in zip(degs, means):
        ax.text(d, m, f"  {m:+.2f}%", fontsize=8, va="bottom")
    ax.axhline(0, color="black", lw=0.6)
    ax.set(xlabel="Battery degradation cost (KRW per kWh discharged)",
           ylabel="Extra revenue vs. no battery (%)",
           title=f"Effect of degradation cost (test 2025, DQN seeds {SUB_SEEDS})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_deg_cost.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 그림 5: 월별
# ---------------------------------------------------------------------------
def daily_cache(name, fn):
    """오라클처럼 오래 걸리는 계산은 한 번만 하고 파일로 저장해 둔다."""
    path = os.path.join("results", f"{name}_daily_deg20.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    r = fn()
    d = pd.DataFrame({"date": r["dates"], "extra_won": r["daily_extra"]})
    d.to_csv(path, index=False)
    return d


def fig_monthly(groups):
    env = load_env(CSV, split="test", degradation_cost=20.0)
    series = {
        "Rule": daily_cache("rule", lambda: evaluate(env, rule_policy)),
        "Oracle": daily_cache("oracle", lambda: evaluate_oracle(env)),
    }
    for name in ["DQN", "PPO (curriculum)"]:
        g = groups.get(name)
        if g is not None and len(g):
            daily = [pd.read_csv(os.path.join(d, "test_daily.csv")) for d in g["dir"]]
            series[name] = pd.DataFrame({"date": daily[0]["date"],
                                         "extra_won": np.mean([x["extra_won"] for x in daily], axis=0)})

    months = range(1, 13)
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / len(series)
    colors = {"Rule": "#999999", "Oracle": "#7a9cc6", "DQN": "#4c9a6a", "PPO (curriculum)": "#e39b54"}
    for k, (name, d) in enumerate(series.items()):
        by_month = d.groupby(pd.to_datetime(d["date"]).dt.month)["extra_won"].sum() / 1e6
        ax.bar(np.array(months) + (k - (len(series) - 1) / 2) * width,
               by_month.reindex(months).values, width, label=name, color=colors.get(name))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(list(months))
    ax.set(xlabel="Month (2025)", ylabel="Extra revenue (million KRW)",
           title="Monthly extra revenue from the battery (DQN/PPO: mean over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_monthly.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 그림 6: 하루 예시
# ---------------------------------------------------------------------------
def fig_example_day(groups, date="2025-04-13"):
    g = groups.get("DQN")
    if g is None or len(g) == 0:
        return
    env = load_env(CSV, split="test", degradation_cost=20.0)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    agent.load(os.path.join(g["dir"].iloc[0], "best_model.pt"))
    day = int(np.where(env.dates == date)[0][0])

    logs = {}
    for name, policy in [("DQN", lambda o, e: agent.greedy_action(o)), ("Rule", rule_policy)]:
        obs, _ = env.reset(options={"day": day})
        acts, socs, extra = [], [], 0.0
        for _ in range(24):
            a = policy(obs, env)
            obs, r, _, _, info = env.step(a)
            # 실제로 배터리가 움직인 경우만 기록 (빈 배터리에서 '방전'은 아무 일도 안 일어남)
            moved = info["charge_in"] > 0 or info["discharge_out"] > 0
            acts.append(a if moved else 2)
            socs.append(info["soc"] / env.capacity * 100)
            extra += r * env.reward_scale
        logs[name] = (acts, socs, extra)

    hours = np.arange(1, 25)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax = axes[0]
    ax.bar(hours, env.gen[day] / 1000, color="#f2c14e", alpha=0.6, label="Solar output (MWh)")
    ax2 = ax.twinx()
    ax2.plot(hours, env.price[day], "k.-", label="SMP (KRW/kWh)")
    ax2.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Solar output (MWh)")
    ax2.set_ylabel("SMP (KRW/kWh)")
    ax.set_title(f"{date}: price and solar output")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    for name, color, style, lw in [("Rule", "#999999", "--", 1.5), ("DQN", "#4c9a6a", "-", 2.2)]:
        acts, socs, extra = logs[name]
        ax.step(hours, socs, where="post", color=color, ls=style, lw=lw,
                label=f"{name} battery level (extra {extra / 1e6:+.2f}M KRW)")
    short = {0: "C100", 1: "C50", 3: "D50", 4: "D100"}     # C = 충전, D = 방전, 숫자 = %
    for h, a in zip(hours, logs["DQN"][0]):
        if a != 2:
            ax.text(h + 0.5, 104, short[a], ha="center", fontsize=7, color="#4c9a6a")
    ax.set(xlabel="Hour", ylabel="Battery level (%)", ylim=(0, 115))
    ax.set_title("Battery level after each hour; DQN actions that moved energy "
                 "(C=charge, D=discharge, % of solar / max power)", fontsize=9)
    ax.legend(fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_example_day.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = load_runs()
    bl = pd.read_csv("results/baselines.csv")
    groups = method_groups(df)

    make_table(groups, bl)
    fig_main(groups, bl)
    fig_learning(groups)
    fig_hyper(df)
    fig_deg(df, bl)
    fig_monthly(groups)
    fig_example_day(groups)
    print(f"[save] {FIG_DIR}/")


if __name__ == "__main__":
    main()
