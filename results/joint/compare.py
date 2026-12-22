"""Pool the two matched evaluation sets. Each row is one fixed trained actor."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = {
    "feed": "固定控制",
    "ppo": "PPO",
    "sac": "SAC",
    "ppo_lstm": "LSTM-PPO",
    "sac_lstm": "LSTM-SAC",
    "transformer": "Transformer-PPO",
    "symmetric": "PPO · 对称价值网络",
    "direct": "PPO · 直接控制",
    "pd": "PPO · 标准 PD",
    "admittance": "PPO · 导纳外环",
}
SEEDS = ("123", "724")


def episodes(name):
    rows = []
    for seed in SEEDS:
        data = json.loads((ROOT / seed / name / "eval.json").read_text())
        rows.extend(data["episodes"])
    return np.asarray(rows)


def main():
    table = [
        "| 方法 | 原控制 | 牵引补偿 | 补偿后稳定插入 | 触发试探后完成 / 触发试探 | 补偿后多次试探成功 | 配对新增 / 损失 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    ratios = []
    for key, name in NAMES.items():
        base = episodes(key)
        comp = episodes("comp_" + key)
        assert len(base) == len(comp) == 256
        ok = comp[:, 1].astype(bool)
        prev = base[:, 1].astype(bool)
        probe = comp[:, 5] > 0
        ratios.append([100 * prev.mean(), 100 * ok.mean()])
        table.append(
            f"| {name} | {prev.sum()} | {ok.sum()} | {int(comp[:, 0].sum())} | {(ok & probe).sum()} / {probe.sum()} | {(ok & (comp[:, 5] > 1)).sum()} | {(ok & ~prev).sum()} / {(prev & ~ok).sum()} |"
        )
        assert ((comp[:, 1:5].sum(1) == 1) & (base[:, 1:5].sum(1) == 1)).all()
    result = "\n".join(table) + "\n"
    print(result)
    (ROOT / "paired.md").write_text(
        "# 每项 256 回合的带线插拔实验\n\n"
        + result
        + "\n同一行使用相同的策略权重，两个评估种子各有 128 个相同起点及锚点。新增和损失分别计加入补偿后从失败转为成功、从成功转为失败的配对回合。多次试探指至少触发两次卸力。直接控制组的触发仅做记录和阶段提示，不会执行预设卸力。\n"
    )
    fig, ax = plt.subplots(figsize=(10, 6.4))
    fig.subplots_adjust(top=0.805, bottom=0.12, left=0.235, right=0.951)
    font = "Noto Sans CJK JP"
    ink = "#142a40"
    fig.text(
        0.046,
        0.921,
        "网线牵引补偿对插拔成功率的影响",
        size=19,
        fontfamily=font,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.046,
        0.86,
        "完整插拔成功率   /   每组 256 个配对回合   /   训练种子 42",
        size=11,
        fontfamily=font,
        color="#506477",
    )
    for i, (before, after) in enumerate(ratios):
        ax.plot([before, after], [i, i], lw=2.5, color="#c9d6dd", zorder=1)
        for j, (x, col) in enumerate([(before, "#9c5524"), (after, "#007769")]):
            ax.scatter(x, i, s=58, marker="o" if j else "s", color=col, zorder=3)
            sign = 1 if (j == 1) == (after >= before) else -1
            ax.annotate(
                f"{x:.1f}%",
                (x, i),
                xytext=(sign * 8, 0),
                textcoords="offset points",
                ha="left" if sign > 0 else "right",
                va="center",
                fontsize=9,
                color=col,
            )
    ax.set_yticks(range(len(NAMES)), NAMES.values(), fontfamily=font, color=ink)
    ax.set_xticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
    ax.set(xlim=(-9, 104), ylim=(len(NAMES) - 0.45, -0.55))
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.7, color="#e7edf0")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.tick_params(axis="x", labelcolor="#506477")
    fig.text(0.725, 0.866, "■  原控制", fontfamily=font, color="#9c5524")
    fig.text(0.824, 0.866, "●  牵引补偿", fontfamily=font, color="#007769")
    fig.savefig(ROOT / "cycles.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
