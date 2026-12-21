"""報告圖：X10 學習曲線（只讀 outputs/learning_curve/，不訓練）。

x = 每個外層折的訓練影片比例 25/50/75/100%，y = top-1；GRU 256、Transformer 128 各一條（3 seed × 5 折平均），
色帶 = 5 折的範圍（每折先取 3 seed 平均，畫最低到最高）。demo30（主要）與 all100 各一個面板。
檢查：每個詞彙、每個模型的 100% 平均要等於 summary.txt 印的值（四捨五入到 0.1），不符就停止、不畫圖。
  nice python scripts/plot_learning_curve.py
輸出：outputs/figures/learning_curve.png
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "outputs/learning_curve"
OUT = ROOT / "outputs/figures/learning_curve.png"
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MODELS = [("GRU", "GRU 256", "#8FB3B0"), ("Transformer", "Transformer 128", "#C8553D")]


def summary_values():
    """summary.txt 每個詞彙區塊裡「模型 100% … top-1 xx.x」的值。"""
    vals, vocab = {}, None
    for line in (LC / "summary.txt").read_text().splitlines():
        m = re.match(r"== (demo30|all100)：", line)
        if m:
            vocab = m.group(1)
        m = re.match(r"\s+(GRU|Transformer)\s+100%.*top-1\s+([\d.]+)", line)
        if m and vocab:
            vals[(vocab, m.group(1))] = float(m.group(2))
    return vals


def main():
    d = pd.read_csv(LC / "runs.csv")
    d["top1"] *= 100
    expect = summary_values()
    rows, bad = {}, {}
    for (vocab, model), g in d[d.model.isin([m for m, _, _ in MODELS])].groupby(["vocab", "model"]):
        fold = g.groupby(["frac", "fold"]).top1.mean().unstack()           # 比例 × 折（3 seed 平均）
        mean = g.groupby(["frac", "seed"]).top1.mean().groupby(level=0).mean()  # 每個 seed 先平均 5 折，再平均 seed
        rows[(vocab, model)] = (mean, fold.min(axis=1), fold.max(axis=1))
        got = round(mean.loc[1.0], 1)
        if got != expect.get((vocab, model)):
            bad[(vocab, model)] = (got, expect.get((vocab, model)))
        print(f"{vocab} {model} 100%：重算 {mean.loc[1.0]:.2f} vs summary.txt {expect.get((vocab, model))}")
    if bad:
        sys.exit(f"檢查不通過，停止：{bad}")

    if not Path(CJK).exists():
        sys.exit("沒有中文字型，請改用英文標籤")
    fm.fontManager.addfont(CJK)
    plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 14})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, (vocab, title) in zip(axes, [("demo30", "30 詞（主要）"), ("all100", "100 詞")]):
        for model, label, c in MODELS:
            mean, lo, hi = rows[(vocab, model)]
            x = mean.index * 100
            ax.fill_between(x, lo.values, hi.values, color=c, alpha=0.2, lw=0)
            ax.plot(x, mean.values, color=c, lw=2.5, marker="o", label=f"{label}（平均）")
            ax.annotate(f"{mean.iloc[-1]:.1f}", (x[-1], mean.iloc[-1]), textcoords="offset points",
                        xytext=(8, -4 if model == "GRU" else 6), fontsize=12, color=c)
        ax.set_xticks([25, 50, 75, 100], ["25%", "50%", "75%", "100%"])
        ax.set_xlim(20, 108)
        ax.set_xlabel("每個外層折使用的訓練影片比例")
        ax.set_title(title)
        ax.grid(color="#E0E0E0")
    axes[0].set_ylabel("top-1（%）")
    axes[0].legend(loc="lower right")
    fig.suptitle("學習曲線：signer 5 折 × 3 seed；色帶 = 5 折範圍（每折取 3 seed 平均）")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
