"""報告圖：分類器每折比較（30 詞，signer 5 折，每折取 3 seed 平均）。只讀 outputs/，不訓練。

每個模型的每折數字用跟原本相同的算法重算：
  GRU、Transformer：巢狀選模（final_compare.nested_deep，outputs/ablation3d）
  RF：outputs/final/rfsvm.csv；SVM：outputs/final/svm_nested.csv（確定性，3 seed 同一結果）
  GRU+Transformer 平均：outputs/final/probs 的機率，各自用巢狀選到的大小，softmax 相加除以 2（同 ensemble_compare.py）
檢查：各模型的平均（3 seed × 5 折）要等於 STATUS「分類器最終比較」的 62.7、70.0、75.8、76.9，
  與 outputs/final/ensemble_paired.csv 的機率平均 80.5（四捨五入到 0.1）；不符就停止、不畫圖。
  nice python scripts/plot_compare.py
輸出：outputs/figures/compare_folds_demo30.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensemble_compare import PR, picks  # noqa: E402
from final_compare import nested_deep  # noqa: E402

VOCAB = "demo30"
ORDER = ["SVM", "RF", "GRU", "Transformer", "GRU+Transformer 平均"]
EXPECT = {"SVM": 62.7, "RF": 70.0, "GRU": 75.8, "Transformer": 76.9}   # STATUS「分類器最終比較」
OUT = ROOT / "outputs/figures/compare_folds_demo30.png"
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def per_fold():
    """回傳 {模型: Series(index=(seed, fold), top1 %)}。"""
    acc = {}
    for name, label in (("GRU", "a2d"), ("Transformer", "a2d_tf")):
        acc[name] = nested_deep(VOCAB, label)[0].set_index(["seed", "fold"]).top1 * 100
    rf = pd.read_csv(ROOT / "outputs/final/rfsvm.csv")
    acc["RF"] = rf[(rf.vocab == VOCAB) & (rf.model == "rf") & (rf.split == "outer")].set_index(["seed", "fold"]).top1 * 100
    sv = pd.read_csv(ROOT / "outputs/final/svm_nested.csv")
    sv = sv[(sv.vocab == VOCAB) & (sv.split == "outer")].set_index("fold").top1 * 100
    acc["SVM"] = pd.concat({s: sv for s in (0, 1, 2)}, names=["seed", "fold"])
    pk = {"GRU": picks(VOCAB, "a2d"), "Transformer": picks(VOCAB, "a2d_tf")}
    npz = {(n, h): np.load(PR / f"{VOCAB}_{'gru' if n == 'GRU' else 'transformer'}_h{h}.npz") for n in pk for h in (128, 256)}
    y = next(iter(npz.values()))["y"]
    ens = {}
    for seed in (0, 1, 2):
        for fold in range(5):
            te = npz[("GRU", 128)][f"te_f{fold}"]
            p = sum(npz[(n, pk[n][(seed, fold)])][f"p_s{seed}_f{fold}"] for n in pk) / 2
            ens[(seed, fold)] = float((p.argmax(1) == y[te]).mean()) * 100
    acc["GRU+Transformer 平均"] = pd.Series(ens).rename_axis(["seed", "fold"])
    return acc


def main():
    acc = per_fold()
    e = pd.read_csv(ROOT / "outputs/final/ensemble_paired.csv")
    expect = dict(EXPECT, **{"GRU+Transformer 平均": float(e[(e.vocab == VOCAB) & (e.kind == "score") & (e.model == "機率平均")].top1.iloc[0])})
    means = {m: acc[m].groupby(level="seed").mean().mean() for m in ORDER}
    bad = {m: (round(means[m], 1), expect[m]) for m in ORDER if round(means[m], 1) != expect[m]}
    print("平均（重算 vs 登記）：" + "、".join(f"{m} {means[m]:.2f} vs {expect[m]}" for m in ORDER))
    if bad:
        sys.exit(f"檢查不通過，停止：{bad}")
    folds = pd.DataFrame({m: acc[m].groupby(level="fold").mean() for m in ORDER})   # 5 折 × 模型，每折 3 seed 平均
    print(folds.round(1).to_string())

    has_cjk = Path(CJK).exists()
    if has_cjk:
        fm.fontManager.addfont(CJK)
        plt.rcParams["font.family"] = "Noto Sans CJK TC"
    labels = ORDER[:-1] + (["GRU+Transformer\n平均"] if has_cjk else ["GRU+Transformer\navg"])
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(ORDER))
    for f, row in folds.iterrows():
        ax.plot(x, row.values, color="#8FB3B0", lw=1, marker="o", ms=4, alpha=0.8, label="每折（3 seed 平均）" if f == 0 else None)
    m = [means[k] for k in ORDER]
    ax.plot(x, m, color="#C8553D", lw=3, marker="s", ms=9, label="平均（3 seed × 5 折）")
    for xi, v in zip(x, m):
        ax.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, -24), ha="center", fontsize=13, color="#C8553D",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_xticks(x, labels)
    ax.set_ylabel("top-1（%）")
    ax.set_ylim(40, 100)
    ax.grid(axis="y", color="#E0E0E0")
    ax.set_title("30 詞分類器比較：signer 5 折（同一組 a2d 特徵、巢狀選模）")
    ax.legend(loc="lower right")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
