"""分類器最終比較：同一組特徵（a2d）、同一套巢狀流程、同一套 signer 5 折。

模型：GRU（預訓練）、GRU（不預訓練）、Transformer（預訓練，Roh et al. 2024 架構）、RF、SVM（內層選 C、gamma）。
- 深度模型：每個（seed、外層折）依內層驗證在 128 / 256 中選大小，報告外層測試分數。
- RF：沒有要選的超參數（沿用基線）；SVM：確定性，3 個 seed 用同一個結果。
- 官方切分：深度模型的大小取「signer CV 內層驗證平均」較高者。
配對比較：先看 15 組（5 折 × 3 seed，seed 彼此不獨立），再看 5 個獨立折（每折取 3 seed 平均）。
措辭（2026-09-27 改）：5/5 折同向 =「穩定較好」、4/5 =「多數折較好」、其餘 =「沒有一致的差異」；都附平均差與幾折較好。
輸出 outputs/final/compare_table.csv、compare_paired.csv，並印出摘要。
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTROOT = ROOT / os.environ.get("ASLCV_OUT", "outputs")  # 重跑時設 ASLCV_OUT 另存，不覆蓋原結果
A3 = OUTROOT / "ablation3d"
MODELS = {"GRU": "a2d", "GRU 不預訓練": "a2d_nopt", "Transformer": "a2d_tf"}
PAIRS = [("Transformer", "GRU"), ("GRU", "GRU 不預訓練"), ("GRU 不預訓練", "RF"), ("GRU", "RF"), ("RF", "SVM")]


def nested_deep(vocab, label):
    d = pd.read_csv(A3 / f"{vocab}_{label}.csv")
    inner = d[d.split == "inner"].set_index(["seed", "fold", "hidden"]).top1
    outer = d[d.split == "outer"].set_index(["seed", "fold", "hidden"])
    rows = []
    for (seed, fold), g in inner.groupby(level=[0, 1]):
        h = g.idxmax()[2]
        rows.append(dict(seed=seed, fold=fold, pick=h, top1=outer.loc[(seed, fold, h), "top1"],
                         top3=outer.loc[(seed, fold, h), "top3"], fit_s=outer.loc[(seed, fold, h), "fit_s"]))
    best_h = d[d.split == "inner"].groupby("hidden").top1.mean().idxmax()
    off = d[(d.split == "official") & (d.hidden == best_h)]
    return pd.DataFrame(rows), off, best_h


def main():
    rows, per_fold, official = [], {}, {}
    for vocab in ["demo30", "all100"]:
        for name, label in MODELS.items():
            r, off, h = nested_deep(vocab, label)
            per_fold[(vocab, name)] = r.set_index(["seed", "fold"]).top1
            official[(vocab, name)] = (off.top1.mean() * 100, off.top1.std() * 100, h)
            rows.append(dict(vocab=vocab, model=name, top1=r.groupby("seed").top1.mean().mean() * 100,
                             top1_sd=r.groupby("seed").top1.mean().std() * 100, top3=r.top3.mean() * 100,
                             fit_s_per_fold=r.fit_s.mean(), picks=r.pick.value_counts().to_dict()))
        rf = pd.read_csv(OUTROOT / "final/rfsvm.csv")
        rf = rf[(rf.vocab == vocab) & (rf.model == "rf")]
        o = rf[rf.split == "outer"]
        per_fold[(vocab, "RF")] = o.set_index(["seed", "fold"]).top1
        official[(vocab, "RF")] = (rf[rf.split == "official"].top1.mean() * 100, rf[rf.split == "official"].top1.std() * 100, "-")
        rows.append(dict(vocab=vocab, model="RF", top1=o.groupby("seed").top1.mean().mean() * 100,
                         top1_sd=o.groupby("seed").top1.mean().std() * 100, top3=o.top3.mean() * 100,
                         fit_s_per_fold=o.fit_s.mean(), picks="-"))
        sv = pd.read_csv(OUTROOT / "final/svm_nested.csv")
        sv = sv[sv.vocab == vocab]
        o = sv[sv.split == "outer"]
        per_fold[(vocab, "SVM")] = pd.concat({s: o.set_index("fold").top1 for s in [0, 1, 2]}, names=["seed", "fold"])
        official[(vocab, "SVM")] = (sv[sv.split == "official"].top1.mean() * 100, 0.0, "-")
        rows.append(dict(vocab=vocab, model="SVM", top1=o.top1.mean() * 100, top1_sd=0.0, top3=o.top3.mean() * 100,
                         fit_s_per_fold=np.nan, picks=o.apply(lambda r: f"C={r.C},g×{r.gamma_x}", axis=1).value_counts().to_dict()))
    tab = pd.DataFrame(rows)
    tab["official_top1"] = [official[(v, m)][0] for v, m in zip(tab.vocab, tab.model)]
    tab["official_sd"] = [official[(v, m)][1] for v, m in zip(tab.vocab, tab.model)]
    tab["official_size"] = [official[(v, m)][2] for v, m in zip(tab.vocab, tab.model)]
    out = OUTROOT / "final"; tab.round(2).to_csv(out / "compare_table.csv", index=False)
    print(tab.round(1).to_string(index=False))

    prs = []
    for vocab in ["demo30", "all100"]:
        for a, b in PAIRS:
            d = (per_fold[(vocab, a)] - per_fold[(vocab, b)].reindex(per_fold[(vocab, a)].index)).dropna() * 100
            f = d.groupby(level="fold").mean()
            k = max((f > 0).sum(), (f < 0).sum()); side = a if f.mean() > 0 else b
            verdict = f"{side} 穩定較好" if k == 5 else f"{side} 多數折較好" if k == 4 else "沒有一致的差異"
            prs.append(dict(vocab=vocab, comparison=f"{a} − {b}", pairs15_better=int((d > 0).sum()), pairs15_worse=int((d < 0).sum()),
                            mean_diff=round(d.mean(), 2), sd_diff=round(d.std(), 2), folds5_better=int((f > 0).sum()),
                            folds5_mean=round(f.mean(), 2), verdict=verdict))
    pr = pd.DataFrame(prs); pr.to_csv(out / "compare_paired.csv", index=False)
    print(); print(pr.to_string(index=False))


if __name__ == "__main__":
    main()
