"""GRU + Transformer 機率平均，與兩個單一模型做 5 折配對比較；並列出 30 詞模型 10 個核心詞的逐詞 top-1 / top-3。

讀 save_probs.py 存的機率（outputs/final/probs/）。每個（seed、外層折）用巢狀選模選到的大小（ablation3d 的 inner 分數），
機率平均 = 兩者 softmax 機率相加除以 2，不另外調權重（沒有要選的東西，所以不需要內層驗證）。
5 折配對：每折取 3 seed 平均；雙尾符號檢定（5 折中變好的折數，二項分布 p=0.5）。
輸出 outputs/final/ensemble_paired.csv、core_words.csv。
"""
import os
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTROOT = ROOT / os.environ.get("ASLCV_OUT", "outputs")  # 重跑時設 ASLCV_OUT 另存，不覆蓋原結果
A3, PR = OUTROOT / "ablation3d", OUTROOT / "final/probs"
CORE = ["want", "pizza", "what", "need", "doctor", "mother", "like", "who", "go", "school"]


def picks(vocab, label):
    d = pd.read_csv(A3 / f"{vocab}_{label}.csv")
    inner = d[d.split == "inner"].set_index(["seed", "fold", "hidden"]).top1
    return {k: g.idxmax()[2] for k, g in inner.groupby(level=[0, 1])}


def sign_p(k, n):
    """雙尾符號檢定：n 折中有 k 折變好。"""
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    rows, core_rows = [], []
    for vocab in ["demo30", "all100"]:
        pk = {"GRU": picks(vocab, "a2d"), "Transformer": picks(vocab, "a2d_tf")}
        npz = {(n, h): np.load(PR / f"{vocab}_{'gru' if n == 'GRU' else 'transformer'}_h{h}.npz")
               for n in pk for h in (128, 256)}
        any_npz = next(iter(npz.values()))
        y, glosses = any_npz["y"], list(any_npz["glosses"])
        per = {m: {} for m in ["GRU", "Transformer", "機率平均"]}
        ranks = {m: [] for m in per}
        for seed in [0, 1, 2]:
            for fold in range(5):
                te = any_npz[f"te_f{fold}"]
                p = {n: npz[(n, pk[n][(seed, fold)])][f"p_s{seed}_f{fold}"] for n in pk}
                p["機率平均"] = (p["GRU"] + p["Transformer"]) / 2
                for m, q in p.items():
                    per[m][(seed, fold)] = float((q.argmax(1) == y[te]).mean())
                    r = (np.argsort(-q, 1) == y[te][:, None]).argmax(1) + 1
                    ranks[m].append(pd.DataFrame(dict(gloss=np.array(glosses)[y[te]], rank=r, seed=seed)))
        acc = {m: pd.Series(v) for m, v in per.items()}
        for m in acc:
            s = acc[m].groupby(level=0).mean()
            rows.append(dict(vocab=vocab, kind="score", model=m, top1=round(s.mean() * 100, 1), top1_sd=round(s.std() * 100, 1)))
        for a, b in [("機率平均", "GRU"), ("機率平均", "Transformer"), ("Transformer", "GRU")]:
            f = ((acc[a] - acc[b]) * 100).groupby(level=1).mean()
            k = int((f > 0).sum()); n = int((f != 0).sum())
            kk = max(k, n - k); side = a if f.mean() > 0 else b
            verdict = f"{side} 穩定較好" if kk == 5 else f"{side} 多數折較好" if kk == 4 else "沒有一致的差異"
            rows.append(dict(vocab=vocab, kind="paired", model=f"{a} − {b}", folds5_better=k, folds5_mean=round(f.mean(), 2),
                             sign_test_p=round(sign_p(k, n), 3), verdict=verdict))
        if vocab == "demo30":
            for m in ["GRU", "Transformer", "機率平均"]:
                r = pd.concat(ranks[m])
                for w in CORE:
                    x = r[r.gloss == w]["rank"]
                    core_rows.append(dict(model=m, gloss=w, videos=int(len(x) / 3), top1=round((x == 1).mean() * 100),
                                          top3=round((x <= 3).mean() * 100)))
    out = OUTROOT / "final"
    res = pd.DataFrame(rows); res.to_csv(out / "ensemble_paired.csv", index=False)
    core = pd.DataFrame(core_rows); core.to_csv(out / "core_words.csv", index=False)
    print(res.to_string(index=False))
    print("\n== 30 詞模型，10 個核心詞（top-1 / top-3 %，3 seed × 5 折的全部測試影片）")
    print(core.assign(v=core.top1.astype(str) + " / " + core.top3.astype(str))
          .pivot(index="gloss", columns="model", values="v").reindex(CORE)
          .join(core.drop_duplicates("gloss").set_index("gloss").videos).to_string())


if __name__ == "__main__":
    main()
