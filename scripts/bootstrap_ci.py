"""最終測試（session B）的信賴區間：以「詞」為單位的 bootstrap，並與 Wilson 區間並列。

bootstrap：30 個詞有放回抽 30 個，重複 10,000 次（seed 0），每次把抽到的詞的所有段落（每詞 5 段）合起來算 top-1 / top-3，
取 2.5% 與 97.5% 分位數。Wilson：把 150 段當成彼此獨立。
Wilson 回答的是「同一個人、同樣這 30 個詞，再錄一次」；詞 bootstrap 回答的是「換一組類似的 30 個詞」。
兩者都**不涵蓋其他比劃者**。
差值：B − A 用詞配對的 bootstrap（每次抽到的詞，A 與 B 同時用這些詞，再相減），回答「A、B 之間是否真的有落差」；
B − 交叉驗證只寫差值：交叉驗證是 WLASL 的其他比劃者，跟 B 沒有共同的抽樣單位可以配對。
部署設定：機率平均；主要結果：伺服器重抽。輸出 outputs/webcam/ci_session_B.csv、ci_diff_B_minus_A.csv
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CV_TOP1 = 0.805  # 交叉驗證 30 詞、機率平均（GRU + Transformer）的 top-1，STATUS.md


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def per_word(session):
    d = pd.read_csv(ROOT / f"outputs/webcam/eval_chuyi_{session}.csv")
    d = d[(d.source == "reextract") & (d.model == "機率平均")]
    return d.groupby("gloss")["rank"].agg(n="size", t1=lambda r: (r == 1).sum(), t3=lambda r: r.between(1, 3).sum())


def main():
    per = per_word("B")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(per), size=(10000, len(per)))
    rows = []
    for k, name in [("t1", "top-1"), ("t3", "top-3")]:
        point = per[k].sum() / per.n.sum()
        boot = per[k].to_numpy()[idx].sum(1) / per.n.to_numpy()[idx].sum(1)
        lo_b, hi_b = np.percentile(boot, [2.5, 97.5]); lo_w, hi_w = wilson(per[k].sum(), per.n.sum())
        rows.append(dict(metric=name, point=point, boot_lo=lo_b, boot_hi=hi_b, wilson_lo=lo_w, wilson_hi=hi_w))
    out = pd.DataFrame(rows); out.round(4).to_csv(ROOT / "outputs/webcam/ci_session_B.csv", index=False)
    for r in out.itertuples():
        print(f"{r.metric}: {r.point:.1%}  詞 bootstrap [{r.boot_lo:.1%}, {r.boot_hi:.1%}]  Wilson [{r.wilson_lo:.1%}, {r.wilson_hi:.1%}]")

    # B − A：用詞配對（同一次抽樣的詞同時用在 A 與 B）
    pa = per_word("A").reindex(per.index)
    assert pa.notna().all().all(), "A 與 B 的詞需一致"
    rows = []
    for k, name in [("t1", "top-1"), ("t3", "top-3")]:
        rate = lambda q: q[k].to_numpy()[idx].sum(1) / q.n.to_numpy()[idx].sum(1)
        diff = rate(per) - rate(pa)
        point = per[k].sum() / per.n.sum() - pa[k].sum() / pa.n.sum()
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(metric=name, A=pa[k].sum() / pa.n.sum(), B=per[k].sum() / per.n.sum(), diff=point, lo=lo, hi=hi,
                         words_B_better=int((per[k] > pa[k]).sum()), words_A_better=int((per[k] < pa[k]).sum())))
    dd = pd.DataFrame(rows); dd.round(4).to_csv(ROOT / "outputs/webcam/ci_diff_B_minus_A.csv", index=False)
    print("\nB − A（詞配對 bootstrap）：")
    for r in dd.itertuples():
        print(f"  {r.metric}: A {r.A:.1%}、B {r.B:.1%}，差 {r.diff * 100:+.1f} 點 [{r.lo * 100:+.1f}, {r.hi * 100:+.1f}]"
              f"（B 較好 {r.words_B_better} 詞、A 較好 {r.words_A_better} 詞、其餘持平）")
    b1 = per.t1.sum() / per.n.sum()
    print(f"\nB − 交叉驗證（top-1）：{b1:.1%} − {CV_TOP1:.1%} = {(b1 - CV_TOP1) * 100:+.1f} 點（不同比劃者，無法配對，只寫差值）")


if __name__ == "__main__":
    main()
