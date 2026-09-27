"""最終測試（session B）的信賴區間：以「詞」為單位的 bootstrap，並與 Wilson 區間並列。

bootstrap：30 個詞有放回抽 30 個，重複 10,000 次（seed 0），每次把抽到的詞的所有段落（每詞 5 段）合起來算 top-1 / top-3，
取 2.5% 與 97.5% 分位數。Wilson：把 150 段當成彼此獨立。
兩者都只反映「這一位錄製者、這 30 個詞」的抽樣誤差，**都不涵蓋其他比劃者**。
部署設定：機率平均；主要結果：伺服器重抽。輸出 outputs/webcam/ci_session_B.csv
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    d = pd.read_csv(ROOT / "outputs/webcam/eval_chuyi_B.csv")
    d = d[(d.source == "reextract") & (d.model == "機率平均")]
    per = d.groupby("gloss")["rank"].agg(n="size", t1=lambda r: (r == 1).sum(), t3=lambda r: r.between(1, 3).sum())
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


if __name__ == "__main__":
    main()
