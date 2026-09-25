"""逐詞分析：每個詞的 top-1 / top-3、最常被搞混的詞對。讀 improve_cv.py 存下的 outputs/improve/preds/<variant>.csv。

輸出 outputs/improve/analysis/<variant>_<vocab>_per_gloss.csv 與 _confusions.csv，並印出摘要。

用法：python scripts/analyze_preds.py --variant A_local_aug_pt_strict
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO_CORE  # noqa: E402

PREDS = ROOT / "outputs/improve/preds"
OUT = ROOT / "outputs/improve/analysis"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--top", type=int, default=12, help="印出幾個最難的詞、幾組最常搞混的詞對")
    a = ap.parse_args()

    df = pd.read_csv(PREDS / f"{a.variant}.csv", dtype={"video_id": str})
    df["top1"] = df["rank"] == 1
    df["top3"] = df["rank"] <= 3
    df["pred"] = df.top5.str.split("|").str[0]
    OUT.mkdir(parents=True, exist_ok=True)

    for vocab, d in df.groupby("vocab"):
        n_seeds = d.seed.nunique()
        g = d.groupby("gloss").agg(videos=("video_id", "nunique"), signers=("signer_id", "nunique"),
                                   top1=("top1", "mean"), top3=("top3", "mean"))
        if vocab == "demo30":
            g["role"] = ["core" if x in DEMO_CORE else "distractor" for x in g.index]
        g = g.sort_values(["top1", "top3"])
        g.round(3).to_csv(OUT / f"{a.variant}_{vocab}_per_gloss.csv")

        wrong = d[~d.top1]
        conf = (wrong.groupby(["gloss", "pred"]).size() / n_seeds).rename("times_per_seed").reset_index()
        conf["share_of_gloss"] = conf.times_per_seed / conf.gloss.map(g.videos)
        conf = conf.sort_values("times_per_seed", ascending=False)
        conf.round(3).to_csv(OUT / f"{a.variant}_{vocab}_confusions.csv", index=False)

        print(f"\n===== {vocab}: {len(g)} glosses, {d.video_id.nunique()} videos, {n_seeds} seeds; "
              f"top1={d.top1.mean():.3f} top3={d.top3.mean():.3f}")
        if vocab == "demo30":
            print("-- core vs distractor（各詞準確率的平均）:")
            print(g.groupby("role")[["top1", "top3"]].mean().round(3).to_string())
        print(f"-- hardest {a.top} glosses (top1 ascending):")
        print(g.head(a.top).round(2).to_string())
        print(f"-- easiest 5 glosses:")
        print(g.tail(5).round(2).to_string())
        print(f"-- most frequent confusions (true -> predicted, per seed):")
        print(conf.head(a.top).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
