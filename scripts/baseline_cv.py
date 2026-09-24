"""基線實驗：{全 100 詞, demo 30 詞} × {Hands, Hands+Pose} × {正規化 開/關} × {RF, SVM, GRU}。

評估方式：signer 分組 5-fold（主要指標），以及官方切分（僅供與文獻對照）。
結果逐列寫入 outputs/baseline_folds.csv（已跑過的組合會跳過），最後彙整成 outputs/baseline_summary.csv。

用法：
  python scripts/baseline_cv.py                        # 全部組合
  python scripts/baseline_cv.py --vocab demo30 --models gru --feats B --norm on   # 單一組合
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, load_dataset, official_split, signer_folds  # noqa: E402
from aslcv.models import make_model, topk_acc  # noqa: E402
from aslcv.preprocess import PrepConfig  # noqa: E402

OUT = ROOT / "outputs"
FOLDS_CSV = OUT / "baseline_folds.csv"
KEYS = ["vocab", "feats", "norm", "model", "eval", "fold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", nargs="+", default=["all100", "demo30"])
    ap.add_argument("--feats", nargs="+", default=["A", "B"])
    ap.add_argument("--norm", nargs="+", default=["on", "off"])
    ap.add_argument("--models", nargs="+", default=["rf", "svm", "gru"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    done = set()
    if FOLDS_CSV.exists():
        done = set(map(tuple, pd.read_csv(FOLDS_CSV, dtype=str)[KEYS].values))

    for vocab, feats, norm in itertools.product(args.vocab, args.feats, args.norm):
        cfg = PrepConfig(use_pose=feats == "B", normalize=norm == "on")
        X, y, meta, glosses = load_dataset(cfg, DEMO30 if vocab == "demo30" else None)
        splits = [("signer5", i, tr, te) for i, (tr, te) in enumerate(signer_folds(y, meta.signer_id.to_numpy(), seed=args.seed))]
        splits.append(("official", 0, *official_split(meta)))
        for model in args.models:
            for ev, fold, tr, te in splits:
                key = (vocab, feats, norm, model, ev, str(fold))
                if key in done:
                    continue
                t = time.time()
                m = make_model(model, len(glosses), args.seed).fit(X[tr], y[tr])
                fit_s = time.time() - t
                s = m.scores(X[te])
                row = dict(zip(KEYS, key), n_train=len(tr), n_test=len(te), fit_s=round(fit_s, 1),
                           top1=topk_acc(s, y[te], 1), top3=topk_acc(s, y[te], 3), top5=topk_acc(s, y[te], 5))
                pd.DataFrame([row]).to_csv(FOLDS_CSV, mode="a", header=not FOLDS_CSV.exists(), index=False)
                print(f"{' '.join(key):40s} top1={row['top1']:.3f} top3={row['top3']:.3f} ({fit_s:.0f}s)", flush=True)

    df = pd.read_csv(FOLDS_CSV)
    summ = (df.groupby(KEYS[:-1]).agg(top1=("top1", "mean"), top1_sd=("top1", "std"), top3=("top3", "mean"),
                                      top5=("top5", "mean"), fit_s=("fit_s", "mean"), n_folds=("fold", "size"))
            .round(3).reset_index())
    summ.to_csv(OUT / "baseline_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
