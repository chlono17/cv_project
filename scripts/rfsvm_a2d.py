"""RF / SVM 用與 GRU、Transformer 相同的特徵（2D + 角度 z=0，FEATURE_SETS["a2d"]）重跑。

signer 5 折（fold seed 0，與其他實驗同一套切分）× 3 個 seed（SVM 與 seed 無關，照樣跑 3 次方便配對），
另跑官方切分。沒有預訓練、沒有資料增強（與基線相同）。超參數沿用基線：RF 500 棵樹；SVM RBF、C=10。
結果：outputs/final/rfsvm.csv（每列一折），外層 split 名稱與 ablation3d 相同（outer / official）。
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTROOT = ROOT / os.environ.get("ASLCV_OUT", "outputs")  # 重跑時設 ASLCV_OUT 另存，不覆蓋原結果
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, load_dataset, official_split, signer_folds  # noqa: E402
from aslcv.models import SkModel, topk_acc  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402

OUT = OUTROOT / "final/rfsvm.csv"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set(map(tuple, pd.read_csv(OUT, dtype=str)[["vocab", "model", "seed", "fold", "split"]].values)) if OUT.exists() else set()
    for vocab in ["demo30", "all100"]:
        X, y, meta, glosses = load_dataset(FEATURE_SETS["a2d"], DEMO30 if vocab == "demo30" else None)
        splits = [(f, tr, te, "outer") for f, (tr, te) in enumerate(signer_folds(y, meta.signer_id.to_numpy(), seed=0))]
        splits.append((0, *official_split(meta), "official"))
        for model in ["rf", "svm"]:
            for seed in [0, 1, 2]:
                for fold, tr, te, split in splits:
                    key = (vocab, model, str(seed), str(fold), split)
                    if key in done:
                        continue
                    t = time.time()
                    s = SkModel(model, len(glosses), seed).fit(X[tr], y[tr]).scores(X[te])
                    row = dict(zip(["vocab", "model", "seed", "fold", "split"], key), fit_s=round(time.time() - t, 1),
                               top1=topk_acc(s, y[te], 1), top3=topk_acc(s, y[te], 3))
                    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                    print(f"{key} top1={row['top1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
