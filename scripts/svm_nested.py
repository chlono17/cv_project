"""SVM（RBF）用內層驗證選 C 與 gamma，特徵 a2d，輸入先 StandardScaler 標準化（在訓練資料上 fit）。

外層：signer 5 折（fold seed 0）與官方切分；內層：外層訓練資料再依比劃者切 4 折取第 1 折當驗證。
格點：C ∈ {0.1, 1, 10, 100}；gamma ∈ {0.1, 1, 10} × (1 / 特徵數)（標準化後 sklearn 的 'scale' 等於 1 / 特徵數）。
SVM 是確定性的，不需要多個 seed。結果：outputs/final/svm_nested.csv
"""
import os
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUTROOT = ROOT / os.environ.get("ASLCV_OUT", "outputs")  # 重跑時設 ASLCV_OUT 另存，不覆蓋原結果
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, load_dataset, official_split, signer_folds  # noqa: E402
from aslcv.models import topk_acc  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402

CS, GS = [0.1, 1, 10, 100], [0.1, 1, 10]


def fit_score(Xtr, ytr, Xte, yte, C, g):
    m = make_pipeline(StandardScaler(), SVC(C=C, gamma=g)).fit(Xtr, ytr)
    s = np.full((len(Xte), int(max(ytr.max(), yte.max())) + 1), -np.inf)
    s[:, m.classes_] = m.decision_function(Xte)
    return topk_acc(s, yte, 1), topk_acc(s, yte, 3)


def main():
    rows = []
    for vocab in ["demo30", "all100"]:
        X, y, meta, _ = load_dataset(FEATURE_SETS["a2d"], DEMO30 if vocab == "demo30" else None)
        X = X.reshape(len(X), -1); signers = meta.signer_id.to_numpy()
        base = 1.0 / X.shape[1]
        splits = [(f, tr, te, "outer") for f, (tr, te) in enumerate(signer_folds(y, signers, seed=0))]
        splits.append((0, *official_split(meta), "official"))
        for fold, tr, te, split in splits:
            itr, iva = signer_folds(y[tr], signers[tr], n_splits=4, seed=0)[0]
            grid = {(C, g): fit_score(X[tr][itr], y[tr][itr], X[tr][iva], y[tr][iva], C, g * base)[0]
                    for C, g in itertools.product(CS, GS)}
            C, g = max(grid, key=grid.get)
            t1, t3 = fit_score(X[tr], y[tr], X[te], y[te], C, g * base)
            rows.append(dict(vocab=vocab, split=split, fold=fold, C=C, gamma_x=g, inner_top1=grid[(C, g)], top1=t1, top3=t3))
            print(rows[-1], flush=True)
    out = OUTROOT / "final/svm_nested.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
