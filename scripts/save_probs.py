"""重跑外層測試（a2d；GRU 與 Transformer；兩種大小；3 seed × 5 折）並存下每支測試影片的 softmax 機率。

ablation3d.py 只存了第一名；逐詞 top-3 與「GRU + Transformer 機率平均」需要完整機率。
訓練設定與 ablation3d.py 完全相同（同一個預訓練檔、seed、增強），所以第一名應與原結果一致（程式會核對）。
輸出 outputs/final/probs/<vocab>_<net>_h<size>.npz：probs (seed, fold) → (n_test, C)、test 索引、詞表。
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTROOT = ROOT / os.environ.get("ASLCV_OUT", "outputs")  # 重跑時設 ASLCV_OUT 另存，不覆蓋原結果
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ablation3d import FINETUNE, strict_ckpt  # noqa: E402
from aslcv.data import DEMO30, load_augmented, load_dataset, signer_folds  # noqa: E402
from aslcv.models import TorchModel  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True, choices=["demo30", "all100"])
    ap.add_argument("--net", required=True, choices=["gru", "transformer"])
    ap.add_argument("--hidden", type=int, required=True)
    a = ap.parse_args()
    cfg = FEATURE_SETS["a2d"]
    X, y, meta, glosses = load_dataset(cfg, DEMO30 if a.vocab == "demo30" else None)
    Xa = load_augmented(meta, cfg, k=10)
    folds = signer_folds(y, meta.signer_id.to_numpy(), seed=0)
    kw = dict(FINETUNE, lr=5e-4) if a.net == "transformer" else FINETUNE
    label = "a2d" if a.net == "gru" else "a2d_tf"
    ref = pd.read_csv(OUTROOT / f"ablation3d/{a.vocab}_{label}.csv")
    ref = ref[(ref.split == "outer") & (ref.hidden == a.hidden)].set_index(["seed", "fold"]).top1
    out = {}
    for seed in [0, 1, 2]:
        for fold, (tr, te) in enumerate(folds):
            m = TorchModel(len(glosses), seed, init=str(strict_ckpt("a2d", a.hidden, a.vocab, fold, a.net)), **kw)
            p = softmax(m.fit(X[tr], y[tr], Xa[tr]).scores(X[te]))
            top1 = float((p.argmax(1) == y[te]).mean())
            flag = "" if abs(top1 - ref.loc[(seed, fold)]) < 1e-9 else f"  ≠ 原結果 {ref.loc[(seed, fold)]:.4f}"
            print(f"{a.vocab} {a.net} h{a.hidden} seed{seed} fold{fold}: top1={top1:.4f}{flag}", flush=True)
            out[f"p_s{seed}_f{fold}"] = p.astype(np.float32); out[f"te_f{fold}"] = te
    d = OUTROOT / "final/probs"; d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{a.vocab}_{a.net}_h{a.hidden}.npz", y=y, glosses=np.array(glosses),
                        video_id=meta.video_id.to_numpy(), **out)


if __name__ == "__main__":
    main()
