"""在 WLASL2000 中「WLASL100 以外」的 1,892 個詞上預訓練 GRU，供之後在 WLASL100 / demo30 微調。

不含任何 WLASL100 的影片，所以預訓練不會看到目標詞。注意：同一位比劃者可能同時出現在預訓練資料
與微調的測試折中（比劃者層級不完全獨立），報告需註明。

輸出 models/pretrain/<name>.pt：state_dict、mu/sd（標準化參數）、PrepConfig、詞表、驗證準確率。

用法：python scripts/pretrain.py --epochs 60
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.augment import augment  # noqa: E402
from aslcv.data import KP_DIR  # noqa: E402
from aslcv.models import TorchModel, topk_acc  # noqa: E402
from aslcv.preprocess import PrepConfig, preprocess  # noqa: E402

CFG = PrepConfig(use_pose=False, hand_local=True)  # 與改進實驗中全 100 詞最佳的 A_local_aug 相同


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k-aug", type=int, default=5)
    ap.add_argument("--min-per-gloss", type=int, default=2, help="影片數少於此的詞不納入")
    ap.add_argument("--name", default="gru_wlasl2000_rest")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    m = pd.read_csv(ROOT / "data/meta/wlasl2000_hf.csv", dtype={"video_id": str})
    m = m[~m.in_wlasl100 & m.video_id.map(lambda v: (KP_DIR / f"{v}.npz").exists())]
    cnt = m.gloss.value_counts()
    m = m[m.gloss.isin(cnt[cnt >= a.min_per_gloss].index)].reset_index(drop=True)
    glosses = sorted(m.gloss.unique())
    vocab = {g: i for i, g in enumerate(glosses)}
    y = m.gloss.map(vocab).to_numpy()
    print(f"pretrain: {len(m)} videos, {len(glosses)} glosses, {m.signer_id.nunique()} signers", flush=True)

    t = time.time()
    rng = np.random.default_rng(a.seed)
    X, Xa = [], []
    for v in m.video_id:
        kp = dict(np.load(KP_DIR / f"{v}.npz"))
        X.append(preprocess(kp, CFG))
        Xa.append(np.stack([preprocess(augment(kp, rng), CFG) for _ in range(a.k_aug)]))
    X, Xa = np.stack(X), np.stack(Xa)
    print(f"features {X.shape} + aug {Xa.shape} in {time.time() - t:.0f}s", flush=True)

    # 每個詞留 1 支當驗證（只用來觀察預訓練是否有學到東西，不用來挑 epoch）
    val = m.groupby("gloss").sample(1, random_state=a.seed).index.to_numpy()
    val = val[cnt[m.gloss.iloc[val]].to_numpy() >= 3]  # 只有 2 支的詞兩支都拿去訓練
    tr = np.setdiff1d(np.arange(len(m)), val)

    t = time.time()
    model = TorchModel(len(glosses), a.seed, epochs=a.epochs, batch=128, lr=2e-3).fit(X[tr], y[tr], Xa[tr])
    s = model.scores(X[val])
    acc1, acc5 = topk_acc(s, y[val], 1), topk_acc(s, y[val], 5)
    print(f"trained in {time.time() - t:.0f}s; val ({len(val)} videos) top1={acc1:.3f} top5={acc5:.3f}", flush=True)

    out = ROOT / f"models/pretrain/{a.name}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.net.state_dict(), mu=model.mu, sd=model.sd, cfg=dataclasses.asdict(CFG),
                    glosses=glosses, val_top1=acc1, val_top5=acc5, n_train=len(tr), epochs=a.epochs), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
