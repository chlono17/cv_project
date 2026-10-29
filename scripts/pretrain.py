"""在 WLASL2000 中「WLASL100 以外」的 1,892 個詞上預訓練 GRU，供之後在 WLASL100 / demo30 微調。

不含任何 WLASL100 的影片，所以預訓練不會看到目標詞。但同一位比劃者可能同時出現在預訓練資料
與微調的測試折中（實測 99~100% 的測試影片都是這種情況），所以另有 --strict 模式：
對每個詞彙 × 每一折，排除該折測試比劃者後各預訓練一次，微調時對應使用，比劃者才真正獨立。

輸出 models/pretrain/<name>.pt（--strict 時為 models/pretrain/strict/<vocab>_fold<k>.pt）：
state_dict、mu/sd（標準化參數）、PrepConfig、詞表、驗證準確率。

用法：
  python scripts/pretrain.py --epochs 60            # 一般版（全部比劃者）
  python scripts/pretrain.py --epochs 60 --strict   # 比劃者獨立版，共 10 個檔
  python scripts/pretrain.py --epochs 150 --hidden 256 --strict --tag h256e150   # 調整模型大小與訓練長度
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
from aslcv.data import DEMO30, KP_DIR, load_dataset, signer_folds  # noqa: E402
from aslcv.models import TorchModel, topk_acc  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, PrepConfig, preprocess  # noqa: E402

CFG = FEATURE_SETS["2d"]  # 預設與改進實驗中全 100 詞最佳的 A_local_aug 相同；--feat 可換成 3D 消融的組合


def build_features(m, k_aug, seed):
    rng = np.random.default_rng(seed)
    X, Xa = [], []
    for v in m.video_id:
        kp = dict(np.load(KP_DIR / f"{v}.npz"))
        X.append(preprocess(kp, CFG))
        Xa.append(np.stack([preprocess(augment(kp, rng), CFG) for _ in range(k_aug)]))
    return np.stack(X), np.stack(Xa)


def fit_and_save(X, Xa, m, idx, out, a):
    """用 m.iloc[idx] 這些影片預訓練並存檔；影片數不足 min_per_gloss 的詞不納入。"""
    sub = m.iloc[idx]
    cnt = sub.gloss.value_counts()
    idx = idx[sub.gloss.isin(cnt[cnt >= a.min_per_gloss].index).to_numpy()]
    sub = m.iloc[idx].reset_index(drop=True)
    glosses = sorted(sub.gloss.unique())
    y = sub.gloss.map({g: i for i, g in enumerate(glosses)}).to_numpy()

    # 每個詞留 1 支當驗證（只用來觀察預訓練是否有學到東西，不用來挑 epoch）；只有 2 支的詞兩支都拿去訓練
    val = sub.groupby("gloss").sample(1, random_state=a.seed).index.to_numpy()
    val = val[sub.gloss.map(cnt).iloc[val].to_numpy() >= 3]
    tr = np.setdiff1d(np.arange(len(sub)), val)

    t = time.time()
    model = TorchModel(len(glosses), a.seed, epochs=a.epochs, batch=128, lr=a.lr,
                       hidden=a.hidden, layers=a.layers, net=a.net).fit(
        X[idx][tr], y[tr], Xa[idx][tr])
    s = model.scores(X[idx][val])
    acc1, acc5 = topk_acc(s, y[val], 1), topk_acc(s, y[val], 5)
    print(f"{out.name}: {len(idx)} videos, {len(glosses)} glosses, {sub.signer_id.nunique()} signers; "
          f"trained in {time.time() - t:.0f}s; val top1={acc1:.3f} top5={acc5:.3f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.net.state_dict(), mu=model.mu, sd=model.sd, cfg=dataclasses.asdict(CFG),
                    arch=dict(net=a.net, hidden=model.hidden, layers=model.layers), glosses=glosses, val_top1=acc1, val_top5=acc5,
                    n_train=len(tr), epochs=a.epochs), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k-aug", type=int, default=5)
    ap.add_argument("--min-per-gloss", type=int, default=2, help="影片數少於此的詞不納入")
    ap.add_argument("--name", default="gru_wlasl2000_rest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strict", action="store_true", help="每個詞彙 × 每一折排除測試比劃者，各預訓練一次")
    ap.add_argument("--hidden", type=int, default=128, help="GRU 每個方向的維度")
    ap.add_argument("--layers", type=int, default=None, help="預設 GRU / LSTM 2 層、CNN 3 層、Transformer 4 層")
    ap.add_argument("--net", default="gru", choices=["gru", "transformer", "lstm", "cnn"])
    ap.add_argument("--out-dir", default="models/pretrain", help="輸出資料夾（相對 repo 根目錄）；新模型的比較另存，不寫進 models/pretrain")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--feat", default="2d", choices=list(FEATURE_SETS), help="特徵組合（見 preprocess.FEATURE_SETS）")
    ap.add_argument("--tag", default="", help="--strict 時的輸出資料夾名稱：models/pretrain/strict_<tag>/")
    a = ap.parse_args()
    global CFG
    CFG = FEATURE_SETS[a.feat]

    m = pd.read_csv(ROOT / "data/meta/wlasl2000_hf.csv", dtype={"video_id": str})
    m = m[~m.in_wlasl100 & m.video_id.map(lambda v: (KP_DIR / f"{v}.npz").exists())].reset_index(drop=True)
    t = time.time()
    X, Xa = build_features(m, a.k_aug, a.seed)
    print(f"pretrain pool: {len(m)} videos, {m.gloss.nunique()} glosses, {m.signer_id.nunique()} signers; "
          f"features {X.shape} + aug {Xa.shape} in {time.time() - t:.0f}s", flush=True)

    if not a.strict:
        fit_and_save(X, Xa, m, np.arange(len(m)), ROOT / a.out_dir / f"{a.name}.pt", a)
        return
    for vocab in ["all100", "demo30"]:
        # 與 improve_cv.py 完全相同的切分（同一個 load_dataset 與 fold seed 0）
        _, y100, meta100, _ = load_dataset(CFG, DEMO30 if vocab == "demo30" else None)
        for fold, (_, te) in enumerate(signer_folds(y100, meta100.signer_id.to_numpy(), seed=0)):
            test_signers = set(meta100.signer_id.iloc[te])
            idx = np.flatnonzero(~m.signer_id.isin(test_signers).to_numpy())
            sub = f"strict_{a.tag}" if a.tag else "strict"
            fit_and_save(X, Xa, m, idx, ROOT / a.out_dir / f"{sub}/{vocab}_fold{fold}.pt", a)


if __name__ == "__main__":
    main()
