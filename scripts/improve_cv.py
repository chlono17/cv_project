"""改進實驗（GRU、正規化開）：手形特徵、資料增強、Pose 點組合，各跑多個 seed。

切分固定用 signer 分組 5-fold（fold seed 0，與 baseline_cv.py 相同），只改變模型 seed。
每個設定寫到 outputs/improve/<variant>.csv，可平行跑多個設定；已跑過的 (vocab, seed, fold) 會跳過。

用法：
  python scripts/improve_cv.py --variant A_local_aug
  python scripts/improve_cv.py --summary            # 彙整全部設定
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, load_augmented, load_dataset, signer_folds  # noqa: E402
from aslcv.models import TorchModel, topk_acc  # noqa: E402
from aslcv.preprocess import PrepConfig  # noqa: E402

OUT = ROOT / "outputs/improve"
PT = str(ROOT / "models/pretrain/gru_wlasl2000_rest.pt")
# 比劃者獨立版：每個詞彙 × 每一折一個預訓練檔（scripts/pretrain.py --strict），{vocab}、{fold} 執行時代入
PT_STRICT = str(ROOT / "models/pretrain/strict/{vocab}_fold{fold}.pt")


def _strict(tag):  # pretrain.py --strict --tag <tag> 的輸出
    return str(ROOT / f"models/pretrain/strict_{tag}/{{vocab}}_fold{{fold}}.pt")
VARIANTS = {  # name: (PrepConfig, 是否增強[, TorchModel 額外參數])
    "A":                (PrepConfig(use_pose=False), False),
    "A_local":          (PrepConfig(use_pose=False, hand_local=True), False),
    "A_aug":            (PrepConfig(use_pose=False), True),
    "A_local_aug":      (PrepConfig(use_pose=False, hand_local=True), True),
    "Barms":            (PrepConfig(pose_set="arms6"), False),
    "Barms_local_aug":  (PrepConfig(pose_set="arms6", hand_local=True), True),
    "Bupper_local_aug": (PrepConfig(pose_set="upper9", hand_local=True), True),
    # WLASL2000 預訓練後微調（需先跑 scripts/pretrain.py；PrepConfig 必須與預訓練相同）
    "A_local_aug_pt":      (PrepConfig(use_pose=False, hand_local=True), True, dict(init=PT, enc_lr_mult=0.3, epochs=100)),
    "A_local_aug_pt_full": (PrepConfig(use_pose=False, hand_local=True), True, dict(init=PT, enc_lr_mult=1.0, epochs=100)),
    "A_local_aug_pt_strict": (PrepConfig(use_pose=False, hand_local=True), True, dict(init=PT_STRICT, enc_lr_mult=0.3, epochs=100)),
    # 預訓練調參（皆為比劃者獨立版）：h = GRU 維度，e = 預訓練 epoch
    "A_local_aug_pt_strict_h128e150": (PrepConfig(use_pose=False, hand_local=True), True, dict(init=_strict("h128e150"), enc_lr_mult=0.3, epochs=100)),
    "A_local_aug_pt_strict_h256e60":  (PrepConfig(use_pose=False, hand_local=True), True, dict(init=_strict("h256e60"), enc_lr_mult=0.3, epochs=100)),
    "A_local_aug_pt_strict_h256e150": (PrepConfig(use_pose=False, hand_local=True), True, dict(init=_strict("h256e150"), enc_lr_mult=0.3, epochs=100)),
}


def _softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def save_preds(variant, vocab, seed, fold, meta_te, y_te, scores, glosses):
    """逐支影片的預測寫到 outputs/improve/preds/<variant>.csv：正確答案的名次、前 5 名與其機率。"""
    order = np.argsort(-scores, 1)
    names = np.array(glosses)
    df = pd.DataFrame(dict(vocab=vocab, seed=seed, fold=fold, video_id=meta_te.video_id.to_numpy(),
                           signer_id=meta_te.signer_id.to_numpy(), gloss=names[y_te],
                           rank=(order == y_te[:, None]).argmax(1) + 1,
                           top5=["|".join(names[o[:5]]) for o in order],
                           # 前 5 名的 softmax 機率（模型有多確定），供 LLM 組句實驗用
                           top5_p=["|".join(f"{v:.3f}" for v in row[o[:5]]) for row, o in zip(_softmax(scores), order)]))
    path = OUT / "preds" / f"{variant}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def run(variant, vocabs, seeds, k_aug):
    cfg, use_aug, *extra = VARIANTS[variant]
    kw = extra[0] if extra else {}
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / f"{variant}.csv"
    done = set()
    if csv.exists():
        done = set(map(tuple, pd.read_csv(csv, dtype=str)[["vocab", "seed", "fold"]].values))
    for vocab in vocabs:
        X, y, meta, glosses = load_dataset(cfg, DEMO30 if vocab == "demo30" else None)
        Xa = load_augmented(meta, cfg, k=k_aug) if use_aug else None
        folds = signer_folds(y, meta.signer_id.to_numpy(), seed=0)
        for seed in seeds:
            for fold, (tr, te) in enumerate(folds):
                if (vocab, str(seed), str(fold)) in done:
                    continue
                t = time.time()
                kw_f = {**kw, "init": kw["init"].format(vocab=vocab, fold=fold)} if "init" in kw else kw
                m = TorchModel(len(glosses), seed, **kw_f).fit(X[tr], y[tr], None if Xa is None else Xa[tr])
                s = m.scores(X[te])
                save_preds(variant, vocab, seed, fold, meta.iloc[te], y[te], s, glosses)
                row = dict(variant=variant, vocab=vocab, seed=seed, fold=fold, fit_s=round(time.time() - t, 1),
                           top1=topk_acc(s, y[te], 1), top3=topk_acc(s, y[te], 3), top5=topk_acc(s, y[te], 5))
                pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
                print(f"{variant} {vocab} seed{seed} fold{fold} top1={row['top1']:.3f} top3={row['top3']:.3f}", flush=True)


def summary():
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv")) if f.name != "summary.csv"])
    per_seed = df.groupby(["vocab", "variant", "seed"])[["top1", "top3"]].mean().reset_index()
    s = per_seed.groupby(["vocab", "variant"]).agg(
        top1=("top1", "mean"), top1_seed_sd=("top1", "std"), top3=("top3", "mean"), n_seeds=("seed", "size"))
    s = (s * [100, 100, 100, 1]).round(1).reset_index()
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--vocab", nargs="+", default=["demo30", "all100"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--k-aug", type=int, default=10)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a.variant, a.vocab, a.seeds, a.k_aug)
