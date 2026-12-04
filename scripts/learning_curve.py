"""X10 學習曲線（STATUS.md「X10 學習曲線：事先登記」）：只用部分訓練影片重訓，看準確率是否還在上升。

分析用：模型只在記憶體裡評估、不存檔、不部署；凍結的辨識系統不動。只用 WLASL（不碰 webcam、MS-ASL）。
流程照 ablation3d.py：signer 5 折、a2d、10 個增強版本、從比劃者獨立預訓練微調（設定不變）；
大小固定為部署的大小（GRU 256、Transformer 128）。每個外層折的訓練影片依詞分開、巢狀地取 25／50／75／100%。

  nice python scripts/learning_curve.py                     # 跑 demo30 與 all100（可中斷後續跑）
  nice python scripts/learning_curve.py --vocab demo30
  python scripts/learning_curve.py --summary                # 檢查 + 曲線 + 配對比較 → outputs/learning_curve/summary.txt
"""
import argparse
import io
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ablation3d import FINETUNE, strict_ckpt  # noqa: E402
from aslcv.data import DEMO30, load_augmented, load_dataset, signer_folds  # noqa: E402
from aslcv.models import TorchModel, topk_acc  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402

OUT = ROOT / "outputs/learning_curve"
FRACS = [0.25, 0.5, 0.75, 1.0]
SEEDS = [0, 1, 2]
NETS = {"GRU": ("gru", 256, FINETUNE), "Transformer": ("transformer", 128, dict(FINETUNE, lr=5e-4))}
MAIN = "機率平均"
REF = {"GRU": ("demo30_a2d.csv", 256), "Transformer": ("demo30_a2d_tf.csv", 128)}  # 100% 檢查用的既有外層結果
KEYS = ["vocab", "frac", "seed", "fold"]


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def subsets(tr, y, seed, fold):
    """依詞分開抽、巢狀（同一個 seed、fold 下小比例包含在大比例裡）；回傳 {比例: 排序後的索引}。"""
    rng = np.random.default_rng([seed, fold])
    perms = {g: rng.permutation(tr[y[tr] == g]) for g in np.unique(y[tr])}
    return {f: np.sort(np.concatenate([p[:max(1, int(np.floor(f * len(p) + 0.5)))] for p in perms.values()]))
            for f in FRACS}


def run(vocab):
    cfg = FEATURE_SETS["a2d"]
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / "runs.csv"
    done = set(map(tuple, pd.read_csv(csv, dtype=str)[KEYS].values)) if csv.exists() else set()
    X, y, meta, glosses = load_dataset(cfg, DEMO30 if vocab == "demo30" else None)
    Xa = load_augmented(meta, cfg, k=10)
    folds = signer_folds(y, meta.signer_id.to_numpy(), seed=0)
    for seed in SEEDS:
        for fold, (tr, te) in enumerate(folds):
            subs = subsets(tr, y, seed, fold)
            assert np.array_equal(subs[1.0], np.sort(tr))
            for frac, sub in subs.items():
                if (vocab, str(frac), str(seed), str(fold)) in done:
                    continue
                probs, rows = {}, []
                for name, (net, hidden, kw) in NETS.items():
                    t = time.time()
                    m = TorchModel(len(glosses), seed, init=str(strict_ckpt("a2d", hidden, vocab, fold, net)), **kw)
                    probs[name] = softmax(m.fit(X[sub], y[sub], Xa[sub]).scores(X[te]))
                    rows.append((name, round(time.time() - t, 1)))
                probs[MAIN] = (probs["GRU"] + probs["Transformer"]) / 2
                fit = dict(rows)
                out = [dict(vocab=vocab, frac=frac, seed=seed, fold=fold, model=k, n_train=len(sub), n_test=len(te),
                            top1=topk_acc(p, y[te], 1), top3=topk_acc(p, y[te], 3), fit_s=fit.get(k, 0.0))
                       for k, p in probs.items()]
                pd.DataFrame(out).to_csv(csv, mode="a", header=not csv.exists(), index=False)
                print(f"{vocab} frac{frac} seed{seed} fold{fold} n={len(sub)}: "
                      + "  ".join(f"{r['model']} {r['top1']:.3f}" for r in out), flush=True)


def summary():
    d = pd.read_csv(OUT / "runs.csv")
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("== 檢查：100% 的外層 top-1（3 seed × 5 折平均）vs ablation3d 同大小的既有結果（差距要 ≤ 1.0 點）")
        ok = True
        for name, (f, h) in REF.items():
            ref = pd.read_csv(ROOT / "outputs/ablation3d" / f)
            ref = ref[(ref.split == "outer") & (ref.hidden == h)].top1.mean() * 100
            new = d[(d.vocab == "demo30") & (d.frac == 1.0) & (d.model == name)].top1.mean() * 100
            ok &= abs(new - ref) <= 1.0
            print(f"  {name} {h}: 本次 {new:.1f}、既有 {ref:.1f}、差 {new - ref:+.1f}")
        if not ok:
            print("差距超過 1.0 點：停止，不報告曲線（依登記）")
        else:
            for vocab in ["demo30", "all100"]:
                v = d[d.vocab == vocab]
                if v.empty:
                    continue
                print(f"\n== {vocab}：各比例的 top-1 / top-3（%，平均 ± 標準差 over 3 seed；每個 seed 先平均 5 折）")
                per_seed = v.groupby(["model", "frac", "seed"])[["top1", "top3", "n_train"]].mean()
                tab = per_seed.groupby(level=[0, 1]).agg(["mean", "std"])
                for (model, frac), r in tab.iterrows():
                    print(f"  {model:12s} {frac:5.0%}  每折訓練影片約 {r[('n_train', 'mean')]:.0f}  "
                          f"top-1 {100 * r[('top1', 'mean')]:5.1f} ± {100 * r[('top1', 'std')]:.1f}   "
                          f"top-3 {100 * r[('top3', 'mean')]:5.1f} ± {100 * r[('top3', 'std')]:.1f}")
                print(f"  配對（{MAIN} top-1，每折取 3 seed 平均，5 折）：")
                fold = v[v.model == MAIN].groupby(["frac", "fold"]).top1.mean().unstack(0) * 100
                for a, b in [(0.75, 1.0), (0.5, 1.0), (0.25, 0.5), (0.5, 0.75)]:
                    diff = fold[b] - fold[a]; n_up = int((diff > 0).sum())
                    word = ("還在上升" if n_up == 5 else "多數折還在上升" if n_up == 4
                            else "看不出還在上升（這個樣本量無法判斷是否已經平了）")
                    main = "（主要）" if (vocab, a, b) == ("demo30", 0.75, 1.0) else ""
                    print(f"    {a:.0%} → {b:.0%}{main}：平均差 {diff.mean():+.1f} 點，{n_up}/5 折較高 → {word}；"
                          f"每折 {' '.join(f'{x:+.1f}' for x in diff)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", nargs="+", default=["demo30", "all100"], choices=["demo30", "all100"])
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(); return
    for v in a.vocab:
        run(v)


if __name__ == "__main__":
    main()
