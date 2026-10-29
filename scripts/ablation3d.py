"""3D 訊號消融 + 巢狀選模 + 官方切分。

候選設定 = 特徵組合（preprocess.FEATURE_SETS：2d / a / a2d / b / ab）× GRU 大小（128 / 256），
一律從比劃者獨立的預訓練（models/pretrain/strict_<feat>_h<H>e60/<vocab>_fold<k>.pt）微調。

每個（詞彙、特徵、GRU 大小、seed、外層折）訓練兩次：
  inner：在外層訓練資料裡再依比劃者切出驗證集（4 折取第 1 折），用來選設定；
  outer：用整個外層訓練資料訓練、在外層測試折上評估，用來報告。
巢狀選模：每個外層折與 seed，依 inner 分數在候選中選一個，報告它的 outer 分數。
  已知限制：inner 驗證集的比劃者有出現在該外層折的預訓練資料中（預訓練只排除外層測試比劃者）。
--official：另外在官方切分（train+val → test）上訓練評估，預訓練用不排除比劃者的一般版
  （models/pretrain/rest_<feat>_h<H>e60.pt），只供與文獻粗略比較。

結果：outputs/ablation3d/<vocab>_<feat>.csv、preds_<vocab>_<feat>.csv；--summary 彙整。
用法：
  python scripts/ablation3d.py --vocab demo30 --feat a --hidden 128 256 --official
  python scripts/ablation3d.py --summary
"""
import os
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTROOT = ROOT / os.environ.get("ASLCV_OUT", "outputs")  # 重跑時設 ASLCV_OUT 另存，不覆蓋原結果
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, load_augmented, load_dataset, official_split, signer_folds  # noqa: E402
from aslcv.models import TorchModel, topk_acc  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402

OUT = OUTROOT / "ablation3d"
KEYS = ["vocab", "feat", "hidden", "seed", "fold", "split"]
FINETUNE = dict(enc_lr_mult=0.3, epochs=100)
PAIRS = [("want", "what"), ("tell", "who"), ("candy", "apple"), ("computer", "work"), ("man", "mother"),
         ("shirt", "thursday"), ("cool", "candy"), ("drink", "cow")]


NET_SUFFIX = {"gru": "", "transformer": "_tf", "lstm": "_lstm", "cnn": "_cnn"}  # 結果檔 feat 欄位的後綴
FT_LR = {"transformer": 5e-4}  # 微調學習率；其餘沿用 TorchModel 預設 1e-3


def _tag(feat, hidden, net):  # GRU 沿用舊命名；Transformer 用 tf<d_model>、LSTM lstm<H>、CNN cnn<H>
    return f"{feat}_h{hidden}e60" if net == "gru" else f"{feat}{NET_SUFFIX[net]}{hidden}e60"


def pretrain_ckpt(rel):
    """預訓練檔：先找 $ASLCV_OUT/pretrain（新模型的比較另存在這裡），沒有再用 models/pretrain。"""
    p = OUTROOT / "pretrain" / rel
    return p if p.exists() else ROOT / "models/pretrain" / rel


def strict_ckpt(feat, hidden, vocab, fold, net="gru"):
    return pretrain_ckpt(f"strict_{_tag(feat, hidden, net)}/{vocab}_fold{fold}.pt")


def run(vocab, feat, hiddens, seeds, official, k_aug, net="gru", no_pretrain=False):
    cfg = FEATURE_SETS[feat]
    # 結果檔的 feat 欄位：Transformer 加 _tf、LSTM 加 _lstm、CNN 加 _cnn；不預訓練加 _nopt
    label = feat + NET_SUFFIX[net] + ("_nopt" if no_pretrain else "")
    OUT.mkdir(parents=True, exist_ok=True)
    csv, pcsv = OUT / f"{vocab}_{label}.csv", OUT / f"preds_{vocab}_{label}.csv"
    done = set(map(tuple, pd.read_csv(csv, dtype=str)[KEYS].values)) if csv.exists() else set()
    X, y, meta, glosses = load_dataset(cfg, DEMO30 if vocab == "demo30" else None)
    Xa = load_augmented(meta, cfg, k=k_aug)
    signers = meta.signer_id.to_numpy()
    names = np.array(glosses)

    def fit_eval(tr, te, init, hidden, seed, fold, split):
        key = (vocab, label, str(hidden), str(seed), str(fold), split)
        if key in done:
            return
        t = time.time()
        if no_pretrain:  # 從頭訓練：沿用改進實驗的設定（150 epoch、單一學習率），只指定模型大小
            m = TorchModel(len(glosses), seed, hidden=hidden, net=net).fit(X[tr], y[tr], Xa[tr])
        else:
            kw = dict(FINETUNE, lr=FT_LR[net]) if net in FT_LR else FINETUNE
            m = TorchModel(len(glosses), seed, init=str(init), **kw).fit(X[tr], y[tr], Xa[tr])
        s = m.scores(X[te])
        row = dict(zip(KEYS, key), n_train=len(tr), n_test=len(te), fit_s=round(time.time() - t, 1),
                   top1=topk_acc(s, y[te], 1), top3=topk_acc(s, y[te], 3))
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        if split != "inner":
            pd.DataFrame(dict(vocab=vocab, feat=label, hidden=hidden, seed=seed, fold=fold, split=split,
                              video_id=meta.video_id.iloc[te].to_numpy(), gloss=names[y[te]],
                              pred=names[s.argmax(1)])).to_csv(pcsv, mode="a", header=not pcsv.exists(), index=False)
        print(f"{vocab} {label} h{hidden} seed{seed} fold{fold} {split}: top1={row['top1']:.3f}", flush=True)

    folds = signer_folds(y, signers, seed=0)
    for hidden in hiddens:
        for seed in seeds:
            for fold, (tr, te) in enumerate(folds):
                init = strict_ckpt(feat, hidden, vocab, fold, net)
                itr, iva = signer_folds(y[tr], signers[tr], n_splits=4, seed=0)[0]
                fit_eval(tr[itr], tr[iva], init, hidden, seed, fold, "inner")
                fit_eval(tr, te, init, hidden, seed, fold, "outer")
            if official:
                tr, te = official_split(meta)
                fit_eval(tr, te, pretrain_ckpt(f"rest_{_tag(feat, hidden, net)}.pt"), hidden, seed, 0, "official")


COMPARISONS = [  # (基準, 比較對象, 說明)
    ("a2d", "a", "角度：z=0 → 有 z（無手腕深度）"), ("a2db", "ab", "角度：z=0 → 有 z（有手腕深度）"),
    ("a2d", "a2db", "加手腕深度（角度 z=0）"), ("a", "ab", "加手腕深度（角度有 z）"),
    ("2d", "a2d", "2D → 加角度（z=0）"), ("2d", "a", "2D → 加角度（有 z）"), ("2d", "b", "2D → 加手腕深度"),
    ("2d", "p", "2D → 加掌寬"), ("a2d", "a2dp", "角度（z=0）→ 再加掌寬"),
]


def paired():
    """同一（詞彙、GRU 大小、seed、外層折）下兩個設定的 top-1 差：15 組中幾組變好、平均差、差的標準差。"""
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*_*.csv")) if not f.name.startswith(("preds_", "summary"))])
    o = df[df.split == "outer"].set_index(["vocab", "hidden", "feat", "seed", "fold"]).top1
    rows = []
    for vocab in ["demo30", "all100"]:
        for hidden in [128, 256]:
            for base, new, desc in COMPARISONS:
                try:
                    a, b = o.loc[(vocab, hidden, base)], o.loc[(vocab, hidden, new)]
                except KeyError:
                    continue
                d = (b - a.reindex(b.index)).dropna() * 100
                if len(d) == 0:
                    continue
                rows.append(dict(vocab=vocab, hidden=hidden, comparison=desc, n=len(d), better=int((d > 0).sum()),
                                 worse=int((d < 0).sum()), mean_diff=round(d.mean(), 2), sd_diff=round(d.std(), 2)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "summary_paired.csv", index=False)
    print(out.to_string(index=False))


def summary():
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*_*.csv")) if not f.name.startswith(("preds_", "summary"))])
    per_seed = df.groupby(["vocab", "split", "feat", "hidden", "seed"])[["top1", "top3"]].mean().reset_index()
    ab = per_seed.groupby(["vocab", "split", "feat", "hidden"]).agg(
        top1=("top1", "mean"), top1_sd=("top1", "std"), top3=("top3", "mean"), n_seeds=("seed", "size")).reset_index()
    ab[["top1", "top1_sd", "top3"]] *= 100
    ab.round(1).to_csv(OUT / "summary_ablation.csv", index=False)
    print("== ablation (outer = signer 5-fold test; official = official split; % mean ± sd over seeds)")
    print(ab[ab.split != "inner"].round(1).to_string(index=False))

    # 巢狀選模：候選不含 a2d（它是對照組，不是要部署的設定）
    cand = df[df.feat != "a2d"]
    inner = cand[cand.split == "inner"].set_index(["vocab", "seed", "fold", "feat", "hidden"]).top1
    outer = cand[cand.split == "outer"].set_index(["vocab", "seed", "fold", "feat", "hidden"])[["top1", "top3"]]
    rows, picks = [], []
    for (vocab, seed, fold), g in inner.groupby(level=[0, 1, 2]):
        best = g.idxmax()
        picks.append(dict(vocab=vocab, pick=f"{best[3]}_h{best[4]}"))
        rows.append(dict(vocab=vocab, seed=seed, fold=fold, **outer.loc[best].to_dict()))
    nested = pd.DataFrame(rows).groupby(["vocab", "seed"])[["top1", "top3"]].mean().groupby("vocab").agg(["mean", "std"]) * 100
    nested.round(1).to_csv(OUT / "summary_nested.csv")
    print("\n== nested selection (pick by inner validation, report outer test)")
    print(nested.round(1).to_string())
    print(pd.DataFrame(picks).groupby("vocab").pick.value_counts().to_string())

    # 指定詞對的錯誤數：每個 seed 平均，真正的詞 → 被猜成的詞（雙向分開列）
    preds = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("preds_*.csv"))])
    preds = preds[preds.split == "outer"]
    n_seeds = preds.groupby(["vocab", "feat", "hidden"]).seed.nunique()
    rows = []
    for (vocab, feat, hidden), g in preds.groupby(["vocab", "feat", "hidden"]):
        for a, b in PAIRS:
            if a not in set(g.gloss) or b not in set(g.gloss):
                continue
            for t, p in ((a, b), (b, a)):
                c = ((g.gloss == t) & (g.pred == p)).sum() / n_seeds.loc[(vocab, feat, hidden)]
                rows.append(dict(vocab=vocab, pair=f"{t}→{p}", feat=feat, hidden=hidden, errors_per_seed=c))
    pe = pd.DataFrame(rows).pivot_table(index=["vocab", "pair"], columns=["hidden", "feat"], values="errors_per_seed")
    pe.round(2).to_csv(OUT / "summary_pairs.csv")
    print("\n== pair errors per seed (outer test)")
    print(pe.round(1).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", choices=["demo30", "all100"])
    ap.add_argument("--feat", choices=list(FEATURE_SETS))
    ap.add_argument("--hidden", nargs="+", type=int, default=[128, 256])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--k-aug", type=int, default=10)
    ap.add_argument("--net", default="gru", choices=list(NET_SUFFIX))
    ap.add_argument("--no-pretrain", action="store_true", help="不預訓練、從頭訓練（分開模型與預訓練的貢獻）")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--paired", action="store_true")
    a = ap.parse_args()
    if a.paired:
        paired()
    elif a.summary:
        summary()
    else:
        run(a.vocab, a.feat, a.hidden, a.seeds, a.official, a.k_aug, a.net, a.no_pretrain)
