"""速度稽核第 2、3(a)、5 節：所有有 ≥2 支影片的詞，分層 5 折交叉驗證（STATUS.md「速度稽核：事先登記」）。

  python scripts/speed_cv.py --folds                 # 建立切分 → outputs/speed_audit/cv_folds.csv（seed 0）
  python scripts/speed_cv.py --fold 0 [--variant aug] # 訓練 4 折、預測第 0 折（GRU 256 + Transformer 128，固定 150 epoch，seed 0）
  python scripts/speed_cv.py --fold 0 --net gru --threads 1   # 只訓練一個模型（CPU 平行：10 個工作各 1 個執行緒）
  python scripts/speed_cv.py --combine 0             # 合併同一折的 GRU、Transformer 機率 → 與 --fold 相同的輸出
  python scripts/speed_cv.py --prep-aug              # 改進版的增強快取（時間速度 k ~ U[1, 2.5] + 空間縮放 s ~ U[0.8, 1.25]）
  python scripts/speed_cv.py --summary               # 第 2 節 per_word.csv 與摘要、第 3(a) 節判定
  python scripts/speed_cv.py --compare               # 第 5 節：改進版 vs 基準（同一個切分）
特徵、增強、模型設定與 v2-A 相同（a2d、10 個增強版本、不預訓練）；沒有 val，用固定 epoch（同 v1 交叉驗證）。
通常由 scripts/speed_queue.py 在 GPU 0 空出來時呼叫。輸出 outputs/speed_audit/cv/、模型 models/speed_audit/。
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = Path("/home/chuyi/cv_project/outputs/speed_audit")
MODELS = Path("/home/chuyi/cv_project/models/speed_audit")
CACHE = Path("/home/chuyi/cv_project/outputs/vocab_scale/cache")
AUG_CACHE = OUT / "cache"
N_FOLDS, SEED, N_CLASSES = 5, 0, 2000
HIDDEN = {"gru": 256, "transformer": 128}


def make_folds():
    meta = pd.read_csv(CACHE / "meta.csv", dtype={"video_id": str})
    cnt = meta.gloss.value_counts()
    m = meta[meta.gloss.map(cnt) >= 2].copy()
    rng = np.random.default_rng(SEED)
    fold = {}
    for g, d in m.sort_values("gloss_idx").groupby("gloss_idx", sort=True):
        vids = list(d.video_id)
        rng.shuffle(vids)
        start = int(rng.integers(N_FOLDS))
        for i, v in enumerate(vids):
            fold[v] = (start + i) % N_FOLDS
    m["fold"] = m.video_id.map(fold)
    m[["video_id", "gloss", "gloss_idx", "split", "signer_id", "fold"]].to_csv(OUT / "cv_folds.csv", index=False)
    print(m.groupby("fold").size().to_string(), f"\n詞 {m.gloss.nunique()}、影片 {len(m)}")


def load_xy(variant):
    meta = pd.read_csv(CACHE / "meta.csv", dtype={"video_id": str})
    folds = pd.read_csv(OUT / "cv_folds.csv", dtype={"video_id": str})
    pos = {v: i for i, v in enumerate(meta.video_id)}
    idx = np.array([pos[v] for v in folds.video_id])
    X = np.load(CACHE / "X.npy", mmap_mode="r")
    Xa = np.load((AUG_CACHE / "Xa_speedaug.npy") if variant == "aug" else (CACHE / "Xa.npy"), mmap_mode="r")
    if variant == "aug":  # 改進版快取的順序與 cv_folds.csv 相同
        return np.asarray(X[idx]), np.asarray(Xa), folds
    return np.asarray(X[idx]), np.asarray(Xa[idx]), folds


def run_fold(k, variant, nets=("gru", "transformer"), threads=4):
    import torch
    from aslcv.models import TorchModel
    torch.set_num_threads(threads)
    X, Xa, folds = load_xy(variant)
    y = folds.gloss_idx.to_numpy()
    tr, te = np.flatnonzero(folds.fold != k), np.flatnonzero(folds.fold == k)
    MODELS.mkdir(parents=True, exist_ok=True)
    probs, info = {}, {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for net in nets:
        t0 = time.time()
        m = TorchModel(N_CLASSES, SEED, hidden=HIDDEN[net], net=net, device=dev).fit(X[tr], y[tr], Xa[tr])
        p = m.scores(X[te])
        p = np.exp(p - p.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        probs[net] = p
        info[net] = dict(fit_s=round(time.time() - t0, 1), device=dev)
        torch.save(dict(state_dict=m.net.state_dict(), arch=dict(net=net, hidden=m.hidden, layers=m.layers), mu=m.mu, sd=m.sd,
                        variant=variant, fold=k), MODELS / f"{variant}_fold{k}_{net}.pt")
        print(f"{variant} fold {k} {net}: {info[net]['fit_s']} s on {dev}", flush=True)
        if len(nets) == 1:  # 平行模式：只存這個模型的機率，之後 --combine
            (OUT / "cv").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / f"cv/{variant}_fold{k}_{net}.npz", video_id=folds.video_id.to_numpy()[te].astype(str),
                                y=y[te], p=p.astype(np.float32))
            json.dump(info[net], open(OUT / f"cv/{variant}_fold{k}_{net}.json", "w"))
            return
    save_fold(k, variant, folds.video_id.to_numpy()[te].astype(str), y[te], probs, info)


def combine(k, variant):
    parts = {n: np.load(OUT / f"cv/{variant}_fold{k}_{n}.npz") for n in ["gru", "transformer"]}
    assert (parts["gru"]["video_id"] == parts["transformer"]["video_id"]).all()
    info = {n: json.load(open(OUT / f"cv/{variant}_fold{k}_{n}.json")) for n in parts}
    save_fold(k, variant, parts["gru"]["video_id"], parts["gru"]["y"], {n: p["p"] for n, p in parts.items()}, info)
    print(f"combined {variant} fold {k}")


def save_fold(k, variant, vids, yt, probs, info):
    te = np.arange(len(yt))
    ens = (probs["gru"] + probs["transformer"]) / 2
    ranks = {n: (p > p[te, yt][:, None]).sum(1) + 1 for n, p in [("ens", ens), *probs.items()]}
    top10 = np.argsort(-ens, 1)[:, :10]
    (OUT / "cv").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"cv/{variant}_fold{k}.npz", video_id=vids, y=yt,
                        rank_ens=ranks["ens"], rank_gru=ranks["gru"], rank_tf=ranks["transformer"], top10=top10,
                        top10_p=np.take_along_axis(ens, top10, 1).astype(np.float32))
    json.dump(info, open(OUT / f"cv/{variant}_fold{k}.json", "w"))


# ---------- 改進版增強 ----------
def speed_scale_augment(kp, rng):
    """時間速度增強（隨機每 k 幀取 1 幀，k ~ U[1, 2.5]）+ 空間縮放（手與手臂的點相對肩膀中心縮放 s ~ U[0.8, 1.25]，肩膀不動）。"""
    from aslcv.augment import augment
    kp = augment(kp, rng)  # 原本的增強照舊
    T = len(kp["hands"])
    k = rng.uniform(1, 2.5)
    idx = np.unique(np.round(np.arange(0, T, k)).astype(int))
    idx = idx[idx < T]
    if len(idx) >= 2:
        kp = {key: (kp[key][idx] if key in ("hands", "hand_score", "pose") else kp[key]) for key in kp}
    s = rng.uniform(0.8, 1.25)
    pose, hands = kp["pose"].copy(), kp["hands"].copy()
    c = np.nanmean(pose[:, [11, 12], :2], axis=1)  # (T, 2) 肩膀中心；等比縮放在正規化座標與像素座標下相同
    hands[..., :2] = (hands[..., :2] - c[:, None, None]) * s + c[:, None, None]
    pose[:, 13:23, :2] = (pose[:, 13:23, :2] - c[:, None]) * s + c[:, None]  # 肘、腕、手部 Pose 點；肩膀不動
    return dict(kp, hands=hands, pose=pose)


def _aug_one(v):
    from aslcv.preprocess import FEATURE_SETS, preprocess
    cfg = FEATURE_SETS["a2d"]
    kp = dict(np.load(ROOT / f"data/keypoints/{v}.npz"))
    rng = np.random.default_rng([SEED, int(v)])
    return np.stack([preprocess(speed_scale_augment(kp, rng), cfg) for _ in range(10)])


def prep_aug(workers=12):
    folds = pd.read_csv(OUT / "cv_folds.csv", dtype={"video_id": str})
    AUG_CACHE.mkdir(parents=True, exist_ok=True)
    from aslcv.preprocess import FEATURE_SETS, feature_dim
    cfg = FEATURE_SETS["a2d"]
    out = np.lib.format.open_memmap(AUG_CACHE / "Xa_speedaug.tmp.npy", "w+", np.float32, (len(folds), 10, cfg.length, feature_dim(cfg)))
    with Pool(workers) as p:
        for i, x in enumerate(p.imap(_aug_one, folds.video_id, chunksize=16)):
            out[i] = x
    out.flush(); del out
    (AUG_CACHE / "Xa_speedaug.tmp.npy").replace(AUG_CACHE / "Xa_speedaug.npy")
    print("prep-aug done")


# ---------- 彙整 ----------
def load_cv(variant):
    parts = [np.load(OUT / f"cv/{variant}_fold{k}.npz") for k in range(N_FOLDS)]
    d = pd.DataFrame({c: np.concatenate([p[c] for p in parts]) for c in ["video_id", "y", "rank_ens", "rank_gru", "rank_tf"]})
    d["fold"] = np.concatenate([[k] * len(p["y"]) for k, p in enumerate(parts)])
    d["top3"] = [list(t[:3]) for p in parts for t in p["top10"]]
    return d


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def summary():
    import json as js
    glosses = [e["gloss"] for e in js.load(open(ROOT / "data/meta/WLASL_v0.3.json"))][:N_CLASSES]
    d = load_cv("base")
    folds = pd.read_csv(OUT / "cv_folds.csv", dtype={"video_id": str})
    vs = pd.read_csv(OUT / "video_speed.csv", dtype={"video_id": str})
    d = d.merge(folds[["video_id", "gloss", "signer_id"]], on="video_id").merge(
        vs[["video_id", "speed_med", "speed_p90", "amplitude", "detect_any"]], on="video_id")
    d["hit1"], d["hit5"] = d.rank_ens == 1, d.rank_ens <= 5
    wrong = d[~d.hit1].assign(pred=lambda x: [glosses[t[0]] for t in x.top3])
    conf = wrong.groupby("gloss").pred.apply(lambda s: "; ".join(f"{k} {v}" for k, v in s.value_counts().head(3).items()))
    allv = folds.groupby("gloss").agg(n_videos=("video_id", "size"), n_signers=("signer_id", "nunique"))
    pw = d.groupby("gloss").agg(gloss_idx=("y", "first"), n_tested=("video_id", "size"), top1=("hit1", "mean"), top5=("hit5", "mean"),
                                speed_med=("speed_med", "median"), speed_p90=("speed_p90", "median"),
                                amplitude=("amplitude", "median"), detect_any=("detect_any", "mean")).join(allv).join(conf.rename("top_confusions"))
    ver = set(pd.read_csv(ROOT / "docs/v2_verifiable_words.csv").gloss)
    pw["verifiable_778"] = pw.index.isin(ver)
    pw["tier_top5"] = pd.cut(pw.top5, [-0.01, 0.5 - 1e-9, 0.8 - 1e-9, 1.0], labels=["<50%", "50–80%", "≥80%"])
    pw = pw.sort_values("gloss_idx")
    pw.to_csv(OUT / "per_word.csv")
    (OUT / "cv_pizza_confusions.txt").write_text(" ".join(
        pd.Series([glosses[t[0]] for t in wrong[wrong.gloss == "pizza"].top3]).value_counts().head(3).index))

    L = [f"第 2 節：分層 5 折交叉驗證（{pw.shape[0]} 詞、{len(d)} 支影片；依影片分折、不分比劃者 → 會比比劃者獨立偏高）", ""]
    L.append(f"整體（機率平均）：top-1 {d.hit1.mean():.1%}、top-5 {d.hit5.mean():.1%}；GRU top-1 {(d.rank_gru == 1).mean():.1%}、Transformer {(d.rank_tf == 1).mean():.1%}")
    L.append("依 top-5 分級（詞數）：" + "、".join(f"{k} {v}" for k, v in pw.tier_top5.value_counts().reindex(["≥80%", "50–80%", "<50%"]).items()))
    few = pw.n_tested <= 2
    L.append(f"   其中被測只有 1～2 次的詞 {few.sum()} 個（準確率只能當參考）：" + "、".join(
        f"{k} {v}" for k, v in pw[few].tier_top5.value_counts().reindex(["≥80%", "50–80%", "<50%"]).items()))
    g = pd.cut(pw.n_videos, [1, 2, 4, 9, 10**6], labels=["2", "3–4", "5–9", "≥10"])
    dd = d.merge(pw[["n_videos"]], left_on="gloss", right_index=True)
    dd["grp"] = pd.cut(dd.n_videos, [1, 2, 4, 9, 10**6], labels=["2", "3–4", "5–9", "≥10"])
    L.append("依每詞影片數（合併 per-instance，95% Wilson）：")
    for k, x in dd.groupby("grp", observed=False):
        lo, hi = wilson(int(x.hit1.sum()), len(x))
        L.append(f"   {k} 支：詞 {int((g == k).sum())}、影片 {len(x)}、top-1 {x.hit1.mean():.1%}（{lo:.1%}–{hi:.1%}）、top-5 {x.hit5.mean():.1%}")
    for name, sel in [("778 個可驗證詞", pw.verifiable_778), ("其他詞", ~pw.verifiable_778)]:
        x = dd[dd.gloss.isin(pw[sel].index)]
        L.append(f"{name}（{int(sel.sum())} 詞）：top-1 {x.hit1.mean():.1%}、top-5 {x.hit5.mean():.1%}；top-5 分級 " +
                 "、".join(f"{k} {v}" for k, v in pw[sel].tier_top5.value_counts().reindex(["≥80%", "50–80%", "<50%"]).items()))
    L.append("清單：outputs/speed_audit/per_word.csv（tier_top5 欄）")
    L.append("")
    L += test_speed_hypothesis(pw, d)
    txt = "\n".join(L)
    (OUT / "cv_summary.txt").write_text(txt + "\n")
    print(txt)


def test_speed_hypothesis(pw, d):
    """第 3(a) 節（事先寫死的判定規則）。"""
    from scipy.stats import spearmanr
    w = pw.dropna(subset=["speed_p90", "top1"]).copy()
    rng = np.random.default_rng(SEED)
    rho = spearmanr(w.speed_p90, w.top1).statistic
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(w), len(w))
        bs.append(spearmanr(w.speed_p90.iloc[i], w.top1.iloc[i]).statistic)

    def coef(x):
        Z = np.column_stack([np.ones(len(x)), (x.speed_p90 - w.speed_p90.mean()) / w.speed_p90.std(), np.log(x.n_videos), x.n_signers])
        sw = np.sqrt(x.n_tested.to_numpy(float))  # 加權最小平方法：每列乘上 √權重 後做普通最小平方
        return np.linalg.lstsq(Z * sw[:, None], x.top1.to_numpy() * sw, rcond=None)[0][1]
    b = coef(w)
    bb = [coef(w.iloc[rng.integers(0, len(w), len(w))]) for _ in range(2000)]
    lo, hi = np.percentile(bb, [2.5, 97.5])
    verdict = "支持：越快越難認" if hi < 0 else ("不支持" if lo > 0 else "這份資料無法判斷")
    L = ["第 3(a) 節：速度假設（詞層級；速度 = 詞的影片 90 百分位速度中位數）"]
    L.append(f"   Spearman（速度 vs top-1）：ρ = {rho:+.3f}（bootstrap 95% CI {np.percentile(bs, 2.5):+.3f}～{np.percentile(bs, 97.5):+.3f}），n = {len(w)} 詞")
    L.append(f"   加權迴歸 top-1 ~ 速度(標準化) + log(影片數) + signer 數（權重 = 被測次數）：速度係數 {b:+.4f}"
             f"（= 速度每快 1 個標準差，top-1 {b * 100:+.1f} 點；95% CI {lo * 100:+.1f}～{hi * 100:+.1f} 點）")
    L.append(f"   → 依登記：「{verdict}」")
    # 次要（探索性）：影片層級 logistic
    from sklearn.linear_model import LogisticRegression
    v = d.merge(pw[["n_videos", "n_signers"]], left_on="gloss", right_index=True).dropna(subset=["speed_p90"]).reset_index(drop=True)
    Zv = np.column_stack([(v.speed_p90 - v.speed_p90.mean()) / v.speed_p90.std(), np.log(v.n_videos), v.n_signers])
    yv = v.hit1.astype(int).to_numpy()

    def lcoef(i):
        return LogisticRegression(C=1e6, max_iter=1000).fit(Zv[i], yv[i]).coef_[0][0]
    b_l = lcoef(np.arange(len(v)))
    groups = [np.flatnonzero(v.gloss.to_numpy() == g) for g in v.gloss.unique()]
    bl = [lcoef(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(300)]
    L.append(f"   （探索性）影片層級 logistic：速度係數 {b_l:+.3f}（勝算比 {np.exp(b_l):.2f}／標準差；以詞重抽 300 次的 95% CI "
             f"{np.percentile(bl, 2.5):+.3f}～{np.percentile(bl, 97.5):+.3f}）")
    q = pd.qcut(w.speed_p90, 5, labels=["最慢 1/5", "2", "3", "4", "最快 1/5"])
    L.append("   依詞速度五等分的平均 top-1：" + "；".join(f"{k} {x.top1.mean():.1%}" for k, x in w.groupby(q, observed=False)))
    json.dump(dict(verdict=verdict, coef=b, lo=lo, hi=hi), open(OUT / "speed_verdict.json", "w"), ensure_ascii=False)
    return L


def compare():
    base, aug = load_cv("base"), load_cv("aug")
    m = base.merge(aug, on="video_id", suffixes=("_b", "_a"))
    L = [f"第 5 節：改進版（時間速度 + 空間縮放增強）vs 基準，同一個 5 折切分（{len(m)} 支影片；不看官方 test）", ""]
    for k, name in [(1, "top-1"), (5, "top-5")]:
        L.append(f"{name}：基準 {(m.rank_ens_b <= k).mean():.1%} → 改進版 {(m.rank_ens_a <= k).mean():.1%}")
        per = m.groupby("fold_b").apply(lambda x: (x.rank_ens_a <= k).mean() - (x.rank_ens_b <= k).mean())
        n_up = int((per > 0).sum())
        word = "穩定較好" if n_up == 5 else "多數折較好" if n_up == 4 else "穩定較差" if n_up == 0 else "多數折較差" if n_up == 1 else "沒有一致的差異"
        L.append(f"   每折差（點）：{' '.join(f'{x * 100:+.1f}' for x in per)} → {n_up}/5 折改進版較高：{word}")
    vs = pd.read_csv(OUT / "video_speed.csv", dtype={"video_id": str})
    pw = pd.read_csv(OUT / "per_word.csv")
    fast = set(pw[pw.speed_p90 >= pw.speed_p90.quantile(0.8)].gloss)
    mm = m.merge(vs[["video_id", "gloss"]], on="video_id")
    x = mm[mm.gloss.isin(fast)]
    L.append(f"速度最快 1/5 的詞（{len(fast)} 詞、{len(x)} 支）：top-1 基準 {(x.rank_ens_b == 1).mean():.1%} → 改進版 {(x.rank_ens_a == 1).mean():.1%}")
    txt = "\n".join(L)
    (OUT / "compare_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", action="store_true")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--variant", default="base", choices=["base", "aug"])
    ap.add_argument("--net", choices=["gru", "transformer"], help="只訓練這個模型（CPU 平行）")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--combine", type=int, help="合併這一折的兩個模型")
    ap.add_argument("--prep-aug", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.folds:
        make_folds()
    elif a.fold is not None:
        run_fold(a.fold, a.variant, (a.net,) if a.net else ("gru", "transformer"), a.threads)
    elif a.combine is not None:
        combine(a.combine, a.variant)
    elif a.prep_aug:
        prep_aug()
    elif a.summary:
        summary()
    elif a.compare:
        compare()
