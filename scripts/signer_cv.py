"""依比劃者分折的交叉驗證（STATUS.md「依比劃者分折的交叉驗證（signer CV）：事先登記」）。

模型、特徵、訓練設定與 scripts/speed_cv.py 完全相同（直接呼叫 speed_cv.run_fold），只換切分檔與輸出位置。
  python scripts/signer_cv.py --folds        # GroupKFold（group = signer_id，shuffle、random_state 0）→ outputs/signer_cv/cv_folds.csv
  python scripts/signer_cv.py --fold 0       # 訓練 4 折、預測第 0 折（通常由 scripts/signer_queue.py 在 GPU 0 空出來時呼叫）
  python scripts/signer_cv.py --summary      # 與依影片分折（speed_cv）在同一批可測影片上比較；只用已完成的折
輸出：/home/chuyi/cv_project/outputs/signer_cv/（cv/、summary.txt、per_word.csv）；模型 /home/chuyi/cv_project/models/signer_cv/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import speed_cv  # noqa: E402

OUT = Path("/home/chuyi/cv_project/outputs/signer_cv")
MODELS = Path("/home/chuyi/cv_project/models/signer_cv")
VIDEO_CV = Path("/home/chuyi/cv_project/outputs/speed_audit")
N_FOLDS, SEED = 5, 0


def make_folds():
    from sklearn.model_selection import GroupKFold
    meta = pd.read_csv(speed_cv.CACHE / "meta.csv", dtype={"video_id": str})
    cnt = meta.gloss.value_counts()
    m = meta[meta.gloss.map(cnt) >= 2].reset_index(drop=True).copy()  # 與 speed_cv 相同的影片範圍
    gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    m["fold"] = -1
    for k, (_, te) in enumerate(gkf.split(m, groups=m.signer_id)):
        m.loc[te, "fold"] = k
    n_signers = m.groupby("gloss").signer_id.nunique()
    m["testable"] = m.gloss.map(n_signers) >= 2  # 所有影片都來自同一位比劃者的詞無法測
    # 某一折的訓練集剛好沒有這個詞（它的比劃者全在同一折）
    has_train = {(g, k): bool(((m.gloss == g) & (m.fold != k)).any()) for g, k in set(zip(m.gloss, m.fold))}
    m["word_in_train"] = [has_train[(g, k)] for g, k in zip(m.gloss, m.fold)]
    OUT.mkdir(parents=True, exist_ok=True)
    m[["video_id", "gloss", "gloss_idx", "split", "signer_id", "fold", "testable", "word_in_train"]].to_csv(OUT / "cv_folds.csv", index=False)
    one = (n_signers == 1).sum()
    lines = [f"切分：{len(m)} 支、{m.gloss.nunique()} 詞、{m.signer_id.nunique()} 位比劃者",
             "每折影片數：" + "、".join(f"{k} 折 {n}" for k, n in m.groupby("fold").size().items()),
             "每折比劃者數：" + "、".join(f"{k} 折 {n}" for k, n in m.groupby("fold").signer_id.nunique().items()),
             f"無法測（所有影片都來自同一位比劃者）：{one} 詞、{int((~m.testable).sum())} 支影片 → 不計入",
             f"可測：{m[m.testable].gloss.nunique()} 詞、{int(m.testable.sum())} 支；"
             f"其中該折訓練集沒有這個詞的：{int((m.testable & ~m.word_in_train).sum())} 支（照樣計入，另附排除的數字）"]
    (OUT / "folds_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def run_fold(k):
    speed_cv.OUT, speed_cv.MODELS = OUT, MODELS  # 只換切分檔與輸出位置；run_fold 讀 OUT/cv_folds.csv
    speed_cv.run_fold(k, "base")


def boot_diff(x, groups, n=2000, seed=SEED):
    """x：每支影片的差（依比劃者 − 依影片）；以詞為單位重抽。"""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    bs = []
    for _ in range(n):
        sel = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        bs.append(x[sel].mean())
    return np.percentile(bs, [2.5, 97.5])


def summary():
    folds = pd.read_csv(OUT / "cv_folds.csv", dtype={"video_id": str})
    done = [k for k in range(N_FOLDS) if (OUT / f"cv/base_fold{k}.npz").exists()]
    if not done:
        sys.exit("還沒有任何完成的折")
    sig = pd.concat([pd.DataFrame({c: np.load(OUT / f"cv/base_fold{k}.npz")[c] for c in ["video_id", "rank_ens"]}) for k in done])
    vid = pd.concat([pd.DataFrame({c: np.load(VIDEO_CV / f"cv/base_fold{k}.npz")[c] for c in ["video_id", "rank_ens"]}) for k in range(N_FOLDS)])
    sig["video_id"], vid["video_id"] = sig.video_id.astype(str), vid.video_id.astype(str)
    d = folds.merge(sig, on="video_id").merge(vid, on="video_id", suffixes=("_signer", "_video"))
    d = d[d.testable].reset_index(drop=True)
    L = [f"依比劃者分折的交叉驗證：已完成 {len(done)}/{N_FOLDS} 折（{done}）" + ("" if len(done) == N_FOLDS else "；**未完成**的折不計入"), ""]
    L.append((OUT / "folds_summary.txt").read_text().strip())
    L.append("")
    for name, sub in [("可測影片（主要）", d), ("排除「該折訓練集沒有這個詞」的影片", d[d.word_in_train])]:
        g = sub.gloss.to_numpy()
        L.append(f"== {name}：{len(sub)} 支、{sub.gloss.nunique()} 詞")
        for k, lab in [(1, "top-1"), (5, "top-5")]:
            hs, hv = (sub.rank_ens_signer <= k).to_numpy(float), (sub.rank_ens_video <= k).to_numpy(float)
            lo, hi = boot_diff(hs - hv, g)
            L.append(f"   {lab}：依影片分折 {hv.mean():.1%} → 依比劃者分折 {hs.mean():.1%}，差 {(hs - hv).mean() * 100:+.1f} 點（以詞 bootstrap 95% CI {lo * 100:+.1f}～{hi * 100:+.1f}）")
        L.append("")
    pw = d.groupby("gloss").agg(n_tested=("video_id", "size"), top1=("rank_ens_signer", lambda r: (r == 1).mean()),
                                top5=("rank_ens_signer", lambda r: (r <= 5).mean()),
                                top5_video=("rank_ens_video", lambda r: (r <= 5).mean()))
    pw["tier_top5"] = pd.cut(pw.top5, [-0.01, 0.5 - 1e-9, 0.8 - 1e-9, 1.0], labels=["<50%", "50–80%", "≥80%"])
    pw["tier_top5_video"] = pd.cut(pw.top5_video, [-0.01, 0.5 - 1e-9, 0.8 - 1e-9, 1.0], labels=["<50%", "50–80%", "≥80%"])
    ver = set(pd.read_csv(ROOT / "docs/v2_verifiable_words.csv").gloss)
    pw["verifiable_778"] = pw.index.isin(ver)
    pw.to_csv(OUT / "per_word.csv")
    order = ["≥80%", "50–80%", "<50%"]
    L.append("== 次要：每詞 top-5 分級（同一批可測詞）")
    L.append("   依比劃者分折：" + "、".join(f"{k} {v}" for k, v in pw.tier_top5.value_counts().reindex(order).items()))
    L.append("   依影片分折（同一批詞，只算這些影片）：" + "、".join(f"{k} {v}" for k, v in pw.tier_top5_video.value_counts().reindex(order).items()))
    x = d[d.gloss.isin(ver)]
    L.append(f"   778 個可驗證詞（其中可測 {pw.verifiable_778.sum()} 詞、{len(x)} 支）：依比劃者 top-1 {(x.rank_ens_signer == 1).mean():.1%}、top-5 {(x.rank_ens_signer <= 5).mean():.1%}"
             f"（依影片 {(x.rank_ens_video == 1).mean():.1%}／{(x.rank_ens_video <= 5).mean():.1%}）；分級 "
             + "、".join(f"{k} {v}" for k, v in pw[pw.verifiable_778].tier_top5.value_counts().reindex(order).items()))
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", action="store_true")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.folds:
        make_folds()
    elif a.fold is not None:
        run_fold(a.fold)
    elif a.summary:
        summary()
