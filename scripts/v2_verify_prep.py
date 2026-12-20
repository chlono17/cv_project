"""v2 webcam 驗證的伺服器端準備（依 STATUS.md「v2 webcam 驗證：事先登記」；只用 CPU）。

  python scripts/v2_verify_prep.py --sample      # 抽樣：50 正式、10 備用、5 練習 → docs/v2_verify_words.csv、outputs/v2_verify/sample.csv
  python scripts/v2_verify_prep.py --reference   # 參考影片：val 優先、沒有 val 才用 train → data/reference_v2/
  python scripts/v2_verify_prep.py --verifiable-list   # 778 個可驗證詞清單 → docs/v2_verifiable_words.csv（demo --v2-vocab verifiable 用）
抽樣只能在登記 commit 之後執行一次；已有 sample.csv 就停止（不重抽）。
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261215
VER = Path("/home/chuyi/cv_project/outputs/vocab_scale/verifiable_words_2000.csv")
OUT = Path("/home/chuyi/cv_project/outputs/v2_verify")
REF = Path("/home/chuyi/cv_project/data/reference_v2")
WORDS = ROOT / "docs/v2_verify_words.csv"


def sample():
    if (OUT / "sample.csv").exists():
        sys.exit(f"{OUT / 'sample.csv'} 已存在，不重抽")
    v = pd.read_csv(VER)
    v = v[v.status == "可驗證"].sort_values("gloss_idx").reset_index(drop=True)
    assert len(v) == 778
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(v))
    role = np.array(["formal"] * 50 + ["backup"] * 10 + ["practice"] * 5)
    s = v.iloc[perm[:65]].assign(role=role, draw=np.arange(1, 66)).reset_index(drop=True)
    order = rng.permutation(50)  # 正式 session 的詞順序
    s["session_order"] = np.nan
    s.loc[order, "session_order"] = np.arange(1, 51)  # 第 order[k] 個正式詞排在第 k+1 位
    s.loc[s.role == "backup", "session_order"] = np.nan
    s.loc[s.role == "practice", "session_order"] = np.arange(1, 6)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "sample.csv", index=False)
    s[["draw", "role", "session_order", "gloss", "gloss_idx"]].to_csv(WORDS, index=False)
    for r in ["formal", "backup", "practice"]:
        x = s[s.role == r].sort_values(["session_order", "draw"])
        print(f"{r}（{len(x)}）：" + " ".join(x.gloss))


def detect_rate(v):
    z = np.load(ROOT / f"data/keypoints/{v}.npz")
    return float((~np.isnan(z["hands"][:, :, 0, 0])).any(1).mean()), *(float(x) for x in z["size"])


def reference():
    s = pd.read_csv(OUT / "sample.csv")
    meta = pd.read_csv("/home/chuyi/cv_project/outputs/vocab_scale/cache/meta.csv", dtype={"video_id": str})
    local = {p.stem: p for p in (ROOT / "data/raw/hf_wlasl/data").rglob("*.mp4")}
    REF.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in s.itertuples():
        cand = meta[(meta.gloss == r.gloss) & meta.video_id.isin(local)]
        src = "val" if (cand.split == "val").any() else "train"
        d = cand[cand.split == src].copy()
        assert len(d), r.gloss
        d[["any_hand", "width", "height"]] = [detect_rate(v) for v in d.video_id]
        d = d.assign(big=d.width >= 480, res=d.width * d.height).sort_values(["big", "any_hand", "res"], ascending=False)
        b = d.iloc[0]
        shutil.copy(local[b.video_id], REF / f"{r.gloss}.mp4")
        shutil.copy(ROOT / f"data/keypoints/{b.video_id}.npz", REF / f"{r.gloss}.npz")
        rows.append(dict(gloss=r.gloss, role=r.role, video_id=b.video_id, source=src, signer_id=b.signer_id,
                         resolution=f"{int(b.width)}x{int(b.height)}", hand_detect=round(b.any_hand, 2), n_candidates=len(d)))
    df = pd.DataFrame(rows)
    df.to_csv(REF / "reference.csv", index=False)
    print(df.groupby(["role", "source"]).size().to_string())
    print(f"寬 < 480 的參考影片：{(df.resolution.str.split('x').str[0].astype(int) < 480).sum()}；偵測率中位數 {df.hand_detect.median():.2f}")


def verifiable_list():
    v = pd.read_csv(VER)
    v[v.status == "可驗證"].sort_values("gloss_idx")[["gloss_idx", "gloss"]].to_csv(ROOT / "docs/v2_verifiable_words.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--verifiable-list", action="store_true")
    a = ap.parse_args()
    if a.verifiable_list:
        verifiable_list()
    if a.sample:
        sample()
    if a.reference:
        reference()
