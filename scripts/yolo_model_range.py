"""v2-B 標註圖的幀是否落在「進入模型的範圍」（標註前記錄的分析規則；只讀檔、只用 CPU，不看任何標註結果）。

依實際的前處理（src/aslcv/preprocess.py 的 preprocess 與 _resample，PrepConfig 預設值；模型訓練用的是 data/keypoints/ 的 v1 關鍵點）：
  1. 裁切：MediaPipe 至少偵測到一隻手的第一幀到最後一幀，前後各多留 trim_margin = 2 幀，超出影片就截到頭尾 → 範圍 [trim_start, trim_end)
     （整支影片都沒偵測到手時不裁切）
  2. 裁切範圍內漏抓的幀用線性內插補值（頭尾沿用最近的有效值）
  3. 線性重取樣成 32 幀：取樣位置 linspace(0, T−1, 32)，每個位置用前後兩幀內插 → 範圍內不一定每一幀都被用到
欄位：in_model_range = trim_start ≤ frame < trim_end（主要）；used_in_resample = 這一幀在重取樣時有非零權重（參考）。
輸出：在 outputs/yolo_eval/annotate/key.csv 與 frames.csv 加上 trim_start、trim_end、n_frames、in_model_range、used_in_resample
（盲標用的 annotation/frames_blind.csv 不動）。
  python scripts/yolo_model_range.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.preprocess import PrepConfig  # noqa: E402

ANN = ROOT / "outputs/yolo_eval/annotate"


def model_range(kp, cfg=PrepConfig()):
    """回傳 (trim_start, trim_end, 重取樣時用到的幀集合)，幀號為原影片的幀號。與 preprocess() 的裁切、_resample() 的取樣相同。"""
    present = ~np.isnan(kp["hands"][:, :, 0, 0])
    T0 = len(present)
    a, b = 0, T0
    if cfg.trim and present.any():
        idx = np.flatnonzero(present.any(1))
        a, b = max(idx[0] - cfg.trim_margin, 0), min(idx[-1] + cfg.trim_margin + 1, T0)
    T = b - a
    if T == 1:
        return a, b, {a}
    src = np.linspace(0, T - 1, cfg.length)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = src - lo
    used = {a + int(i) for i, ww in zip(lo, w) if ww < 1} | {a + int(i) for i, ww in zip(hi, w) if ww > 0}
    return a, b, used


def main():
    key = pd.read_csv(ANN / "key.csv", dtype={"video_id": str})
    rows = []
    for r in key.itertuples():
        kp = dict(np.load(ROOT / f"data/keypoints/{r.video_id}.npz"))
        a, b, used = model_range(kp)
        rows.append(dict(trim_start=a, trim_end=b, n_frames=len(kp["hands"]), in_model_range=a <= r.frame < b,
                         used_in_resample=r.frame in used))
    add = pd.DataFrame(rows)
    key = pd.concat([key.drop(columns=[c for c in add if c in key], errors="ignore"), add], axis=1)
    key.to_csv(ANN / "key.csv", index=False)
    fr = pd.read_csv(ANN / "frames.csv", dtype={"video_id": str})
    fr = fr.drop(columns=[c for c in add if c in fr], errors="ignore").merge(
        key[["original", *add.columns]].rename(columns={"original": "image"}), on="image", how="left")
    fr.to_csv(ANN / "frames.csv", index=False)
    print(key.groupby("category").agg(n=("image", "size"), in_model_range=("in_model_range", "sum"),
                                      used_in_resample=("used_in_resample", "sum")).to_string())
    print(f"全部：in_model_range {int(key.in_model_range.sum())}/{len(key)}、used_in_resample {int(key.used_in_resample.sum())}/{len(key)}")


if __name__ == "__main__":
    main()
