"""v2 動作幅度（A 線登記的定義；B 線用同一份結果挑評估影片）。只讀關鍵點檔，不訓練、不跑 MediaPipe。

每支影片：Pose 左右手腕（landmark 15、16）座標乘回長寬比，裁掉頭尾休息幀（同 preprocess 的 trim：手出現區段前後各 2 幀），
Pose 缺的幀線性補值；每隻手相鄰幀位移的總和，兩手取較大，除以肩寬（整段肩寬中位數）。每詞取全部可用影片的中位數。
用 Pose 而不用 Hands 的手腕：快速動作時 Hands 常漏抓，會讓大動作詞的幅度被低估。
輸出（不進 git）：/home/chuyi/cv_project/outputs/vocab_scale/amplitude_video.csv、amplitude_word.csv
用法：python scripts/motion_amplitude.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.preprocess import L_SH, L_WR, PrepConfig, R_SH, R_WR, _interp_missing  # noqa: E402
from vocab_inventory import KP, OUT, wlasl_instances  # noqa: E402

TRIM = PrepConfig().trim_margin


def amplitude(kp):
    """回傳 (幅度, 左手腕路徑長, 右手腕路徑長, 肩寬, 使用幀數)；幅度 = 兩手取大 ÷ 肩寬。"""
    w, h = (float(v) for v in kp["size"])
    pose = kp["pose"][:, :, :2].astype(np.float64) * np.array([w / h, 1.0])
    present = ~np.isnan(kp["hands"][:, :, 0, 0])
    if present.any():
        idx = np.flatnonzero(present.any(1))
        a, b = max(idx[0] - TRIM, 0), min(idx[-1] + TRIM + 1, len(pose))
        pose = pose[a:b]
    pts = pose[:, [L_WR, R_WR, L_SH, R_SH]]
    ok = ~np.isnan(pts).any((1, 2))
    if ok.sum() < 2:
        return np.nan, np.nan, np.nan, np.nan, len(pose)
    pts = _interp_missing(pts, ok)
    sw = np.median(np.linalg.norm(pts[ok, 2] - pts[ok, 3], axis=-1))
    path = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=-1).sum(0)  # (2,)
    return max(path) / sw, path[0], path[1], sw, len(pose)


def one(v):
    return (v, *amplitude(dict(np.load(KP / f"{v}.npz"))))


def main():
    df = wlasl_instances()
    df = df[df.available].reset_index(drop=True)
    with Pool(8) as p:
        res = p.map(one, df.video_id, chunksize=64)
    a = pd.DataFrame(res, columns=["video_id", "amplitude", "path_left", "path_right", "shoulder_px", "n_frames_used"])
    vid = df.merge(a, on="video_id")
    vid.to_csv(OUT / "amplitude_video.csv", index=False)
    word = vid.groupby(["gloss_idx", "gloss"]).agg(amplitude=("amplitude", "median"), n_videos=("video_id", "size")).reset_index()
    word.to_csv(OUT / "amplitude_word.csv", index=False)
    print(f"videos {len(vid)}（幅度 NaN {vid.amplitude.isna().sum()}）；words {len(word)}")
    print(word.amplitude.describe().round(2).to_string())
    w100 = word[word.gloss_idx < 100].sort_values("amplitude")
    print("WLASL100 最小 10：", w100.head(10)[["gloss", "amplitude"]].round(2).values.tolist())
    print("WLASL100 最大 10：", w100.tail(10)[["gloss", "amplitude"]].round(2).values.tolist())


if __name__ == "__main__":
    main()
