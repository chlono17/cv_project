"""v2-B 的 MediaPipe 部分（aslcv 環境、CPU；依 STATUS.md「v2-B … 事先登記」）。

  --video  對 eval_videos.csv 的每支原始影片用 src/aslcv/keypoints.py 的 Extractor（VIDEO 模式，同 v1）重跑，
           存 outputs/yolo_eval/mp/<id>.npz，並與 data/keypoints/<id>.npz 核對 → mp_check.csv
  --blur   從 MediaPipe 雙手都抓到的幀，每支影片抽最多 3 幀（seed 0），沿手的移動方向加線性動作模糊（核長 0、9、17、25、33），
           存圖到 outputs/yolo_eval/blur/，清單 blur_frames.csv；再用同一個手部模型檔的 IMAGE 模式偵測 → mp_blur.npz
  --annot  人工標註清單：掉幀、快速、模糊、正常各 50 幀 → outputs/yolo_eval/annotate/frames.csv 與幀圖（有人臉，不進 git）
輸出都在 /home/chuyi/cv_project/outputs/yolo_eval/（不進 git）。
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = Path("/home/chuyi/cv_project/outputs/yolo_eval")
KERNELS = [0, 9, 17, 25, 33]
WRIST, MID_MCP = 0, 9


def _video(row):
    from aslcv.keypoints import Extractor
    vid, path = row
    ex = Extractor()
    kp = ex.process_video(path)
    ex.close()
    np.savez_compressed(OUT / f"mp/{vid}.npz", **kp)
    old = dict(np.load(ROOT / f"data/keypoints/{vid}.npz"))
    same_len = len(old["hands"]) == len(kp["hands"])
    r = dict(video_id=vid, n_frames=len(kp["hands"]), n_frames_v1=len(old["hands"]), same_len=same_len)
    if same_len:
        a, b = ~np.isnan(kp["hands"][:, :, 0, 0]), ~np.isnan(old["hands"][:, :, 0, 0])
        r["mask_agree"] = float((a == b).mean())
        both = a & b
        r["max_abs_diff"] = float(np.nanmax(np.abs(kp["hands"][both] - old["hands"][both]))) if both.any() else 0.0
    return r


def run_video(workers):
    ev = pd.read_csv(OUT / "eval_videos.csv", dtype={"video_id": str})
    (OUT / "mp").mkdir(exist_ok=True)
    with Pool(workers) as p:
        rows = p.map(_video, list(zip(ev.video_id, ev.raw_path)), chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mp_check.csv", index=False)
    print(df.describe().round(4).to_string())


def px(hands, size):
    """(…, 21, 3) 正規化座標 → 像素 (…, 21, 2)。"""
    return hands[..., :2] * np.asarray(size, np.float64)


def read_frame(path, t):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
    ok, f = cap.read()
    cap.release()
    if not ok:  # 有些編碼不能精確跳幀：退回逐幀讀
        cap = cv2.VideoCapture(str(path))
        for _ in range(t + 1):
            ok, f = cap.read()
        cap.release()
    return f


def read_all(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def motion_kernel(k, angle):
    ker = np.zeros((k, k), np.float32)
    c = (k - 1) / 2
    dx, dy = np.cos(angle) * c, np.sin(angle) * c
    cv2.line(ker, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return ker / ker.sum()


def run_blur():
    from mediapipe.tasks.python import BaseOptions, vision
    import mediapipe as mp
    ev = pd.read_csv(OUT / "eval_videos.csv", dtype={"video_id": str})
    rng = np.random.default_rng(0)
    (OUT / "blur").mkdir(exist_ok=True)
    rows = []
    for r in ev.itertuples():
        kp = dict(np.load(OUT / f"mp/{r.video_id}.npz"))
        det = ~np.isnan(kp["hands"][:, :, 0, 0])
        T = len(det)
        cand = [t for t in range(1, T - 1) if det[t].all()]
        if not cand:
            continue
        pick = sorted(rng.choice(cand, size=min(3, len(cand)), replace=False))
        frames = read_all(r.raw_path)
        h = px(kp["hands"], kp["size"])
        for t in pick:
            disp = []
            for s in range(2):
                disp.append(h[t + 1, s, WRIST] - h[t - 1, s, WRIST] if det[t - 1, s] and det[t + 1, s] else np.zeros(2))
            d = max(disp, key=lambda v: np.linalg.norm(v))
            angle = float(np.arctan2(d[1], d[0])) if np.linalg.norm(d) >= 1 else 0.0
            for k in KERNELS:
                img = frames[t] if k == 0 else cv2.filter2D(frames[t], -1, motion_kernel(k, angle))
                f = OUT / f"blur/{r.video_id}_{t:04d}_k{k:02d}.png"
                cv2.imwrite(str(f), img)
                rows.append(dict(video_id=r.video_id, gloss=r.gloss, group=r.group, frame=t, angle=angle,
                                 disp_px=float(np.linalg.norm(d)), k=k, path=str(f), width=img.shape[1], height=img.shape[0]))
    bf = pd.DataFrame(rows)
    bf.to_csv(OUT / "blur_frames.csv", index=False)
    print(f"blur images {len(bf)} from {bf.video_id.nunique()} videos")

    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "models/mediapipe/hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=2))
    kpts = np.full((len(bf), 2, 21, 2), np.nan, np.float32)
    for i, r in enumerate(bf.itertuples()):
        img = cv2.imread(r.path)
        res = hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        for j, lms in enumerate(res.hand_landmarks[:2]):
            kpts[i, j] = [(p.x * r.width, p.y * r.height) for p in lms]
    hand.close()
    np.savez_compressed(OUT / "mp_blur.npz", kpts=kpts)
    n = (~np.isnan(kpts[:, :, 0, 0])).sum(1)
    print(bf.assign(n=n).groupby("k").n.mean().to_string())


def lap_var(gray, cx, cy, half):
    h, w = gray.shape
    x0, x1, y0, y1 = int(max(cx - half, 0)), int(min(cx + half, w)), int(max(cy - half, 0)), int(min(cy + half, h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return np.nan
    return float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())


def dropped_instances(det):
    """指標 1 的掉幀：(t, slot, 前一幀 a, 後一幀 b)。"""
    T = len(det)
    out = []
    for s in range(2):
        for t in range(T):
            if det[t, s]:
                continue
            a = next((t - d for d in (1, 2) if t - d >= 0 and det[t - d, s]), None)
            b = next((t + d for d in (1, 2) if t + d < T and det[t + d, s]), None)
            if a is not None and b is not None:
                out.append((t, s, a, b))
    return out


def run_annot():
    ev = pd.read_csv(OUT / "eval_videos.csv", dtype={"video_id": str})
    rng = np.random.default_rng(0)
    rows = []
    for r in ev.itertuples():
        kp = dict(np.load(OUT / f"mp/{r.video_id}.npz"))
        det = ~np.isnan(kp["hands"][:, :, 0, 0])
        h = px(kp["hands"], kp["size"])
        pose = kp["pose"][:, :, :2] * np.asarray(kp["size"])
        sw = np.nanmedian(np.linalg.norm(pose[:, 11] - pose[:, 12], axis=-1))
        frames = read_all(r.raw_path)
        T = min(len(frames), len(det))
        drops = {t for t, *_ in dropped_instances(det[:T])}
        for t in range(T):
            speed = [np.linalg.norm(h[t, s, WRIST] - h[t - 1, s, WRIST]) for s in range(2) if t > 0 and det[t, s] and det[t - 1, s]]
            gray = cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY)
            lv = [lap_var(gray, *pose[t, j], 0.4 * sw) for j in (15, 16) if not np.isnan(pose[t, j]).any()]
            rows.append(dict(video_id=r.video_id, gloss=r.gloss, group=r.group, frame=t, dropped=t in drops,
                             both=bool(det[t].all()), speed=max(speed) / sw if speed else np.nan,
                             lap=np.nanmin(lv) if lv else np.nan))
    f = pd.DataFrame(rows)
    f["lap_rel"] = f.lap / f.groupby("video_id").lap.transform("median")  # 相對同一支影片的中位數（影片畫質差很多）
    f["speed_rank"], f["lap_rank"] = f.speed.rank(pct=True), f.lap_rel.rank(pct=True)
    cats = {
        "dropped": f[f.dropped],
        "fast": f[f.speed_rank >= 0.9],
        "blur": f[f.lap_rank <= 0.1],
        "normal": f[f.both & (f.speed_rank - 0.5).abs().le(0.15) & (f.lap_rank - 0.5).abs().le(0.15)],
    }
    picks, used = [], set()
    for cat, c in cats.items():
        c = c[~c.set_index(["video_id", "frame"]).index.isin(used)]
        c = c.sample(frac=1, random_state=int(rng.integers(1 << 30))).groupby("video_id").head(2).head(50)
        used |= set(zip(c.video_id, c.frame))
        picks.append(c.assign(category=cat))
    p = pd.concat(picks).reset_index(drop=True)
    d = OUT / "annotate/frames"
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in p.itertuples():
        fn = d / f"{r.category}_{r.video_id}_{r.frame:04d}.png"
        cv2.imwrite(str(fn), read_frame(ev.set_index("video_id").raw_path[r.video_id], r.frame))
        paths.append(fn.name)
    p["image"] = paths
    p.to_csv(OUT / "annotate/frames.csv", index=False)
    print(p.category.value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--blur", action="store_true")
    ap.add_argument("--annot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.video:
        run_video(a.workers)
    if a.blur:
        run_blur()
    if a.annot:
        run_annot()
