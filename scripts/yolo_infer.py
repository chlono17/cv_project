"""v2-B：YOLO 手部關鍵點推論（aslcv-yolo 環境）。每幀單獨推論、imgsz 640、conf 0.25（預設）。

  --videos  eval_videos.csv 的每支原始影片逐幀 → outputs/yolo_eval/<tag>/video/<id>.npz（frame、box、conf、kpts）
  --blur    blur_frames.csv 的每張圖 → outputs/yolo_eval/<tag>/blur.npz（每張圖最多 2 個框，依信心排序）
  YOLO_CONFIG_DIR=/home/chuyi/cv_project/models/yolo/config python scripts/yolo_infer.py --weights <best.pt> --tag n640 --videos --blur
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np

assert os.environ.get("YOLO_CONFIG_DIR") == "/home/chuyi/cv_project/models/yolo/config", "要先設 YOLO_CONFIG_DIR"
OUT = Path("/home/chuyi/cv_project/outputs/yolo_eval")


def detect(model, img, device):
    r = model.predict(img, imgsz=640, conf=0.25, device=device, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 21, 3), np.float32)
    kp = r.keypoints
    k = np.concatenate([kp.xy.cpu().numpy(), (kp.conf.cpu().numpy() if kp.conf is not None else np.ones(kp.xy.shape[:2]))[..., None]], -1)
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), k.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--videos", action="store_true")
    ap.add_argument("--blur", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO, settings
    assert settings["sync"] is False
    import torch
    torch.set_num_threads(8)
    model = YOLO(a.weights)
    d = OUT / a.tag
    (d / "video").mkdir(parents=True, exist_ok=True)
    if a.videos:
        rows = list(csv.DictReader(open(OUT / "eval_videos.csv")))
        for i, r in enumerate(rows):
            cap = cv2.VideoCapture(r["raw_path"])
            fr, bx, cf, kp = [], [], [], []
            t = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                b, c, k = detect(model, img, a.device)
                fr += [t] * len(b); bx.append(b); cf.append(c); kp.append(k)
                t += 1
            cap.release()
            np.savez_compressed(d / f"video/{r['video_id']}.npz", frame=np.array(fr, np.int32), n_frames=t,
                                box=np.concatenate(bx), conf=np.concatenate(cf), kpts=np.concatenate(kp))
            if i % 20 == 0:
                print(f"video {i}/{len(rows)}", flush=True)
    if a.blur:
        rows = list(csv.DictReader(open(OUT / "blur_frames.csv")))
        K = np.full((len(rows), 2, 21, 3), np.nan, np.float32)
        C = np.zeros((len(rows), 2), np.float32)
        N = np.zeros(len(rows), np.int32)
        for i, r in enumerate(rows):
            b, c, k = detect(model, cv2.imread(r["path"]), a.device)
            o = np.argsort(-c)[:2]
            K[i, :len(o)], C[i, :len(o)], N[i] = k[o], c[o], len(c)
        np.savez_compressed(d / "blur.npz", kpts=K, conf=C, n_boxes=N)
        print(f"blur {len(rows)} images done")


if __name__ == "__main__":
    main()
