"""v2-B 指標 4：速度（batch 1、暖機 20 幀、量 200 幀）。只在 GPU 0 完全沒有程序時跑（由呼叫者先確認 nvidia-smi）。

  YOLO（aslcv-yolo 環境）：YOLO_CONFIG_DIR=… python scripts/yolo_speed.py --backend yolo --weights <pt> --device 0|cpu
  MediaPipe（aslcv 環境）：python scripts/yolo_speed.py --backend mediapipe          # Hands、Hands+Pose 都量（VIDEO 模式，同部署）
結果附加到 /home/chuyi/cv_project/outputs/yolo_eval/speed.csv
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/home/chuyi/cv_project/outputs/yolo_eval")
WARM, MEAS = 20, 200


def frames():
    out = []
    for r in csv.DictReader(open(OUT / "eval_videos.csv")):
        cap = cv2.VideoCapture(r["raw_path"])
        while len(out) < WARM + MEAS:
            ok, f = cap.read()
            if not ok:
                break
            out.append(f)
        cap.release()
        if len(out) >= WARM + MEAS:
            return out
    return out


def gpu_procs():
    q = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    return [x for x in q.stdout.split() if x.strip()]


def timeit(fn, fs):
    for f in fs[:WARM]:
        fn(f)
    ts = []
    for f in fs[WARM:WARM + MEAS]:
        t = time.perf_counter(); fn(f); ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.mean(ts)), len(ts)


def write(row):
    row["load1"] = round(os.getloadavg()[0], 1)  # 量測當下的 CPU 負載（CPU 速度會受其他程式影響）
    f = OUT / "speed.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["yolo", "mediapipe"], required=True)
    ap.add_argument("--weights")
    ap.add_argument("--device", default="0")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    fs = frames()
    before = gpu_procs()
    stamp = time.strftime("%F %T")
    if a.backend == "yolo":
        import torch
        torch.set_num_threads(a.threads)
        from ultralytics import YOLO
        m = YOLO(a.weights)
        dev = a.device

        def fn(f):
            m.predict(f, imgsz=640, conf=0.25, device=dev, verbose=False)
            if dev != "cpu":
                torch.cuda.synchronize()
        med, mean, n = timeit(fn, fs)
        write(dict(time=stamp, backend="yolo", device=dev, weights=a.weights, threads=a.threads, n_warm=WARM, n_meas=n,
                   median_ms=round(med, 2), mean_ms=round(mean, 2), gpu0_procs_before=";".join(before), gpu0_procs_after=";".join(gpu_procs())))
    else:
        sys.path.insert(0, str(ROOT / "src"))
        from aslcv.keypoints import Extractor
        ex = Extractor()
        t0 = [0.0]

        def both(f):
            t0[0] += 40
            ex.process_frame(f, t0[0])

        def hands_only(f):
            import mediapipe as mp
            t0[0] += 40
            ts = max(int(t0[0]), ex._last_ts + 1); ex._last_ts = ts
            ex.hand.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), ts)
        for name, fn in [("mediapipe_hands", hands_only), ("mediapipe_hands_pose", both)]:
            med, mean, n = timeit(fn, fs)
            write(dict(time=stamp, backend=name, device="cpu", weights="models/mediapipe", threads="mediapipe", n_warm=WARM, n_meas=n,
                       median_ms=round(med, 2), mean_ms=round(mean, 2), gpu0_procs_before=";".join(before), gpu0_procs_after=";".join(gpu_procs())))
        ex.close()


if __name__ == "__main__":
    main()
