"""v2-B：在 Hand Keypoints 資料集上訓練 YOLO26-pose（aslcv-yolo 環境；依 STATUS.md「v2-B … 事先登記」）。

從官方 pose 權重開始、imgsz 640、其餘用 Ultralytics 預設；time = 距截止時間（預設 06:50，即 07:00 前留 10 分鐘）的小時數，
驗證集只用來選 best.pt。Ultralytics 設定由 YOLO_CONFIG_DIR 隔離（sync=False），不上傳任何東西。
  YOLO_CONFIG_DIR=/home/chuyi/cv_project/models/yolo/config python scripts/yolo_train.py --model yolo26n-pose.pt --name n640
輸出：/home/chuyi/cv_project/models/yolo/runs/pose/<name>/weights/best.pt
"""
import argparse
import datetime as dt
import os
import sys
from pathlib import Path

assert os.environ.get("YOLO_CONFIG_DIR") == "/home/chuyi/cv_project/models/yolo/config", "要先設 YOLO_CONFIG_DIR"
YOLO_DIR = Path("/home/chuyi/cv_project/models/yolo")
DATA_YAML = YOLO_DIR / "hand-keypoints.yaml"


def write_yaml():
    import ultralytics
    src = Path(ultralytics.__file__).parent / "cfg/datasets/hand-keypoints.yaml"
    lines = [ln for ln in src.read_text().splitlines() if not ln.startswith("download:")]
    lines = [("path: /home/chuyi/datasets/hand-keypoints" if ln.startswith("path:") else ln) for ln in lines]
    DATA_YAML.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n-pose.pt")
    ap.add_argument("--name", default="n640")
    ap.add_argument("--deadline", default="06:50")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from ultralytics import YOLO, settings
    assert settings["sync"] is False
    write_yaml()
    now = dt.datetime.now()
    hh, mm = map(int, a.deadline.split(":"))
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    hours = (deadline - now).total_seconds() / 3600
    print(f"start {now:%T}, deadline {deadline:%T}, time={hours:.3f} h", flush=True)
    if hours < 0.25:
        print("SKIP: 距截止不到 15 分鐘，不訓練"); sys.exit(3)
    model = YOLO(str(YOLO_DIR / "weights" / a.model))
    model.train(data=str(DATA_YAML), imgsz=640, time=hours, epochs=100, batch=a.batch, workers=a.workers, device=0,
                project=str(YOLO_DIR / "runs/pose"), name=a.name, exist_ok=False, seed=0, plots=False)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
