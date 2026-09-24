"""筆電 webcam 錄製工具（§3.3 自錄測試集）。逐詞提示，空白鍵開始/結束一段，同時存原始影片與關鍵點。

  python scripts/webcam_record.py --signer A --session 1 --reps 5
  python scripts/webcam_record.py --signer A --session 1 --words want pizza --reps 2   # 只錄指定詞

按鍵：空白 = 開始/結束錄製　r = 重錄上一段　n = 跳過這個詞　q = 離開（已錄的都會保留）
輸出：data/webcam/<signer>/session<k>/<gloss>_<n>.mp4 與 .npz（格式與 data/keypoints 相同），
      以及 data/webcam/<signer>/session<k>/log.csv

注意：
- 送進 MediaPipe 的是「未鏡像」的原始畫面（與 WLASL 一致）；螢幕上的預覽才做鏡像，方便對照自己。
- 需要有畫面的 OpenCV：筆電請安裝 opencv-python（不是 headless 版）。
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30  # noqa: E402
from aslcv.keypoints import Extractor  # noqa: E402

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw(frame, hands):
    h, w = frame.shape[:2]
    for s, col in ((0, (0, 200, 255)), (1, (255, 120, 0))):
        if np.isnan(hands[s, 0, 0]):
            continue
        pts = [(int(x * w), int(y * h)) for x, y, _ in hands[s]]
        for a, b in HAND_EDGES:
            cv2.line(frame, pts[a], pts[b], col, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="錄製者代號，例如 A、B")
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--words", nargs="+", default=DEMO30)
    ap.add_argument("--camera", default="0", help="攝影機編號或影片路徑")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()

    out_dir = ROOT / f"data/webcam/{a.signer}/session{a.session}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    logw = csv.writer(log)
    if new_log:
        logw.writerow(["file", "gloss", "rep", "frames", "seconds", "fps", "hand_detect", "time"])

    cap = cv2.VideoCapture(int(a.camera) if a.camera.isdigit() else a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    ex = Extractor()
    t0 = time.monotonic()

    queue = [(g, r) for g in a.words for r in range(1, a.reps + 1)]
    queue = [(g, r) for g, r in queue if not (out_dir / f"{g}_{r}.npz").exists()]  # 可中斷後續錄
    i, recording, buf, last_saved = 0, False, None, None
    while i < len(queue):
        ok, frame = cap.read()
        if not ok:
            print("讀不到攝影機畫面"); break
        hands, score, pose = ex.process_frame(frame, (time.monotonic() - t0) * 1000)
        gloss, rep = queue[i]

        if recording:
            buf["frames"].append(frame.copy()); buf["hands"].append(hands)
            buf["score"].append(score); buf["pose"].append(pose)

        view = cv2.flip(frame, 1)  # 只有預覽鏡像
        draw(view, hands * [-1, 1, 1] + [1, 0, 0])  # 預覽已鏡像，x 跟著翻；顏色仍代表 MediaPipe 的 Left/Right
        status = "REC" if recording else "ready"
        cv2.putText(view, f"[{i + 1}/{len(queue)}] {gloss.upper()}  #{rep}  {status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255) if recording else (0, 200, 0), 2)
        cv2.putText(view, "space=start/stop  r=redo last  n=skip  q=quit", (20, view.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("webcam_record", view)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            if not recording:
                recording, buf = True, dict(frames=[], hands=[], score=[], pose=[], t=time.monotonic())
            else:
                recording = False
                n = len(buf["frames"])
                if n < 5:
                    print("太短，已捨棄"); continue
                secs = time.monotonic() - buf["t"]
                fps = n / secs
                stem = out_dir / f"{gloss}_{rep}"
                h, w = buf["frames"][0].shape[:2]
                vw = cv2.VideoWriter(str(stem.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                for f in buf["frames"]:
                    vw.write(f)
                vw.release()
                H = np.stack(buf["hands"])
                np.savez_compressed(stem.with_suffix(".npz"), hands=H, hand_score=np.stack(buf["score"]),
                                    pose=np.stack(buf["pose"]), fps=np.float32(fps), size=np.array([w, h], np.float32))
                det = float((~np.isnan(H[:, :, 0, 0])).any(1).mean())
                logw.writerow([stem.name, gloss, rep, n, round(secs, 2), round(fps, 1), round(det, 3), time.strftime("%F %T")])
                log.flush()
                print(f"saved {stem.name}: {n} frames, {secs:.1f}s, hand detected {det:.0%}")
                last_saved = i
                i += 1
        elif key == ord("r") and not recording and last_saved is not None:
            g, r = queue[last_saved]
            for ext in (".mp4", ".npz"):
                (out_dir / f"{g}_{r}{ext}").unlink(missing_ok=True)
            print(f"重錄 {g}_{r}")
            i, last_saved = last_saved, None
        elif key == ord("n") and not recording:
            i += 1
        elif key == ord("q"):
            break

    cap.release(); cv2.destroyAllWindows(); ex.close(); log.close()
    print(f"完成；檔案在 {out_dir}")


if __name__ == "__main__":
    main()
