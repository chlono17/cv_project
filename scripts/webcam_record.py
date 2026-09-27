"""筆電 webcam 錄製工具（§3.3 自錄測試集）。每個詞先播放 WLASL 參考影片，空白鍵開始／結束一段，存關鍵點與原始影片。

  python scripts/webcam_record.py --signer chuyi --session A --reps 5
  python scripts/webcam_record.py --signer chuyi --session A --words want pizza --reps 2   # 只錄指定詞
session 名稱：A = 可拿來微調的第一輪；B 與其他人的資料只當測試（README §3.3）。

按鍵：空白 = 開始/結束錄製　p = 重播參考影片　r = 重錄上一段　n = 跳過這個詞　q = 離開（已錄的都會保留）
參考影片：data/reference/<gloss>.mp4（scripts/make_reference.py 產生）；沒有就略過播放。
輸出：data/webcam/<signer>/session<k>/<gloss>_<n>.npz（格式與 data/keypoints 相同）、.mp4（原始畫面）、log.csv
送進 MediaPipe 與存檔的都是未翻轉的原始畫面（與 WLASL 相同）；只有螢幕預覽與參考影片播放做鏡像。
中斷後重新執行，會從還沒錄的段落接著錄。錄製與 demo 共用 src/aslcv/live.py。
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30  # noqa: E402
from aslcv.live import LiveCapture, Segment, draw_preview, play_reference, save_segment  # noqa: E402

WIN = "webcam_record"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="錄製者代號，例如 chuyi")
    ap.add_argument("--session", required=True, help="A 或 B（A 可用於微調，B 只當測試）")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--words", nargs="+", default=DEMO30)
    ap.add_argument("--camera", default="0", help="攝影機編號或影片路徑")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-reference", action="store_true", help="不播放參考影片")
    a = ap.parse_args()

    out_dir = ROOT / f"data/webcam/{a.signer}/session{a.session}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    logw = csv.writer(log)
    if new_log:
        logw.writerow(["file", "gloss", "rep", "frames", "seconds", "fps", "hand_detect", "time"])

    queue = [(g, r) for g in a.words for r in range(1, a.reps + 1)]
    queue = [(g, r) for g, r in queue if not (out_dir / f"{g}_{r}.npz").exists()]  # 可中斷後續錄
    cam = LiveCapture(a.camera, a.width, a.height)
    i, seg, last_saved, shown = 0, None, None, None
    while i < len(queue):
        gloss, rep = queue[i]
        ref = ROOT / f"data/reference/{gloss}.mp4"
        if shown != gloss and not a.no_reference and ref.exists():  # 換到新詞時先播參考影片
            play_reference(ref, WIN, gloss.upper())
            shown = gloss
        got = cam.read()
        if got is None:
            print("讀不到攝影機畫面"); break
        frame, hands, score, pose = got
        if seg is not None:
            seg.add(frame, hands, score, pose)
        view = draw_preview(frame, hands, rec=seg is not None, lines=[
            f"[{i + 1}/{len(queue)}] {gloss.upper()}  #{rep}  {'REC' if seg is not None else 'ready'}",
            "space=start/stop  p=replay reference  r=redo last  n=skip  q=quit"])
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            if seg is None:
                seg = Segment()
            else:
                s, seg = seg, None
                if len(s) < 5:
                    print("太短，已捨棄"); continue
                stem = out_dir / f"{gloss}_{rep}"
                kp = save_segment(stem, s)
                det = s.hand_detect_rate()
                logw.writerow([stem.name, gloss, rep, len(s), round(s.seconds(), 2), round(float(kp["fps"]), 1),
                               round(det, 3), time.strftime("%F %T")])
                log.flush()
                print(f"saved {stem.name}: {len(s)} frames, {s.seconds():.1f}s, hand detected {det:.0%}")
                last_saved = i
                i += 1
        elif key == ord("p") and seg is None and ref.exists():
            play_reference(ref, WIN, gloss.upper())
        elif key == ord("r") and seg is None and last_saved is not None:
            g, r = queue[last_saved]
            for ext in (".mp4", ".npz"):
                (out_dir / f"{g}_{r}{ext}").unlink(missing_ok=True)
            print(f"重錄 {g}_{r}")
            i, last_saved = last_saved, None
        elif key == ord("n") and seg is None:
            i += 1
        elif key == ord("q"):
            break

    cam.close(); cv2.destroyAllWindows(); log.close()
    print(f"完成；檔案在 {out_dir}")


if __name__ == "__main__":
    main()
