"""筆電 webcam 錄製工具（§3.3 自錄測試集）。每個詞先播放 WLASL 參考影片，空白鍵開始／結束一段，存關鍵點與原始影片。

  python scripts/webcam_record.py --signer chuyi --session A --reps 5
  python scripts/webcam_record.py --signer chuyi --session A --words want pizza --reps 2   # 只錄指定詞
session 名稱：A = 可拿來微調的第一輪；B 與其他人的資料只當測試（README §3.3）。

  python scripts/webcam_record.py --self-check      # 安裝後檢查（攝影機、MediaPipe、視窗、模型）
順序：5 輪（--reps），每輪把 30 詞打亂一次；順序依 signer + session 固定並存成 order.csv，中斷後照同一順序接著錄。
參考影片只在第 1 輪自動播放；第 2 輪起按 p 才播。
按鍵：空白 = 開始/結束錄製　p = 播放參考影片　r = 重錄上一段　n = 跳過這個詞　q = 離開（已錄的都會保留）
參考影片：data/reference/<gloss>.mp4（scripts/make_reference.py 產生）；沒有就略過播放。
輸出：data/webcam/<signer>/session<k>/<gloss>_<n>.npz（格式與 data/keypoints 相同）、.mp4（原始畫面）、log.csv
送進 MediaPipe 與存檔的都是未翻轉的原始畫面（與 WLASL 相同）；只有螢幕預覽與參考影片播放做鏡像。
中斷後重新執行，會從還沒錄的段落接著錄。錄製與 demo 共用 src/aslcv/live.py。
"""
import argparse
import csv
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.data import DEMO30  # noqa: E402
from aslcv.live import LiveCapture, Segment, draw_preview, play_reference, save_segment  # noqa: E402

WIN = "webcam_record"


def self_check(camera, width, height, window=True):
    """安裝後的自我檢查：套件、模型檔、參考影片、攝影機、MediaPipe、視窗、部署模型推論。全部通過回傳 True。"""
    ok = True

    def item(name, fn):
        nonlocal ok
        try:
            msg = fn()
            print(f"[OK]   {name}" + (f"：{msg}" if msg else ""))
        except Exception as e:  # noqa: BLE001  自我檢查要把所有問題一次列出
            ok = False
            print(f"[FAIL] {name}：{e}")

    import numpy as np
    import torch
    import mediapipe
    item("套件", lambda: f"mediapipe {mediapipe.__version__}、opencv {cv2.__version__}、torch {torch.__version__}、"
                       f"mps={torch.backends.mps.is_available()}")
    for f in ["models/mediapipe/hand_landmarker.task", "models/mediapipe/pose_landmarker_full.task",
              "models/final/gru_demo30_a2d.pt"]:
        item(f"檔案 {f}", lambda f=f: (ROOT / f).stat() and None)
    item("參考影片", lambda: (lambda n: f"{n} / {len(DEMO30)} 個詞" if n == len(DEMO30) else (_ for _ in ()).throw(
        FileNotFoundError(f"只有 {n} / {len(DEMO30)} 個，缺的詞不會播放")))(
        sum((ROOT / f"data/reference/{g}.mp4").exists() for g in DEMO30)))
    state = {}

    def cam_test():
        cam = LiveCapture(camera, width, height)
        got = None
        for _ in range(30):  # 攝影機剛打開的前幾幀可能是空的
            got = cam.read()
            if got is not None:
                break
        state["cam"] = cam
        if got is None:
            raise RuntimeError("讀不到畫面（macOS 需在 系統設定 → 隱私權與安全性 → 相機 允許終端機）")
        state["got"] = got
        h, w = got[0].shape[:2]
        return f"{w}×{h}，這一幀偵測到 {int((~np.isnan(got[1][:, 0, 0])).sum())} 隻手（沒入鏡也正常）"
    item("攝影機 + MediaPipe", cam_test)

    def window_test():
        frame, hands = state["got"][0], state["got"][1]
        cv2.imshow(WIN, draw_preview(frame, hands, lines=["self-check: window OK"]))
        cv2.waitKey(1500); cv2.destroyAllWindows()

    def model_test():
        from webcam_eval import load_model  # 與 webcam_eval.py 同一份讀檔程式
        from aslcv.preprocess import preprocess
        net, cfg, mu, sd, glosses = load_model(ROOT / "models/final/gru_demo30_a2d.pt")
        kp = dict(np.load(ROOT / "data/reference/want.npz")) if (ROOT / "data/reference/want.npz").exists() else None
        if kp is None:
            raise FileNotFoundError("data/reference/want.npz")
        x = preprocess(kp, cfg)
        with torch.no_grad():
            pred = glosses[int(net(torch.tensor((x - mu) / sd, dtype=torch.float32)[None]).argmax())]
        return f"參考影片 WANT → 預測 {pred.upper()}"
    item("部署模型推論", model_test)
    if window:  # 最後才開視窗：沒有螢幕的環境（伺服器）Qt 會直接中止程式
        item("預覽視窗", window_test)
    if "cam" in state:
        state["cam"].close()
    print("自我檢查" + ("全部通過" if ok else "有項目失敗，請依上面的訊息處理"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", help="錄製者代號，例如 chuyi")
    ap.add_argument("--session", help="A 或 B（A 可用於微調，B 只當測試）")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--words", nargs="+", default=DEMO30)
    ap.add_argument("--camera", default="0", help="攝影機編號或影片路徑")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-reference", action="store_true", help="不播放參考影片")
    ap.add_argument("--self-check", action="store_true", help="只做安裝後的自我檢查，不錄製")
    ap.add_argument("--no-window", action="store_true", help="自我檢查時跳過視窗（只在沒有螢幕的伺服器測試用）")
    a = ap.parse_args()
    if a.self_check:
        sys.exit(0 if self_check(a.camera, a.width, a.height, window=not a.no_window) else 1)
    if not (a.signer and a.session):
        ap.error("錄製時需要 --signer 與 --session")

    out_dir = ROOT / f"data/webcam/{a.signer}/session{a.session}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    logw = csv.writer(log)
    if new_log:
        logw.writerow(["file", "gloss", "rep", "frames", "seconds", "fps", "hand_detect", "time", "camera"])

    # 每輪 30 詞打亂；種子由 signer + session 決定，順序存檔，中斷後重跑照同一順序
    order_path = out_dir / "order.csv"
    if order_path.exists():
        queue = [(row["gloss"], int(row["rep"])) for row in csv.DictReader(open(order_path))]
    else:
        rng = np.random.default_rng(zlib.crc32(f"{a.signer}/{a.session}".encode()))
        queue = [(g, r) for r in range(1, a.reps + 1) for g in rng.permutation(a.words)]
        with open(order_path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["round_pos", "gloss", "rep"])
            w.writerows([(i, g, r) for i, (g, r) in enumerate(queue)])
    queue = [(g, r) for g, r in queue if not (out_dir / f"{g}_{r}.npz").exists()]  # 可中斷後續錄
    cam = LiveCapture(a.camera, a.width, a.height)
    i, seg, last_saved, shown = 0, None, None, None
    while i < len(queue):
        gloss, rep = queue[i]
        ref = ROOT / f"data/reference/{gloss}.mp4"
        if rep == 1 and shown != gloss and not a.no_reference and ref.exists():  # 只有第 1 輪自動播參考影片
            play_reference(ref, WIN, gloss.upper())
            shown = gloss
        got = cam.read()
        if got is None:
            print("讀不到攝影機畫面"); break
        frame, hands, score, pose = got
        if seg is not None:
            seg.add(frame, hands, score, pose)
        view = draw_preview(frame, hands, rec=seg is not None, lines=[
            f"[{i + 1}/{len(queue)}] round {rep}/{a.reps}  {gloss.upper()}  {'REC' if seg is not None else 'ready'}",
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
                               round(det, 3), time.strftime("%F %T"), a.camera])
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
