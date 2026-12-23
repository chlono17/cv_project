"""筆電 webcam 錄製工具（§3.3 自錄測試集）：每一段開始前都播 WLASL 參考影片，空白鍵開始／結束一段，存原始影片。

  python scripts/webcam_record.py --signer chuyi --session A --reps 5
  python scripts/webcam_record.py --signer chuyi --session A --words want pizza --reps 2   # 只錄指定詞
  python scripts/webcam_record.py --self-check      # 安裝後檢查（攝影機、MediaPipe、視窗、模型）
  python scripts/webcam_record.py --model-set v2 --signer chuyi --session v2final --words bedroom --reps 3 --practice-first
      # v2 驗證（通常由 scripts/v2_verify_run.py 呼叫）：參考影片用 data/reference_v2、同一個詞連續錄 --reps 次、不打亂、不寫 order.csv；
      # --practice-first：第 1 次之前先練習（不錄，Enter 結束）；--edge-check：預覽畫出邊界、手碰到邊緣就提示、每段存檔後顯示手貼邊的幀比例；
      # --show-pred：每段存檔後顯示 v2 前 5 名（用預覽的關鍵點，只供練習 session 確認工具；最終 session 不用）
--model-set msasl：錄製流程與 v1 完全相同（錄製本來就不用模型），只有 --self-check 改查 v2-MSASL 的模型。
不加 --model-set（= v1）時，行為與 v2 功能加入前完全相同。
session 名稱：A = 驗證（選模型、換詞、必要時微調）；B 與其他組員 = 最終測試（見 STATUS.md）。

順序：5 輪（--reps），每輪把 30 詞打亂一次；順序依 signer + session 固定並存成 order.csv，中斷後照同一順序接著錄。
每一段開始前自動播放參考影片（每一輪都播）；播完畫面顯示大字的詞與「按空白鍵開始，比完再按一次」；p 可重播。
按鍵：空白 = 開始/結束錄製　p = 重播參考影片　r = 重錄上一段　n = 跳過這個詞　q = 離開（已錄的都會保留）

錄製：背景執行緒以鏡頭原本的幀率（約 30 fps）把每一幀寫進 .mp4，並記下每幀時間戳（<stem>_ts.npy）；
MediaPipe 只用來畫預覽、算偵測率，跑不及就跳幀。關鍵點不在錄製時存：伺服器從 .mp4 重抽（主要結果），
筆電版本錄完後用 scripts/extract_webcam_local.py 離線抽。
品質檢查：短於 1 秒、或預覽中偵測到手的幀不到 20% 的片段不存，提示重錄（記在 rejects.csv）。
輸出：data/webcam/<signer>/session<k>/<gloss>_<n>.mp4、<gloss>_<n>_ts.npy、log.csv、order.csv、rejects.csv
送進 MediaPipe 與存檔的都是未翻轉的原始畫面（與 WLASL 相同）；只有螢幕預覽與參考影片播放做鏡像。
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
from aslcv.live import LiveCapture, RecordingCapture, draw_preview, play_reference  # noqa: E402

MIN_SECONDS, MIN_HAND = 1.0, 0.20
WIN = "webcam_record"


def self_check(camera, width, height, window=True, model_set="v1", words=None):
    """安裝後的自我檢查：套件、模型檔、參考影片、攝影機、MediaPipe、視窗、部署模型推論。全部通過回傳 True。
    model_set="v2"：改查 v2 模型（sha256）、data/reference_v2 的參考影片（words 指定的詞）與 v2 推論。
    model_set="msasl"：與 v1 相同，另外查 v2-MSASL 的 sha256，推論改用 v2-MSASL。"""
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
    if model_set == "v2":
        from aslcv.v2 import V2_MODELS, load_v2
        words = words or []
        item("v2 模型（6 個，sha256）", lambda: f"{len(load_v2())} 個模型、{len(V2_MODELS)} 個 sha256 都相符")
        item("v2 參考影片", lambda: (lambda n: f"{n} / {len(words)} 個詞" if n == len(words) else (_ for _ in ()).throw(
            FileNotFoundError(f"只有 {n} / {len(words)} 個")))(sum((ROOT / f"data/reference_v2/{g}.mp4").exists() for g in words)))
    else:
        for f in ["models/mediapipe/hand_landmarker.task", "models/mediapipe/pose_landmarker_full.task",
                  "models/final/gru_demo30_a2d.pt"]:
            item(f"檔案 {f}", lambda f=f: (ROOT / f).stat() and None)
        item("參考影片", lambda: (lambda n: f"{n} / {len(DEMO30)} 個詞" if n == len(DEMO30) else (_ for _ in ()).throw(
            FileNotFoundError(f"只有 {n} / {len(DEMO30)} 個，缺的詞不會播放")))(
            sum((ROOT / f"data/reference/{g}.mp4").exists() for g in DEMO30)))
    if model_set == "msasl":
        from aslcv.msasl import MSASL_MODELS, check_msasl
        item("v2-MSASL 模型（sha256）", lambda: check_msasl() or f"{len(MSASL_MODELS)} 個都相符")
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

    def model_test_v2():
        from aslcv.v2 import load_v2, predict_kp
        w = next(g for g in words if (ROOT / f"data/reference_v2/{g}.npz").exists())
        names, _ = predict_kp(load_v2(), dict(np.load(ROOT / f"data/reference_v2/{w}.npz")))
        return f"參考影片 {w.upper()} → 前 5 名 {', '.join(x.upper() for x in names[:5])}"

    def model_test_msasl():
        from aslcv.msasl import fake_kp, load_msasl
        from demo import predict
        names, _ = predict(load_msasl(), fake_kp())
        return f"假輸入跑得動（前三名 {', '.join(x.upper() for x in names[:3])}，沒有意義；核對用 msasl_selfcheck.py）"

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
    item("部署模型推論", {"v2": model_test_v2, "msasl": model_test_msasl}.get(model_set, model_test))
    if window:  # 最後才開視窗：沒有螢幕的環境（伺服器）Qt 會直接中止程式
        item("預覽視窗", window_test)
    if "cam" in state:
        state["cam"].close()
    print("自我檢查" + ("全部通過" if ok else "有項目失敗，請依上面的訊息處理"))
    return ok


EDGE = 0.02  # 取景檢查：手的任一點距畫面邊緣 < 2%（與 scripts/webcam_audit.py 相同）


def hand_touches_edge(hands):
    xy = hands[..., :2]
    ok = ~np.isnan(xy[:, 0, 0])
    return bool(ok.any() and (np.minimum(xy[ok], 1 - xy[ok]).min() < EDGE))


def draw_edge(view, touch):
    """預覽畫上 2% 邊界框；手碰到邊緣時框變紅並提示。"""
    h, w = view.shape[:2]
    m = int(EDGE * min(h, w))
    cv2.rectangle(view, (int(EDGE * w), int(EDGE * h)), (w - int(EDGE * w), h - int(EDGE * h)),
                  (0, 0, 255) if touch else (0, 200, 0), 3 if touch else 1)
    if touch:
        cv2.putText(view, "HAND AT FRAME EDGE - move back / adjust camera", (m + 10, h - m - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return view


def big_word(view, word, lines):
    """在預覽畫面中央顯示大字的詞與提示。"""
    h, w = view.shape[:2]
    size = cv2.getTextSize(word, cv2.FONT_HERSHEY_DUPLEX, 3.0, 6)[0]
    cv2.putText(view, word, ((w - size[0]) // 2, h // 2), cv2.FONT_HERSHEY_DUPLEX, 3.0, (0, 0, 0), 12)
    cv2.putText(view, word, ((w - size[0]) // 2, h // 2), cv2.FONT_HERSHEY_DUPLEX, 3.0, (255, 255, 255), 6)
    for k, t in enumerate(lines):
        sz = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        y = h // 2 + 60 + 40 * k
        cv2.putText(view, t, ((w - sz[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(view, t, ((w - sz[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", help="錄製者代號，例如 chuyi")
    ap.add_argument("--session", help="A = 驗證；B / 其他組員 = 最終測試")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--words", nargs="+", default=DEMO30)
    ap.add_argument("--camera", default="0", help="攝影機編號或影片路徑")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-reference", action="store_true", help="不播放參考影片")
    ap.add_argument("--self-check", action="store_true", help="只做安裝後的自我檢查，不錄製")
    ap.add_argument("--no-window", action="store_true", help="自我檢查時跳過視窗（只在沒有螢幕的伺服器測試用）")
    ap.add_argument("--model-set", default="v1", choices=["v1", "v2", "msasl"],
                    help="v2 = v2 webcam 驗證（見檔頭）；msasl = 只影響 --self-check；預設 v1 行為不變")
    ap.add_argument("--practice-first", action="store_true", help="v2：每個詞第 1 次之前先練習（不錄）")
    ap.add_argument("--edge-check", action="store_true", help="v2：取景檢查（手碰到畫面邊緣就提示）")
    ap.add_argument("--show-pred", action="store_true", help="v2：每段存檔後顯示前 5 名（只用在練習 session）")
    ap.add_argument("--v2-models", default="all", choices=["all", "seed0"], help="v2：6 個模型（all）或 seed 0 的 2 個")
    a = ap.parse_args()
    v2 = a.model_set == "v2"
    if not v2 and (a.practice_first or a.edge_check or a.show_pred):
        ap.error("--practice-first、--edge-check、--show-pred 只能配 --model-set v2")
    if v2 and a.words == DEMO30:
        ap.error("--model-set v2 需要 --words（v2 驗證的詞）")
    if a.self_check:
        sys.exit(0 if self_check(a.camera, a.width, a.height, window=not a.no_window, model_set=a.model_set,
                                 words=a.words if v2 else None) else 1)
    if not (a.signer and a.session):
        ap.error("錄製時需要 --signer 與 --session")
    from aslcv.keypoints import Extractor

    out_dir = ROOT / f"data/webcam/{a.signer}/session{a.session}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def open_log(name, header):
        path = out_dir / name
        new = not path.exists()
        f = open(path, "a", newline=""); w = csv.writer(f)
        if new:
            w.writerow(header)
        return f, w
    log, logw = open_log("log.csv", ["file", "gloss", "rep", "frames", "seconds", "fps", "preview_frames",
                                     "hand_detect", "time", "camera"])
    rej, rejw = open_log("rejects.csv", ["gloss", "rep", "frames", "seconds", "hand_detect", "reason", "time", "camera"])

    # 每輪 30 詞打亂；種子由 signer + session 決定，順序存檔，中斷後重跑照同一順序
    order_path = out_dir / "order.csv"
    if v2:  # v2：照給的詞順序，每個詞連續 --reps 次，不打亂、不寫 order.csv
        queue = [(str(g), r) for g in a.words for r in range(1, a.reps + 1)]
    elif order_path.exists():
        queue = [(row["gloss"], int(row["rep"])) for row in csv.DictReader(open(order_path))]
    else:
        rng = np.random.default_rng(zlib.crc32(f"{a.signer}/{a.session}".encode()))
        queue = [(str(g), r) for r in range(1, a.reps + 1) for g in rng.permutation(a.words)]
        with open(order_path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["round_pos", "gloss", "rep"])
            w.writerows([(i, g, r) for i, (g, r) in enumerate(queue)])
    queue = [(g, r) for g, r in queue if not (out_dir / f"{g}_{r}.mp4").exists()]  # 可中斷後續錄

    ref_dir = ROOT / ("data/reference_v2" if v2 else "data/reference")
    v2_models = None
    if a.show_pred:
        from aslcv.v2 import SEED0, load_v2, predict_kp
        v2_models = load_v2(SEED0 if a.v2_models == "seed0" else None)
    cam = RecordingCapture(a.camera, a.width, a.height)
    ex = Extractor()
    i, recording, last_saved, played, msg = 0, False, None, None, ""
    rec_hands, rec_kp, rec_edge = [], [], []
    practiced = set() if a.practice_first else None  # 已練習過的詞
    while i < len(queue):
        gloss, rep = queue[i]
        ref = ref_dir / f"{gloss}.mp4"
        if played != (gloss, rep) and not recording and not a.no_reference and ref.exists():
            play_reference(ref, WIN, gloss.upper())  # 每一段開始前都播
            played = (gloss, rep)
        got = cam.latest_frame()
        if got is None:
            print("讀不到攝影機畫面"); break
        frame, t = got
        hands, score, pose = ex.process_frame(frame, t * 1000)  # 只用最新一幀（跳幀）
        touch = a.edge_check and hand_touches_edge(hands)
        if recording:
            rec_hands.append(bool((~np.isnan(hands[:, 0, 0])).any()))
            rec_kp.append((hands, score, pose)); rec_edge.append(touch)
        view = draw_preview(frame, hands, rec=recording, lines=[
            f"[{i + 1}/{len(queue)}] round {rep}/{a.reps}  {'REC' if recording else ''}",
            "space=start/stop  p=replay reference  r=redo last  n=skip  q=quit"])
        if a.edge_check:
            draw_edge(view, touch)
        practicing = practiced is not None and gloss not in practiced and rep == 1
        if practicing:
            view = big_word(view, gloss.upper(), ["PRACTICE (not recorded): sign it a few times",
                                                  "press ENTER when ready to record, p = replay reference"])
        elif not recording:
            view = big_word(view, gloss.upper(), [msg] if msg else ["press SPACE to start, press again when done"])
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF

        if practicing:
            if key in (13, 10):
                practiced.add(gloss); played = None  # 練習完，正式第 1 次前再播一次參考影片（同 A/B）
            elif key == ord("p") and ref.exists():
                play_reference(ref, WIN, gloss.upper())
            elif key == ord("q"):
                break
            continue
        if key == ord(" "):
            stem = out_dir / f"{gloss}_{rep}"
            tmp = stem.with_name(stem.name + ".tmp.mp4")
            if not recording:
                cam.start(tmp); recording, rec_hands, rec_kp, rec_edge, msg = True, [], [], [], ""
            else:
                stamps = cam.stop(); recording = False
                n = len(stamps); secs = stamps[-1] - stamps[0] if n > 1 else 0.0
                det = float(np.mean(rec_hands)) if rec_hands else 0.0
                reason = ("too short" if secs < MIN_SECONDS else "") or ("hands not detected" if det < MIN_HAND else "")
                if reason:
                    tmp.unlink(missing_ok=True)
                    rejw.writerow([gloss, rep, n, round(secs, 2), round(det, 3), reason, time.strftime("%F %T"), a.camera])
                    rej.flush()
                    msg = (f"TOO SHORT ({secs:.1f}s < {MIN_SECONDS:.0f}s) - sign again" if reason == "too short"
                           else f"HANDS NOT DETECTED ({det:.0%} < {MIN_HAND:.0%}) - sign again")
                    print(f"不存：{gloss}_{rep}（{reason}），請重錄")
                    continue
                tmp.rename(stem.with_suffix(".mp4"))
                np.save(stem.with_name(stem.name + "_ts.npy"), np.array(stamps))
                fps = (n - 1) / secs if secs > 0 else 0.0
                logw.writerow([stem.name, gloss, rep, n, round(secs, 2), round(fps, 1), len(rec_hands), round(det, 3),
                               time.strftime("%F %T"), a.camera])
                log.flush()
                print(f"saved {stem.name}: {n} frames, {secs:.1f}s, {fps:.1f} fps, hand detected {det:.0%}（預覽 {len(rec_hands)} 幀）")
                last_saved, i, msg = i, i + 1, ""
                if a.edge_check and rec_edge:
                    msg = f"hands touched the frame edge in {np.mean(rec_edge):.0%} of frames"
                    print(f"  取景：手碰到畫面邊緣的幀 {np.mean(rec_edge):.0%}")
                if v2_models is not None and len(rec_kp) >= 5:
                    h_, s_, p_ = zip(*rec_kp)
                    kp = dict(hands=np.stack(h_), hand_score=np.stack(s_), pose=np.stack(p_),
                              fps=np.float32(len(rec_kp) / max(secs, 1e-6)), size=np.array(frame.shape[1::-1], np.float32))
                    names, probs = predict_kp(v2_models, kp)
                    top5 = ", ".join(f"{c.upper()} {q:.2f}" for c, q in zip(names[:5], probs[:5]))
                    print(f"  前 5 名（預覽關鍵點，只供確認工具）：{top5}")
                    msg = (msg + " | " if msg else "") + "top-5: " + " ".join(c.upper() for c in names[:5])
        elif key == ord("p") and not recording and ref.exists():
            play_reference(ref, WIN, gloss.upper())
        elif key == ord("r") and not recording and last_saved is not None:
            g, r = queue[last_saved]
            (out_dir / f"{g}_{r}.mp4").unlink(missing_ok=True)
            (out_dir / f"{g}_{r}_ts.npy").unlink(missing_ok=True)
            print(f"重錄 {g}_{r}")
            i, last_saved, played = last_saved, None, None
        elif key == ord("n") and not recording:
            i += 1
        elif key == ord("q"):
            if recording:
                cam.stop()
                (out_dir / f"{gloss}_{rep}.tmp.mp4").unlink(missing_ok=True)
            break

    cam.close(); ex.close(); cv2.destroyAllWindows(); log.close(); rej.close()
    print(f"完成；檔案在 {out_dir}")


if __name__ == "__main__":
    main()
