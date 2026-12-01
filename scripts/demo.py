"""即時 demo（筆電）：逐詞比劃 → 辨識前三名 → 比劃者確認 → LLM 造句。設計見 STATUS.md「Demo 設計」。

  python scripts/demo.py                          # 一般模式：Enter 確認第 1 名，2 / 3 改選（GRU + Transformer 機率平均）
  python scripts/demo.py --model models/final/gru_demo30_a2d.pt   # 只用一個模型（備案、除錯）
  python scripts/demo.py --confirm strict         # 退路模式：每個詞都要按 1 / 2 / 3 明確選
  python scripts/demo.py --replay data/webcam/chuyi/sessionA   # 重播模式：空白鍵依序載入存好的 .npz（現場攝影機出問題時）
  python scripts/demo.py --gestures               # 加上手勢操作（A1，src/aslcv/gesture.py）；鍵盤照常可用
  python scripts/demo.py --gestures --auto-segment  # 再加自動切段（A1-2）：手舉起來開始、放下 0.6 秒結束，完全不用鍵盤

按鍵：空白 = 開始/結束比一個詞　Enter/1/2/3 = 確認　r = 前三名都不對，丟掉重比（畫面記一次）　d = 刪掉上一個詞
      s = 送出（LLM 造句）　c = 清空重來　q = 離開
畫面：已確認的詞序列（改選過的詞標成橘色並加 *）、「第一名猜對 X / N」、重比次數、目前這個詞的前三名與機率、LLM 句子。
辨識：預設用凍結點的部署設定——GRU 與 Transformer 各自 softmax 後取平均（與 webcam_eval.py、msasl_eval.py 相同），
      啟動時檢查兩個模型檔的 sha256 等於凍結點，不同就停止。見 STATUS.md「demo 改用機率平均：事先登記」。
LLM 只造句（src/aslcv/sentence.py，README §7.1 規則）；Ollama 連不到或兩次都不合規則時，直接顯示詞序列。
手勢（--gestures，只在有攝影機時）：比詞的時候一律當手語；畫面有前三名時舉 1/2/3 根手指反白、比讚確認、搖手重比；
      詞與詞之間雙手合掌 = 送出。門檻見 STATUS.md「A1 手勢操作：事先登記」。
自動切段（--auto-segment，只在有攝影機時）：閒置時手先放下，舉起來就開始錄一個詞、放下 0.6 秒就結束；錄的時候只看合掌
      （合掌 = 丟掉這段並送出）。規則見 STATUS.md「A1-2 自動切段：事先登記」。空白鍵仍可用。
錄製與 demo 共用 src/aslcv/live.py；送進 MediaPipe 的畫面不翻轉，只有預覽鏡像。
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.gesture import ControlState  # noqa: E402
from aslcv.gesture import PRAYER, GestureTracker  # noqa: E402
from aslcv.live import LiveCapture, Segment, draw_preview  # noqa: E402
from aslcv.segment import AutoSegmenter, is_active  # noqa: E402
from aslcv.preprocess import preprocess  # noqa: E402
from aslcv.sentence import make_sentence  # noqa: E402
from msasl_eval import FROZEN_SHA, sha256  # noqa: E402
from webcam_eval import MODELS, load_model, softmax  # noqa: E402

WIN = "ASL demo"


class DemoState:
    """與畫面無關的狀態（方便在沒有螢幕的環境測試）。"""

    def __init__(self, strict=False):
        self.strict, self.words, self.pending, self.sentence = strict, [], None, None
        self.redos = 0  # 前三名都不對、丟掉重比的次數
        self.sel = None  # 手勢反白的候選（只用於顯示；確認時才算數）

    def set_pending(self, names, probs):
        self.pending = dict(names=list(names[:3]), probs=[float(p) for p in probs[:3]])
        self.sentence, self.sel = None, None

    def confirm(self, k):
        """k = 0/1/2（第幾名）；一般模式 Enter 傳 None = 第 1 名；退路模式不接受 None。"""
        if self.pending is None or (k is None and self.strict):
            return False
        k = 0 if k is None else k
        self.words.append(dict(word=self.pending["names"][k], rank=k + 1, top1=self.pending["names"][0]))
        self.pending, self.sel = None, None
        return True

    def redo(self):
        """前三名都不對：丟掉這個詞、記一次重比。"""
        if self.pending is None:
            return False
        self.pending, self.redos, self.sel = None, self.redos + 1, None
        return True

    def top1_hits(self):
        return sum(w["rank"] == 1 for w in self.words), len(self.words)


def load_models(path=None):
    """不指定 path：凍結點的 GRU + Transformer（先檢查 sha256）；指定：只用那一個模型。"""
    if path:
        return {Path(path).stem: load_model(path)}
    for name, rel in MODELS.items():
        if not sha256(ROOT / rel).startswith(FROZEN_SHA[name]):
            sys.exit(f"{rel} 的 sha256 與凍結點（{FROZEN_SHA[name]}…）不同，停止")
    models = {name: load_model(ROOT / rel) for name, rel in MODELS.items()}
    assert len({tuple(m[4]) for m in models.values()}) == 1, "各模型詞表需一致"
    return models


def predict(models, kp):
    """各模型 softmax 後取平均（只有一個模型時就是它自己），回傳依機率排序的 (詞, 機率)。"""
    probs = []
    for net, cfg, mu, sd, _ in models.values():
        x = preprocess(kp, cfg)
        with torch.no_grad():
            probs.append(softmax(net(torch.tensor((x - mu) / sd, dtype=torch.float32)[None])[0].numpy()))
    p = np.mean(probs, 0)
    order = np.argsort(-p)
    return np.array(next(iter(models.values()))[4])[order], p[order]


def send(st, llm_model):
    """把確認好的詞序列送 LLM 造句。"""
    words = [w["word"] for w in st.words]
    try:
        sent, _ = make_sentence(words, llm_model)
    except OSError:  # Ollama 沒開或連不到
        sent = None
    st.sentence = sent or ("[LLM unavailable] " + " ".join(w.upper() for w in words))


def render(view, st, rec, llm_model, gestures=False, clf="GRU+Transformer avg"):
    h, w = view.shape[:2]
    ov = view.copy(); cv2.rectangle(ov, (0, h - 190), (w, h), (0, 0, 0), -1); view = cv2.addWeighted(ov, 0.55, view, 0.45, 0)
    x = 20
    for item in st.words:  # 詞序列：改選過的詞橘色 + *
        txt = item["word"].upper() + ("*" if item["rank"] != 1 else "")
        col = (0, 140, 255) if item["rank"] != 1 else (255, 255, 255)
        cv2.putText(view, txt, (x, h - 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
        x += cv2.getTextSize(txt + " ", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
    hit, n = st.top1_hits()
    cv2.putText(view, f"top-1 correct {hit}/{n}   re-signed {st.redos}" + ("   (* = changed by signer)" if hit < n else ""), (20, h - 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if st.pending:
        x = 20
        for i, (c, p) in enumerate(zip(st.pending["names"], st.pending["probs"])):
            txt = f"{i + 1} {c.upper()} {p:.0%}"
            if st.sel == i:  # 手勢反白
                tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
                cv2.rectangle(view, (x - 6, h - 100), (x + tw + 6, h - 65), (0, 255, 255), 2)
            cv2.putText(view, txt, (x, h - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            x += cv2.getTextSize(txt + "   ", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
        hint = ("press 1/2/3" + ("" if st.strict else " or Enter") + " to confirm, r = none correct, sign again")
        if gestures:
            hint = "fingers 1/2/3 = pick, thumbs-up = confirm, wave = sign again   (" + hint + ")"
        cv2.putText(view, hint, (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    if st.sentence:
        cv2.putText(view, st.sentence, (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 255, 120), 2)
    status = "REC" if rec else ("confirm the word" if st.pending else "space = sign a word, s = make sentence"
                                + (" (or palms together)" if gestures else ""))
    cv2.putText(view, f"{status}   [{'strict' if st.strict else 'normal'} mode, {clf}, LLM {llm_model}]", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if rec else (0, 200, 0), 2)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="只用這一個模型檔（備案、除錯）；預設 = 凍結點的 GRU + Transformer 機率平均")
    ap.add_argument("--confirm", default="normal", choices=["normal", "strict"])
    ap.add_argument("--llm-model", default="qwen2.5:7b", help="本機 Ollama 模型名稱")
    ap.add_argument("--replay", help="重播模式：依序載入這個資料夾裡的 .npz，不開攝影機")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--gestures", action="store_true", help="加上手勢操作（只在有攝影機時；鍵盤照常可用）")
    ap.add_argument("--auto-segment", action="store_true", help="自動切段：手舉起來開始、放下結束（只在有攝影機時）")
    a = ap.parse_args()
    model = load_models(a.model)
    clf = " + ".join(model) + (" avg" if len(model) > 1 else " only")
    st = DemoState(strict=a.confirm == "strict")
    replay = sorted(Path(a.replay).glob("*.npz")) if a.replay else None
    cam = None if replay else LiveCapture(a.camera)
    seg, blank, ctl = None, np.zeros((720, 1280, 3), np.uint8), None
    auto, pray, was_idle = (AutoSegmenter() if a.auto_segment and cam else None), None, True
    while True:
        if cam:
            got = cam.read()
            if got is None:
                print("讀不到攝影機畫面"); break
            frame, hands, score, pose = got
            if seg is not None:
                seg.add(frame, hands, score, pose, keep_frame=False)
            view = draw_preview(frame, hands)
            now = time.monotonic()
            if auto:
                idle = st.pending is None and seg is None
                if idle and not was_idle:
                    auto.reset()  # 剛確認／重比完：手要先放下才會開始下一個詞
                was_idle = idle
                if idle:
                    ev = auto.update(is_active(hands), (hands, score, pose, now), now)
                    if ev and ev[0] == "start":
                        pray = GestureTracker((frame.shape[1], frame.shape[0]), only=(PRAYER,))
                    elif ev and ev[0] == "end" and len(ev[1]) >= 5:
                        h_, s_, p_, t_ = zip(*ev[1])
                        kp = dict(hands=np.stack(h_), hand_score=np.stack(s_), pose=np.stack(p_),
                                  fps=np.float32((len(t_) - 1) / max(t_[-1] - t_[0], 1e-6)),
                                  size=np.array((frame.shape[1], frame.shape[0]), np.float32))
                        st.set_pending(*predict(model, kp))
                    if auto.recording() and pray.update(hands, now) == PRAYER:  # 錄的時候只看合掌
                        auto.cancel()
                        if st.words:
                            send(st, a.llm_model)
            if a.gestures:
                if ctl is None:
                    ctl = ControlState((frame.shape[1], frame.shape[0]), strict=st.strict)
                rec = seg is not None or (auto is not None and auto.recording())
                mode = "sign" if rec else "await" if st.pending else "idle"
                if mode != ctl.mode:  # 鍵盤操作也會改變狀態，每幀同步
                    ctl.set_mode(mode, now)
                act = ctl.step(hands, now)
                if act and act[0] == "select":
                    st.sel = act[1]
                elif act and act[0] == "confirm":
                    st.confirm(act[1])
                elif act and act[0] == "redo":
                    st.redo()
                elif act and act[0] == "send" and st.words:
                    send(st, a.llm_model)
        else:
            view = blank.copy()
        cv2.imshow(WIN, render(view, st, seg is not None or bool(auto and auto.recording()), a.llm_model, gestures=bool(ctl), clf=clf))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and st.pending is None:
            if replay:  # 重播：直接載入下一段
                if replay:
                    kp = dict(np.load(replay.pop(0))); st.set_pending(*predict(model, kp))
            elif seg is None:
                if not (auto and auto.recording()):  # 自動切段正在錄：空白鍵不另開一段
                    seg = Segment()
            else:
                s, seg = seg, None
                if len(s) >= 5:
                    st.set_pending(*predict(model, s.kp((frame.shape[1], frame.shape[0]))))
        elif key in (13, 10):
            st.confirm(None)
        elif key in (ord("1"), ord("2"), ord("3")):
            st.confirm(key - ord("1"))
        elif key == ord("r"):
            st.redo()
        elif key == ord("d") and st.words and st.pending is None:
            st.words.pop()
        elif key == ord("c"):
            st = DemoState(strict=st.strict)
        elif key == ord("s") and st.words and st.pending is None:
            send(st, a.llm_model)
        elif key == ord("q"):
            break
    if cam:
        cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
