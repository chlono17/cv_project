"""即時 demo（筆電）：逐詞比劃 → 辨識前三名 → 比劃者確認 → LLM 造句。設計見 STATUS.md「Demo 設計」。

  python scripts/demo.py                          # 一般模式：Enter 確認第 1 名，2 / 3 改選（GRU + Transformer 機率平均）
  python scripts/demo.py --model models/final/gru_demo30_a2d.pt   # 只用一個模型（備案、除錯）
  python scripts/demo.py --confirm strict         # 退路模式：每個詞都要按 1 / 2 / 3 明確選
  python scripts/demo.py --replay data/webcam/chuyi/sessionA   # 重播模式：空白鍵依序載入存好的 .npz（現場攝影機出問題時）
  python scripts/demo.py --gestures               # 加上手勢操作（A1，src/aslcv/gesture.py）；鍵盤照常可用
  python scripts/demo.py --gestures --auto-segment  # 再加自動切段（A1-2）：手舉起來開始、放下 0.6 秒結束，完全不用鍵盤
  python scripts/demo.py --gestures --steps 1 --fist  # 一步確認（手指直接確認）＋握拳刪除上一個詞（A1 擴充）
  python scripts/demo.py --gestures --cross       # 等待確認時雙手食指交叉 ✖ = 重比（搖手、r 照常可用）
  python scripts/demo.py --gestures --log outputs/x7/run01.csv --target "WANT PIZZA"   # X7：自動記錄事件
  python scripts/demo.py --llm-model qwen2.5:7b --prompt current   # LLM 備案：舊的部署設定（只出英文）
  python scripts/demo.py --gestures --auto-segment --speak --camera 1   # 上台：免鍵盤 + 念出句子（macOS say，先英文再繁中）

按鍵：空白 = 開始/結束比一個詞　Enter/1/2/3 = 確認　r = 前三名都不對，丟掉重比（畫面記一次）　d = 刪掉上一個詞
      s = 送出（LLM 造句）　c = 清空重來　q = 離開
畫面：已確認的詞序列（改選過的詞標成橘色並加 *）、「第一名猜對 X / N」、重比次數、目前這個詞的前三名與機率、LLM 句子。
      版面：上方狀態列（READY / REC / CONFIRM）、下方面板（詞序列卡片、前三名卡片與機率長條、句子）；繪圖輔助在 src/aslcv/ui.py。
      繪圖時間：設環境變數 ASL_UI_TIMING=1 會每 150 幀印一次平均（PowerShell：$env:ASL_UI_TIMING=1）；離線量測 scripts/bench_ui.py。
辨識：預設用凍結點的部署設定——GRU 與 Transformer 各自 softmax 後取平均（與 webcam_eval.py、msasl_eval.py 相同），
      啟動時檢查兩個模型檔的 sha256 等於凍結點，不同就停止。見 STATUS.md「demo 改用機率平均：事先登記」。
LLM 只造句（src/aslcv/sentence.py，README §7.1 規則）；Ollama 連不到或兩次都不合規則時，直接顯示詞序列。
      預設 qwen3.5:4b + 改良 prompt（make_sentence_v2，英文 + 繁中），thinking 關、temperature 0、seed 0、num_ctx 2048，
      與判過分的設定相同（bench_llm.py --think off；STATUS.md「X8」與 566c21e 的規則）。繁中用 OpenCV 5 的
      cv2.FontFace("sans")（內建中文字型）畫在畫面上，同時印在終端機。
手勢（--gestures，只在有攝影機時）：比詞的時候一律當手語；畫面有前三名時舉 1/2/3 根手指反白、比讚確認、搖手重比；
      詞與詞之間雙手合掌 = 送出。門檻見 STATUS.md「A1 手勢操作：事先登記」。
      --steps 1：手指直接確認第 1/2/3 名、讚 = 第 1 名（預設 2 = 上面的兩步）；--fist：詞與詞之間握拳 1 秒 = 刪除上一個詞
      （自動切段時閒置一舉手就開始錄，看不到握拳；X2 結果錄詞中不解讀握拳，請用 d 鍵）。畫面：按住進度圈、手指變色（伸直綠、彎曲灰、不確定黃）、右上角列出目前有效的手勢。
      見 STATUS.md「A1 擴充：一步／兩步確認、握拳…：事先登記」。
--log：每個事件寫一列 csv（時間、事件、狀態、內容、目前的詞序列），給 X7 量時間與錯詞；--target 是這次要比的句子。
自動切段（--auto-segment，只在有攝影機時）：閒置時手先放下，舉起來就開始錄一個詞、放下 0.6 秒就結束；錄的時候只看合掌
      （合掌 = 丟掉這段並送出）。規則見 STATUS.md「A1-2 自動切段：事先登記」。空白鍵仍可用。
錄製與 demo 共用 src/aslcv/live.py；送進 MediaPipe 的畫面不翻轉，只有預覽鏡像。
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.gesture import ControlState, finger_states, to_px  # noqa: E402
from aslcv.gesture import CROSS, FIST, ONE, PRAYER, THREE, THUMB, TWO, WAVE, GestureTracker  # noqa: E402
from aslcv.live import LiveCapture, Segment, draw_preview  # noqa: E402
from aslcv.segment import AutoSegmenter, is_active  # noqa: E402
from aslcv.preprocess import preprocess  # noqa: E402
from aslcv.sentence import make_sentence, make_sentence_v2  # noqa: E402
from aslcv.speech import Speaker  # noqa: E402
from aslcv import ui  # noqa: E402
from msasl_eval import FROZEN_SHA, sha256  # noqa: E402
from webcam_eval import MODELS, load_model, softmax  # noqa: E402

WIN = "ASL demo"
FINGER_CHAINS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]  # 拇、食、中、無名、小
STATE_COLORS = {1: (0, 200, 0), 0: (150, 150, 150), -1: (0, 220, 255)}  # BGR：伸直綠、彎曲灰、不確定黃


class EventLog:
    """X7 用：每個事件一列（相對開始的秒數、事件、狀態、內容、目前的詞序列）。path=None 時不記錄。"""

    def __init__(self, path, meta):
        self.f = self.w = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "w", newline="", encoding="utf-8"); self.w = csv.writer(self.f)
            self.w.writerow(["t", "event", "mode", "detail", "words"])
            self.t0 = time.monotonic()
            self.w.writerow([0.0, "meta", "", ";".join(f"{k}={v}" for k, v in meta.items()), ""])

    def __call__(self, event, mode, detail, st):
        if self.w:
            self.w.writerow([round(time.monotonic() - self.t0, 3), event, mode, detail, " ".join(w["word"] for w in st.words)])
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def meaning(g, steps):
    """畫面上的手勢說明（英文）。"""
    k = {ONE: 1, TWO: 2, THREE: 3}.get(g)
    if k:
        return f"{k} finger{'s' if k > 1 else ''} = " + (f"confirm #{k}" if steps == 1 else f"pick #{k}")
    return {THUMB: "thumbs-up = confirm" + (" #1" if steps == 1 else ""), WAVE: "wave = none correct, sign again",
            PRAYER: "palms together = send", FIST: "fist 1 s = delete last word",
            CROSS: "cross index fingers = none correct, sign again"}[g]


def draw_gestures(view, hands, size, valid, prog, steps):
    """手指變色、按住進度圈、右上角有效手勢卡片（預覽是鏡像，x 要翻轉）。"""
    h, w = view.shape[:2]
    k = h / 720
    if valid:
        for s in (0, 1):
            if np.isnan(hands[s, 0, 0]):
                continue
            fs, thumb = finger_states(to_px(hands[s], size))
            pts = [(int((1 - x) * w), int(y * h)) for x, y, _ in hands[s]]
            for chain, st in zip(FINGER_CHAINS, [thumb] + fs):
                for a, b in zip(chain[:-1], chain[1:]):
                    cv2.line(view, pts[a], pts[b], STATE_COLORS[st], 4, cv2.LINE_AA)
        # 右上角卡片：目前有效的手勢；正在按住的那一個標黃色
        row, fs_, pad = int(28 * k), int(17 * k), int(14 * k)
        x0, y0, x1 = w - int(410 * k), int(68 * k), w - int(14 * k)
        y1 = y0 + pad + int(22 * k) + row * len(valid) + int(6 * k)
        ui.blend_rect(view, x0, y0, x1, y1, ui.BG, 0.72)
        ui.text(view, "GESTURES", (x0 + pad, y0 + pad + int(13 * k)), ui.MUTED, int(14 * k), 700)
        for i, g in enumerate(valid):
            on = bool(prog) and prog[0] == g
            yy = y0 + pad + int(22 * k) + row * i + int(20 * k)
            cv2.circle(view, (x0 + pad + int(5 * k), yy - int(6 * k)), int(4 * k), ui.YELLOW if on else ui.MUTED, -1, cv2.LINE_AA)
            ui.text(view, meaning(g, steps), (x0 + pad + int(18 * k), yy), ui.YELLOW if on else ui.TEXT, fs_, 600 if on else 400)
    if prog:
        g, frac, pos = prog
        r = int(26 * k)
        c = (int(w - pos[0] * w / size[0]) + int(60 * k), max(int(110 * k), int(pos[1] * h / size[1]) - int(60 * k)))
        ui.ring(view, c, r, frac, ui.YELLOW)
        ui.pill(view, meaning(g, steps), c[0] + r + int(14 * k), c[1] - int(13 * k), ui.YELLOW, ui.BG, int(18 * k))
    return view


class DemoState:
    """與畫面無關的狀態（方便在沒有螢幕的環境測試）。"""

    def __init__(self, strict=False):
        self.strict, self.words, self.pending, self.sentence, self.zh = strict, [], None, None, None
        self.redos = 0  # 前三名都不對、丟掉重比的次數
        self.sel = None  # 手勢反白的候選（只用於顯示；確認時才算數）

    def set_pending(self, names, probs):
        self.pending = dict(names=list(names[:3]), probs=[float(p) for p in probs[:3]])
        self.sentence, self.zh, self.sel = None, None, None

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

    def delete_last(self):
        """刪掉上一個確認的詞（d 鍵或握拳）；有前三名等待確認時不刪。"""
        if self.pending is not None or not self.words:
            return False
        self.words.pop()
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


def top3(st):
    return " | ".join(f"{c} {p:.2f}" for c, p in zip(st.pending["names"], st.pending["probs"]))


def send(st, llm_model, prompt="improved", speaker=None):
    """把確認好的詞序列送 LLM 造句。improved = 判過分的設定（見檔頭）；current = 舊的部署設定。
    speaker（--speak）：造好之後在背景念出來；只念已經決定好的句子，不改變輸出。"""
    words = [w["word"] for w in st.words]
    zh = None
    try:
        if prompt == "improved":
            sent, zh, _ = make_sentence_v2(words, llm_model, options=dict(temperature=0, seed=0, num_ctx=2048), think=False)
        else:
            sent, _ = make_sentence(words, llm_model)
    except OSError:  # Ollama 沒開或連不到
        sent = None
    st.sentence = sent or ("[LLM unavailable] " + " ".join(w.upper() for w in words))
    st.zh = zh if sent else None  # 英文沒通過檢查時不顯示繁中
    if st.zh:
        print(f"{sent}  {st.zh}")
    if speaker is not None:
        speaker.speak(st.sentence, st.zh)


def _words_row(view, st, x, y, right, k):
    """詞序列（改選過的詞橘色 + *）與統計；放不下時只畫最後幾個，前面用 … 表示。"""
    hit, n = st.top1_hits()
    lab = int(15 * k)
    tx = ui.text(view, "WORDS", (x, y + int(14 * k)), ui.MUTED, lab, 700)
    if hit < n:
        ui.text(view, "* = changed by signer", (tx + int(14 * k), y + int(14 * k)), ui.ORANGE, lab, 600)
    ui.text(view, f"top-1 correct {hit} / {n}     re-signed {st.redos}", (right, y + int(14 * k)), ui.TEXT, int(17 * k), 600,
            align="right")
    cy, ch, fsz, pad, gap = y + int(24 * k), int(40 * k), int(24 * k), int(12 * k), int(8 * k)
    if not st.words:
        ui.text(view, "no words yet", (x, cy + int(28 * k)), ui.MUTED, int(20 * k))
        return
    chips = [(it["word"].upper() + ("*" if it["rank"] != 1 else ""), it["rank"] != 1) for it in st.words]
    widths = [ui.text_w(t, fsz, 700) + 2 * pad for t, _ in chips]
    room, start = right - x, len(chips)
    used = 0
    while start > 0 and used + widths[start - 1] + gap <= room - int(40 * k):
        start -= 1; used += widths[start] + gap
    if start > 0:  # 太多詞：前面的省略
        x = ui.text(view, "...", (x, cy + int(28 * k)), ui.MUTED, fsz, 700) + gap
    for (t, changed), cw in zip(chips[start:], widths[start:]):
        ui.round_rect(view, x, cy, x + cw, cy + ch, ui.CARD, int(10 * k))
        if changed:
            ui.round_rect(view, x, cy, x + cw, cy + ch, ui.ORANGE, int(10 * k), 2)
        ui.text(view, t, (x + pad, cy + int(29 * k)), ui.ORANGE if changed else ui.TEXT, fsz, 700)
        x += cw + gap


def _candidates(view, st, x, y, right, k, gestures, steps):
    """前三名卡片：名次、詞、機率與長條；手勢反白的候選加黃框。下面一行是操作提示。"""
    gap, ch = int(14 * k), int(68 * k)
    cw = (right - x - 2 * gap) // 3
    for i, (c, p) in enumerate(zip(st.pending["names"], st.pending["probs"])):
        cx = x + i * (cw + gap)
        ui.round_rect(view, cx, y, cx + cw, y + ch, ui.CARD, int(12 * k))
        if st.sel == i:
            ui.round_rect(view, cx, y, cx + cw, y + ch, ui.YELLOW, int(12 * k), max(2, int(3 * k)))
        bx, by, br = cx + int(30 * k), y + ch // 2, int(18 * k)
        cv2.circle(view, (bx, by), br, ui.YELLOW, -1, cv2.LINE_AA)
        ui.text(view, str(i + 1), (bx, by + int(8 * k)), (20, 20, 20), int(22 * k), 800, align="center")
        tx = cx + int(60 * k)
        pr = f"{p:.0%}"
        ui.text(view, pr, (cx + cw - int(14 * k), y + int(33 * k)), ui.YELLOW, int(24 * k), 700, align="right")
        room = cw - int(74 * k) - ui.text_w(pr, int(24 * k), 700) - int(8 * k)
        fsz = int(28 * k)
        tw = ui.text_w(c.upper(), fsz, 700)
        if tw > room:  # 長詞縮小字
            fsz = max(int(14 * k), int(fsz * room / tw))
        ui.text(view, c.upper(), (tx, y + int(33 * k)), ui.TEXT, fsz, 700)
        ui.bar(view, tx, y + int(45 * k), cw - int(74 * k), int(10 * k), p, ui.YELLOW)
    hint = ("press 1/2/3" + ("" if st.strict else " or Enter") + " to confirm, r = none correct, sign again")
    if gestures:
        hint = ("fingers 1/2/3 = confirm" if steps == 1 else "fingers 1/2/3 = pick, thumbs-up = confirm") + \
            ", wave = sign again   (" + hint + ")"
    ui.text(view, hint, (x, y + ch + int(25 * k)), ui.YELLOW, _fit(hint, int(17 * k), 400, right - x))


def _fit(s, size, weight, room):
    """一行放不下時縮小字。"""
    tw = ui.text_w(s, size, weight)
    return size if tw <= room else max(12, int(size * room / tw))


def render(view, st, rec, llm_model, gestures=False, clf="GRU+Transformer avg", steps=2):
    """上方狀態列；下方面板：詞序列與統計、前三名卡片或 LLM 句子。繪圖輔助在 src/aslcv/ui.py，只混合面板區塊。"""
    h, w = view.shape[:2]
    k = h / 720
    m = int(20 * k)
    # 上方狀態列
    bar_h = int(56 * k)
    ui.blend_rect(view, 0, 0, w, bar_h, ui.BG, 0.7)
    if rec:
        tag, col, status = "REC", ui.RED, "recording a word"
    elif st.pending:
        tag, col, status = "CONFIRM", ui.YELLOW, "confirm the word"
    else:
        tag, col, status = "READY", ui.GREEN_DOT, "space = sign a word, s = make sentence" + (" (or palms together)" if gestures else "")
    py = (bar_h - int(20 * k * 1.5)) // 2
    x = ui.pill(view, tag, m, py, (20, 20, 20) if not rec else ui.TEXT, col, int(20 * k), 800)
    cfg = f"{'strict' if st.strict else 'normal'} mode  ·  {clf}  ·  LLM {llm_model}"
    csz = _fit(cfg, int(15 * k), 400, w // 3)  # 右邊的設定最多佔三分之一寬，剩下給狀態文字
    ui.text(view, cfg, (w - m, py + int(22 * k)), ui.MUTED, csz, 400, align="right")
    room = w - m - ui.text_w(cfg, csz) - int(24 * k) - (x + int(14 * k))
    ui.text(view, status, (x + int(14 * k), py + int(22 * k)), ui.TEXT, _fit(status, int(20 * k), 600, room), 600)
    if rec:
        ui.border(view, ui.RED, max(3, int(6 * k)))
    # 下方面板：高度依內容
    pad, words_h = int(12 * k), int(70 * k)
    pend_h = int(108 * k) if st.pending else 0
    lines = [s for s in (st.sentence, st.zh) if s]
    sent_h = int(46 * k) * len(lines) + (int(6 * k) if lines else 0)
    y0 = h - (pad + words_h + pend_h + sent_h + pad)
    ui.blend_rect(view, 0, y0, w, h, ui.BG, 0.75)
    cv2.line(view, (0, y0), (w, y0), (90, 85, 80), 1)
    y = y0 + pad
    _words_row(view, st, m, y, w - m, k)
    y += words_h
    if st.pending:
        _candidates(view, st, m, y, w - m, k, gestures, steps)
        y += pend_h
    if lines:
        y += int(6 * k)
        sz = int(28 * k)
        en = st.sentence
        if en.startswith("[LLM unavailable]"):  # Ollama 連不到或不合規則：標籤 + 詞序列
            x = ui.pill(view, "LLM unavailable", m, y + int(6 * k), (20, 20, 20), ui.ORANGE, int(16 * k), 700)
            rest = en[len("[LLM unavailable]"):].strip()
            ui.text(view, rest, (x + int(14 * k), y + int(32 * k)), ui.TEXT, _fit(rest, sz, 600, w - m - x - int(14 * k)), 600)
        else:
            ui.text(view, en, (m, y + int(32 * k)), ui.GREEN, _fit(en, sz, 600, w - 2 * m), 600)
        if st.zh:
            y += int(46 * k)
            ui.text(view, st.zh, (m, y + int(32 * k)), ui.GREEN, _fit(st.zh, sz, 600, w - 2 * m), 600)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="只用這一個模型檔（備案、除錯）；預設 = 凍結點的 GRU + Transformer 機率平均")
    ap.add_argument("--confirm", default="normal", choices=["normal", "strict"])
    ap.add_argument("--llm-model", default="qwen3.5:4b", help="本機 Ollama 模型名稱")
    ap.add_argument("--prompt", default="improved", choices=["improved", "current"],
                    help="improved = 改良 prompt（英文 + 繁中，預設）；current = 舊 prompt（只出英文，備案配 qwen2.5:7b）")
    ap.add_argument("--replay", help="重播模式：依序載入這個資料夾裡的 .npz，不開攝影機")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--gestures", action="store_true", help="加上手勢操作（只在有攝影機時；鍵盤照常可用）")
    ap.add_argument("--auto-segment", action="store_true", help="自動切段：手舉起來開始、放下結束（只在有攝影機時）")
    ap.add_argument("--steps", type=int, default=2, choices=[1, 2], help="手勢確認：2 = 手指反白、讚確認（預設）；1 = 手指直接確認")
    ap.add_argument("--fist", action="store_true", help="詞與詞之間握拳 1 秒 = 刪除上一個詞（按鍵切段時有效）")
    ap.add_argument("--cross", action="store_true", help="等待確認時雙手食指交叉 = 三個都不對、重比（搖手與 r 照常可用）")
    ap.add_argument("--log", help="X7：事件記錄 csv 的路徑")
    ap.add_argument("--target", default="", help="X7：這次要比的句子（只寫進記錄）")
    ap.add_argument("--speak", action="store_true", help="LLM 造好句子後用 macOS 的 say 念出來（先英文、再繁中；預設關）")
    ap.add_argument("--en-voice", default="Samantha", help="--speak 的英文聲音（say -v '?' 可列出）")
    ap.add_argument("--zh-voice", default="Meijia", help="--speak 的繁中聲音（台灣中文：Meijia）")
    a = ap.parse_args()
    model = load_models(a.model)
    speaker = Speaker(True, a.en_voice, a.zh_voice) if a.speak else None
    clf = " + ".join(model) + (" avg" if len(model) > 1 else " only")
    st = DemoState(strict=a.confirm == "strict")
    replay = sorted(Path(a.replay).glob("*.npz")) if a.replay else None
    cam = None if replay else LiveCapture(a.camera)
    seg, blank, ctl = None, np.zeros((720, 1280, 3), np.uint8), None
    auto, pray, was_idle = (AutoSegmenter() if a.auto_segment and cam else None), None, True
    log = EventLog(a.log, dict(target=a.target, steps=a.steps, fist=a.fist, cross=a.cross, gestures=a.gestures, auto_segment=a.auto_segment,
                               confirm=a.confirm, clf=clf, llm=a.llm_model, prompt=a.prompt))
    mode = "idle"
    timer = ui.FrameTimer(bool(os.environ.get("ASL_UI_TIMING")))  # 設 ASL_UI_TIMING=1：每 150 幀印一次繪圖時間
    while True:
        t_draw = 0.0
        if cam:
            got = cam.read()
            if got is None:
                print("讀不到攝影機畫面"); break
            frame, hands, score, pose = got
            if seg is not None:
                seg.add(frame, hands, score, pose, keep_frame=False)
            view = draw_preview(frame, hands)
            now = time.monotonic()
            size = (frame.shape[1], frame.shape[0])
            if auto:
                idle = st.pending is None and seg is None
                if idle and not was_idle:
                    auto.reset()  # 剛確認／重比完：手要先放下才會開始下一個詞
                was_idle = idle
                if idle:
                    ev = auto.update(is_active(hands), (hands, score, pose, now), now)
                    if ev and ev[0] == "start":
                        pray = GestureTracker(size, only=(PRAYER,))  # X2：握拳在錄詞中誤觸太多（A 2.67% > 2%），只看合掌
                        log("seg_start", "sign", "auto", st)
                    elif ev and ev[0] == "end" and len(ev[1]) >= 5:
                        h_, s_, p_, t_ = zip(*ev[1])
                        kp = dict(hands=np.stack(h_), hand_score=np.stack(s_), pose=np.stack(p_),
                                  fps=np.float32((len(t_) - 1) / max(t_[-1] - t_[0], 1e-6)),
                                  size=np.array((frame.shape[1], frame.shape[0]), np.float32))
                        st.set_pending(*predict(model, kp))
                        log("pending", "await", top3(st), st)
                    g = pray.update(hands, now) if auto.recording() else None  # 錄的時候只看合掌
                    if g == PRAYER:
                        auto.cancel()
                        log("gesture", "sign", "prayer: segment dropped", st)
                        if st.words:
                            send(st, a.llm_model, a.prompt, speaker); log("send", "idle", st.sentence, st)
            rec = seg is not None or (auto is not None and auto.recording())
            mode = "sign" if rec else "await" if st.pending else "idle"
            if a.gestures:
                if ctl is None:
                    ctl = ControlState(size, strict=st.strict, steps=a.steps, fist=a.fist, cross=a.cross)
                if mode != ctl.mode:  # 鍵盤操作也會改變狀態，每幀同步
                    ctl.set_mode(mode, now)
                act = ctl.step(hands, now)
                if act and act[0] == "select":
                    st.sel = act[1]; log("select", mode, act[1] + 1, st)
                elif act and act[0] == "confirm":
                    k = act[1]; word = st.pending["names"][k]
                    if st.confirm(k):
                        log("confirm", mode, f"gesture #{k + 1} {word}", st)
                elif act and act[0] == "redo":
                    st.redo(); log("redo", mode, "gesture", st)
                elif act and act[0] == "send" and st.words:
                    send(st, a.llm_model, a.prompt, speaker); log("send", mode, st.sentence, st)
                elif act and act[0] == "delete" and st.delete_last():
                    log("delete", mode, "gesture", st)
                pr = ctl.progress(now)
                if pr is None and pray is not None and auto is not None and auto.recording():
                    pr = pray.progress()  # 自動切段錄詞中：合掌的進度
                t0 = time.perf_counter()
                view = draw_gestures(view, hands, size, ctl.valid(), pr, a.steps)
                t_draw += time.perf_counter() - t0
        else:
            view = blank.copy()
        t0 = time.perf_counter()
        view = render(view, st, seg is not None or bool(auto and auto.recording()), a.llm_model, gestures=bool(ctl), clf=clf,
                      steps=a.steps)
        timer.add(t_draw + time.perf_counter() - t0)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and st.pending is None:
            if replay:  # 重播：直接載入下一段
                if replay:
                    kp = dict(np.load(replay.pop(0))); st.set_pending(*predict(model, kp))
                    log("pending", "await", top3(st), st)
            elif seg is None:
                if not (auto and auto.recording()):  # 自動切段正在錄：空白鍵不另開一段
                    seg = Segment(); log("seg_start", "sign", "key", st)
            else:
                s, seg = seg, None
                if len(s) >= 5:
                    st.set_pending(*predict(model, s.kp((frame.shape[1], frame.shape[0]))))
                    log("pending", "await", top3(st), st)
                else:
                    log("seg_short", "idle", len(s), st)
        elif key in (13, 10):
            word = st.pending["names"][0] if st.pending else ""
            if st.confirm(None):
                log("confirm", mode, f"key #1 {word}", st)
        elif key in (ord("1"), ord("2"), ord("3")):
            k = key - ord("1"); word = st.pending["names"][k] if st.pending else ""
            if st.confirm(k):
                log("confirm", mode, f"key #{k + 1} {word}", st)
        elif key == ord("r"):
            if st.redo():
                log("redo", mode, "key", st)
        elif key == ord("d"):
            if st.delete_last():
                log("delete", mode, "key", st)
        elif key == ord("c"):
            st = DemoState(strict=st.strict); log("clear", mode, "key", st)
        elif key == ord("s") and st.words and st.pending is None:
            send(st, a.llm_model, a.prompt, speaker); log("send", mode, st.sentence, st)
        elif key == ord("q"):
            log("quit", mode, "", st)
            break
    log.close()
    if speaker is not None:
        speaker.stop()
    if cam:
        cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
