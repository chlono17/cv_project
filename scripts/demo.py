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
      版面：上方漸層狀態列（READY / REC 計時 / CONFIRM）、手的四角框、下方漸層面板（詞序列卡片、前三名卡片與漸層機率條、句子）；
      錄製中畫面四角紅色括號；剛確認的詞閃一下。繪圖輔助在 src/aslcv/ui.py。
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
import math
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
        # 右上角玻璃卡片：目前有效的手勢；正在按住的那一個金色、左邊一條金線
        row, pad = int(30 * k), int(16 * k)
        x0, y0, x1 = w - int(400 * k), int(84 * k), w - int(20 * k)
        y1 = y0 + int(44 * k) + row * len(valid) + int(8 * k)
        ui.glass(view, x0, y0, x1, y1, int(14 * k))
        ui.label(view, "GESTURES", (x0 + pad, y0 + int(28 * k)), ui.MUTED, int(13 * k))
        for i, g in enumerate(valid):
            on = bool(prog) and prog[0] == g
            yy = y0 + int(44 * k) + row * i
            if on:
                ui.blend_rect(view, x0 + 1, yy, x1 - 1, yy + row - int(2 * k), ui.GOLD, 0.12)
                cv2.line(view, (x0 + 1, yy + int(4 * k)), (x0 + 1, yy + row - int(6 * k)), ui.GOLD, max(2, int(3 * k)))
            ui.text(view, meaning(g, steps), (x0 + pad, yy + int(21 * k)), ui.GOLD if on else ui.SOFT, int(17 * k), 600 if on else 400)
    if prog:
        g, frac, pos = prog
        r = int(24 * k)
        c = (int(w - pos[0] * w / size[0]) + int(64 * k), max(int(120 * k), int(pos[1] * h / size[1]) - int(64 * k)))
        ui.ring(view, c, r, frac, ui.GOLD)
        s, sz = meaning(g, steps), int(17 * k)
        px, py = c[0] + r + int(18 * k), c[1] - int(sz * 0.8)
        ui.pill(view, s, px, py, ui.GOLD, ui.BG, sz, 600, pad=int(16 * k), edge=ui.GOLD)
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


_MOTION = ui.Motion()  # 畫面用的時間狀態（錄製計時、剛確認的詞閃一下）；只影響畫面


def _stat(view, lab, val, right, base, k):
    """右對齊的「標籤 + 數字」；回傳左端 x。"""
    ui.text(view, val, (right, base), ui.TEXT, int(22 * k), 700, align="right")
    vw = ui.text_w(val, int(22 * k), 700)
    return ui.label(view, lab, (right - vw - int(10 * k), base - int(2 * k)), ui.MUTED, int(12 * k), align="right")


def _words_row(view, st, x, y, right, k, now):
    """詞序列（改選過的詞橘色 + *、剛確認的詞閃一下）與統計；放不下時只畫最後幾個，前面用 ... 表示。"""
    hit, n = st.top1_hits()
    base = y + int(16 * k)
    tx = ui.label(view, "WORDS", (x, base), ui.MUTED, int(13 * k))
    if hit < n:
        ui.text(view, "*  changed by signer", (tx + int(16 * k), base), ui.ORANGE, int(14 * k), 600)
    lx = _stat(view, "RE-SIGNED", str(st.redos), right, base + int(4 * k), k)
    _stat(view, "TOP-1 CORRECT", f"{hit} / {n}", lx - int(26 * k), base + int(4 * k), k)
    cy, ch, fsz, pad, gap = y + int(28 * k), int(42 * k), int(24 * k), int(14 * k), int(8 * k)
    if not st.words:
        ui.text(view, "no words yet", (x, cy + int(29 * k)), ui.MUTED, int(20 * k))
        return
    chips = [(it["word"].upper() + ("*" if it["rank"] != 1 else ""), it["rank"] != 1) for it in st.words]
    widths = [ui.text_w(t, fsz, 700) + 2 * pad for t, _ in chips]
    room, start, used = right - x, len(chips), 0
    while start > 0 and used + widths[start - 1] + gap <= room - int(40 * k):
        start -= 1; used += widths[start] + gap
    if start > 0:  # 太多詞：前面的省略
        x = ui.text(view, "...", (x, cy + int(29 * k)), ui.MUTED, fsz, 700) + gap
    fl = _MOTION.flash(now)
    last = len(chips) - 1
    for i, ((t, changed), cw) in enumerate(zip(chips[start:], widths[start:]), start):
        edge = ui.ORANGE if changed else ui.HAIR
        if i == last and fl > 0:  # 剛確認：外框由薄荷綠淡回原色
            edge = ui.mix(edge, ui.MINT, fl)
        ui.card(view, x, cy, x + cw, cy + ch, int(10 * k), ui.CARD, edge, 2 if changed or (i == last and fl > 0) else 1)
        ui.text(view, t, (x + pad, cy + int(30 * k)), ui.ORANGE if changed else ui.TEXT, fsz, 700)
        x += cw + gap


def _candidates(view, st, x, y, right, k, gestures, steps):
    """前三名卡片：名次、詞、機率與漸層長條；手勢反白的候選金框 + 柔光。下面一行是操作提示。"""
    gap, ch = int(14 * k), int(70 * k)
    cw = (right - x - 2 * gap) // 3
    for i, (c, p) in enumerate(zip(st.pending["names"], st.pending["probs"])):
        cx = x + i * (cw + gap)
        on = st.sel == i
        if on:
            ui.glow(view, cx, y, cx + cw, y + ch, ui.GOLD, int(14 * k), int(12 * k))
        ui.card(view, cx, y, cx + cw, y + ch, int(14 * k), ui.CARD, ui.GOLD if on else ui.HAIR, 2 if on else 1)
        bx, by, br = cx + int(32 * k), y + ch // 2, int(17 * k)
        if on:
            cv2.circle(view, (bx, by), br, ui.GOLD, -1, cv2.LINE_AA)
        else:
            cv2.circle(view, (bx, by), br, ui.GOLD, max(1, int(2 * k)), cv2.LINE_AA)
        ui.text(view, str(i + 1), (bx, by + int(7 * k)), ui.DARK if on else ui.GOLD, int(19 * k), 800, align="center")
        tx = cx + int(64 * k)
        pr = f"{p:.0%}"
        ui.text(view, pr, (cx + cw - int(16 * k), y + int(34 * k)), ui.GOLD, int(22 * k), 700, align="right")
        room = cw - int(80 * k) - ui.text_w(pr, int(22 * k), 700) - int(10 * k)
        ui.text(view, c.upper(), (tx, y + int(34 * k)), ui.TEXT, ui.fit(c.upper(), int(26 * k), 700, room, int(14 * k)), 700)
        ui.grad_bar(view, tx, y + int(46 * k), cw - int(80 * k), max(4, int(8 * k)), p)
    hint = ("press 1/2/3" + ("" if st.strict else " or Enter") + " to confirm, r = none correct, sign again")
    if gestures:
        hint = ("fingers 1/2/3 = confirm" if steps == 1 else "fingers 1/2/3 = pick, thumbs-up = confirm") + \
            ", wave = sign again   (" + hint + ")"
    ui.text(view, hint, (x, y + ch + int(26 * k)), ui.SOFT, ui.fit(hint, int(16 * k), 400, right - x))


def _hand_boxes(view, hands, color, k):
    """每隻偵測到的手畫四角括號框（預覽是鏡像，x 要翻轉）。"""
    if hands is None:
        return
    h, w = view.shape[:2]
    for s in range(hands.shape[0]):
        if np.isnan(hands[s, 0, 0]):
            continue
        xs, ys = (1 - hands[s, :, 0]) * w, hands[s, :, 1] * h
        p = int(18 * k)
        ui.corners(view, xs.min() - p, ys.min() - p, xs.max() + p, ys.max() + p, color, int(20 * k), max(2, int(2 * k)))


def render(view, st, rec, llm_model, gestures=False, clf="GRU+Transformer avg", steps=2, hands=None):
    """上方狀態列；下方面板：詞序列與統計、前三名卡片或 LLM 句子；手的四角框。
    繪圖輔助在 src/aslcv/ui.py；半透明與漸層只混合需要的區塊。hands 只用來畫手的框。"""
    h, w = view.shape[:2]
    k = h / 720
    m = int(28 * k)
    now = _MOTION.update(rec, len(st.words))
    # 手的四角框：錄製中紅、等待確認金、其他白
    _hand_boxes(view, hands, ui.RED if rec else ui.GOLD if st.pending else (235, 235, 235), k)
    # 上方：由深到透明的漸層，沒有硬邊
    ui.fade_rect(view, 0, int(84 * k), ui.BG, 0.88, 0.0)
    sz, py = int(17 * k), int(18 * k)
    if rec:
        pulse = 0.5 + 0.5 * math.cos((now - (_MOTION.rec_t0 or now)) * 2 * math.pi / 1.2)
        x = ui.pill(view, f"REC  {_MOTION.rec_seconds(now):4.1f}s", m, py, ui.TEXT, ui.RED, sz, 800, pad=int(14 * k),
                    dot=ui.mix((120, 120, 255), ui.TEXT, pulse))
        status = "recording a word"
    elif st.pending:
        x = ui.pill(view, "CONFIRM", m, py, ui.DARK, ui.GOLD, sz, 800, pad=int(14 * k))
        status = "confirm the word"
    else:
        x = ui.pill(view, "READY", m, py, ui.MINT, None, sz, 800, pad=int(14 * k), dot=ui.MINT, edge=ui.MINT)
        status = "space = sign a word, s = make sentence" + (" (or palms together)" if gestures else "")
    cfg = f"{'strict' if st.strict else 'normal'} mode   ·   {clf}   ·   LLM {llm_model}"
    csz = ui.fit(cfg, int(14 * k), 400, w // 3)
    base = py + int(sz * 1.6 * 0.7)
    ui.text(view, cfg, (w - m, base), ui.MUTED, csz, 400, align="right")
    room = w - m - ui.text_w(cfg, csz) - int(24 * k) - (x + int(16 * k))
    ui.text(view, status, (x + int(16 * k), base + int(1 * k)), ui.TEXT, ui.fit(status, int(19 * k), 600, room), 600)
    # 下方面板：高度依內容；上緣 70 px 漸層淡入
    pad, words_h = int(14 * k), int(78 * k)
    pend_h = int(112 * k) if st.pending else 0
    lines = [s for s in (st.sentence, st.zh) if s]
    sent_h = int(44 * k) * len(lines) + (int(10 * k) if lines else 0)
    y0 = h - (pad + words_h + pend_h + sent_h + pad)
    fz = int(56 * k)
    ui.fade_rect(view, y0 - fz, y0 + int(10 * k), ui.BG, 0.0, 0.82)
    ui.blend_rect(view, 0, y0 + int(10 * k), w, h, ui.BG, 0.82)
    y = y0 + pad
    _words_row(view, st, m, y, w - m, k, now)
    y += words_h
    if st.pending:
        _candidates(view, st, m, y, w - m, k, gestures, steps)
        y += pend_h
    if lines:
        y += int(6 * k)
        sz = int(28 * k)
        cv2.line(view, (m, y + int(6 * k)), (m, y + int(44 * k) * len(lines) - int(4 * k)), ui.MINT, max(2, int(3 * k)), cv2.LINE_AA)
        tx = m + int(18 * k)
        en = st.sentence
        if en.startswith("[LLM unavailable]"):  # Ollama 連不到或不合規則：標籤 + 詞序列
            x = ui.pill(view, "LLM unavailable", tx, y + int(8 * k), ui.ORANGE, None, int(15 * k), 700, pad=int(10 * k), edge=ui.ORANGE)
            rest = en[len("[LLM unavailable]"):].strip()
            ui.text(view, rest, (x + int(14 * k), y + int(33 * k)), ui.TEXT, ui.fit(rest, sz, 600, w - m - x - int(14 * k)), 600)
        else:
            ui.text(view, en, (tx, y + int(33 * k)), ui.MINT, ui.fit(en, sz, 700, w - m - tx), 700)
        if st.zh:
            y += int(44 * k)
            ui.text(view, st.zh, (tx, y + int(33 * k)), ui.TEXT, ui.fit(st.zh, sz, 500, w - m - tx), 500)
    if rec:  # 畫面四角的紅色括號（取代整圈紅框；最後畫，才不會被面板蓋住）
        ui.corners(view, int(8 * k), int(8 * k), w - int(8 * k), h - int(8 * k), ui.RED, int(48 * k), max(3, int(4 * k)))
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
        gdraw = None  # 手勢層（手指顏色、進度圈、手勢卡片）在 render 之後畫，才不會被手的框和面板蓋住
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
                gdraw = (hands, size, ctl.valid(), pr, a.steps)
        else:
            view = blank.copy()
        t0 = time.perf_counter()
        view = render(view, st, seg is not None or bool(auto and auto.recording()), a.llm_model, gestures=bool(ctl), clf=clf,
                      steps=a.steps, hands=hands if cam else None)
        if gdraw:
            view = draw_gestures(view, *gdraw)
        timer.add(time.perf_counter() - t0)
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
