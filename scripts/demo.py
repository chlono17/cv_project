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
  python scripts/demo.py --model-set v2 --camera 1   # v2-2000：2000 詞、6 個模型機率平均（sha256 檢查），顯示前三名、按 1～3 確認
  python scripts/demo.py --model-set v2 --v2-vocab verifiable   # v2：只在 778 個可驗證詞裡選（其他詞機率設 0）
不加 --model-set（= v1）時，行為與 v2 功能加入前完全相同。
  python scripts/demo.py --gestures --auto-segment --lattice --camera 1   # LLM 從前三名造句：連續比完一句，再用 1/2/3 根手指選句子
  python scripts/demo.py --gestures --auto-segment --lattice --llm-url http://localhost:11435 --lattice-fallback qwen3.5:4b
      # 主後端接實驗室（先 ssh -L 11435:localhost:11434 at；用 11435 是因為筆電本機的 Ollama 佔 11434），連不到改用筆電本機模型

按鍵：空白 = 開始/結束比一個詞　Enter/1/2/3 = 確認　r = 前三名都不對，丟掉重比（畫面記一次）　d = 刪掉上一個詞
      s = 送出（LLM 造句）　c = 清空重來　q = 離開
畫面：已確認的詞序列（改選過的詞標成橘色並加 *）、「第一名猜對 X / N」、重比次數、目前這個詞的前三名與機率、LLM 句子。
      版面（精緻簡約，繪圖輔助在 src/aslcv/ui.py）：左上狀態卡片——待機（灰）、錄製中（紅，整個畫面加紅框、秒數）、
      確認這個詞（藍）、選一個句子（紫）、造句完成（綠），旁邊一句「現在該做什麼」；下方浮起的卡片放詞序列與統計，
      再加上這個狀態的內容（前三名／句子候選／造句結果）。陶土橘只用在改選的詞。字太長會自動縮小，1280×720 與 640×480 都排得下。
      字型：有系統字型就用（Windows Segoe UI / Georgia；macOS SF / Georgia），沒有就用 OpenCV 5 內建字型；中文自動用內建中文字型。
      選句子（與 LLM 線的約定，見 choosing()）：st.candidates = 最多 3 個 dict(en, zh, words, ranks)，st.sel = 反白的那句；
      這一版只負責畫，選句的動作由 LLM 線接上。沒有模型與攝影機時預覽：python scripts/bench_ui.py --show。
      繪圖時間：設環境變數 ASL_UI_TIMING=1 會每 150 幀印一次平均（PowerShell：$env:ASL_UI_TIMING=1；macOS：ASL_UI_TIMING=1 python ...）。
辨識：預設用凍結點的部署設定——GRU 與 Transformer 各自 softmax 後取平均（與 webcam_eval.py、msasl_eval.py 相同），
      啟動時檢查兩個模型檔的 sha256 等於凍結點，不同就停止。見 STATUS.md「demo 改用機率平均：事先登記」。
LLM 只造句（src/aslcv/sentence.py，README §7.1 規則）；Ollama 連不到或兩次都不合規則時，直接顯示詞序列。
      預設 qwen3.5:4b + 改良 prompt（make_sentence_v2，英文 + 繁中），thinking 關、temperature 0、seed 0、num_ctx 2048，
      與判過分的設定相同（bench_llm.py --think off；STATUS.md「X8」與 566c21e 的規則）。繁中用 OpenCV 5 的
      cv2.FontFace("sans")（內建中文字型）畫在畫面上，同時印在終端機。
手勢（--gestures，只在有攝影機時）：比詞的時候一律當手語；畫面有前三名時舉 1/2/3 根手指反白、比讚確認、搖手重比；
      詞與詞之間雙手合掌 = 送出。門檻見 STATUS.md「A1 手勢操作：事先登記」。
      --steps 1：手指直接確認第 1/2/3 名、讚 = 第 1 名（預設 2 = 上面的兩步）；--fist：詞與詞之間握拳 1 秒 = 刪除上一個詞
      （自動切段時閒置一舉手就開始錄，看不到握拳；X2 結果錄詞中不解讀握拳，請用 d 鍵）。畫面：按住進度圈（中間是手勢圖示）、手指變色（伸直綠、彎曲灰、不確定黃；錄詞中不上色）、
      右上角只列這個狀態有效的手勢；搖手在 S4 只認出 1/10，排最後並標「備用」，重比建議用交叉 ✖（--cross）或 r。
      見 STATUS.md「A1 擴充：一步／兩步確認、握拳…：事先登記」。
--log：每個事件寫一列 csv（時間、事件、狀態、內容、目前的詞序列），給 X7 量時間與錯詞；--target 是這次要比的句子。
自動切段（--auto-segment，只在有攝影機時）：閒置時手先放下，舉起來就開始錄一個詞、放下 0.6 秒就結束；錄的時候只看合掌
      （合掌 = 丟掉這段並送出）。規則見 STATUS.md「A1-2 自動切段：事先登記」。空白鍵仍可用。
錄製與 demo 共用 src/aslcv/live.py；送進 MediaPipe 的畫面不翻轉，只有預覽鏡像。
--lattice（src/aslcv/lattice.py；登記見 STATUS.md「LLM 從前三名造句：事先登記」）：每個詞的前三名不等確認、直接排進 lattice；
      合掌或 s 送出 → LLM 給最多 3 句（st.candidates，與 UI 線的約定）→ 1/2/3 根手指或 1/2/3 鍵（Enter = 第 1 句）選；
      交叉 ✖、搖手、r = 都不對 → 剩下的位置逐詞確認；LLM 連不到或沒有合格的句子也逐詞確認。
      後端：--llm-backend ollama|openai、--llm-url、--llm-model（src/aslcv/llm_backend.py；API key 只從環境變數讀）。
      LLM 在背景呼叫（等待時畫面照常更新、顯示「造句中」）；每排進一個詞就先在背景送出目前的 lattice（提早送出，--no-prefetch 關），
      合掌或 s 時結果多半已經回來。見 STATUS.md「補登記：lattice 提早送出與等待時畫面不凍結」。
      不加 --lattice 時，畫面、按鍵、手勢、--log 事件都跟原本一樣。
"""
import argparse
import re
import csv
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv import lattice as LAT  # noqa: E402
from aslcv.gesture import ControlState, finger_states, to_px  # noqa: E402
from aslcv.gesture import CROSS, FIST, ONE, PRAYER, THREE, THUMB, TWO, WAVE, GestureTracker  # noqa: E402
from aslcv.live import LiveCapture, Segment, draw_preview, draw_skeleton_view  # noqa: E402
from aslcv.llm_backend import Backend, add_args as add_llm_args, from_args as llm_from_args  # noqa: E402
from aslcv.segment import AutoSegmenter, is_active  # noqa: E402
from aslcv.preprocess import preprocess  # noqa: E402
from aslcv.sentence import make_sentence, make_sentence_v2  # noqa: E402
from aslcv.speech import Speaker  # noqa: E402
from aslcv.v2 import predict_kp  # noqa: E402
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


GESTURE_ICON = {ONE: "1", TWO: "2", THREE: "3", THUMB: "check", CROSS: "cross", PRAYER: "send", FIST: "delete", WAVE: "wave"}


def meaning(g, steps, ctx="await", strict=False):
    """畫面上的手勢說明（繁中）。ctx：await = 等待確認、idle = 詞與詞之間、sign = 自動切段錄詞中、choose = 選句子。
    搖手在 S4（G1L）只認出 1/10，標成「備用」並排在最後；重比主要推薦雙手食指交叉（--cross）或 r 鍵。"""
    k = {ONE: 1, TWO: 2, THREE: 3}.get(g)
    if ctx == "choose":
        return f"{k} 根手指 = 選第 {k} 句" if k else "雙手食指交叉 = 都不對"
    if k:
        return f"{k} 根手指 = " + (f"確認第 {k} 名" if steps == 1 else f"選第 {k} 名")
    if g == THUMB:
        return "比讚 = 確認第 1 名" if steps == 1 else ("比讚 = 確認選中的" if strict else "比讚 = 確認選中的（沒選 = 第 1 名）")
    return {WAVE: "搖手 = 重比（備用，不穩）", FIST: "握拳 1 秒 = 刪除上一個詞", CROSS: "雙手食指交叉 = 都不對，重比",
            PRAYER: "雙手合掌 = 丟掉這段並送出" if ctx == "sign" else "雙手合掌 = 送出造句"}[g]


def shown_gestures(valid, ctx, steps, strict=False, cross=False):
    """畫面要列的手勢：只列這個狀態有效的；搖手排最後；一步＋退路模式時讚沒有作用，不列。"""
    if ctx == "choose":
        return (ONE, TWO, THREE) + ((CROSS,) if cross else ())
    if ctx == "sign":
        return (PRAYER,)  # 自動切段錄詞中只看合掌
    out = [g for g in valid if not (g == THUMB and steps == 1 and strict)]
    return tuple([g for g in out if g != WAVE] + [g for g in out if g == WAVE])


def draw_gestures(view, hands, size, valid, prog, steps, ctx="await", strict=False):
    """手指變色、按住進度圈（中間是手勢圖示）、右上角目前有效的手勢卡片（預覽是鏡像，x 要翻轉）。在 render() 之後畫。"""
    h, w = view.shape[:2]
    k = h / 720
    if valid and ctx != "sign":  # 錄詞中不幫手指上色，免得干擾比手語
        for s in (0, 1):
            if np.isnan(hands[s, 0, 0]):
                continue
            fs, thumb = finger_states(to_px(hands[s], size))
            pts = [(int((1 - x) * w), int(y * h)) for x, y, _ in hands[s]]
            for chain, st in zip(FINGER_CHAINS, [thumb] + fs):
                for a, b in zip(chain[:-1], chain[1:]):
                    cv2.line(view, pts[a], pts[b], STATE_COLORS[st], 4, cv2.LINE_AA)
    box = None  # 手勢卡片的位置（進度圈的說明避開它）
    if valid:
        row, pad, sz, ir = int(36 * k), int(14 * k), int(16 * k), int(12 * k)
        lines = [meaning(g, steps, ctx, strict) for g in valid]
        bw = min(int(w * 0.4), max(ui.text_w(s, sz, 600) for s in lines) + 2 * pad + 2 * ir + int(14 * k))
        x1, y0 = w - int(24 * k), int(80 * k)
        x0 = x1 - bw
        y1 = y0 + int(38 * k) + row * len(valid) + int(6 * k)
        box = (x0, y0, x1, y1)
        ui.card(view, x0, y0, x1, y1, int(16 * k))
        ui.text(view, "可用的手勢", (x0 + pad, y0 + int(26 * k)), ui.HINT, int(13 * k), 600)
        for i, (g, s) in enumerate(zip(valid, lines)):
            yy = y0 + int(36 * k) + row * i
            on = bool(prog) and prog[0] == g
            backup = g == WAVE
            if on:
                ui.round_rect(view, x0 + int(6 * k), yy, x1 - int(6 * k), yy + row - int(4 * k), ui.DARK, int(10 * k))
            cx, cy = x0 + pad + ir, yy + (row - int(4 * k)) // 2
            cv2.circle(view, (cx, cy), ir, (70, 70, 70) if on else ui.SAND, -1, cv2.LINE_AA)
            ui.icon(view, GESTURE_ICON[g], (cx, cy), ir, ui.IVORY if on else (ui.HINT if backup else ui.INK))
            fg = ui.IVORY if on else (ui.HINT if backup else ui.INK)
            ui.text(view, s, (cx + ir + int(12 * k), cy + int(6 * k)), fg,
                    ui.fit(s, sz, 600 if on else 400, x1 - pad - (cx + ir + int(12 * k))), 600 if on else 400)
    if prog:
        g, frac, pos = prog
        r = int(24 * k)
        c = (int(w - pos[0] * w / size[0]) + int(64 * k), max(int(120 * k), int(pos[1] * h / size[1]) - int(64 * k)))
        s, sz = meaning(g, steps, ctx, strict), int(16 * k)
        tw = ui.text_w(s, sz, 600)
        lw = tw + int(28 * k)
        c = (max(r + int(16 * k), min(c[0], w - r - int(16 * k))), c[1])
        px = c[0] + r + int(22 * k)
        hit = px + lw > w - int(8 * k) or (box and px + lw > box[0] and px < box[2] and box[1] < c[1] + int(18 * k) and c[1] - int(18 * k) < box[3])
        if hit:  # 右邊放不下或會蓋到手勢卡片：說明改放在圈的左邊
            px = c[0] - r - int(22 * k) - lw
        ui.ring(view, c, r, frac)
        ui.icon(view, GESTURE_ICON[g], c, int(r * 0.8), ui.INK)
        ui.card(view, px, c[1] - int(18 * k), px + tw + int(28 * k), c[1] + int(18 * k), int(18 * k))
        ui.text(view, s, (px + int(14 * k), c[1] + int(6 * k)), ui.INK, sz, 600)
    return view


class DemoState:
    """與畫面無關的狀態（方便在沒有螢幕的環境測試）。"""

    def __init__(self, strict=False, k=3):
        self.strict, self.words, self.pending, self.sentence, self.zh = strict, [], None, None, None
        self.k = k  # 顯示幾個候選（目前 v1、v2 都是 3）
        self.redos = 0  # 前三名都不對、丟掉重比的次數
        self.sel = None  # 手勢反白的候選（只用於顯示；確認時才算數）
        # --lattice 才會用到（src/aslcv/lattice.py）：還沒確認的位置、句子候選（UI 線約定的 st.candidates）、退回逐詞確認的佇列
        self.lattice, self.candidates, self.cand_raw, self.cand_pos, self.queue = [], None, None, None, []
        self.waiting, self.wait_t0, self.wait_mode, self.wait_ready, self.job = None, None, None, False, None  # --lattice 背景造句

    def set_pending(self, names, probs):
        self.pending = dict(names=list(names[:self.k]), probs=[float(p) for p in probs[:self.k]])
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
    """不指定 path：凍結點的 GRU + Transformer（先檢查 sha256）；指定：只用那些模型（可多個，機率平均）。"""
    if path:
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        models = {Path(q).stem: load_model(q) for q in paths}
        assert len({tuple(m[4]) for m in models.values()}) == 1, "各模型詞表需一致"
        return models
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


def load_v2_set(which="all"):
    """v2：6 個模型（all）或 seed 0 的 2 個；sha256 與登記不同就停止。"""
    from aslcv.v2 import SEED0, load_v2
    try:
        return load_v2(SEED0 if which == "seed0" else None)
    except ValueError as e:
        sys.exit(str(e))


def v2_mask(models):
    """只在 778 個可驗證詞裡選：docs/v2_verifiable_words.csv 的詞為 True。"""
    import pandas as pd
    ok = set(pd.read_csv(ROOT / "docs/v2_verifiable_words.csv").gloss)
    return np.array([g in ok for g in next(iter(models.values()))[4]])


def top3(st):
    return " | ".join(f"{c} {p:.2f}" for c, p in zip(st.pending["names"], st.pending["probs"]))


# 彩蛋詞 67：sentence.py 的檢查只認英文字母（sha256 鎖定、不改），所以送 LLM 前換成英文代號，造好句再換回 67。
# 代號演變（2026-12-24 實測，筆電 qwen3.5:4b 與 Groq qwen3.8-27b）：sixseven 會被拆成 six seven（檢查判缺詞）；
# xqz 沒有意思，連續比時 Groq 依「說不通就換第二名」把它換掉；meme 有意思，兩種模式都保留（I like the meme. / I like memes.）。
WORD_ALIAS = {"67": "meme"}
# 換回時連冠詞、複數、中文譯名一起換：the meme / memes → 67，這個迷因 / 迷因 → 67
BACK_PATTERNS = {"meme": [r"\b(?:the |a |an |this |that )?memes?\b", r"(?:這個|那個|一個|這|那)?(?:迷因|梗圖)"]}


def alias_words(words):
    back = {WORD_ALIAS[w]: w for w in words if w in WORD_ALIAS}
    return [WORD_ALIAS.get(w, w) for w in words], back


def unalias(text, back):
    if not text:
        return text
    for a, w in back.items():
        for pat in BACK_PATTERNS.get(a, [re.escape(a)]):
            text = re.sub(pat, w, text, flags=re.IGNORECASE)
    return text


REV_ALIAS = {v: k for k, v in WORD_ALIAS.items()}  # xqz → 67（顯示用）
_fixed = LAT.fixed
LAT.fixed = lambda word: _fixed(WORD_ALIAS.get(word.lower(), word))  # --lattice：已確認的 67 送 LLM 時也用代號


def lattice_unalias(st):
    """--lattice：候選、選定的詞與句子、退回逐詞確認的佇列，在畫面上都把代號換回 67。只改顯示與狀態，不改 LLM 的輸出判斷。"""
    if st.candidates:
        for c in st.candidates:
            c["en"], c["zh"] = unalias(c["en"], REV_ALIAS), unalias(c["zh"], REV_ALIAS)
            c["words"] = [REV_ALIAS.get(w, w) for w in c["words"]]
    for w in st.words:
        w["word"], w["top1"] = REV_ALIAS.get(w["word"], w["word"]), REV_ALIAS.get(w.get("top1"), w.get("top1"))
    st.sentence, st.zh = unalias(st.sentence, REV_ALIAS), unalias(st.zh, REV_ALIAS)
    if st.pending is not None:
        st.pending["names"] = [REV_ALIAS.get(n, n) for n in st.pending["names"]]
    st.queue = [[dict(o, gloss=REV_ALIAS.get(o["gloss"].lower(), o["gloss"].lower()).upper()) for o in pos] for pos in st.queue]


def save_seg(a, kp, st):
    """--save-segments：把這一段的關鍵點（沒有影像）和前三名存成 npz，方便事後畫骨架比對。只寫檔，不影響辨識與流程。"""
    if not getattr(a, "save_segments", None):
        return
    out = Path(a.save_segments); out.mkdir(parents=True, exist_ok=True)
    names = list(st.pending["names"]); probs = list(st.pending["probs"])
    tag = time.strftime("%H%M%S")
    f = out / f"{tag}_{names[0]}.npz"
    np.savez(f, **{k: np.asarray(v) for k, v in kp.items()}, top3=np.array(names), top3_p=np.array(probs, np.float32),
             mode=np.array("lattice" if a.lattice else "word"))
    print(f"存下這段：{f}  前三名 " + " | ".join(f"{n} {p:.2f}" for n, p in zip(names, probs)))


def send(st, llm_model, prompt="improved", speaker=None, host="http://localhost:11434"):
    """把確認好的詞序列送 LLM 造句。improved = 判過分的設定（見檔頭）；current = 舊的部署設定。
    speaker（--speak）：造好之後在背景念出來；只念已經決定好的句子，不改變輸出。"""
    words = [w["word"] for w in st.words]
    words, back = alias_words(words)
    zh = None
    try:
        if prompt == "improved":
            sent, zh, _ = make_sentence_v2(words, llm_model, host=host, options=dict(temperature=0, seed=0, num_ctx=2048), think=False)
        else:
            sent, _ = make_sentence(words, llm_model)
    except OSError:  # Ollama 沒開或連不到
        sent = None
    sent, zh = unalias(sent, back), unalias(zh, back)
    words = [back.get(w, w) for w in words]
    st.sentence = sent or ("[LLM unavailable] " + " ".join(w.upper() for w in words))
    st.zh = zh if sent else None  # 英文沒通過檢查時不顯示繁中
    if st.zh:
        print(f"{sent}  {st.zh}")
    if speaker is not None:
        speaker.speak(st.sentence, st.zh)


def apply_lattice(st, res):
    """--lattice：背景造句的結果 (候選, 說明) 回來了 → 有合格候選進選句子狀態，否則退回逐詞確認。回傳 (事件, 說明)。"""
    cands, label = res
    if cands:
        LAT.offer(st, cands)
        lattice_unalias(st)
        for i, c in enumerate(st.candidates):
            print(f"{i + 1}. {c['en']}  {c['zh']}")
        return "lattice_send", f"{label} | " + " | ".join(f"{i + 1} {c['en']}" for i, c in enumerate(st.candidates))
    LAT.reject(st)
    lattice_unalias(st)
    return "lattice_reject", label


def word_sentence_host(a, backend):
    """退回逐詞確認之後的造句（make_sentence_v2，只走 Ollama）：主後端是 Ollama 就用它，否則用 --lattice-fallback 的筆電本機模型。"""
    if backend is not None and backend.kind == "ollama":
        return a.llm_model, backend.url
    return (a.lattice_fallback or a.llm_model), "http://127.0.0.1:11434"


def draw_lattice(view, st, gestures, steps):
    """--lattice 的畫面（暫用；PR #12 的 UI 合併後改用它的句子卡片）：還沒確認的位置、句子候選（反白 = st.sel）。"""
    face = cv2.FontFace("sans")
    h, w = view.shape[:2]
    if st.lattice and not st.candidates:
        txt = "not confirmed yet: " + "  ".join(REV_ALIAS.get(p[0]["gloss"].lower(), p[0]["gloss"]).upper() + "?" for p in st.lattice) + "   (palms together / s = make sentences)"
        cv2.putText(view, txt, (20, 75), (255, 255, 0), face, 22, 600)
    if st.candidates:
        ov = view.copy(); cv2.rectangle(ov, (10, 55), (w - 10, 70 + 62 * len(st.candidates) + 34), (0, 0, 0), -1)
        view[:] = cv2.addWeighted(ov, 0.6, view, 0.4, 0)
        for i, c in enumerate(st.candidates):
            y = 90 + 62 * i
            col = (0, 255, 255) if st.sel == i else (255, 255, 255)
            if st.sel == i:
                cv2.rectangle(view, (14, y - 28), (w - 14, y + 30), col, 2)
            words = " ".join(wd.upper() + ("*" if r != 1 else "") for wd, r in zip(c["words"], c["ranks"]))
            cv2.putText(view, f"{i + 1}  {c['en']}", (24, y), col, face, 26, 600)
            cv2.putText(view, f"{c['zh'] or ''}     [{words}]", (52, y + 24), (200, 200, 200), face, 18, 400)
        hint = ("fingers 1/2/3 = choose" if steps == 1 else "fingers 1/2/3 = pick, thumbs-up = choose") if gestures else "keys 1/2/3 (Enter = 1)"
        cv2.putText(view, hint + ", crossed fingers / r = none correct (confirm word by word)",
                    (24, 70 + 62 * len(st.candidates) + 22), (0, 255, 255), face, 18, 400)
    return view


def draw_wait(view, st):
    """--lattice：背景造句時的提示（畫面照常更新）。"""
    if st.waiting is None and st.job is None:
        return view
    cv2.putText(view, f"making sentences...  {time.monotonic() - st.wait_t0:.1f}s", (20, 112), (0, 255, 255), cv2.FontFace("sans"), 24, 600)
    return view


_MOTION = ui.Motion()  # 畫面用的時間狀態（錄製計時、剛確認的詞）；只影響畫面
PHASES = {  # 狀態 → (標籤, 顏色)
    "ready": ("待機", ui.GRAY), "rec": ("錄製中", ui.RED), "await": ("確認這個詞", ui.BLUE),
    "choose": ("選一個句子", ui.VIOLET), "done": ("造句完成", ui.GREEN)}


def choosing(st):
    """「選句子」狀態（與 LLM 線的約定）：st.candidates 是最多 3 個 dict(en=英文, zh=繁中或 None, words=[這句用的詞],
    ranks=[每個詞在前三名的名次，可省略])，且沒有等待確認的詞。st.sel = 手勢反白的那一句（0/1/2 或 None）。"""
    return bool(getattr(st, "candidates", None)) and st.pending is None


def phase(st, rec):
    return "rec" if rec else "await" if st.pending else "choose" if choosing(st) else "done" if st.sentence else "ready"


def _status(view, st, ph, k, m, gestures, steps, auto, replay, now, clf, llm_model):
    """左上狀態卡片：狀態色的圓點與淡色底 + 狀態名稱 + 這個狀態該做什麼；右上小字是設定（畫面寬度 < 960 不顯示）。"""
    h, w = view.shape[:2]
    label, col = PHASES[ph]
    if ph == "rec":
        label = f"錄製中 {_MOTION.rec_seconds(now):.1f} 秒"
        hint = "放下手 0.6 秒就結束" if auto else "再按一次空白鍵結束"
    elif ph == "await":
        hint = (("比 1/2/3 根手指直接確認" if steps == 1 else "比 1/2/3 根手指選，比讚確認") if gestures
                else ("按 1 / 2 / 3 確認" if st.strict else "按 Enter 確認第 1 名，2 / 3 改選"))
    elif ph == "choose":
        hint = "比 1/2/3 根手指選一句" if gestures else "按 1 / 2 / 3 選一句"
    elif ph == "done":
        hint = "空白鍵繼續比下一個詞，c 清空重來" + ("" if not auto else "（或舉手）")
    elif replay:
        hint = "按空白鍵載入下一段"
    elif auto:
        hint = "舉手開始比一個詞，放下 0.6 秒結束"
    else:
        hint = "按空白鍵開始比一個詞" + (("，s 造句" + ("（或雙手合掌）" if gestures else "")) if st.words else "")
    cfg = None
    if w >= 960:
        cfg = f"{'退路' if st.strict else '一般'}模式 · " + (f"{'一步' if steps == 1 else '兩步'}手勢 · " if gestures else "") + \
            f"{clf} · LLM {llm_model}"
    sz, hs = int(17 * k), int(15 * k)
    x0, y0, hh = m, int(20 * k), int(44 * k)
    lw = ui.text_w(label, sz, 600)
    room = w - m - ((ui.text_w(cfg, int(12 * k)) + int(40 * k)) if cfg else 0) - x0 - int(70 * k) - lw
    hsz = ui.fit(hint, hs, 400, room, int(10 * k))
    x1 = x0 + int(46 * k) + lw + int(20 * k) + ui.text_w(hint, hsz) + int(20 * k)
    ui.card(view, x0, y0, x1, y0 + hh, hh // 2, fill=ui.tint(col, 0.16), edge=ui.tint(col, 0.35))
    cy = y0 + hh // 2
    if ph == "rec":  # 錄製中圓點一明一暗（週期 1.2 秒）
        a = 0.5 + 0.5 * np.cos((now - (_MOTION.rec_t0 or now)) * 2 * np.pi / 1.2)
        cv2.circle(view, (x0 + int(24 * k), cy), int(9 * k), ui.tint(col, 0.35), -1, cv2.LINE_AA)
        cv2.circle(view, (x0 + int(24 * k), cy), int((5 + 2 * a) * k), col, -1, cv2.LINE_AA)
    else:
        cv2.circle(view, (x0 + int(24 * k), cy), int(6 * k), col, -1, cv2.LINE_AA)
    x = ui.text(view, label, (x0 + int(42 * k), cy + int(6 * k)), ui.INK, sz, 600)
    ui.text(view, hint, (x + int(16 * k), cy + int(5 * k)), ui.SUB, hsz, 400)
    if cfg:
        cw = ui.text_w(cfg, int(12 * k)) + int(28 * k)
        ui.card(view, w - m - cw, y0 + int(6 * k), w - m, y0 + hh - int(6 * k), (hh - int(12 * k)) // 2, lift=False)
        ui.text(view, cfg, (w - m - int(14 * k), cy + int(5 * k)), ui.HINT, int(12 * k), 400, align="right")


def _words_row(view, st, x, y, right, k, now):
    """左：已確認的詞（改選過的橘色加 *；剛確認的詞底下一條線、0.9 秒淡掉）。右：第一名猜對、重比次數。"""
    hit, n = st.top1_hits()
    lab, val = int(13 * k), int(24 * k)
    rx = right
    for name, v in (("重比", str(st.redos)), ("第一名猜對", f"{hit} / {n}")):
        cw = max(ui.text_w(v, val, 600), ui.text_w(name, lab))
        ui.text(view, name, (rx, y + int(14 * k)), ui.HINT, lab, 400, align="right")
        ui.text(view, v, (rx, y + int(46 * k)), ui.INK, val, 600, align="right")
        rx -= cw + int(28 * k)
    tx = ui.text(view, "已確認的詞", (x, y + int(14 * k)), ui.HINT, lab, 400)
    if hit < n:
        ui.text(view, "*  比劃者改選", (tx + int(14 * k), y + int(14 * k)), ui.ACCENT, lab, 600)
    base = y + int(46 * k)
    room = rx - x - int(16 * k)
    if not st.words:
        ui.text(view, "還沒有詞", (x, base), ui.HINT, int(20 * k), 400)
        return
    toks = [(it["word"].upper() + ("*" if it["rank"] != 1 else ""), it["rank"] != 1) for it in st.words]
    gap = ui.text_w("  ", val, 600)
    widths = [ui.text_w(t, val, 600) for t, _ in toks]
    start, used, ell = len(toks), 0, ui.text_w("…  ", val, 600)
    while start > 0 and used + widths[start - 1] + gap <= room - ell:
        start -= 1; used += widths[start] + gap
    if start > 0:  # 太多詞：前面的省略
        x = ui.text(view, "…", (x, base), ui.HINT, val, 600) + gap
    fl = _MOTION.flash(now)
    for i, ((t, changed), tw) in enumerate(zip(toks[start:], widths[start:]), start):
        ui.text(view, t, (x, base), ui.ACCENT if changed else ui.INK, val, 600)
        if i == len(toks) - 1 and fl > 0:
            cv2.line(view, (x, base + int(8 * k)), (x + tw, base + int(8 * k)), ui.mix(ui.IVORY, ui.INK, fl), max(2, int(3 * k)))
        x += tw + gap


def _cards(view, n, x, y, right, ch, k, gap=12):
    """一列 n 張等寬卡片的位置。"""
    gap = int(gap * k)
    cw = (right - x - (n - 1) * gap) // n
    return [(x + i * (cw + gap), y, x + i * (cw + gap) + cw, y + ch) for i in range(n)]


def _candidates(view, st, x, y, right, k, gestures, steps, cross):
    """前三名（st.k）：名次、詞、機率與細機率條；手勢選中的那張深色。下面一行是完整的按鍵／手勢說明。"""
    n = len(st.pending["names"])
    for i, ((x0, y0, x1, y1), c, p) in enumerate(zip(_cards(view, n, x, y, right, int(72 * k), k), st.pending["names"], st.pending["probs"])):
        on = st.sel == i
        ui.round_rect(view, x0, y0, x1, y1, ui.DARK if on else ui.SAND, int(14 * k))
        fg, sub = (ui.IVORY, (170, 175, 176)) if on else (ui.INK, ui.HINT)
        ui.text(view, str(i + 1), (x0 + int(26 * k), y0 + int(48 * k)), sub, int(30 * k), 400, align="center", kind="serif")
        tx = x0 + int(54 * k)
        pr = f"{p:.0%}"
        ui.text(view, pr, (x1 - int(16 * k), y0 + int(33 * k)), sub, int(17 * k), 400, align="right")
        room = x1 - int(16 * k) - ui.text_w(pr, int(17 * k)) - int(12 * k) - tx
        ui.text(view, c.upper(), (tx, y0 + int(33 * k)), fg, ui.fit(c.upper(), int(24 * k), 600, room, int(12 * k)), 600)
        ui.bar(view, tx, y0 + int(48 * k), x1 - int(16 * k) - tx, max(3, int(4 * k)), p, fg, (80, 80, 80) if on else ui.LINE)
    nums = " / ".join(str(i + 1) for i in range(n))
    keys = "鍵盤：" + (nums if st.strict else "Enter / " + nums) + " 確認 · r 都不對、重比"
    if gestures:
        keys += " · 雙手食指交叉 ✖ 也是重比" if cross else " · 搖手也可重比（不穩，建議用 r）"
    ui.text(view, keys, (x, y + int(72 * k) + int(26 * k)), ui.HINT, ui.fit(keys, int(14 * k), 400, right - x))


def _sentences(view, st, x, y, right, k, gestures, cross):
    """選句子：最多 3 張句子卡片（名次、英文、繁中、這句用的詞）；手勢選中的那張深色。"""
    cands = list(st.candidates)[:3]
    boxes = _cards(view, len(cands), x, y, right, int(132 * k), k)
    for i, ((x0, y0, x1, y1), c) in enumerate(zip(boxes, cands)):
        on = st.sel == i
        ui.round_rect(view, x0, y0, x1, y1, ui.DARK if on else ui.SAND, int(14 * k))
        fg, sub, hint = (ui.IVORY, (200, 204, 205), (160, 165, 166)) if on else (ui.INK, ui.SUB, ui.HINT)
        pad = int(16 * k)
        ui.text(view, str(i + 1), (x0 + pad, y0 + int(30 * k)), hint, int(20 * k), 400, kind="serif")
        tx, room = x0 + pad + int(26 * k), x1 - pad - (x0 + pad + int(26 * k))
        lines, sz = ui.wrap(c.get("en") or "", int(21 * k), 400, room, 2, "serif", int(11 * k))
        for j, ln in enumerate(lines):
            ui.text(view, ln, (tx, y0 + int(30 * k) + j * int(sz * 1.3)), fg, sz, 400, kind="serif")
        if c.get("zh"):  # 繁中緊接在英文下面
            zy = y0 + int(30 * k) + (len(lines) - 1) * int(sz * 1.3) + int(30 * k)
            ui.text(view, c["zh"], (tx, zy), sub, ui.fit(c["zh"], int(16 * k), 400, room, int(10 * k)))
        words = c.get("words") or []
        ranks = c.get("ranks") or [1] * len(words)
        wx = tx
        for wd, rk in zip(words, ranks):
            t = wd.upper() + ("*" if rk != 1 else "")
            wx = ui.text(view, t, (wx, y0 + int(116 * k)), ui.ACCENT if rk != 1 else hint, int(12 * k), 600) + int(8 * k)
    keys = ("比 1/2/3 根手指選一句" + (" · 雙手食指交叉 ✖ = 都不對" if cross else "")) if gestures else "按 1 / 2 / 3 選一句"
    ui.text(view, keys, (x, y + int(132 * k) + int(26 * k)), ui.HINT, ui.fit(keys, int(14 * k), 400, right - x))


def render(view, st, rec, llm_model, gestures=False, clf="GRU+Transformer avg", steps=2, auto=False, cross=False, replay=False):
    """畫面：左上狀態卡片（五個狀態各一個顏色）；下方浮起的卡片：已確認的詞與統計，加上這個狀態的內容
    （前三名／句子候選／造句結果）。錄製中整個畫面加紅框。繪圖輔助在 src/aslcv/ui.py。
    auto、cross、replay 只影響提示文字。"""
    h, w = view.shape[:2]
    k = h / 720
    m = int(24 * k)
    now = _MOTION.update(rec, len(st.words))
    ph = phase(st, rec)
    if ph == "rec":  # 錄製中要明顯：整個畫面紅框
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), ui.RED, max(4, int(6 * k)))
    _status(view, st, ph, k, m, gestures, steps, auto, replay, now, clf, llm_model)
    # 下方卡片：高度依內容
    pad, words_h = int(18 * k), int(62 * k)
    body = {"await": int(112 * k), "choose": int(172 * k)}.get(ph, 0)
    lines = [s for s in (st.sentence, st.zh) if s] if ph == "done" else []
    unavailable = ph == "done" and st.sentence.startswith("[LLM unavailable]")
    if lines:
        body = int(96 * k) if unavailable or len(lines) == 2 else int(58 * k)
    x0, x1 = m, w - m
    y1 = h - int(20 * k)
    y0 = y1 - (pad + words_h + (int(14 * k) + body if body else 0) + pad)
    ui.card(view, x0, y0, x1, y1, int(20 * k))
    ix, iright = x0 + int(22 * k), x1 - int(22 * k)
    y = y0 + pad
    _words_row(view, st, ix, y, iright, k, now)
    y += words_h
    if body:
        cv2.line(view, (ix, y + int(6 * k)), (iright, y + int(6 * k)), ui.LINE, 1, cv2.LINE_AA)
        y += int(14 * k)
    if ph == "await":
        _candidates(view, st, ix, y + int(4 * k), iright, k, gestures, steps, cross)
    elif ph == "choose":
        _sentences(view, st, ix, y + int(4 * k), iright, k, gestures, cross)
    elif lines:
        en = st.sentence
        if unavailable:  # Ollama 連不到或不合規則：說明 + 詞序列
            ui.text(view, "LLM 無法使用，直接顯示確認的詞", (ix, y + int(18 * k)), ui.HINT, int(13 * k))
            rest = en[len("[LLM unavailable]"):].strip()
            ui.text(view, rest, (ix, y + int(62 * k)), ui.INK, ui.fit(rest, int(30 * k), 400, iright - ix, kind="serif"), 400, kind="serif")
        else:
            ui.text(view, en, (ix, y + int(36 * k)), ui.INK, ui.fit(en, int(32 * k), 400, iright - ix, kind="serif"), 400, kind="serif")
            if st.zh:
                ui.text(view, st.zh, (ix, y + int(80 * k)), ui.SUB, ui.fit(st.zh, int(24 * k), 400, iright - ix), 400)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", help="只用這些模型檔（可多個、機率平均；備案、除錯、彩蛋候選模型）；預設 = 凍結點的 GRU + Transformer 機率平均")
    ap.add_argument("--confirm", default="normal", choices=["normal", "strict"])
    ap.add_argument("--llm-model", default="qwen3.5:4b", help="本機 Ollama 模型名稱")
    ap.add_argument("--prompt", default="improved", choices=["improved", "current"],
                    help="improved = 改良 prompt（英文 + 繁中，預設）；current = 舊 prompt（只出英文，備案配 qwen2.5:7b）")
    ap.add_argument("--replay", help="重播模式：依序載入這個資料夾裡的 .npz，不開攝影機")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--skeleton-only", action="store_true", help="畫面不顯示攝影機影像（沒有臉），只畫 MediaPipe 骨架；辨識照常用原始畫面。錄 demo 影片用")
    ap.add_argument("--gestures", action="store_true", help="加上手勢操作（只在有攝影機時；鍵盤照常可用）")
    ap.add_argument("--auto-segment", action="store_true", help="自動切段：手舉起來開始、放下結束（只在有攝影機時）")
    ap.add_argument("--steps", type=int, default=2, choices=[1, 2], help="手勢確認：2 = 手指反白、讚確認（預設）；1 = 手指直接確認")
    ap.add_argument("--fist", action="store_true", help="詞與詞之間握拳 1 秒 = 刪除上一個詞（按鍵切段時有效）")
    ap.add_argument("--cross", action="store_true", help="等待確認時雙手食指交叉 = 三個都不對、重比（搖手與 r 照常可用）")
    ap.add_argument("--log", help="X7：事件記錄 csv 的路徑")
    ap.add_argument("--save-segments", help="把每一段比的關鍵點（不含影像）與前三名存到這個資料夾（除錯、骨架比對用）")
    ap.add_argument("--target", default="", help="X7：這次要比的句子（只寫進記錄）")
    ap.add_argument("--speak", action="store_true", help="LLM 造好句子後用 macOS 的 say 念出來（先英文、再繁中；預設關）")
    ap.add_argument("--en-voice", default="Samantha", help="--speak 的英文聲音（say -v '?' 可列出）")
    ap.add_argument("--zh-voice", default="Meijia", help="--speak 的繁中聲音（台灣中文：Meijia）")
    ap.add_argument("--model-set", default="v1", choices=["v1", "v2"], help="v2 = v2-2000（2000 詞模型）、前三名；預設 v1 行為不變")
    ap.add_argument("--v2-models", default="all", choices=["all", "seed0"], help="v2：6 個模型（all）或 seed 0 的 2 個")
    ap.add_argument("--v2-vocab", default="all", choices=["all", "verifiable"], help="v2：2000 詞裡選（all）或只在 778 個可驗證詞裡選")
    ap.add_argument("--lattice", action="store_true",
                    help="LLM 從前三名直接造句：詞不逐一確認，送出後選句子（1/2/3），交叉 = 都不對 → 逐詞確認（建議配 --auto-segment）")
    ap.add_argument("--no-prefetch", action="store_true", help="--lattice：不要每排進一個詞就先在背景送出（只在合掌／s 時送）")
    ap.add_argument("--lattice-fallback", help="--lattice：主後端連不到時改用的筆電本機 Ollama 模型（例如 qwen3.5:4b）")
    add_llm_args(ap, model=False)
    a = ap.parse_args()
    v2 = a.model_set == "v2"
    if v2:
        if a.model:
            ap.error("--model 只用在 v1")
        model = load_v2_set(a.v2_models)
        mask = v2_mask(model) if a.v2_vocab == "verifiable" else None
        classify = lambda m, kp: predict_kp(m, kp, mask)  # noqa: E731
    else:
        model, classify = load_models(a.model), predict
    speaker = Speaker(True, a.en_voice, a.zh_voice) if a.speak else None
    clf = " + ".join(model) + (" avg" if len(model) > 1 else " only")
    if v2:
        clf = f"v2 {len(model)} models avg" + (", 778 words" if a.v2_vocab == "verifiable" else ", 2000 words")
    st = DemoState(strict=a.confirm == "strict")  # v1、v2 都顯示前三名、選 1/2/3（使用者 2026-12-20 決定）
    backend = llm_from_args(a) if a.lattice else None
    backends = [backend] + ([Backend("ollama", None, a.lattice_fallback)] if a.lattice and a.lattice_fallback else [])
    wmodel, whost = word_sentence_host(a, backend) if a.lattice else (a.llm_model, "http://localhost:11434")
    pf = LAT.Prefetcher(backends) if a.lattice else None
    if a.lattice:  # 開始時在背景把本機／實驗室的 Ollama 模型載好（雲端不用）；離開時卸載
        threading.Thread(target=lambda: [b.warm() for b in backends], daemon=True).start()

    def to_lattice():
        """--lattice：剛辨識完的前三名直接排進 lattice，不等確認。"""
        if a.lattice and st.pending is not None and not st.queue:
            st.pending["names"] = [WORD_ALIAS.get(n, n) for n in st.pending["names"]]  # 67 → 代號（見 WORD_ALIAS）
            st.lattice.append(LAT.from_pending(st.pending)); st.pending = None
            log("lattice_add", "idle", " ".join(p[0]["gloss"] for p in st.lattice), st)
            if not a.no_prefetch and st.waiting is None and pf.request(LAT.positions_of(st)):
                log("lattice_prefetch", "idle", len(st.lattice), st)

    def do_send(mode):
        """--lattice 的送出：LLM 在背景呼叫，這裡只登記「開始等」；結果由 poll() 每幀檢查。"""
        if st.waiting is not None or st.job is not None:
            return  # 已經在等，不重複送出
        st.wait_t0, st.wait_mode = time.monotonic(), mode
        if st.lattice:
            pos = LAT.positions_of(st)
            st.waiting, st.wait_ready = pos, pf.result(pos) is not None
            pf.request(pos)
        elif st.words:  # 退回逐詞確認後的造句，也在背景（畫面不凍結）
            st.job = threading.Thread(target=send, args=(st, wmodel, a.prompt, speaker), kwargs=dict(host=whost), daemon=True)
            st.job.start()

    def poll():
        """每幀檢查背景造句：lattice 變了就改等新的；結果回來就顯示候選（或退回逐詞確認）。"""
        if st.waiting is not None:
            if not st.lattice:  # 等待時把詞都刪光了
                st.waiting = None; log("lattice_cancel", st.wait_mode, "lattice empty", st)
                return
            pos = LAT.positions_of(st)
            if pos != st.waiting:  # 等待時又比了詞或刪了詞：改等新的 lattice
                st.waiting, st.wait_ready = pos, False
                pf.request(pos)
            res = pf.result(pos)
            if res is not None:
                wait = time.monotonic() - st.wait_t0
                head = max(0.0, st.wait_t0 - pf.started.get(pf.key(pos), st.wait_t0))
                st.waiting = None
                ev, detail = apply_lattice(st, res)
                log(ev, st.wait_mode, f"wait={wait:.2f}s ready={int(st.wait_ready)} head={head:.2f}s | {detail}", st)
                if ev == "lattice_reject":
                    log("pending", "await", top3(st), st)
        if st.job is not None and not st.job.is_alive():
            st.job = None
            log("send", st.wait_mode, f"wait={time.monotonic() - st.wait_t0:.2f}s | {st.sentence}", st)

    def do_choose(k, how):
        c = LAT.choose(st, k)
        lattice_unalias(st)
        if c:
            log("choose", "choose", f"{how} #{k + 1} {c['en']}", st)
            print(f"{st.sentence}  {st.zh}")
            if speaker is not None:
                speaker.speak(st.sentence, st.zh)

    def do_reject(how):
        if st.candidates:
            LAT.reject(st); lattice_unalias(st); log("lattice_reject", "choose", how, st); log("pending", "await", top3(st), st)

    replay = sorted(Path(a.replay).glob("*.npz")) if a.replay else None
    cam = None if replay else LiveCapture(a.camera)
    seg, blank, ctl = None, np.zeros((720, 1280, 3), np.uint8), None
    auto, pray, was_idle = (AutoSegmenter() if a.auto_segment and cam else None), None, True
    log = EventLog(a.log, dict(target=a.target, steps=a.steps, fist=a.fist, cross=a.cross, gestures=a.gestures, auto_segment=a.auto_segment,
                               confirm=a.confirm, clf=clf, llm=a.llm_model, prompt=a.prompt,
                               **(dict(lattice=LAT.PROMPT_VERSION, llm_backend=repr(backend), fallback=a.lattice_fallback) if a.lattice else {})))
    mode = "idle"
    timer = ui.FrameTimer(bool(os.environ.get("ASL_UI_TIMING")))  # 設 ASL_UI_TIMING=1：每 150 幀印一次繪圖時間
    while True:
        gdraw = None  # 手勢層（手指顏色、進度圈、手勢卡片）在 render 之後畫，才不會被手的框和面板蓋住
        if a.lattice:
            poll()
        if cam:
            got = cam.read()
            if got is None:
                print("讀不到攝影機畫面"); break
            frame, hands, score, pose = got
            if seg is not None:
                seg.add(frame, hands, score, pose, keep_frame=False)
            view = draw_skeleton_view(frame, hands, pose) if a.skeleton_only else draw_preview(frame, hands)
            now = time.monotonic()
            size = (frame.shape[1], frame.shape[0])
            if auto:
                idle = st.pending is None and seg is None and not st.candidates and st.job is None  # 選句子、最後造句時不開始錄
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
                        st.set_pending(*classify(model, kp)); save_seg(a, kp, st)
                        log("pending", "await", top3(st), st)
                        to_lattice()
                    g = pray.update(hands, now) if auto.recording() else None  # 錄的時候只看合掌
                    if g == PRAYER:
                        auto.cancel()
                        log("gesture", "sign", "prayer: segment dropped", st)
                        if a.lattice:
                            do_send("idle")
                        elif st.words:
                            send(st, a.llm_model, a.prompt, speaker); log("send", "idle", st.sentence, st)
            rec = seg is not None or (auto is not None and auto.recording())
            mode = "sign" if rec else "await" if st.pending else "choose" if st.candidates else "idle"
            if a.gestures:
                if ctl is None:
                    ctl = ControlState(size, strict=st.strict, steps=a.steps, fist=a.fist, cross=a.cross)
                cmode = "await" if mode == "choose" else mode  # 選句子：手勢判斷沿用「等待確認」（gesture.py 不改）
                if cmode != ctl.mode:  # 鍵盤操作也會改變狀態，每幀同步
                    ctl.set_mode(cmode, now)
                act = ctl.step(hands, now)
                if mode == "choose" and act:  # --lattice 才會進來
                    if act[0] == "select":
                        st.sel = act[1]; log("select", mode, act[1] + 1, st)
                    elif act[0] == "confirm":
                        do_choose(act[1], "gesture")
                    elif act[0] == "redo":
                        do_reject("gesture")
                elif act and act[0] == "select":
                    st.sel = act[1]; log("select", mode, act[1] + 1, st)
                elif act and act[0] == "confirm":
                    k = act[1]; word = st.pending["names"][k]
                    if st.confirm(k):
                        log("confirm", mode, f"gesture #{k + 1} {word}", st)
                elif act and act[0] == "redo":
                    st.redo(); log("redo", mode, "gesture", st)
                elif act and act[0] == "send" and a.lattice:
                    do_send(mode)
                elif act and act[0] == "send" and st.words:
                    send(st, a.llm_model, a.prompt, speaker); log("send", mode, st.sentence, st)
                elif act and act[0] == "delete" and a.lattice and st.lattice:
                    st.lattice.pop(); log("delete", mode, "gesture lattice", st)
                elif act and act[0] == "delete" and st.delete_last():
                    log("delete", mode, "gesture", st)
                pr = ctl.progress(now)
                if pr is None and pray is not None and auto is not None and auto.recording():
                    pr = pray.progress()  # 自動切段錄詞中：合掌的進度
                if choosing(st):  # 選句子（LLM 線）：列 1/2/3 與交叉
                    ctx = "choose"
                elif mode == "sign":  # 自動切段錄詞中只看合掌；按鍵切段錄詞中不列手勢
                    ctx = "sign" if auto is not None and auto.recording() else "key"
                else:
                    ctx = mode
                shown = () if ctx == "key" else shown_gestures(ctl.valid(), ctx, a.steps, st.strict, a.cross)
                gdraw = (hands, size, shown, pr if pr and pr[0] in shown else None, a.steps, ctx, st.strict)
        else:
            view = blank.copy()
        t0 = time.perf_counter()
        view = render(view, st, seg is not None or bool(auto and auto.recording()), a.llm_model, gestures=bool(ctl), clf=clf,
                      steps=a.steps, auto=auto is not None, cross=a.cross, replay=replay is not None)
        if gdraw:
            view = draw_gestures(view, *gdraw)
        timer.add(time.perf_counter() - t0)
        if a.lattice:
            if not choosing(st):  # 選句子時由 UI 的句子卡片（_candidates）畫；這裡只畫還沒確認的位置
                view = draw_lattice(view, st, bool(ctl), a.steps)
            view = draw_wait(view, st)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if st.candidates and key in (13, 10, ord("1"), ord("2"), ord("3"), ord("r")):  # --lattice 選句子
            if key == ord("r"):
                do_reject("key")
            else:
                do_choose(0 if key in (13, 10) else key - ord("1"), "key")
            key = 255
        if key == ord(" ") and st.pending is None and not st.candidates and st.job is None:
            if replay:  # 重播：直接載入下一段
                if replay:
                    kp = dict(np.load(replay.pop(0))); st.set_pending(*classify(model, kp))
                    log("pending", "await", top3(st), st)
                    to_lattice()
            elif seg is None:
                if not (auto and auto.recording()):  # 自動切段正在錄：空白鍵不另開一段
                    seg = Segment(); log("seg_start", "sign", "key", st)
            else:
                s, seg = seg, None
                if len(s) >= 5:
                    kp = s.kp((frame.shape[1], frame.shape[0])); st.set_pending(*classify(model, kp)); save_seg(a, kp, st)
                    log("pending", "await", top3(st), st)
                    to_lattice()
                else:
                    log("seg_short", "idle", len(s), st)
        elif key in (13, 10):
            word = st.pending["names"][0] if st.pending else ""
            if st.confirm(None):
                log("confirm", mode, f"key #1 {word}", st)
        elif key in tuple(ord(str(i)) for i in range(1, st.k + 1)):
            k = key - ord("1"); word = st.pending["names"][k] if st.pending else ""
            if st.confirm(k):
                log("confirm", mode, f"key #{k + 1} {word}", st)
        elif key == ord("r"):
            if st.redo():
                log("redo", mode, "key", st)
        elif key == ord("d") and a.lattice and st.lattice and not st.candidates:
            st.lattice.pop(); log("delete", mode, "key lattice", st)
        elif key == ord("d"):
            if st.delete_last():
                log("delete", mode, "key", st)
        elif key == ord("c"):
            st = DemoState(strict=st.strict, k=st.k); log("clear", mode, "key", st)
        elif key == ord("s") and a.lattice and st.pending is None and not st.candidates:
            do_send(mode)
        elif key == ord("s") and st.words and st.pending is None:
            send(st, a.llm_model, a.prompt, speaker); log("send", mode, st.sentence, st)
        elif key == ord("q"):
            log("quit", mode, "", st)
            break
        if a.lattice and LAT.next_pending(st):  # 退回逐詞確認：上一個確認完，拿下一個位置
            log("pending", "await", top3(st), st)
    log.close()
    if a.lattice:
        for b in backends:
            b.unload()
    if speaker is not None:
        speaker.stop()
    if cam:
        cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
