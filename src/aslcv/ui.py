"""demo 畫面的繪圖輔助（只畫圖，不碰辨識、手勢判斷或 LLM）。

設計：黑、白、灰為主，像相機 App 與字幕一樣不搶畫面；只有兩個有意義的顏色——紅 = 錄製中、橘 = 比劃者改選的詞。
選中的東西用黑白反轉表示，不用發光或外框。文字一律用文字色（白、灰），不用資料色。
只用 OpenCV 5 + numpy：文字用 OpenCV 5 的 FontFace（內建 sans，含中文字型）。
效能：半透明只混合需要的區塊（不複製整張畫面），同色陣列快取。量法：scripts/bench_ui.py；
demo 執行時設環境變數 ASL_UI_TIMING=1 會定期印出平均。座標以 1280×720 為基準，其他解析度依高度等比例縮放。
"""
import time

import cv2
import numpy as np

# BGR 色票
INK = (12, 12, 12)         # 面板底色（近黑）
FILL = (44, 44, 44)        # 候選詞卡片底色
TRACK = (78, 78, 78)       # 機率條軌道
TEXT = (245, 245, 245)     # 主要文字
SOFT = (200, 200, 200)     # 次要文字
MUTED = (150, 150, 150)    # 標籤、提示
RED = (48, 48, 228)        # 只用在錄製中
ORANGE = (0, 140, 255)     # 只用在比劃者改選的詞

_FONT = None
_SOLID = {}  # 同色陣列快取（大小、顏色）


def font():
    global _FONT
    if _FONT is None:
        _FONT = cv2.FontFace("sans")
    return _FONT


def text(img, s, org, color, size, weight=400, align="left"):
    """畫一行字（org = 基線上的左端；align=right / center 時是右端 / 中點），回傳下一個字可以接著畫的 x。"""
    flags = {"right": cv2.PUT_TEXT_ALIGN_RIGHT, "center": cv2.PUT_TEXT_ALIGN_CENTER}.get(align, cv2.PUT_TEXT_ALIGN_LEFT)
    end, _ = cv2.putText(img, s, (int(org[0]), int(org[1])), color, font(), int(size), weight, flags)
    return end[0]


def text_w(s, size, weight=400):
    """文字寬度（像素）。"""
    return cv2.getTextSize((0, 0), s, (0, 0), font(), int(size), weight)[2]


def fit(s, size, weight, room, smallest=12):
    """一行放不下時縮小字，回傳字的大小。"""
    tw = text_w(s, size, weight)
    return size if tw <= room else max(smallest, int(size * room / tw))


def mix(c0, c1, t):
    """兩個顏色內插（t = 0 → c0，1 → c1）。"""
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))


def blend_rect(img, x0, y0, x1, y1, color, alpha):
    """半透明矩形：只混合這個區塊（in-place）。alpha = 顏色的比重。"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    const = _SOLID.get((roi.shape, color))
    if const is None:  # 每幀重新配置要約 1 ms，快取後整個混合約 0.15 ms
        if len(_SOLID) > 64:
            _SOLID.clear()
        const = _SOLID[(roi.shape, color)] = np.full(roi.shape, color, np.uint8)
    cv2.addWeighted(roi, 1 - alpha, const, alpha, 0, dst=roi)


def round_rect(img, x0, y0, x1, y1, color, r=8):
    """實心圓角矩形。"""
    x0, y0, x1, y1, r = int(x0), int(y0), int(x1), int(y1), int(r)
    r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def bar(img, x, y, w, h, frac, color, track):
    """細的機率條：軌道 + 填色，兩端圓角（一個數列一個顏色，不用漸層）。"""
    round_rect(img, x, y, x + w, y + h, track, h // 2)
    fw = int(round(w * max(0.0, min(1.0, frac))))
    if fw > 0:
        round_rect(img, x, y, x + max(fw, h), y + h, color, h // 2)


def ring(img, c, r, frac, color=TEXT, track=TRACK, thickness=4):
    """按住進度圈：深色底盤 + 灰色軌道 + 白色進度弧。"""
    c = (int(c[0]), int(c[1]))
    cv2.circle(img, c, r + thickness + 4, INK, -1, cv2.LINE_AA)
    cv2.circle(img, c, r, track, thickness, cv2.LINE_AA)
    f = max(0.0, min(1.0, frac))
    if f > 0:
        cv2.ellipse(img, c, (r, r), -90, 0, 360 * f, color, thickness, cv2.LINE_AA)


class Motion:
    """畫面用的時間狀態（只影響畫面）：錄製開始時間、最近一次多了一個確認的詞的時間。"""

    def __init__(self):
        self.rec_t0, self.n_words, self.flash_t = None, 0, -1e9

    def update(self, rec, n_words, now=None):
        now = time.monotonic() if now is None else now
        if rec and self.rec_t0 is None:
            self.rec_t0 = now
        elif not rec:
            self.rec_t0 = None
        if n_words > self.n_words:
            self.flash_t = now
        self.n_words = n_words
        return now

    def rec_seconds(self, now):
        return 0.0 if self.rec_t0 is None else now - self.rec_t0

    def flash(self, now, dur=0.9):
        """剛確認的詞的強調程度（1 → 0）。"""
        return max(0.0, 1 - (now - self.flash_t) / dur)


class FrameTimer:
    """量每幀繪圖時間：enabled 時每 every 幀印一次平均與最大值（毫秒）。"""

    def __init__(self, enabled, every=150):
        self.enabled, self.every, self.ts = enabled, every, []

    def add(self, sec):
        if not self.enabled:
            return
        self.ts.append(sec * 1000)
        if len(self.ts) >= self.every:
            a = np.array(self.ts)
            print(f"[ui] draw time over {len(a)} frames: mean {a.mean():.2f} ms, p95 {np.percentile(a, 95):.2f} ms, max {a.max():.2f} ms")
            self.ts = []
