"""demo 畫面的繪圖輔助（只畫圖，不碰辨識、手勢判斷或 LLM）。

只用 OpenCV 5 + numpy：文字用 OpenCV 5 的 FontFace（內建 sans，含中文字型）。
效能：半透明與漸層只混合該區塊（不複製整張畫面），用到的同色陣列、漸層權重都快取；柔光只在小區塊、半解析度做。
量法：scripts/bench_ui.py；demo 執行時設環境變數 ASL_UI_TIMING=1 會定期印出平均。
座標以 1280×720 為基準，其他解析度依高度等比例縮放。
"""
import math
import time

import cv2
import numpy as np

# BGR 色票（深色玻璃 + 金色重點）
BG = (26, 20, 16)          # 面板底色（深藍黑）
CARD = (50, 42, 36)        # 卡片底色
HAIR = (92, 82, 74)        # 卡片細邊框
TEXT = (246, 246, 246)
SOFT = (210, 205, 200)     # 次要文字
MUTED = (150, 142, 135)    # 標籤
GOLD = (70, 200, 255)      # 候選詞、手勢進度
GOLD_HI = (150, 232, 255)  # 漸層亮端
ORANGE = (40, 140, 255)    # 比劃者改選的詞
MINT = (150, 228, 160)     # LLM 句子、剛確認的詞
RED = (70, 70, 240)        # 錄製中
DARK = (22, 18, 16)        # 金底上的深色字

_FONT = None
_SOLID = {}  # 同色陣列快取（大小、顏色）
_GRAD = {}   # 漸層長條快取


def font():
    global _FONT
    if _FONT is None:
        _FONT = cv2.FontFace("sans")
    return _FONT


def _cache_put(cache, key, val):
    if len(cache) > 64:
        cache.clear()
    cache[key] = val
    return val


def text(img, s, org, color, size, weight=400, align="left"):
    """畫一行字（org = 基線上的左端；align=right / center 時是右端 / 中點），回傳下一個字可以接著畫的 x。"""
    flags = {"right": cv2.PUT_TEXT_ALIGN_RIGHT, "center": cv2.PUT_TEXT_ALIGN_CENTER}.get(align, cv2.PUT_TEXT_ALIGN_LEFT)
    end, _ = cv2.putText(img, s, (int(org[0]), int(org[1])), color, font(), int(size), weight, flags)
    return end[0]


def text_w(s, size, weight=400):
    """文字寬度（像素）。"""
    return cv2.getTextSize((0, 0), s, (0, 0), font(), int(size), weight)[2]


def label(img, s, org, color, size, weight=700, align="left"):
    """字距拉開的小標籤（例如 WORDS）：字母之間插細空格 U+2009，一次畫完（逐字畫要多 0.2 ms）。
    靠左時回傳右端 x，靠右時回傳左端 x。"""
    t = "\u2009".join(s)
    if align == "right":
        text(img, t, org, color, size, weight, align="right")
        return int(org[0] - text_w(t, size, weight))
    return text(img, t, org, color, size, weight)


def fit(s, size, weight, room, smallest=12):
    """一行放不下時縮小字，回傳字的大小。"""
    tw = text_w(s, size, weight)
    return size if tw <= room else max(smallest, int(size * room / tw))


def mix(c0, c1, t):
    """兩個顏色內插（t = 0 → c0，1 → c1）。"""
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))


def _clip(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    return max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))


def blend_rect(img, x0, y0, x1, y1, color, alpha):
    """半透明矩形：只混合這個區塊（in-place）。alpha = 顏色的比重。"""
    x0, y0, x1, y1 = _clip(img, x0, y0, x1, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    const = _SOLID.get((roi.shape, color))
    if const is None:  # 每幀重新配置要約 1 ms，快取後整個混合約 0.15 ms
        const = _cache_put(_SOLID, (roi.shape, color), np.full(roi.shape, color, np.uint8))
    cv2.addWeighted(roi, 1 - alpha, const, alpha, 0, dst=roi)


def fade_rect(img, y0, y1, color, a_top, a_bot, band=4):
    """整列寬的垂直漸層遮罩：上緣 alpha = a_top、下緣 = a_bot（例如 0 → 0.85 讓面板自然淡入）。
    每 band 列用同一個 alpha 混合（每段差不到 0.05，看不出階梯），比逐像素浮點混合快約一倍。"""
    x0, y0, x1, y1 = _clip(img, 0, y0, img.shape[1], y1)
    n = y1 - y0
    if n <= 0:
        return
    for i in range(0, n, band):
        t = (i + band / 2) / n
        blend_rect(img, x0, y0 + i, x1, min(y1, y0 + i + band), color, a_top + (a_bot - a_top) * t)


def round_rect(img, x0, y0, x1, y1, color, r=10, thickness=-1):
    """圓角矩形（thickness=-1 填滿，否則畫外框）。"""
    x0, y0, x1, y1, r = int(x0), int(y0), int(x1), int(y1), int(r)
    r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    t = thickness
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, t, cv2.LINE_AA)
    cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, t, cv2.LINE_AA)
    for (cx, cy), ang in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)):
        cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, color, t, cv2.LINE_AA)


def card(img, x0, y0, x1, y1, r=12, fill=CARD, edge=HAIR, t=1):
    """實心卡片 + 細邊框。"""
    round_rect(img, x0, y0, x1, y1, fill, r)
    if edge is not None:
        round_rect(img, x0, y0, x1, y1, edge, r, t)


def glass(img, x0, y0, x1, y1, r=14, alpha=0.72):
    """半透明玻璃卡片：區塊混合深色 + 細邊框 + 上緣一條淡淡的亮線。"""
    blend_rect(img, x0, y0, x1, y1, BG, alpha)
    round_rect(img, x0, y0, x1, y1, HAIR, r, 1)
    cv2.line(img, (int(x0) + r, int(y0) + 1), (int(x1) - r, int(y0) + 1), (120, 110, 100), 1, cv2.LINE_AA)


def glow(img, x0, y0, x1, y1, color, r=12, spread=10, strength=1.0):
    """外框柔光：在小區塊、四分之一解析度畫外框，模糊後放大加回去（約 0.2～0.3 ms）。
    區塊比外框大 3 倍 spread，光暈在區塊邊界前就淡掉，看不到方形邊緣。"""
    s = 4
    m = spread * 3
    gx0, gy0, gx1, gy1 = _clip(img, x0 - m, y0 - m, x1 + m, y1 + m)
    if gx1 - gx0 < 4 * s or gy1 - gy0 < 4 * s:
        return
    roi = img[gy0:gy1, gx0:gx1]
    sw, sh = (gx1 - gx0 + s - 1) // s, (gy1 - gy0 + s - 1) // s
    layer = np.zeros((sh, sw, 3), np.uint8)
    c = tuple(int(v * strength) for v in color)
    round_rect(layer, (x0 - gx0) / s, (y0 - gy0) / s, (x1 - gx0) / s, (y1 - gy0) / s, c, r / s, 2)
    layer = cv2.GaussianBlur(layer, (0, 0), max(0.8, spread / (s * 1.6)))
    cv2.add(roi, cv2.resize(layer, (gx1 - gx0, gy1 - gy0), interpolation=cv2.INTER_LINEAR), dst=roi)


def pill(img, s, x, y, fg, bg, size, weight=600, pad=10, dot=None, edge=None):
    """膠囊標籤：(x, y) = 左上角；dot = 左邊小圓點顏色；edge = 外框顏色。回傳右邊界 x。"""
    tw, hgt = text_w(s, size, weight), int(size * 1.6)
    extra = int(size * 0.95) if dot is not None else 0
    x1 = x + pad * 2 + extra + tw
    if bg is not None:
        round_rect(img, x, y, x1, y + hgt, bg, hgt // 2)
    if edge is not None:
        round_rect(img, x, y, x1, y + hgt, edge, hgt // 2, 1)
    if dot is not None:
        cv2.circle(img, (x + pad + int(size * 0.3), y + hgt // 2), max(2, int(size * 0.28)), dot, -1, cv2.LINE_AA)
    text(img, s, (x + pad + extra, y + int(hgt * 0.7)), fg, size, weight)
    return x1


def grad_bar(img, x, y, w, h, frac, c0=GOLD, c1=GOLD_HI, back=(70, 62, 56)):
    """機率長條：深色軌道 + 左深右亮的漸層，兩端圓角。"""
    x, y, w, h = int(x), int(y), int(w), int(h)
    round_rect(img, x, y, x + w, y + h, back, h // 2)
    fw = int(round(w * max(0.0, min(1.0, frac))))
    if fw < h:
        if fw > 0:
            cv2.circle(img, (x + h // 2, y + h // 2), h // 2, c0, -1, cv2.LINE_AA)
        return
    key = (w, h, c0, c1)
    g = _GRAD.get(key)
    if g is None:
        t = np.linspace(0, 1, w, dtype=np.float32)[:, None]
        row = (np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t).astype(np.uint8)
        g = _cache_put(_GRAD, key, np.ascontiguousarray(np.broadcast_to(row[None], (h, w, 3))))
    r = h // 2
    x0, x1 = x + r, x + fw - r
    if x1 > x0:
        img[y:y + h, x0:x1] = g[:, r:r + (x1 - x0)]
    cv2.circle(img, (x + r, y + r), r, tuple(int(v) for v in g[0, 0]), -1, cv2.LINE_AA)
    cv2.circle(img, (x + fw - r, y + r), r, tuple(int(v) for v in g[0, max(0, fw - 1)]), -1, cv2.LINE_AA)


def corners(img, x0, y0, x1, y1, color, length, t=2):
    """四角括號框（不畫完整外框，畫面比較乾淨）。"""
    x0, y0, x1, y1, L = int(x0), int(y0), int(x1), int(y1), int(length)
    L = max(4, min(L, (x1 - x0) // 2, (y1 - y0) // 2))
    for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * L, cy), color, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), color, t, cv2.LINE_AA)


def ring(img, c, r, frac, color, back=(110, 100, 92), thickness=5):
    """按住進度圈：深色底盤 + 細軌道 + 進度弧（底下先畫一條較寬、較暗的弧當光暈，不用模糊）+ 弧端亮點。"""
    c = (int(c[0]), int(c[1]))
    cv2.circle(img, c, r + 9, BG, -1, cv2.LINE_AA)
    cv2.circle(img, c, r, back, 1, cv2.LINE_AA)
    f = max(0.0, min(1.0, frac))
    if f <= 0:
        return
    cv2.ellipse(img, c, (r, r), -90, 0, 360 * f, mix(BG, color, 0.35), thickness + 6, cv2.LINE_AA)
    cv2.ellipse(img, c, (r, r), -90, 0, 360 * f, color, thickness, cv2.LINE_AA)
    a = math.radians(-90 + 360 * f)
    cv2.circle(img, (int(c[0] + r * math.cos(a)), int(c[1] + r * math.sin(a))), max(2, thickness - 1), GOLD_HI, -1, cv2.LINE_AA)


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
        """剛確認的詞的亮度（1 → 0）。"""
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
