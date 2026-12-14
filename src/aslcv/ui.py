"""demo 畫面的繪圖輔助（只畫圖，不碰辨識、手勢判斷或 LLM）。

只用 OpenCV 5 + numpy：文字用 OpenCV 5 的 FontFace（內建 sans，含中文字型），半透明面板只混合該區塊（不複製整張畫面），
讓每幀繪圖時間維持在幾毫秒內（量法：scripts/bench_ui.py；demo 執行時設環境變數 ASL_UI_TIMING=1 會定期印出平均）。
座標以 1280×720 為基準，其他解析度依高度等比例縮放。
"""
import cv2
import numpy as np

# BGR 色票
BG = (28, 24, 22)          # 面板底色（深灰藍）
CARD = (58, 50, 46)        # 卡片底色
TEXT = (245, 245, 245)
MUTED = (170, 170, 170)
YELLOW = (0, 215, 255)     # 候選詞、手勢進度
ORANGE = (0, 140, 255)     # 比劃者改選的詞
GREEN = (120, 225, 120)    # LLM 句子
GREEN_DOT = (90, 200, 90)  # 待機狀態
RED = (60, 60, 235)        # 錄製中

_FONT = None
_SOLID = {}  # blend_rect 用的同色陣列，依（大小、顏色）快取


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


def blend_rect(img, x0, y0, x1, y1, color, alpha):
    """半透明矩形：只混合這個區塊（in-place）。alpha = 面板顏色的比重。"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    key = (roi.shape, color)
    const = _SOLID.get(key)
    if const is None:  # 同色陣列快取起來：每幀重新配置一塊要約 1 ms，快取後整個混合約 0.15 ms
        if len(_SOLID) > 64:
            _SOLID.clear()
        const = _SOLID[key] = np.full(roi.shape, color, np.uint8)
    cv2.addWeighted(roi, 1 - alpha, const, alpha, 0, dst=roi)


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


def pill(img, s, x, y, fg, bg, size, weight=600, pad=10, dot=None):
    """膠囊標籤：(x, y) = 左上角；dot = 左邊小圓點顏色。回傳右邊界 x。"""
    tw, hgt = text_w(s, size, weight), int(size * 1.5)
    extra = int(size * 0.9) if dot is not None else 0
    x1 = x + pad * 2 + extra + tw
    round_rect(img, x, y, x1, y + hgt, bg, hgt // 2)
    if dot is not None:
        cv2.circle(img, (x + pad + int(size * 0.3), y + hgt // 2), int(size * 0.3), dot, -1, cv2.LINE_AA)
    text(img, s, (x + pad + extra, y + int(hgt * 0.72)), fg, size, weight)
    return x1


def bar(img, x, y, w, h, frac, color, back=(90, 85, 80)):
    """水平進度條（機率）。"""
    round_rect(img, x, y, x + w, y + h, back, h // 2)
    fw = int(round(w * max(0.0, min(1.0, frac))))
    if fw >= h:
        round_rect(img, x, y, x + fw, y + h, color, h // 2)


def ring(img, c, r, frac, color, back=(200, 200, 200), thickness=6):
    """按住進度圈：深色底盤 + 灰色外圈 + 依進度填滿的弧。"""
    c = (int(c[0]), int(c[1]))
    cv2.circle(img, c, r + 6, BG, -1, cv2.LINE_AA)
    cv2.circle(img, c, r, back, 2, cv2.LINE_AA)
    if frac > 0:
        cv2.ellipse(img, c, (r, r), -90, 0, 360 * min(1.0, frac), color, thickness, cv2.LINE_AA)


def border(img, color, t):
    """整個畫面的外框（錄製中）。"""
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, t)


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
