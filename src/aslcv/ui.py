"""demo 畫面的繪圖輔助（只畫圖，不碰辨識、手勢判斷或 LLM）。

設計：精緻簡約——浮在畫面上的象牙白圓角卡片（淡邊框 + 淡陰影）、深暖灰文字、句子用襯線字；
陶土橘只用在比劃者改選的詞；五個狀態各有一個顏色（只上在圓點與淡色底，文字不用彩色）；選中的東西用深色卡片表示。
字型：OpenCV 5 的 cv2.FontFace 可以直接讀 TTF，所以先找系統字型（Windows：Segoe UI、Georgia；macOS：SF、Georgia），
找不到才用 OpenCV 內建字型（sans、uni）；中文缺字時 OpenCV 會自動改用內建中文字型。不需要另外安裝套件。
效能：卡片陰影的形狀依大小快取，每幀只做一次減法；同色陣列快取。量法：scripts/bench_ui.py；
demo 執行時設環境變數 ASL_UI_TIMING=1 會定期印出平均。座標以 1280×720 為基準，其他解析度依高度等比例縮放。
"""
import os
import time

import cv2
import numpy as np

# BGR 色票（暖色調）
IVORY = (245, 249, 250)    # 卡片底色 #FAF9F5
SAND = (230, 238, 240)     # 卡片內的次要底色 #F0EEE6
LINE = (220, 230, 232)     # 細邊框、機率條軌道 #E8E6DC
INK = (19, 20, 20)         # 主要文字 #141413
DARK = (29, 30, 31)        # 選中的卡片 #1F1E1D
SUB = (89, 93, 94)         # 次要文字 #5E5D59
HINT = (127, 134, 135)     # 標籤、提示 #87867F
ACCENT = (87, 119, 217)    # 陶土橘 #D97757：只用在改選的詞
# 狀態色（只用在狀態標籤的圓點、淡色底與錄製外框；文字一律用 INK / SUB / HINT）
GRAY = (144, 152, 155)     # 待機 #9B9890
RED = (69, 69, 214)        # 錄製中 #D64545
BLUE = (219, 111, 47)      # 確認這個詞 #2F6FDB
VIOLET = (198, 91, 123)    # 選一個句子 #7B5BC6
GREEN = (92, 143, 58)      # 造句完成 #3A8F5C

_WIN, _MAC = "C:/Windows/Fonts/", "/System/Library/Fonts/"
_FACES = {  # (類別, 粗細) → 依序嘗試的字型檔；最後一個是 OpenCV 內建字型
    ("sans", 400): [_WIN + "segoeui.ttf", _MAC + "SFNS.ttf", "sans"],
    ("sans", 600): [_WIN + "seguisb.ttf", _MAC + "SFNS.ttf", "sans"],
    ("sans", 700): [_WIN + "segoeuib.ttf", _MAC + "SFNS.ttf", "sans"],
    ("serif", 400): [_WIN + "georgia.ttf", _MAC + "Supplemental/Georgia.ttf", "uni"],
    ("serif", 700): [_WIN + "georgiab.ttf", _MAC + "Supplemental/Georgia Bold.ttf", "uni"],
}
_SCALE = {"segoeui": 1.12, "seguisb": 1.12, "segoeuib": 1.12, "SFNS": 1.06, "georgia": 1.06, "georgiab": 1.06,
          "Georgia": 1.06, "Georgia Bold": 1.06}  # 系統字型同樣像素看起來比內建字型小，放大到差不多
_LOADED = {}
_SOLID = {}   # 同色陣列快取（大小、顏色）
_SHADOW = {}  # 陰影形狀快取（大小、圓角）


def face(kind="sans", weight=400):
    """回傳 (FontFace, 放大倍率)；依 _FACES 的順序找第一個存在的字型檔。"""
    w = min((400, 600, 700) if kind == "sans" else (400, 700), key=lambda v: abs(v - weight))
    key = (kind, w)
    if key not in _LOADED:
        for p in _FACES[key]:
            if "/" in p and not os.path.exists(p):
                continue
            try:
                f = cv2.FontFace(p)
            except cv2.error:
                continue
            _LOADED[key] = (f, _SCALE.get(os.path.splitext(os.path.basename(p))[0], 1.0))
            break
    return _LOADED[key]


def font_names():
    """目前實際用到的字型（印在終端機，方便確認 Windows / Mac 是否找到系統字型）。"""
    return {f"{k}{w}": face(k, w)[0].getName() for k, w in _FACES}


def text(img, s, org, color, size, weight=400, align="left", kind="sans"):
    """畫一行字（org = 基線上的左端；align=right / center 時是右端 / 中點），回傳下一個字可以接著畫的 x。"""
    f, sc = face(kind, weight)
    flags = {"right": cv2.PUT_TEXT_ALIGN_RIGHT, "center": cv2.PUT_TEXT_ALIGN_CENTER}.get(align, cv2.PUT_TEXT_ALIGN_LEFT)
    end, _ = cv2.putText(img, s, (int(org[0]), int(org[1])), color, f, max(6, int(size * sc)), weight, flags)
    return end[0]


def text_w(s, size, weight=400, kind="sans"):
    """文字寬度（像素）。"""
    f, sc = face(kind, weight)
    return cv2.getTextSize((0, 0), s, (0, 0), f, max(6, int(size * sc)), weight)[2]


def fit(s, size, weight, room, smallest=12, kind="sans"):
    """一行放不下時縮小字，回傳字的大小。"""
    tw = text_w(s, size, weight, kind)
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


def round_outline(img, x0, y0, x1, y1, color, r=8, t=1):
    """圓角矩形外框（細邊框）。"""
    x0, y0, x1, y1, r = int(x0), int(y0), int(x1), int(y1), int(r)
    r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    for p, q in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
        cv2.line(img, p, q, color, t, cv2.LINE_AA)
    for (cx, cy), ang in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)):
        cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, color, t, cv2.LINE_AA)


def shadow(img, x0, y0, x1, y1, r, spread=14, strength=38, dy=4):
    """柔和陰影：模糊過的圓角形狀依大小快取，每幀只對該區塊做一次減法（變暗）。"""
    w, h, s = int(x1 - x0), int(y1 - y0), int(spread)
    key = (w, h, int(r), s, strength)
    m = _SHADOW.get(key)
    if m is None:
        if len(_SHADOW) > 32:
            _SHADOW.clear()
        m = np.zeros((h + 4 * s, w + 4 * s), np.float32)
        round_rect(m, 2 * s, 2 * s, 2 * s + w, 2 * s + h, 1.0, r)
        m = cv2.GaussianBlur(m, (0, 0), s / 2)
        m = _SHADOW[key] = cv2.merge([(m * strength).astype(np.uint8)] * 3)
    gx0, gy0 = int(x0) - 2 * s, int(y0) - 2 * s + dy
    cx0, cy0, cx1, cy1 = _clip(img, gx0, gy0, gx0 + m.shape[1], gy0 + m.shape[0])
    if cx1 > cx0 and cy1 > cy0:
        roi = img[cy0:cy1, cx0:cx1]
        cv2.subtract(roi, m[cy0 - gy0:cy1 - gy0, cx0 - gx0:cx1 - gx0], dst=roi)


def card(img, x0, y0, x1, y1, r=16, fill=IVORY, edge=LINE, lift=True):
    """浮起來的卡片：陰影 + 實心圓角底 + 細邊框。"""
    if lift:
        shadow(img, x0, y0, x1, y1, r)
    round_rect(img, x0, y0, x1, y1, fill, r)
    if edge is not None:
        round_outline(img, x0, y0, x1, y1, edge, r)


def bar(img, x, y, w, h, frac, color, track=LINE):
    """細的機率條：軌道 + 填色，兩端圓角（一個數列一個顏色）。"""
    round_rect(img, x, y, x + w, y + h, track, h // 2)
    fw = int(round(w * max(0.0, min(1.0, frac))))
    if fw > 0:
        round_rect(img, x, y, x + max(fw, h), y + h, color, h // 2)


def ring(img, c, r, frac, color=INK, track=LINE, thickness=4):
    """按住進度圈：象牙白底盤（含陰影）+ 淡色軌道 + 深色進度弧。"""
    c = (int(c[0]), int(c[1]))
    R = r + thickness + 6
    shadow(img, c[0] - R, c[1] - R, c[0] + R, c[1] + R, R, spread=8, strength=40, dy=2)
    cv2.circle(img, c, R, IVORY, -1, cv2.LINE_AA)
    cv2.circle(img, c, r, track, thickness, cv2.LINE_AA)
    f = max(0.0, min(1.0, frac))
    if f > 0:
        cv2.ellipse(img, c, (r, r), -90, 0, 360 * f, color, thickness, cv2.LINE_AA)


def tint(color, t=0.14, base=IVORY):
    """狀態色的淡色版（卡片底色用）。"""
    return mix(base, color, t)


def wrap(s, size, weight, room, max_lines=2, kind="sans", smallest=12):
    """把一句話斷成最多 max_lines 行（英文依空白、中文依字），放不下就縮小字；回傳 (行, 字的大小)。"""
    size = int(size)
    while True:
        lines, cur = [], ""
        tokens = s.split(" ") if " " in s else list(s)
        sep = " " if " " in s else ""
        for t in tokens:
            cand = (cur + sep + t) if cur else t
            if text_w(cand, size, weight, kind) <= room or not cur:
                cur = cand
            else:
                lines.append(cur); cur = t
        lines.append(cur)
        if (len(lines) <= max_lines and all(text_w(x, size, weight, kind) <= room for x in lines)) or size <= smallest:
            return lines[:max_lines], size
        size = max(smallest, int(size * 0.92))


def icon(img, name, c, r, color):
    """手勢的小圖示（線條畫，Windows / Mac 一樣）：'1' '2' '3' 數字、check 讚、cross ✖、send 合掌送出、delete 握拳刪除、wave 搖手。"""
    x, y = int(c[0]), int(c[1])
    t = max(2, int(r * 0.16))
    if name in ("1", "2", "3"):
        text(img, name, (x, y + int(r * 0.42)), color, r * 1.15, 600, align="center")
    elif name == "check":
        pts = np.array([(x - r * 0.45, y), (x - r * 0.12, y + r * 0.35), (x + r * 0.5, y - r * 0.4)], np.int32)
        cv2.polylines(img, [pts], False, color, t, cv2.LINE_AA)
    elif name == "cross":
        a = int(r * 0.42)
        cv2.line(img, (x - a, y - a), (x + a, y + a), color, t + 1, cv2.LINE_AA)
        cv2.line(img, (x - a, y + a), (x + a, y - a), color, t + 1, cv2.LINE_AA)
    elif name == "send":
        a = int(r * 0.45)
        cv2.line(img, (x, y + a), (x, y - a), color, t, cv2.LINE_AA)
        cv2.polylines(img, [np.array([(x - a * 0.7, y - a * 0.2), (x, y - a), (x + a * 0.7, y - a * 0.2)], np.int32)], False, color, t, cv2.LINE_AA)
    elif name == "delete":
        a = int(r * 0.45)
        cv2.line(img, (x + a, y), (x - a, y), color, t, cv2.LINE_AA)
        cv2.polylines(img, [np.array([(x - a * 0.2, y - a * 0.7), (x - a, y), (x - a * 0.2, y + a * 0.7)], np.int32)], False, color, t, cv2.LINE_AA)
    elif name == "wave":
        xs = np.linspace(-r * 0.5, r * 0.5, 13)
        pts = np.stack([x + xs, y + r * 0.22 * np.sin(xs / (r * 0.5) * 2 * np.pi)], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, color, t, cv2.LINE_AA)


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
