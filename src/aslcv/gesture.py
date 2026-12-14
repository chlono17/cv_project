"""A1 手勢操作：從 MediaPipe 手部 21 點判斷控制手勢（規則與門檻見 STATUS.md「A1 手勢操作：事先登記」）。

- frame_gesture(hands, size)：單幀靜態手勢 ONE / TWO / THREE / THUMB / PRAYER / NONE（fist=True 時另有 FIST）
- GestureTracker：逐幀餵入，依「連續 0.5 秒（握拳 1.0 秒）穩定且手停住」或「1.5 秒內搖手」觸發，含不應期
- ControlState：狀態機（辨識中不解讀；等待確認解讀 1/2/3/讚/搖手；閒置解讀合掌，fist=True 時加握拳）
  一步／兩步確認、握拳見 STATUS.md「A1 擴充：一步／兩步確認、握拳…：事先登記」
  雙手食指交叉 CROSS（cross=True，只在等待確認）= 重比，見 STATUS.md「雙手食指交叉 ✖ = 重比：事先登記」
座標：hands 為 (2, 21, 3)，x、y 是影像正規化座標（畫面不翻轉），沒偵測到為 NaN；size = (寬, 高)。
只用 2D，x × 寬、y × 高 校正長寬比；門檻都是掌長（手腕到中指根）的倍數。辨識系統不受影響。
"""
from collections import deque

import numpy as np

NONE, ONE, TWO, THREE, THUMB, PRAYER, WAVE, FIST = "none", "one", "two", "three", "thumb", "prayer", "wave", "fist"
CROSS = "cross"
STATIC = (ONE, TWO, THREE, THUMB, PRAYER)

# 事先登記的門檻（改動要記成事後變更）
EXT, CURL = 1.5, 1.3            # 四指：指尖到手腕 / 指根到手腕；CURL 1.2 → 1.3 是事後變更（S4 依 G1L 定案，2026-12-14）
THUMB_EXT, THUMB_IN = 0.8, 0.5  # 拇指尖到食指根，掌長倍數
UP = 0.5                        # 指尖比指根高（掌長倍數）
PRAYER_CENTER, PRAYER_TIP = 0.8, 0.6
HOLD_S, STILL = 0.5, 0.6        # 穩定時間（秒）、手腕範圍上限（掌長倍數）
WAVE_S, WAVE_DET, WAVE_OPEN, WAVE_AMP, WAVE_REV = 1.5, 0.8, 0.6, 0.5, 3
REFRACT_S = 0.3
SETTLE_S = 0.5                  # 進入可解讀的狀態後先等多久
FIST_HOLD_S = 1.0               # 握拳的穩定時間（A1 擴充登記）
AWAIT_GESTURES = (ONE, TWO, THREE, THUMB, WAVE)

FINGERS = [(8, 5), (12, 9), (16, 13), (20, 17)]  # (指尖, 指根)：食、中、無名、小


def to_px(hand, size):
    return hand[:, :2] * np.asarray(size, np.float64)[None]


def palm_len(p):
    return float(np.linalg.norm(p[9] - p[0]))


def finger_states(p):
    """p = (21, 2) 像素座標。回傳四指狀態（1 伸直、0 彎曲、-1 不確定）與拇指狀態。"""
    pl = palm_len(p)
    fs = []
    for tip, mcp in FINGERS:
        r = np.linalg.norm(p[tip] - p[0]) / max(np.linalg.norm(p[mcp] - p[0]), 1e-6)
        fs.append(1 if r >= EXT else 0 if r <= CURL else -1)
    t = np.linalg.norm(p[4] - p[5]) / max(pl, 1e-6)
    thumb = 1 if t >= THUMB_EXT else 0 if t <= THUMB_IN else -1
    return fs, thumb


def _up(p, idx, use_up=True):
    if not use_up:
        return True
    pl = palm_len(p)
    return all(p[mcp, 1] - p[tip, 1] >= UP * pl for tip, mcp in (FINGERS[i] for i in idx))


def hand_gesture(p, use_up=True, fist=False):
    """單隻手的靜態手勢（不含 PRAYER）。use_up=False 只給敏感度分析用（拿掉「手指朝上」條件）。
    fist=True 才判斷握拳（只在閒置與自動切段的錄詞中），其他情況的結果與 A1 登記完全相同。"""
    if palm_len(p) < 1e-6:
        return NONE
    fs, thumb = finger_states(p)
    if -1 in fs:
        return NONE
    ext = tuple(i for i, f in enumerate(fs) if f == 1)
    if ext == (0,) and _up(p, ext, use_up):
        return ONE
    if ext == (0, 1) and _up(p, ext, use_up):
        if thumb == 0:
            return TWO
        if thumb == 1:
            return THREE  # ASL 的 3：拇指＋食＋中
        return NONE
    if ext == (0, 1, 2) and _up(p, ext, use_up):
        return THREE
    if ext == () and thumb == 1 and p[2, 1] - p[4, 1] >= UP * palm_len(p):
        return THUMB
    if fist and ext == () and thumb == 0:
        return FIST
    return NONE


def n_extended(p):
    return sum(f == 1 for f in finger_states(p)[0])


def is_prayer(pa, pb):
    pl = (palm_len(pa) + palm_len(pb)) / 2
    if pl < 1e-6:
        return False
    ca, cb = pa[[0, 5, 9, 13, 17]].mean(0), pb[[0, 5, 9, 13, 17]].mean(0)
    return (np.linalg.norm(ca - cb) <= PRAYER_CENTER * pl and np.linalg.norm(pa[12] - pb[12]) <= PRAYER_TIP * pl
            and n_extended(pa) >= 3 and n_extended(pb) >= 3 and pa[12, 1] < pa[0, 1] and pb[12, 1] < pb[0, 1])


def index_only(p):
    """食指伸直、中／無名／小指彎曲（拇指不管、不要求朝上）：交叉手勢裡每一隻手的樣子。"""
    return palm_len(p) >= 1e-6 and finger_states(p)[0] == [1, 0, 0, 0]


def _segments_cross(a, b, c, d):
    """線段 ab 與 cd 是否相交（2D；端點剛好碰到也算）。"""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_seg(p, q, r):
        return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return ((o1 == 0 and on_seg(a, b, c)) or (o2 == 0 and on_seg(a, b, d))
            or (o3 == 0 and on_seg(c, d, a)) or (o4 == 0 and on_seg(c, d, b)))


def is_cross(pa, pb):
    """雙手食指交叉：兩隻手都是 index_only，且兩隻食指（指根 5 → 指尖 8）的線段相交。"""
    return index_only(pa) and index_only(pb) and _segments_cross(pa[5], pa[8], pb[5], pb[8])


def frame_gesture(hands, size, use_up=True, fist=False, cross=False):
    """單幀手勢與「位置」（手勢那隻手的手腕，PRAYER／CROSS 為兩手中點；用來判斷手有沒有停住）和掌長。
    cross=True 才判斷雙手食指交叉；兩隻手都只伸食指但沒交叉 → NONE（避免交叉成形前被當成比 1）。"""
    det = [s for s in (0, 1) if not np.isnan(hands[s, 0, 0])]
    ps = {s: to_px(hands[s], size) for s in det}
    if len(det) == 2 and is_prayer(ps[0], ps[1]):
        return PRAYER, (ps[0][0] + ps[1][0]) / 2, (palm_len(ps[0]) + palm_len(ps[1])) / 2
    if cross and len(det) == 2 and index_only(ps[0]) and index_only(ps[1]):
        if _segments_cross(ps[0][5], ps[0][8], ps[1][5], ps[1][8]):
            return CROSS, (ps[0][0] + ps[1][0]) / 2, (palm_len(ps[0]) + palm_len(ps[1])) / 2
        return NONE, None, None
    found = {}
    for s in det:
        g = hand_gesture(ps[s], use_up, fist)
        if g != NONE:
            found[s] = g
    if len(set(found.values())) != 1:
        return NONE, None, None
    s = next(iter(found))
    return found[s], ps[s][0], palm_len(ps[s])


class GestureTracker:
    """逐幀餵入 (hands, t秒)，回傳這一幀觸發的手勢（沒有就 None）。"""

    def __init__(self, size, hold_s=HOLD_S, still=STILL, use_up=True, only=None, fist=False, cross=False):
        """only = 只看這些手勢（其他一律當 NONE）；自動切段的辨識中只看 (PRAYER,)（加 --fist 時含 FIST）。
        fist = 是否判斷握拳（穩定時間 FIST_HOLD_S）；cross = 是否判斷雙手食指交叉。"""
        self.size, self.hold_s, self.still, self.use_up, self.only = size, hold_s, still, use_up, only
        self.fist, self.cross = fist, cross
        self.run = []                 # 目前連續同一靜態手勢的 (t, 位置, 掌長)
        self.run_g = NONE
        self.hist = deque()           # 搖手用：(t, {slot: (手腕x, 掌長, 張開)})
        self.armed, self.none_since = True, None

    def reset(self):
        self.__init__(self.size, self.hold_s, self.still, self.use_up, self.only, self.fist, self.cross)

    def hold_for(self, g):
        return FIST_HOLD_S if g == FIST else self.hold_s

    def progress(self):
        """目前持續中的靜態手勢與進度（0～1，給畫面畫圓圈）、那隻手的手腕像素位置；沒有就 None。"""
        if not self.armed or self.run_g == NONE or not self.run:
            return None
        return self.run_g, min(1.0, (self.run[-1][0] - self.run[0][0]) / self.hold_for(self.run_g)), self.run[-1][1]

    def update(self, hands, t):
        g, pos, pl = frame_gesture(hands, self.size, self.use_up, self.fist, self.cross)
        if self.only is not None and g not in self.only:
            g = NONE
        # 不應期：觸發後要 NONE 連續 REFRACT_S 秒才重新開放
        wave_now = self._wave(hands, t) and (self.only is None or WAVE in self.only)
        if not self.armed:
            if g == NONE and not wave_now:
                self.none_since = t if self.none_since is None else self.none_since
                if t - self.none_since >= REFRACT_S:
                    self.armed = True
            else:
                self.none_since = None
            self.run, self.run_g = [], NONE
            return None
        if wave_now:
            return self._fire(WAVE)
        if g == NONE or g != self.run_g:
            self.run, self.run_g = ([] if g == NONE else [(t, pos, pl)]), g
            return None
        self.run.append((t, pos, pl))
        if self.run[-1][0] - self.run[0][0] >= self.hold_for(g):
            xy = np.array([r[1] for r in self.run])
            plm = float(np.median([r[2] for r in self.run]))
            if self.still is None or (np.ptp(xy, 0) <= self.still * plm).all():
                return self._fire(g)
            self.run.pop(0)  # 還在動：視窗往前滑
        return None

    def _fire(self, g):
        self.armed, self.none_since, self.run, self.run_g = False, None, [], NONE
        self.hist.clear()
        return g

    def _wave(self, hands, t):
        info = {}
        for s in (0, 1):
            if not np.isnan(hands[s, 0, 0]):
                p = to_px(hands[s], self.size)
                info[s] = (p[0, 0], palm_len(p), n_extended(p) >= 3)
        self.hist.append((t, info))
        while self.hist and t - self.hist[0][0] > WAVE_S:
            self.hist.popleft()
        if t - self.hist[0][0] < WAVE_S * 0.9:  # 視窗還沒滿
            return False
        n = len(self.hist)
        for s in (0, 1):
            rows = [h[s] for _, h in self.hist if s in h]
            if len(rows) < WAVE_DET * n or sum(r[2] for r in rows) < WAVE_OPEN * len(rows):
                continue
            if count_reversals([r[0] for r in rows], WAVE_AMP * float(np.median([r[1] for r in rows]))) >= WAVE_REV:
                return True
        return False


def count_reversals(xs, amp):
    """方向反轉次數：每段擺動至少 amp 才算（遲滯，小抖動不算）。"""
    if amp <= 0 or len(xs) < 3:
        return 0
    n, direction, lo, hi = 0, 0, xs[0], xs[0]
    for x in xs[1:]:
        lo, hi = min(lo, x), max(hi, x)
        if direction == 0:  # 還沒決定方向：從起點量
            if x - lo >= amp:
                direction, lo, hi = 1, x, x
            elif hi - x >= amp:
                direction, lo, hi = -1, x, x
        elif direction == 1:  # 往右：hi 是這段的最遠點
            if hi - x >= amp:
                n, direction, lo, hi = n + 1, -1, x, x
        elif x - lo >= amp:  # 往左
            n, direction, lo, hi = n + 1, 1, x, x
    return n


class ControlState:
    """手勢操作的狀態機。mode：'sign'（辨識中）、'await'（等待確認）、'idle'（詞與詞之間）。
    step() 回傳要執行的動作：('select', k)、('confirm', k)、('redo',)、('send',)、('delete',) 或 None。
    steps = 2：手指只反白、讚確認（A1 登記）；steps = 1：手指直接確認第 k 名、讚 = 第 1 名。fist = 閒置時握拳刪除上一個詞。
    cross = 等待確認時雙手食指交叉 = 重比（與搖手相同）。"""

    def __init__(self, size, strict=False, steps=2, fist=False, cross=False):
        self.tracker, self.strict, self.steps, self.fist = GestureTracker(size), strict, steps, fist
        self.cross = cross
        self.mode, self.since, self.sel = "idle", 0.0, None

    def set_mode(self, mode, t):
        self.mode, self.since, self.sel = mode, t, None
        self.tracker.fist = self.fist and mode == "idle"  # 握拳只在閒置判斷，等待確認的判斷與 A1 相同
        self.tracker.cross = self.cross and mode == "await"  # 交叉只在等待確認判斷
        self.tracker.reset()

    def valid(self):
        """目前狀態有效的手勢（畫面說明與進度圈用）。"""
        if self.mode == "await":
            return AWAIT_GESTURES + ((CROSS,) if self.cross else ())
        if self.mode == "idle":
            return (PRAYER, FIST) if self.fist else (PRAYER,)
        return ()

    def progress(self, t):
        if self.mode == "sign" or t - self.since < SETTLE_S:
            return None
        pr = self.tracker.progress()
        return pr if pr and pr[0] in self.valid() else None

    def step(self, hands, t):
        if self.mode == "sign" or t - self.since < SETTLE_S:
            return None  # 辨識中一律當手語；剛切換狀態先讓手放下
        g = self.tracker.update(hands, t)
        if g is None:
            return None
        if self.mode == "await":
            if g in (ONE, TWO, THREE):
                k = (ONE, TWO, THREE).index(g)
                if self.steps == 1:
                    return ("confirm", k)
                self.sel = k
                return ("select", self.sel)
            if g == THUMB and self.steps == 1:
                return None if self.strict else ("confirm", 0)
            if g == THUMB and (self.sel is not None or not self.strict):
                return ("confirm", 0 if self.sel is None else self.sel)
            if g == WAVE or g == CROSS:
                return ("redo",)
        elif self.mode == "idle" and g == PRAYER:
            return ("send",)
        elif self.mode == "idle" and g == FIST:
            return ("delete",)
        return None
