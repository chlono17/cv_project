"""A1-2 自動切段：手舉起來開始、放下結束（規則與門檻見 STATUS.md「A1-2 自動切段：事先登記」）。

「活動幀」= 至少偵測到一隻手，與凍結的 preprocess 裁休息幀用的條件相同；切段只決定哪些幀送進 preprocess，辨識系統不動。
AutoSegmenter 逐幀餵入 (是否活動, 這一幀的資料, t秒)，回傳事件：
  ("start",)        開始錄一段（已含開始前 0.3 秒的幀）
  ("end", items)    一段結束，items = 這段每一幀的資料（依序）
  ("drop",)         太短，丟掉
"""
from collections import deque

import numpy as np

ARM_S = 0.5     # 進入閒置後，要先連續這麼久沒有手才開放開始
START_S = 0.15  # 連續活動這麼久才開始
PRE_S = 0.3     # 開始前多帶的幀
END_S = 0.6     # 連續沒有手這麼久才結束
MAX_S = 6.0     # 最長一段
MIN_S = 0.3     # 第一個到最後一個活動幀至少相距這麼久


def is_active(hands):
    return bool((~np.isnan(hands[:, 0, 0])).any())


class AutoSegmenter:
    def __init__(self):
        self.reset()

    def reset(self):
        """回到閒置、還沒待命（手要先放下）。"""
        self.state, self.items = "wait_arm", []
        self.buf = deque()                 # 待命時最近的 (t, 活動, 資料)，給開始前的幀用
        self.inactive_since = self.active_since = self.last_active = self.t_start = None

    def cancel(self):
        """丟掉正在錄的段（例如合掌送出）；手還舉著，所以回到還沒待命。"""
        self.reset()

    def recording(self):
        return self.state == "rec"

    def update(self, active, item, t):
        if active:
            self.inactive_since = None
            self.active_since = t if self.active_since is None else self.active_since
        else:
            self.active_since = None
            self.inactive_since = t if self.inactive_since is None else self.inactive_since

        if self.state == "wait_arm":
            if not active and t - self.inactive_since >= ARM_S:
                self.state = "armed"
            return None

        if self.state == "armed":
            self.buf.append((t, active, item))
            while self.buf and t - self.buf[0][0] > PRE_S + START_S + 0.2:  # 多留一點，開始時再依時間篩
                self.buf.popleft()
            if active and t - self.active_since >= START_S - 1e-9:
                t0 = self.active_since - PRE_S - 1e-9
                self.items = [it for tt, _, it in self.buf if tt >= t0]
                self.first_active, self.last_active, self.t_start = self.active_since, t, t0
                self.state, self.buf = "rec", deque()
                return ("start",)
            return None

        # rec
        self.items.append(item)
        if active:
            self.last_active = t
        ended = (not active and t - self.inactive_since >= END_S - 1e-9) or t - self.t_start >= MAX_S
        if not ended:
            return None
        items, span = self.items, self.last_active - self.first_active
        forced = active  # 到最長時間時手還在
        self.reset()
        if not forced:
            self.state, self.inactive_since = "armed", t  # 手已經放下超過 END_S（> ARM_S），直接待命
        if span < MIN_S - 1e-9:
            return ("drop",)
        return ("end", items)
