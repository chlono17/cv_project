"""A1 手勢規則的單元測試（合成關鍵點）：python tests/test_gesture.py（不需要 pytest）"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aslcv.gesture import (FIST, NONE, ONE, PRAYER, THREE, THUMB, TWO, WAVE, ControlState,  # noqa: E402
                           GestureTracker, count_reversals, frame_gesture, hand_gesture)

SIZE = (1280, 720)
MCP = {5: (-30, -95), 9: (0, -100), 13: (25, -95), 17: (48, -85)}  # 像素，相對手腕；y 向下


def hand_px(ext=(), thumb="in"):
    """手掌朝鏡頭、手指朝上的合成手（像素座標、相對手腕）。ext = 伸直的手指（0 食、1 中、2 無名、3 小）。"""
    p = np.zeros((21, 2))
    for i, m in enumerate((5, 9, 13, 17)):
        b = np.array(MCP[m], float); d = b / np.linalg.norm(b)
        p[m] = b
        if i in ext:
            p[m + 1], p[m + 2], p[m + 3] = b + 35 * d, b + 60 * d, b + 80 * d
        else:  # 彎曲：指尖回到掌心
            p[m + 1], p[m + 2], p[m + 3] = b + 25 * d, b * 0.85, b * 0.7
    p[1], p[2] = (-25, -30), (-45, -55)
    p[3], p[4] = {"in": ((-40, -70), (-25, -65)), "out": ((-80, -65), (-115, -75))}[thumb]
    return p


def thumbs_up_px():
    """握拳、拇指朝上（從側面看拳頭）。"""
    p = np.zeros((21, 2))
    for m, b in {5: (-10, -100), 9: (-5, -85), 13: (0, -70), 17: (5, -55)}.items():
        b = np.array(b, float)
        p[m], p[m + 1], p[m + 2], p[m + 3] = b, b + (30, 0), b + (25, 15), b * 0.7
    p[1], p[2], p[3], p[4] = (-20, -50), (-25, -85), (-25, -135), (-25, -180)
    return p


def rotate(p, deg):
    a = np.deg2rad(deg)
    return p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def to_hands(left=None, right=None, at=((500, 400), (780, 400)), scale=1.0):
    """把像素手放到畫面上，轉成 (2, 21, 3) 正規化座標；None = 沒偵測到。"""
    h = np.full((2, 21, 3), np.nan)
    for s, p in enumerate((left, right)):
        if p is not None:
            xy = (p * scale + np.array(at[s])) / np.array(SIZE)
            h[s, :, :2], h[s, :, 2] = xy, 0
    return h


def test_static_single_hand():
    assert hand_gesture(hand_px((0,))) == ONE
    assert hand_gesture(hand_px((0,), "out")) == ONE          # 拇指不管
    assert hand_gesture(hand_px((0, 1))) == TWO
    assert hand_gesture(hand_px((0, 1, 2))) == THREE
    assert hand_gesture(hand_px((0, 1), "out")) == THREE      # ASL 的 3
    assert hand_gesture(thumbs_up_px()) == THUMB
    assert hand_gesture(hand_px((0, 1, 2, 3), "out")) == NONE  # 張開的手不是控制手勢
    assert hand_gesture(hand_px(())) == NONE                   # 拳頭、拇指收起
    assert hand_gesture(hand_px((1,))) == NONE                 # 只有中指
    assert hand_gesture(hand_px((0, 3))) == NONE


def test_pointing_sideways_is_not_one():
    side = rotate(hand_px((0,)), 90)
    assert hand_gesture(side) == NONE
    assert hand_gesture(side, use_up=False) == ONE  # 敏感度分析：拿掉朝上條件
    assert hand_gesture(rotate(thumbs_up_px(), 180)) == NONE  # 拇指朝下


def test_scale_and_aspect():
    for scale in (0.4, 1.0, 2.0):
        assert frame_gesture(to_hands(right=hand_px((0, 1))), SIZE)[0] == TWO
        assert frame_gesture(to_hands(right=hand_px((0, 1)), scale=scale), SIZE)[0] == TWO


def test_two_hands():
    assert frame_gesture(to_hands(hand_px((0,)), hand_px(())), SIZE)[0] == ONE
    assert frame_gesture(to_hands(hand_px((0,)), hand_px((0, 1))), SIZE)[0] == NONE  # 兩隻手不一致
    assert frame_gesture(to_hands(), SIZE)[0] == NONE


def test_prayer():
    open_ = hand_px((0, 1, 2, 3), "out")
    close = ((620, 400), (660, 400))
    assert frame_gesture(to_hands(open_, open_ * [-1, 1], at=close), SIZE)[0] == PRAYER
    assert frame_gesture(to_hands(open_, open_ * [-1, 1]), SIZE)[0] != PRAYER          # 兩手分開
    assert frame_gesture(to_hands(open_, None, at=close), SIZE)[0] != PRAYER          # 只抓到一隻手
    fist = hand_px(())
    assert frame_gesture(to_hands(fist, fist * [-1, 1], at=close), SIZE)[0] != PRAYER  # 拳頭碰拳頭


def run(tracker, frames, fps=30.0):
    return [(i / fps, g) for i, h in enumerate(frames) if (g := tracker.update(h, i / fps)) is not None]


def test_hold_fires_once_then_rearms():
    one, empty = to_hands(right=hand_px((0,))), to_hands()
    fired = run(GestureTracker(SIZE), [one] * 30 + [empty] * 12 + [one] * 20)
    assert [g for _, g in fired] == [ONE, ONE], fired
    assert 0.45 <= fired[0][0] <= 0.6, fired
    # 不放下就一直舉著：只觸發一次
    assert [g for _, g in run(GestureTracker(SIZE), [one] * 90)] == [ONE]
    # 中間只停 0.1 秒不夠解除不應期
    assert [g for _, g in run(GestureTracker(SIZE), [one] * 30 + [empty] * 3 + [one] * 30)] == [ONE]


def test_short_or_moving_does_not_fire():
    one = hand_px((0,))
    assert run(GestureTracker(SIZE), [to_hands(right=one)] * 12) == []  # 0.4 秒不夠
    moving = [to_hands(right=one, at=((0, 0), (400 + 12 * i, 400))) for i in range(40)]  # 每幀移 12 px
    assert run(GestureTracker(SIZE), moving) == []
    assert [g for _, g in run(GestureTracker(SIZE, still=None), moving)] == [ONE]


def test_count_reversals():
    assert count_reversals([0, 1, 2, 1, 0, 1, 2], 1.5) == 2
    assert count_reversals([0, 0.3, 0, 0.3, 0, 0.3], 0.5) == 0  # 抖動不算
    assert count_reversals([0, 5, 10], 1) == 0
    assert count_reversals(list(np.sin(np.linspace(0, 4 * np.pi, 60))), 0.9) == 4  # 峰、谷、峰、谷


def wave_frames(amp_px, open_hand=True, seconds=2.0, hz=2.0, fps=30.0):
    p = hand_px((0, 1, 2, 3), "out") if open_hand else hand_px(())
    return [to_hands(right=p, at=((0, 0), (640 + amp_px * np.sin(2 * np.pi * hz * i / fps), 400)))
            for i in range(int(seconds * fps))]


def test_wave():
    assert [g for _, g in run(GestureTracker(SIZE), wave_frames(100))] == [WAVE]  # 擺幅 ±1 掌長
    assert run(GestureTracker(SIZE), wave_frames(15)) == []                      # 擺幅太小
    assert run(GestureTracker(SIZE), wave_frames(100, open_hand=False)) == []     # 握拳不算
    assert run(GestureTracker(SIZE), wave_frames(100, seconds=0.8)) == []         # 太短


def test_control_state():
    one, two, empty = to_hands(right=hand_px((0,))), to_hands(right=hand_px((0, 1))), to_hands()
    up = to_hands(right=thumbs_up_px())
    open_ = hand_px((0, 1, 2, 3), "out")
    pray = to_hands(open_, open_ * [-1, 1], at=((620, 400), (660, 400)))

    def actions(cs, frames, t0=0.0, fps=30.0):
        return [a for i, h in enumerate(frames) if (a := cs.step(h, t0 + i / fps)) is not None]

    cs = ControlState(SIZE)
    cs.set_mode("sign", 0.0)
    assert actions(cs, [one] * 60 + [up] * 60) == []  # 辨識中一律當手語
    cs.set_mode("await", 0.0)
    assert actions(cs, [empty] * 15 + [two] * 30 + [empty] * 15 + [up] * 30) == [("select", 1), ("confirm", 1)]
    cs.set_mode("await", 0.0)
    assert actions(cs, [up] * 40) == [("confirm", 0)]  # 一般模式：讚 = 確認第 1 名
    cs.set_mode("await", 0.0)
    assert actions(cs, [up] * 10) == []  # 剛進入狀態的 0.5 秒不解讀
    cs.set_mode("await", 0.0)
    assert actions(cs, [empty] * 15 + wave_frames(100)) == [("redo",)]
    strict = ControlState(SIZE, strict=True)
    strict.set_mode("await", 0.0)
    assert actions(strict, [up] * 40) == []  # 退路模式：一定要先用手指選
    strict.set_mode("await", 0.0)
    assert actions(strict, [empty] * 15 + [one] * 30 + [empty] * 15 + [up] * 30) == [("select", 0), ("confirm", 0)]
    cs.set_mode("idle", 0.0)
    assert actions(cs, [up] * 40 + [empty] * 15 + [one] * 40) == []  # 閒置只解讀合掌
    cs.set_mode("idle", 0.0)
    assert actions(cs, [pray] * 40) == [("send",)]
    cs.set_mode("await", 0.0)
    assert actions(cs, [pray] * 40) == []



def test_fist():
    fist = hand_px(())
    assert hand_gesture(fist) == NONE                      # 預設不判斷握拳（與 A1 相同）
    assert hand_gesture(fist, fist=True) == FIST
    assert hand_gesture(hand_px((), "out"), fist=True) == NONE  # 拇指伸出不算
    assert hand_gesture(thumbs_up_px(), fist=True) == THUMB
    assert hand_gesture(hand_px((0,)), fist=True) == ONE
    # 等待確認時（fist=False）一隻手握拳不影響另一隻手的 1 根手指
    assert frame_gesture(to_hands(fist, hand_px((0,)), at=((300, 400), (900, 400))), SIZE)[0] == ONE
    f = to_hands(right=fist)
    fired = run(GestureTracker(SIZE, fist=True), [f] * 40)
    assert [g for _, g in fired] == [FIST] and 0.95 <= fired[0][0] <= 1.1, fired  # 要 1.0 秒
    assert run(GestureTracker(SIZE, fist=True), [f] * 25) == []
    assert run(GestureTracker(SIZE), [f] * 40) == []


def test_one_step_and_fist_state():
    one, two, empty = to_hands(right=hand_px((0,))), to_hands(right=hand_px((0, 1))), to_hands()
    up, f = to_hands(right=thumbs_up_px()), to_hands(right=hand_px(()))

    def actions(cs, frames, t0=0.0, fps=30.0):
        return [a for i, h in enumerate(frames) if (a := cs.step(h, t0 + i / fps)) is not None]

    cs = ControlState(SIZE, steps=1)
    cs.set_mode("await", 0.0)
    assert actions(cs, [empty] * 15 + [two] * 30) == [("confirm", 1)]  # 一步：手指直接確認
    cs.set_mode("await", 0.0)
    assert actions(cs, [up] * 40) == [("confirm", 0)]
    strict = ControlState(SIZE, strict=True, steps=1)
    strict.set_mode("await", 0.0)
    assert actions(strict, [up] * 40) == []
    strict.set_mode("await", 0.0)
    assert actions(strict, [empty] * 15 + [one] * 30) == [("confirm", 0)]
    # 握拳：只在閒置、且要開 fist
    assert (lambda c: (c.set_mode("idle", 0.0), actions(c, [f] * 60))[1])(ControlState(SIZE)) == []
    cf = ControlState(SIZE, fist=True)
    cf.set_mode("idle", 0.0)
    assert actions(cf, [f] * 60) == [("delete",)]
    cf.set_mode("await", 0.0)
    assert actions(cf, [f] * 60) == []
    # 進度：等待確認時 1 根手指持續中
    cs = ControlState(SIZE)
    cs.set_mode("await", 0.0)
    actions(cs, [empty] * 15 + [one] * 8)
    g, frac, pos = cs.progress(23 / 30)
    assert g == ONE and 0.3 < frac < 0.6, (g, frac)
    cs.set_mode("idle", 0.0)
    actions(cs, [empty] * 15 + [one] * 8)
    assert cs.progress(23 / 30) is None  # 閒置時 1 根手指無效，不畫進度


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
