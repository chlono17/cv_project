"""雙手食指交叉 CROSS（--cross）的單元測試：python tests/test_cross.py（不需要 pytest）
規則見 STATUS.md「雙手食指交叉 ✖ = 重比：事先登記」。合成手沿用 test_gesture.py。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_gesture import SIZE, hand_px, rotate, thumbs_up_px, to_hands  # noqa: E402

from aslcv.gesture import (CROSS, NONE, ONE, PRAYER, THUMB, WAVE, ControlState, frame_gesture,  # noqa: E402
                           index_only, is_cross)

FPS = 30.0


def crossed(tilt=40, gap=0, scale=1.0):
    """左手（鏡像）往右上、右手往左上各只伸食指，手腕距中線 110 + gap/2 像素：gap = 0 時兩隻食指相交成 ✖。"""
    left = rotate(hand_px((0,)) * np.array([-1, 1]), tilt)
    right = rotate(hand_px((0,)), -tilt)
    cx, cy, d = 640, 450, 110 + gap / 2
    return to_hands(left, right, at=((cx - d * scale, cy), (cx + d * scale, cy)), scale=scale)


def test_frame_cross():
    h = crossed()
    assert frame_gesture(h, SIZE, cross=True)[0] == CROSS
    for scale in (0.5, 1.0, 1.5):  # 遠近
        assert frame_gesture(crossed(scale=scale), SIZE, cross=True)[0] == CROSS
    ps = [(h[s, :, :2] * np.array(SIZE)) for s in (0, 1)]
    assert index_only(ps[0]) and index_only(ps[1]) and is_cross(ps[0], ps[1])


def test_off_by_default_is_unchanged():
    """不加 --cross：與 A1 完全相同（交叉的雙手不會是 CROSS）。"""
    assert frame_gesture(crossed(), SIZE)[0] != CROSS
    two_ones = to_hands(hand_px((0,)), hand_px((0,)))
    assert frame_gesture(two_ones, SIZE)[0] == ONE  # A1 原本的行為


def test_two_ones_not_crossed_is_none():
    """兩隻手都比 1、但分開（沒交叉）→ NONE，避免一步模式在交叉成形前就選第 1 名。"""
    assert frame_gesture(crossed(gap=300), SIZE, cross=True)[0] == NONE
    assert frame_gesture(to_hands(hand_px((0,)), hand_px((0,))), SIZE, cross=True)[0] == NONE


def test_other_gestures_unaffected():
    one = to_hands(right=hand_px((0,)))
    assert frame_gesture(one, SIZE, cross=True)[0] == ONE         # 單手比 1 照常
    thumb = to_hands(right=thumbs_up_px())
    assert frame_gesture(thumb, SIZE, cross=True)[0] == THUMB
    # 兩手只伸食指以外的形狀（例如一手張開）不是交叉
    mixed = to_hands(rotate(hand_px((0,)), -40), rotate(hand_px((0, 1, 2, 3), "out"), 40),
                     at=((570, 450), (710, 450)))
    assert frame_gesture(mixed, SIZE, cross=True)[0] != CROSS


def run_state(cs, frames, t0=0.0):
    out = []
    for i, h in enumerate(frames):
        act = cs.step(h, t0 + i / FPS)
        if act:
            out.append(act)
    return out


def test_control_state_cross_redo():
    for steps in (1, 2):
        cs = ControlState(SIZE, steps=steps, cross=True)
        cs.set_mode("await", 0.0)
        assert CROSS in cs.valid() and WAVE in cs.valid()
        acts = run_state(cs, [crossed()] * int(1.5 * FPS))
        assert acts == [("redo",)], (steps, acts)  # 只觸發一次（不應期）


def test_cross_only_in_await():
    cs = ControlState(SIZE, cross=True)
    cs.set_mode("idle", 0.0)
    assert CROSS not in cs.valid()
    assert run_state(cs, [crossed()] * int(1.5 * FPS)) == []
    cs = ControlState(SIZE, cross=False)  # 沒開 --cross：等待確認時交叉也不算
    cs.set_mode("await", 0.0)
    assert CROSS not in cs.valid()
    assert ("redo",) not in run_state(cs, [crossed()] * int(1.5 * FPS))


def test_forming_cross_does_not_pick_one():
    """一步模式：兩手先各自舉起比 1（分開）再靠近交叉，不可以先觸發「確認第 1 名」。"""
    cs = ControlState(SIZE, steps=1, cross=True)
    cs.set_mode("await", 0.0)
    frames = [crossed(gap=300)] * int(0.8 * FPS) + [crossed()] * int(1.0 * FPS)
    acts = run_state(cs, frames)
    assert acts == [("redo",)], acts


def test_prayer_still_wins():
    """合掌的判斷在交叉之前、不變。"""
    flat = hand_px((0, 1, 2, 3), "out")
    pray = to_hands(flat, flat, at=((630, 420), (650, 420)))
    g = frame_gesture(pray, SIZE, cross=True)[0]
    assert g == frame_gesture(pray, SIZE)[0]
    assert g in (PRAYER, NONE)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"全部通過（{len(tests)} 組）")
