"""A1-2 自動切段的單元測試：python tests/test_segment.py（不需要 pytest）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aslcv.segment import AutoSegmenter  # noqa: E402

FPS = 30.0


def run(pattern, seg=None):
    """pattern = [(是否活動, 秒數), ...]；回傳 [(事件, 第幾幀, items)]。items 是幀編號。"""
    seg = seg or AutoSegmenter()
    acts = [a for a, s in pattern for _ in range(round(s * FPS))]
    out = []
    for i, a in enumerate(acts):
        ev = seg.update(a, i, i / FPS)
        if ev:
            out.append((ev[0], i, ev[1] if len(ev) > 1 else None))
    return out


def test_one_sign():
    ev = run([(False, 1.0), (True, 1.0), (False, 1.0)])
    assert [e for e, _, _ in ev] == ["start", "end"], ev
    items = ev[1][2]
    assert items[0] == 30 - 9 and 30 in items and 59 in items  # 開始前 0.3 秒（9 幀）、整段活動幀都在
    assert ev[1][1] == 60 + 18  # 第一個沒有手的幀之後 0.6 秒結束


def test_needs_hands_down_first():
    assert run([(True, 2.0), (False, 1.0)]) == []           # 一開始手就舉著：不會開始
    ev = run([(True, 1.0), (False, 0.6), (True, 1.0), (False, 1.0)])
    assert [e for e, _, _ in ev] == ["start", "end"]


def test_short_blips():
    assert run([(False, 1.0), (True, 0.1), (False, 1.0)]) == []                          # 不到 0.15 秒不開始
    assert [e for e, _, _ in run([(False, 1.0), (True, 0.2), (False, 1.0)])] == ["start", "drop"]  # 不到 0.3 秒丟掉


def test_gaps():
    ev = run([(False, 1.0), (True, 0.8), (False, 0.3), (True, 0.8), (False, 1.0)])
    assert [e for e, _, _ in ev] == ["start", "end"]                     # 短暫掉偵測：還是同一段
    ev = run([(False, 1.0), (True, 0.8), (False, 0.8), (True, 0.8), (False, 1.0)])
    assert [e for e, _, _ in ev] == ["start", "end", "start", "end"]     # 放下 0.8 秒：兩段


def test_max_length():
    ev = run([(False, 1.0), (True, 8.0), (False, 1.0), (True, 1.0), (False, 1.0)])
    assert [e for e, _, _ in ev][:2] == ["start", "end"]
    assert abs(len(ev[1][2]) / FPS - 6.0) <= 0.05  # 整段（含開始前 0.3 秒）6 秒
    assert [e for e, _, _ in ev] == ["start", "end", "start", "end"]  # 手放下後才能開始下一段


def test_cancel():
    seg = AutoSegmenter()
    run([(False, 1.0), (True, 0.5)], seg)
    assert seg.recording()
    seg.cancel()
    assert not seg.recording() and seg.state == "wait_arm"


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
