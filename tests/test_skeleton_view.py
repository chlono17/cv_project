"""--skeleton-only：輸出畫面不含任何攝影機畫面的像素，只有背景色與骨架。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aslcv.live import draw_skeleton_view  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    hands = np.full((2, 21, 3), np.nan, np.float32)
    pose = np.full((33, 4), np.nan, np.float32)
    v = draw_skeleton_view(frame, hands, pose)
    assert v.shape == frame.shape and (v == 40).all(), "沒有偵測到人時應該是純背景"
    hands[0] = np.column_stack([np.linspace(0.3, 0.5, 21), np.linspace(0.3, 0.6, 21), np.zeros(21)])
    pose[11:17, :2] = [[0.4, 0.5], [0.6, 0.5], [0.35, 0.65], [0.65, 0.65], [0.3, 0.8], [0.7, 0.8]]
    pose[:11, :2] = 0.5  # 臉部點：不應該被畫出
    v = draw_skeleton_view(frame, hands, pose)
    bg = (v == 40).all(axis=2)
    assert 0 < (~bg).sum() < 0.2 * bg.size, "應該只有骨架線條"
    print("OK", int((~bg).sum()), "個骨架像素")


if __name__ == "__main__":
    main()
