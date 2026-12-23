"""手機錄製試辦版的審核工具：列出待審片段、畫骨架動畫（與參考影片並排）、核准或退回。

  python scripts/crowd_review.py list [--state pending|approved|rejected]
  python scripts/crowd_review.py render <id>              # → outputs/crowd/review/<id>.gif（只有骨架，沒有人臉）
  python scripts/crowd_review.py approve <id> --reviewer 名字
  python scripts/crowd_review.py reject <id> --reviewer 名字 --reason "比成別的詞"

核准標準見 STATUS.md「手機錄製試辦版：事先登記」。只有 approved/ 的片段會被 crowd_train.py 使用。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.crowd import STATES, find_clip, list_clips, review  # noqa: E402

DATA = ROOT / "data/crowd"
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


def reference_kp(word):
    """參考影片（錄製者模仿的那支）的關鍵點；找不到就回傳 None。"""
    import pandas as pd
    from aslcv.data import KP_DIR
    ref = ROOT / "data/reference/reference.csv"
    if not ref.exists():
        return None
    r = pd.read_csv(ref, dtype={"video_id": str})
    row = r[r.gloss == word]
    p = KP_DIR / f"{row.video_id.iloc[0]}.npz" if len(row) else None
    return dict(np.load(p)) if p is not None and p.exists() else None


def draw(ax, kp, i, title):
    ax.clear(); ax.set_title(title, fontsize=9); ax.set_aspect("equal"); ax.axis("off")
    w, h = (float(v) for v in kp["size"])
    ax.set_xlim(0, w / h); ax.set_ylim(1, 0)
    sx = np.array([w / h, 1.0])
    pose = kp["pose"][min(i, len(kp["pose"]) - 1), :, :2] * sx
    for a, b in POSE_EDGES:
        if not np.isnan(pose[[a, b]]).any():
            ax.plot(*pose[[a, b]].T, color="#999", lw=2)
    for s, c in ((0, "#c0392b"), (1, "#2471a3")):  # slot 0 = MediaPipe 標 Left（紅），slot 1 = Right（藍）
        hd = kp["hands"][min(i, len(kp["hands"]) - 1), s, :, :2] * sx
        if np.isnan(hd).any():
            continue
        for a, b in HAND_EDGES:
            ax.plot(*hd[[a, b]].T, color=c, lw=1.5)


def render(cid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    state = find_clip(DATA, cid)
    if state is None:
        sys.exit(f"找不到 {cid}")
    kp = dict(np.load(DATA / state / f"{cid}.npz"))
    word = next(m["word"] for m in list_clips(DATA, state) if m["id"] == cid)
    ref = reference_kp(word)
    panels = [(kp, f"{cid}")] + ([(ref, f"參考影片：{word}")] if ref is not None else [])
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    axes = np.atleast_1d(axes)
    n = max(len(p["hands"]) for p, _ in panels)

    def frame(i):
        for ax, (p, t) in zip(axes, panels):
            draw(ax, p, int(i * len(p["hands"]) / n), t)

    out = ROOT / "outputs/crowd/review" / f"{cid}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, frame, frames=n).save(out, writer=PillowWriter(fps=15))
    plt.close(fig)
    print(out)


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA), help="資料夾（彩蛋詞用 data/crowd_extra）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("--state", default="pending", choices=STATES)
    p = sub.add_parser("render"); p.add_argument("id")
    for name in ("approve", "reject"):
        p = sub.add_parser(name); p.add_argument("id"); p.add_argument("--reviewer", required=True)
        p.add_argument("--reason", default="")
    a = ap.parse_args()
    DATA = Path(a.data)
    if a.cmd == "list":
        clips = list_clips(DATA, a.state)
        for m in clips:
            print(f"{m['id']}\t{m['word']}\t{m['contributor']}\t{m['frames']} 幀\t手 {m['hand_rate']:.0%}\t{m['received']}")
        print(f"共 {len(clips)} 段（{a.state}）")
    elif a.cmd == "render":
        render(a.id)
    else:
        try:
            review(DATA, a.id, "approved" if a.cmd == "approve" else "rejected", a.reviewer, a.reason)
        except ValueError as e:
            sys.exit(str(e))
        print(f"{a.id} → {a.cmd}d")


if __name__ == "__main__":
    main()
