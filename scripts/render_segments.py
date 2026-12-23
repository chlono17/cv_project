"""把 demo --save-segments 存下的段落（或手機片段 .npz）畫成骨架動畫 GIF，可以多段並排比較。只有骨架，沒有影像。

  python scripts/render_segments.py outputs/seg/0701_want.npz data/crowd_extra/pending/20261224-062154_67_angi_257739.npz
  → 存成第一個檔案旁邊的 compare_<時間>.gif，並列印每段的前三名
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from crowd_review import draw  # noqa: E402


def main(paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    panels = []
    for p in map(Path, paths):
        kp = dict(np.load(p, allow_pickle=False))
        if "size" not in kp:
            kp["size"] = np.array([640.0, 480.0])
        title = p.stem
        if "top3" in kp:
            title += "\n" + " | ".join(f"{n} {q:.2f}" for n, q in zip(kp["top3"], kp["top3_p"]))
            print(p.name, "前三名：", title.split("\n")[1], "模式：", str(kp.get("mode", "")))
        panels.append((kp, title))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4))
    axes = np.atleast_1d(axes)
    n = max(len(k["hands"]) for k, _ in panels)

    def frame(i):
        for ax, (k, t) in zip(axes, panels):
            draw(ax, k, int(i * len(k["hands"]) / n), t)

    out = Path(paths[0]).parent / f"compare_{time.strftime('%H%M%S')}.gif"
    FuncAnimation(fig, frame, frames=n).save(out, writer=PillowWriter(fps=15))
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
