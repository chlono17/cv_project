"""把某個詞的所有 WLASL100 影片排成格子同時播放，讓人依比法挑參考影片。
只標影片編號：不畫骨架、不顯示任何辨識結果或離群分數。每支播完停在最後一幀，最後多停 1 秒。

  python scripts/make_grid.py school help like time     # → data/reference/<gloss>_grid.mp4
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TW, TH, FPS, COLS = 400, 300, 25, 4


def make(gloss, local, meta):
    vids = sorted(meta[(meta.gloss == gloss) & meta.in_hf].video_id)
    clips = []
    for v in vids:
        cap = cv2.VideoCapture(str(local[v])); fps = cap.get(cv2.CAP_PROP_FPS) or 25; fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]; s = min(TW / w, TH / h); f = cv2.resize(f, (int(w * s), int(h * s)))
            tile = np.zeros((TH, TW, 3), np.uint8); y0, x0 = (TH - f.shape[0]) // 2, (TW - f.shape[1]) // 2
            tile[y0:y0 + f.shape[0], x0:x0 + f.shape[1]] = f
            cv2.rectangle(tile, (0, 0), (120, 30), (0, 0, 0), -1)
            cv2.putText(tile, v, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            fr.append(tile)
        clips.append((fr, fps))
    rows = -(-len(clips) // COLS)
    blank = np.zeros((TH, TW, 3), np.uint8)
    dur = max(len(f) / fps for f, fps in clips)
    out = ROOT / f"data/reference/{gloss}_grid.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (TW * COLS, TH * rows))
    for k in range(int(dur * FPS) + FPS):
        t = k / FPS
        tiles = [f[min(int(t * fps), len(f) - 1)] for f, fps in clips] + [blank] * (rows * COLS - len(clips))
        vw.write(np.vstack([np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(rows)]))
    vw.release()
    print(f"{gloss}: {out.name}，{len(vids)} 支（由左到右、由上到下）：{', '.join(vids)}")


def main():
    meta = pd.read_csv(ROOT / "data/meta/wlasl100.csv", dtype={"video_id": str})
    local = {p.stem: p for p in (ROOT / "data/raw/hf_wlasl/data").rglob("*.mp4")}
    for g in sys.argv[1:]:
        make(g, local, meta)


if __name__ == "__main__":
    main()
