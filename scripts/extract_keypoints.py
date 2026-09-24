"""平行抽取影片關鍵點，每支影片存成 data/keypoints/<video_id>.npz。可中斷後續跑。

用法：
  python scripts/extract_keypoints.py --videos data/meta/wlasl100_videos.txt --workers 16
  （清單檔每行一個 mp4 路徑；檔名去掉副檔名即 video_id）
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
OUT = Path(__file__).resolve().parents[1] / "data/keypoints"
_ex = None


def _init():
    global _ex
    os.nice(10)  # 共用主機，降低優先權
    from aslcv.keypoints import Extractor
    _ex = Extractor()


def _work(path):
    out = OUT / f"{Path(path).stem}.npz"
    if out.exists():
        return path, "skip", 0
    try:
        t = time.time()
        r = _ex.process_video(path)
        if len(r["hands"]) == 0:
            return path, "empty", 0
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **r)
        tmp.rename(out)
        return path, "ok", time.time() - t
    except Exception as e:  # noqa: BLE001  單支失敗不中斷整批
        return path, f"error: {e}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    paths = [l.strip() for l in open(args.videos) if l.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    counts, fails, t0 = {}, [], time.time()
    with Pool(args.workers, initializer=_init) as pool:
        for n, (path, status, _) in enumerate(pool.imap_unordered(_work, paths, chunksize=4), 1):
            key = status.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
            if key != "ok" and key != "skip":
                fails.append(f"{path}\t{status}")
            if n % 100 == 0 or n == len(paths):
                print(f"[{n}/{len(paths)}] {counts} {time.time() - t0:.0f}s", flush=True)
    if fails:
        (OUT / "_failures.txt").write_text("\n".join(fails) + "\n")
        print(f"{len(fails)} failures -> {OUT / '_failures.txt'}")


if __name__ == "__main__":
    main()
