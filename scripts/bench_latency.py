"""量「每個詞推論一次」的延遲（在 MacBook Air 上執行）。

一次推論 = 一段錄好的關鍵點 → preprocess → 分類器前向運算 → 前 3 名。不含 MediaPipe：MediaPipe 是在比劃時
逐幀執行的，另外量「每幀 MediaPipe」的時間（--video 給一支影片即可）。
模型用與正式實驗相同的架構與大小（GRU 256、Transformer d_model 128/256），權重隨機即可，延遲與權重無關；
若有 models/final/gru_demo30_a2d.pt 會一併量實際檔案。

  python scripts/bench_latency.py --video data/reference/want.mp4
"""
import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.models import NETS  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, feature_dim, preprocess  # noqa: E402


def timeit(fn, n=200, warm=20):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * len(ts)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "data/reference/want.mp4"))
    ap.add_argument("--threads", type=int, default=0, help="torch CPU 執行緒數；0 = 預設")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    print(f"machine: {platform.platform()} | {platform.processor()} | torch {torch.__version__} | threads {torch.get_num_threads()}")

    from aslcv.keypoints import Extractor
    ex = Extractor()
    t = time.perf_counter(); kp = ex.process_video(a.video); mp_s = time.perf_counter() - t
    n = len(kp["hands"])
    print(f"MediaPipe（Hand + Pose）每幀：{mp_s / n * 1000:.1f} ms（{n} 幀，約 {n / mp_s:.1f} fps）")

    cfg = FEATURE_SETS["a2d"]; d = feature_dim(cfg)
    pm, p95 = timeit(lambda: preprocess(kp, cfg), n=100)
    print(f"preprocess（一段）：median {pm:.2f} ms，p95 {p95:.2f} ms")
    x = torch.tensor(preprocess(kp, cfg))[None]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for net, hidden in [("gru", 256), ("transformer", 128), ("transformer", 256)]:
        for dev in devices:
            m = NETS[net](d, 30, hidden=hidden, layers=4 if net == "transformer" else 2).to(dev).eval()
            xd = x.to(dev)

            def fwd():
                with torch.no_grad():
                    out = m(xd)
                    if dev == "mps":
                        torch.mps.synchronize()
                    return out
            med, p = timeit(fwd)
            print(f"{net:11s} {hidden:3d} on {dev}: median {med:.2f} ms，p95 {p:.2f} ms")
    ex.close()


if __name__ == "__main__":
    main()
