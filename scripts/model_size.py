"""各神經網路的參數量與 CPU 推論延遲（一段 32 幀、batch 1；權重隨機即可，延遲與權重無關）。

輸入維度 = a2d 特徵；分類層 100 詞與 30 詞都列。CPU 4 執行緒（共用伺服器，延遲僅供相對比較）。
輸出 $ASLCV_OUT/final/model_size.csv。
"""
import os
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.models import DEFAULT_LAYERS, NETS  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, feature_dim  # noqa: E402

OUT = ROOT / os.environ.get("ASLCV_OUT", "outputs") / "final/model_size.csv"


@torch.no_grad()
def latency_ms(net, x, n=200, warm=20):
    for _ in range(warm):
        net(x)
    ts = []
    for _ in range(n):
        t = time.perf_counter(); net(x); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def main():
    torch.set_num_threads(4)
    d = feature_dim(FEATURE_SETS["a2d"])
    x = torch.randn(1, 32, d)
    rows = []
    for name, cls in NETS.items():
        for h in [128, 256]:
            row = dict(net=name, hidden=h, layers=DEFAULT_LAYERS[name])
            for c in [100, 30]:
                net = cls(d, c, hidden=h, layers=DEFAULT_LAYERS[name]).eval()
                row[f"params_{c}"] = sum(p.numel() for p in net.parameters())
            row["cpu_ms"] = round(latency_ms(net, x), 2)
            rows.append(row); print(row, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
