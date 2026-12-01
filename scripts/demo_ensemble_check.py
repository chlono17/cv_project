"""檢查 demo.py 的機率平均與 webcam 最終評估逐段相同（STATUS.md「demo 改用機率平均：事先登記」）。

  nice python scripts/demo_ensemble_check.py

1. 用 demo.py 的 load_models() / predict() 重算 data/webcam_reextract session A、B 各 150 段，
   每段的前三名與機率（小數兩位）要等於 outputs/webcam/eval_chuyi_{A,B}.csv 的機率平均列；整體 top-1 / top-3 要等於登記的數字
2. 伺服器 CPU（4 執行緒）每個詞的推論時間：只用 GRU vs 機率平均（preprocess + 模型），只描述
輸出：outputs/demo_check/summary.txt
"""
import io
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import demo  # noqa: E402

REGISTERED = {"sessionA": (78.0, 96.7), "sessionB": (76.7, 94.0)}


def main():
    torch.set_num_threads(4)
    both = demo.load_models()
    gru = {"GRU": both["GRU"]}
    buf, ok = io.StringIO(), True
    with redirect_stdout(buf):
        for sess, reg in REGISTERED.items():
            ref = pd.read_csv(ROOT / f"outputs/webcam/eval_chuyi_{sess[-1]}.csv")
            ref = ref[(ref.source == "reextract") & (ref.model == "機率平均")].set_index("file")
            same, top1, top3, t_gru, t_avg = 0, 0, 0, [], []
            files = sorted((ROOT / "data/webcam_reextract/chuyi" / sess).glob("*.npz"))
            for f in files:
                kp = dict(np.load(f))
                t0 = time.perf_counter(); demo.predict(gru, kp); t_gru.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); names, p = demo.predict(both, kp); t_avg.append(time.perf_counter() - t0)
                r = ref.loc[f.stem + ".mp4"]
                same += "|".join(names[:3]) == r.top3 and "|".join(f"{v:.2f}" for v in p[:3]) == r.top3_p
                gloss = f.stem.rsplit("_", 1)[0]
                top1 += names[0] == gloss; top3 += gloss in names[:3]
            n = len(files)
            t1, t3 = 100 * top1 / n, 100 * top3 / n
            match = same == n == len(ref) and abs(t1 - reg[0]) < 0.05 and abs(t3 - reg[1]) < 0.05
            ok &= match
            print(f"{sess}: 前三名與機率相同 {same}/{n}；top-1 / top-3 {t1:.1f} / {t3:.1f}（登記 {reg[0]} / {reg[1]}）"
                  f" → {'通過' if match else '**不通過**'}")
            print(f"  每個詞推論時間（伺服器 CPU 4 執行緒，中位數 / 最大）：只用 GRU {1000 * np.median(t_gru):.1f} / {1000 * max(t_gru):.1f} ms；"
                  f"機率平均 {1000 * np.median(t_avg):.1f} / {1000 * max(t_avg):.1f} ms")
        print("全部通過" if ok else "有不通過的項目：停止，不改模型，找原因")
    out = ROOT / "outputs/demo_check"; out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
