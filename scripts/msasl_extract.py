"""MS-ASL train／val 片段抽關鍵點（資料擴充用；登記見 STATUS.md「MS-ASL 資料擴充（30 詞）」）。

  python scripts/msasl_extract.py --split train
  python scripts/msasl_extract.py --split val

讀 data/msasl/trainval/<split>/clips_pad10_20.csv 中下載成功的片段，用伺服器 mediapipe（keypoints.Extractor，與 v1 相同）
抽關鍵點，存到 data/msasl_kp/trainval/<split>/<片段檔名>.npz（不與 test 的快取 data/msasl_kp/clips_pad10_20/ 混用）。
已存在的跳過，可中斷後重跑。只用 CPU，不做任何預測。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val"])
    a = ap.parse_args()
    base = ROOT / "data/msasl/trainval" / a.split
    lst = pd.read_csv(base / "clips_pad10_20.csv", encoding="utf-8-sig", dtype={"signer_id": str})
    lst = lst[lst.ok == 1]
    out = ROOT / "data/msasl_kp/trainval" / a.split
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in lst.file if not (out / (Path(f).stem + ".npz")).exists()]
    print(f"{a.split}：{len(lst)} 段下載成功，{len(lst) - len(todo)} 段已有關鍵點，要抽 {len(todo)} 段", flush=True)
    if not todo:
        return
    from aslcv.keypoints import Extractor
    ex = Extractor()
    no_hand = 0
    for i, f in enumerate(todo, 1):
        kp = ex.process_video(base / "clips_pad10_20" / f)
        np.savez_compressed(out / (Path(f).stem + ".npz"), **kp)
        no_hand += int(len(kp["hands"]) == 0 or np.isnan(kp["hands"][:, :, 0, 0]).all())
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)
    ex.close()
    print(f"完成；本次全部幀都偵測不到手的片段：{no_hand} 段（依登記照常保留）", flush=True)


if __name__ == "__main__":
    main()
