"""把 demo --save-segments 存下的段落（筆電鏡頭、demo 同一套切段）轉成手機錄製的格式，存到 <data>/pending/，之後照常審核、訓練。
用同一個 parse_upload 檢查（幀數、偵測到手的比例等），不合格的段落跳過並印出原因。只有關鍵點，沒有影像。

  python scripts/seg_to_crowd.py --word 67 --contributor angi_cam outputs/seg67/*.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.crowd import UploadError, parse_upload, save_upload  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--word", required=True)
    ap.add_argument("--contributor", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/crowd_extra"))
    a = ap.parse_args()
    ok = 0
    for f in a.files:
        z = dict(np.load(f, allow_pickle=False))
        obj = dict(consent=True, contributor=a.contributor, word=a.word, client="demo.py --save-segments（筆電鏡頭）",
                   hands=z["hands"].tolist(), hand_score=z["hand_score"].tolist(), pose=z["pose"].tolist(),
                   fps=float(z["fps"]), size=z["size"].tolist())
        try:
            kp, meta = parse_upload(obj, [a.word])
        except UploadError as e:
            print(f"跳過 {Path(f).name}：{e}")
            continue
        print(f"{Path(f).name} → {save_upload(a.data, kp, meta)}（{meta['frames']} 幀、手 {meta['hand_rate']:.0%}）")
        ok += 1
    print(f"共轉了 {ok} 段，存在 {a.data}/pending/")


if __name__ == "__main__":
    main()
