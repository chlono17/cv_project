"""在筆電上，錄完後從存下的原始影片離線抽關鍵點（筆電的 mediapipe 版本），供與伺服器重抽的結果比對。

  python scripts/extract_webcam_local.py --signer chuyi --session A
讀 data/webcam/<signer>/session<k>/*.mp4，寫 data/webcam_laptop/<signer>/session<k>/<同名>.npz 與 version.txt。
已抽過的會跳過；之後用 sync_webcam_to_server.sh 一起同步回伺服器。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", default="*")
    ap.add_argument("--session", default="*")
    a = ap.parse_args()
    import mediapipe
    from aslcv.keypoints import Extractor
    videos = sorted(p for p in (ROOT / "data/webcam").glob(f"{a.signer}/session{a.session}/*.mp4") if ".tmp" not in p.name)
    ex = Extractor()
    done = 0
    for v in videos:
        out = ROOT / "data/webcam_laptop" / v.relative_to(ROOT / "data/webcam")
        out = out.with_suffix(".npz")
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **ex.process_video(v))
        (out.parent / "version.txt").write_text(f"mediapipe {mediapipe.__version__}\n")
        done += 1
        print(f"[{done}] {out.relative_to(ROOT)}", flush=True)
    ex.close()
    print(f"完成：新抽 {done} 段（mediapipe {mediapipe.__version__}），共 {len(videos)} 段影片")


if __name__ == "__main__":
    main()
