"""為 30 詞各挑一支 WLASL 參考影片，複製到 data/reference/<gloss>.mp4（錄製工具播放用）。

挑法：該詞的影片中，寬 ≥ 480 的優先，再取「至少一隻手」偵測率最高者；並列時取解析度較高者。
只看影片品質與 MediaPipe 偵測率，不看辨識結果。清單寫到 data/reference/reference.csv。
人工依比法挑的參考影片（docs/reference_choices.csv）優先於自動挑選，並在清單中記錄理由。
WLASL 授權為 C-UDA，只供專案成員錄製時參考。
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30  # noqa: E402


def main():
    det = pd.read_csv(ROOT / "outputs/detection_per_video.csv", dtype={"video_id": str})
    local = {p.stem: p for p in (ROOT / "data/raw/hf_wlasl/data").rglob("*.mp4")}
    out = ROOT / "data/reference"; out.mkdir(parents=True, exist_ok=True)
    manual = pd.read_csv(ROOT / "docs/reference_choices.csv", dtype={"video_id": str}).set_index("gloss")
    rows = []
    for g in DEMO30:
        d = det[det.gloss == g].assign(big=lambda x: x.width >= 480, res=lambda x: x.width * x.height)
        if g in manual.index:
            r = d[d.video_id == manual.loc[g, "video_id"]].iloc[0]
        else:
            r = d.sort_values(["big", "any_hand", "res"], ascending=False).iloc[0]
        shutil.copy(local[r.video_id], out / f"{g}.mp4")
        rows.append(dict(gloss=g, video_id=r.video_id, signer_id=r.signer_id, resolution=f"{int(r.width)}x{int(r.height)}",
                         hand_detect=round(r.any_hand, 2),
                         chosen_by=manual.loc[g, "chosen_by"] if g in manual.index else "自動（畫質與偵測率）",
                         reason=manual.loc[g, "reason"] if g in manual.index else ""))
    pd.DataFrame(rows).to_csv(out / "reference.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
