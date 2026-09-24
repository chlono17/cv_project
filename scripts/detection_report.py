"""量測 MediaPipe 在 WLASL100 上的偵測率（pilot 數字）。

輸出 outputs/detection_per_video.csv、outputs/detection_per_gloss.csv，並印出摘要。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KP = ROOT / "data/keypoints"
OUT = ROOT / "outputs"


def main():
    meta = pd.read_csv(ROOT / "data/meta/wlasl100.csv", dtype={"video_id": str})
    rows = []
    for r in meta.itertuples():
        f = KP / f"{r.video_id}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        hands = ~np.isnan(z["hands"][:, :, 0, 0])  # (T, 2)
        pose = ~np.isnan(z["pose"][:, 0, 0])
        rows.append(dict(
            video_id=r.video_id, gloss=r.gloss, split=r.split, signer_id=r.signer_id,
            n_frames=len(hands), json_len=(r.frame_end - r.frame_start + 1) if r.frame_end > 0 else -1,
            width=z["size"][0], height=z["size"][1], fps=float(z["fps"]),
            any_hand=hands.any(1).mean(), both_hands=hands.all(1).mean(),
            left_slot=hands[:, 0].mean(), right_slot=hands[:, 1].mean(), pose=pose.mean(),
        ))
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "detection_per_video.csv", index=False)
    g = df.groupby("gloss")[["any_hand", "both_hands", "pose"]].mean().assign(n=df.groupby("gloss").size())
    g.sort_values("any_hand").to_csv(OUT / "detection_per_gloss.csv")

    print(f"videos: {len(df)}  frames: {df.n_frames.sum()}")
    print("frame-level (video-averaged):")
    print(df[["any_hand", "both_hands", "left_slot", "right_slot", "pose"]].mean().round(3).to_string())
    print(f"videos with <50% hand frames: {(df.any_hand < .5).sum()}  with 0%: {(df.any_hand == 0).sum()}")
    print("resolution:", df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).to_dict())
    m = df[df.json_len > 0]
    print(f"n_frames == json frame range: {(m.n_frames == m.json_len).mean():.0%} of {len(m)} "
          f"(median diff {np.median(m.n_frames - m.json_len):.0f})")
    print("worst 10 glosses by any_hand:")
    print(g.sort_values("any_hand").head(10).round(3).to_string())


if __name__ == "__main__":
    main()
