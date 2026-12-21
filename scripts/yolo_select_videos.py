"""v2-B：挑 YOLO 掉幀評估用的 WLASL100 影片（依 STATUS.md「v2-B … 事先登記」）。只讀檔，不跑模型。

詞的動作幅度用 scripts/motion_amplitude.py 的結果（A 線定義）；幅度最大 10 詞（pizza 不在其中就加成第 11 個）、最小 10 詞；
每詞取有原始影片（data/raw/hf_wlasl，只讀）且有關鍵點的影片，依 video_id 排序取前 5 支。
輸出：/home/chuyi/cv_project/outputs/yolo_eval/eval_videos.csv
用法：python scripts/yolo_select_videos.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AMP = Path("/home/chuyi/cv_project/outputs/vocab_scale")
OUT = Path("/home/chuyi/cv_project/outputs/yolo_eval")
RAW = ROOT / "data/raw/hf_wlasl/data"


def main():
    word = pd.read_csv(AMP / "amplitude_word.csv")
    vid = pd.read_csv(AMP / "amplitude_video.csv", dtype={"video_id": str})
    w100 = word[word.gloss_idx < 100].sort_values("amplitude")
    large = list(w100.tail(10).gloss)
    if "pizza" not in large:
        large.append("pizza")
    small = list(w100.head(10).gloss)
    raw = {p.stem: p for p in RAW.glob("*/*.mp4")}
    rows = []
    for group, words in [("large", large), ("small", small)]:
        for g in words:
            v = vid[(vid.gloss == g) & vid.video_id.isin(raw.keys())].sort_values("video_id").head(5)
            for r in v.itertuples():
                rows.append(dict(video_id=r.video_id, gloss=g, group=group, word_amplitude=float(w100.set_index("gloss").amplitude[g]),
                                 video_amplitude=r.amplitude, split=r.split, signer_id=r.signer_id, raw_path=str(raw[r.video_id])))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "eval_videos.csv", index=False)
    print(df.groupby(["group", "gloss"], sort=False).agg(n=("video_id", "size"), amp=("word_amplitude", "first")).round(2).to_string())
    print(f"total {len(df)} videos")


if __name__ == "__main__":
    main()
