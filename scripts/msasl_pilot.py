"""MS-ASL 試抓：檢查 30 個 demo 詞的影片還有幾成抓得到。

用法（在伺服器或自己的電腦上，需先 python -m pip install yt-dlp，下載剪片需要 ffmpeg）：
  python msasl_pilot.py --msasl-dir MS-ASL --wlasl WLASL_v0.3.json --split test --n 100
      只檢查連結是否還能用，不下載任何影片（預設）
  python msasl_pilot.py ... --download --out data/msasl
      另外把能用的影片下載下來，依 start/end 剪成片段，並依 box 裁出比劃者

注意：
  - MS-ASL 與 WLASL 一樣是 C-UDA 授權，只限學術用途；下載的影片放在 data/ 底下，不進 git、不上傳外部服務
  - 與 WLASL 來自同一支 YouTube 影片、同一個詞的片段會自動排除（很可能是同一段影片）
  - 結果寫在 <out>/pilot_log.csv
"""
import argparse, csv, json, random, re, subprocess, sys
from pathlib import Path
from urllib.parse import urlparse, parse_qs

DEMO30 = ["want", "pizza", "what", "need", "doctor", "mother", "like", "who", "go", "school",
          "eat", "drink", "help", "tell", "family", "work", "time", "yes", "no", "later", "before", "man",
          "dog", "apple", "candy", "computer", "play", "walk", "deaf", "basketball"]


def ytid(u):
    p = urlparse(u if "://" in u else "https://" + u)
    if "youtu.be" in p.netloc:
        return p.path.strip("/").split("/")[0]
    q = parse_qs(p.query)
    if "v" in q:
        return q["v"][0]
    m = re.search(r"/(?:embed|v|shorts)/([^/?]+)", p.path)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msasl-dir", required=True)
    ap.add_argument("--wlasl", required=True, help="WLASL_v0.3.json，用來排除重複影片")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--n", type=int, default=100, help="抽幾支來源影片（不是片段）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default="data/msasl")
    a = ap.parse_args()

    d = Path(a.msasl_dir)
    classes = json.load(open(d / "MSASL_classes.json", encoding="utf-8"))
    labels = {classes.index(w): w for w in DEMO30}
    splits = ["train", "val", "test"] if a.split == "all" else [a.split]
    clips = [dict(x, split=s) for s in splits for x in json.load(open(d / f"MSASL_{s}.json", encoding="utf-8")) if x["label"] in labels]

    wl_dup = set()
    for g in json.load(open(a.wlasl, encoding="utf-8")):
        for ins in g["instances"]:
            y = ytid(ins["url"])
            if y:
                wl_dup.add((y, g["gloss"]))
    before = len(clips)
    clips = [c for c in clips if (ytid(c["url"]), labels[c["label"]]) not in wl_dup]
    print(f"{before} 個片段，排除與 WLASL 重複的 {before - len(clips)} 個，剩 {len(clips)} 個")

    by_url = {}
    for c in clips:
        by_url.setdefault(c["url"], []).append(c)
    urls = sorted(by_url)
    random.Random(a.seed).shuffle(urls)
    urls = urls[:a.n]

    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    rows, ok = [], 0
    for i, u in enumerate(urls, 1):
        vid = ytid(u)
        cmd = [sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings", "--no-playlist", u]
        if a.download:
            cmd[3:3] = ["-f", "mp4/bestvideo[ext=mp4]/best", "-o", str(out / "raw" / f"{vid}.%(ext)s")]
        else:
            cmd[3:3] = ["--skip-download", "--print", "id"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        good = r.returncode == 0
        ok += good
        err = "" if good else (r.stderr.strip().splitlines() or ["?"])[-1][:120]
        n_cut = 0
        if good and a.download:
            src = next((out / "raw").glob(f"{vid}.*"), None)
            for j, c in enumerate(by_url[u]):
                y0, x0, y1, x1 = c["box"]
                crop = f"crop=iw*{x1 - x0:.4f}:ih*{y1 - y0:.4f}:iw*{x0:.4f}:ih*{y0:.4f}"
                dst = out / "clips" / f"{vid}_{j}_{labels[c['label']]}.mp4"
                rr = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(c["start_time"]), "-to", str(c["end_time"]),
                                     "-i", str(src), "-vf", crop, "-an", str(dst)], capture_output=True)
                n_cut += rr.returncode == 0
        for c in by_url[u]:
            rows.append(dict(url=u, youtube_id=vid, word=labels[c["label"]], split=c["split"], signer_id=c["signer_id"],
                             start=c["start_time"], end=c["end_time"], available=int(good), error=err))
        print(f"[{i}/{len(urls)}] {'OK ' if good else 'NG '} {vid} 片段 {len(by_url[u])}" + (f" 剪出 {n_cut}" if a.download else "") + (f"  {err}" if err else ""))

    with open(out / "pilot_log.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    clips_ok = sum(r["available"] for r in rows)
    print(f"\n來源影片：{ok}/{len(urls)} 可用（{ok / len(urls):.0%}）；對應片段：{clips_ok}/{len(rows)}（{clips_ok / len(rows):.0%}）")
    print(f"紀錄：{out / 'pilot_log.csv'}")


if __name__ == "__main__":
    sys.exit(main())
