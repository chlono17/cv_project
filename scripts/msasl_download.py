"""MS-ASL 片段下載：只下載標註的那幾秒，並裁出比劃者。

先用 msasl_pilot.py 檢查過連結，再用這支下載。只處理 pilot_log.csv 中 available=1 的影片。

用法（需要 python -m pip install yt-dlp，以及 ffmpeg；Windows 可用 winget install ffmpeg）：
  python msasl_download.py
      預設讀取同一個資料夾裡的 MS-ASL/MS-ASL、WLASL_v0.3.json、data/msasl/pilot_log.csv

輸出（全部在 --out 底下）：
  clips_pad10_20/<youtube_id>_<開始秒數>_<詞>.mp4   裁好的片段（只有畫面，沒有聲音）
  clips_pad10_20.csv                         每個片段的詞、比劃者、切分、檔名、是否成功
  clips_pad10_20_check/sheet*.jpg            檢查裁切用的縮圖（對照 sheet_index.csv）
預設方框左右、上方各擴大 10%，下方擴大 20%（--pad、--pad-bottom）。
已經存在的片段會跳過，中斷後可以重跑接續。

注意：MS-ASL 為 C-UDA 授權，只限學術用途；影片放在 data/ 底下，不進 git、不上傳外部服務。
"""
import argparse, csv, json, re, shutil, subprocess, sys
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
    here = Path(__file__).resolve().parent  # 預設都相對於這支程式所在的資料夾，直接按執行也能跑
    ap = argparse.ArgumentParser()
    ap.add_argument("--msasl-dir", default=str(here / "MS-ASL" / "MS-ASL"))
    ap.add_argument("--wlasl", default=str(here / "WLASL_v0.3.json"), help="WLASL_v0.3.json，用來排除重複影片")
    ap.add_argument("--log", default=str(here / "data" / "msasl" / "pilot_log.csv"), help="msasl_pilot.py 產生的 pilot_log.csv")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--out", default=str(here / "data" / "msasl"))
    ap.add_argument("--max-height", type=int, default=720)
    ap.add_argument("--pad", type=float, default=0.10, help="方框左右與上方各擴大方框寬／高的比例")
    ap.add_argument("--pad-bottom", type=float, default=0.20, help="方框下方擴大的比例（低位置的手勢）")
    a = ap.parse_args()

    for f in [Path(a.msasl_dir) / "MSASL_classes.json", Path(a.wlasl), Path(a.log)]:
        if not f.exists():
            sys.exit(f"找不到 {f}，請確認檔案位置，或用參數指定（--msasl-dir、--wlasl、--log）")
    if not shutil.which("ffmpeg"):
        sys.exit("找不到 ffmpeg。Windows 請執行 winget install ffmpeg，裝完後關掉終端機再重新打開。")

    d = Path(a.msasl_dir)
    classes = json.load(open(d / "MSASL_classes.json", encoding="utf-8"))
    labels = {classes.index(w): w for w in DEMO30}
    splits = ["train", "val", "test"] if a.split == "all" else [a.split]
    clips = [dict(x, split=s) for s in splits for x in json.load(open(d / f"MSASL_{s}.json", encoding="utf-8"))
             if x["label"] in labels]

    wl_dup = set()
    for g in json.load(open(a.wlasl, encoding="utf-8")):
        for ins in g["instances"]:
            y = ytid(ins["url"])
            if y:
                wl_dup.add((y, g["gloss"]))
    clips = [c for c in clips if (ytid(c["url"]), labels[c["label"]]) not in wl_dup]

    with open(a.log, encoding="utf-8-sig") as f:
        ok_ids = {r["youtube_id"] for r in csv.DictReader(f) if r["available"] == "1"}
    clips = [c for c in clips if ytid(c["url"]) in ok_ids]
    print(f"要下載 {len(clips)} 個片段，來自 {len({ytid(c['url']) for c in clips})} 支影片")

    out = Path(a.out)
    tag = f"clips_pad{round(a.pad * 100)}_{round(a.pad_bottom * 100)}"  # 不同邊界設定放不同資料夾，不會混到舊的片段
    clip_dir = out / tag
    clip_dir.mkdir(parents=True, exist_ok=True)
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    fmt = f"bv*[height<={a.max_height}][ext=mp4]/bv*[height<={a.max_height}]/b[height<={a.max_height}]/b"
    rows, n_ok = [], 0
    for i, c in enumerate(clips, 1):
        vid, word = ytid(c["url"]), labels[c["label"]]
        s, e = float(c["start_time"]), float(c["end_time"])
        name = f"{vid}_{s:.3f}_{word}.mp4"
        dst = clip_dir / name
        err = ""
        if not dst.exists():
            tmp = out / "tmp" / f"{vid}_{s:.3f}"
            for old in (out / "tmp").glob(tmp.name + ".*"):
                old.unlink()
            r = subprocess.run([sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings", "--no-playlist",
                                "-f", fmt, "--download-sections", f"*{s}-{e}", "--force-keyframes-at-cuts",
                                "-o", str(tmp) + ".%(ext)s", c["url"]], capture_output=True, text=True)
            src = next((out / "tmp").glob(tmp.name + ".*"), None)
            if r.returncode != 0 or src is None:
                err = "download: " + ((r.stderr.strip().splitlines() or ["?"])[-1][:120])
            else:
                y0, x0, y1, x1 = c["box"]
                bw, bh = x1 - x0, y1 - y0
                x0, x1 = max(0.0, x0 - a.pad * bw), min(1.0, x1 + a.pad * bw)
                y0, y1 = max(0.0, y0 - a.pad * bh), min(1.0, y1 + a.pad_bottom * bh)
                crop = (f"crop=trunc(iw*{x1 - x0:.4f}/2)*2:trunc(ih*{y1 - y0:.4f}/2)*2:"
                        f"iw*{x0:.4f}:ih*{y0:.4f}")
                rr = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", crop, "-an",
                                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(dst)],
                                    capture_output=True, text=True)
                if rr.returncode != 0:
                    err = "crop: " + ((rr.stderr.strip().splitlines() or ["?"])[-1][:120])
                    dst.unlink(missing_ok=True)
                src.unlink(missing_ok=True)
        good = dst.exists()
        n_ok += good
        rows.append(dict(file=name if good else "", word=word, split=c["split"], signer_id=c["signer_id"],
                         youtube_id=vid, start=s, end=e, ok=int(good), error=err))
        print(f"[{i}/{len(clips)}] {'OK' if good else 'NG'} {name}" + (f"  {err}" if err else ""))

    with open(out / f"{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n成功 {n_ok}/{len(rows)} 個片段；比劃者 {len({r['signer_id'] for r in rows if r['ok']})} 人")
    print(f"片段在 {clip_dir}，清單在 {out / (tag + '.csv')}")

    # 檢查用縮圖：每段取中間一幀，依比劃者排序，每張 7×4 格；只有縮圖需要給別人看，影片本身不必離開本機
    chk = out / f"{tag}_check"
    frames = chk / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.jpg"):
        old.unlink()
    good_rows = sorted((r for r in rows if r["ok"]), key=lambda r: (int(r["signer_id"]), r["file"]))
    with open(chk / "sheet_index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "row", "col", "signer_id", "word", "file"])
        for k, r in enumerate(good_rows):
            mid = (r["end"] - r["start"]) / 2
            jpg = frames / f"{k:03d}.jpg"
            for ss in [f"{mid:.3f}", "0"]:  # 中間抓不到就改抓第一幀
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", ss, "-i", str(clip_dir / r["file"]),
                                "-frames:v", "1", "-vf", "scale=200:150:force_original_aspect_ratio=decrease,"
                                "pad=200:150:(ow-iw)/2:(oh-ih)/2:color=gray", str(jpg)], capture_output=True)
                if jpg.exists():
                    break
            if not jpg.exists():  # 仍失敗就放一格灰色，保持編號連續
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:size=200x150",
                                "-frames:v", "1", str(jpg)], capture_output=True)
            w.writerow([k // 28 + 1, k % 28 // 7 + 1, k % 7 + 1, r["signer_id"], r["word"], r["file"]])
    for sheet in range((len(good_rows) + 27) // 28):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-start_number", str(sheet * 28), "-i", str(frames / "%03d.jpg"),
                        "-frames:v", "1", "-vf", "tile=7x4:color=white:padding=4", str(chk / f"sheet{sheet + 1}.jpg")],
                       capture_output=True)
    print(f"檢查用縮圖在 {chk}（sheet*.jpg，對照 sheet_index.csv 看每格是哪個片段）")


if __name__ == "__main__":
    sys.exit(main())
