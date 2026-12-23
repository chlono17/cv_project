"""demo 要不要從 v1 改用 v2-MSASL：等 session C（資料夾 sessionC2）收齊後評估一次。登記見 STATUS.md「v2-MSASL demo 切換：事先登記」。

  python scripts/v2msasl_demo_switch.py --check    # 只看收齊了沒，不預測
  CUDA_VISIBLE_DEVICES="" nohup nice -n 19 python scripts/v2msasl_demo_switch.py --watch &
      # 每 2 分鐘檢查；收齊（連續兩次檔案大小不變）就評估一次；2026-12-24 13:00 前沒收齊就結束
只跑一次：開始預測前寫 outputs/v2msasl_demo_switch/DONE，存在就拒絕重跑。
輸出 outputs/v2msasl_demo_switch/：status.txt（目前狀態）、clips.csv、words.csv、summary.txt、STATUS_draft.md（不會自動改 STATUS.md）
"""
import argparse
import csv
import datetime as dt
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.data import DEMO30  # noqa: E402

CLIPS = ROOT / "data/webcam/chuyi/sessionC2"
OUT = ROOT / "outputs/v2msasl_demo_switch"
REPS = 3
REGISTERED = "2026-12-24 00:15:30"  # 登記 commit d32bbd3 的時間；早於這個時間錄的片段不收
DEADLINE = dt.datetime(2026, 12, 24, 13, 0)
EVERY = 120
N_BOOT, SEED, MARGIN = 2000, 0, -5.0


def readiness(folder, since=REGISTERED):
    """收齊了沒：(是否收齊, 說明, 檔案大小的快照)。快照連續兩次相同才評估，避免 rsync 傳到一半。"""
    folder = Path(folder)
    if not (folder / "log.csv").exists():
        return False, "還沒有 log.csv", None
    want = {f"{g}_{r}" for g in DEMO30 for r in range(1, REPS + 1)}
    with open(folder / "log.csv", newline="", encoding="utf-8") as f:
        rows = {r["file"]: r for r in csv.DictReader(f)}  # 重錄過的段以最後一列為準
    mp4 = {p.stem: p.stat().st_size for p in folder.glob("*.mp4") if ".tmp" not in p.name}
    got = want & set(rows) & set(mp4)
    if len(got) < len(want):
        miss = sorted(want - got)
        return False, f"{len(got)}/{len(want)} 段；還缺 {', '.join(miss[:5])}{'…' if len(miss) > 5 else ''}", None
    extra = (set(mp4) | set(rows)) - want
    if extra:
        return False, f"有不在 30 詞 × {REPS} 次裡的片段：{', '.join(sorted(extra)[:5])}，需要人工確認", None
    old = sorted(k for k in want if rows[k]["time"] <= since)
    if old:
        return False, f"有 {len(old)} 段錄製時間早於登記（{', '.join(old[:5])}），需要人工確認", None
    return True, f"{len(want)} 段收齊", tuple(sorted(mp4.items()))


def predict_all(models, kps):
    """每段的前三名與正確詞的名次；與 v2msasl_webcam.py（session A 比較）相同：各模型用自己的 cfg、mu、sd，softmax 後平均。"""
    from demo import predict
    rows = []
    for name, kp in kps.items():
        gloss = name.rsplit("_", 1)[0]
        names, _ = predict(models, kp)
        rows.append(dict(file=name, gloss=gloss, pred=str(names[0]), rank=int(np.flatnonzero(names == gloss)[0]) + 1,
                         top3="|".join(names[:3])))
    return pd.DataFrame(rows)


def boot_ci(df, col="top1"):
    """以詞為單位的配對 bootstrap（與 session A 比較相同）：v2 − v1 的平均差，百分點，95% 區間。"""
    per = df.groupby("gloss")[[f"{col}_v1", f"{col}_v2"]].agg(["sum", "count"])
    s1, s2, n = per[(f"{col}_v1", "sum")].values, per[(f"{col}_v2", "sum")].values, per[(f"{col}_v1", "count")].values
    idx = np.random.default_rng(SEED).integers(0, len(n), size=(N_BOOT, len(n)))
    lo, hi = np.percentile((s2[idx].sum(1) - s1[idx].sum(1)) / n[idx].sum(1) * 100, [2.5, 97.5])
    return float(lo), float(hi)


def condition1(lo):
    return lo > MARGIN


def report(a, b, out=OUT):
    """a、b = v1、v2 的 predict_all 結果 → 寫 clips／words／summary／STATUS 草稿，回傳摘要文字。"""
    df = a.merge(b, on=["file", "gloss"], suffixes=("_v1", "_v2"), validate="one_to_one")
    for k in (1, 3):
        for m in ("v1", "v2"):
            df[f"top{k}_{m}"] = (df[f"rank_{m}"] <= k).astype(int)
    df.to_csv(out / "clips.csv", index=False)
    words = df.groupby("gloss")[["top1_v1", "top1_v2", "top3_v1", "top3_v2"]].sum()
    words["top1_diff"] = words.top1_v2 - words.top1_v1
    words.sort_values(["top1_diff", "top1_v1"]).to_csv(out / "words.csv")
    n, table = len(df), []
    for k in (1, 3):
        x, y = df[f"top{k}_v1"], df[f"top{k}_v2"]
        lo, hi = boot_ci(df, f"top{k}")
        if k == 1:
            low = lo
        table.append(f"| top-{k} | {x.mean() * 100:.1f}%（{x.sum()}/{n}） | {y.mean() * 100:.1f}%（{y.sum()}/{n}） | {(y.mean() - x.mean()) * 100:+.1f} 點 "
                     f"| [{lo:+.1f}, {hi:+.1f}] | {int((y > x).sum())} 段／{int((x > y).sum())} 段 |")
    if condition1(low):
        dec = (f"條件 1 **成立**（下界 {low:+.2f} > −5）→ 筆電自我檢查（條件 2）也通過就**改用 v2-MSASL**，沒通過就留 v1")
    else:
        dec = f"條件 1 **不成立**（下界 {low:+.2f}，沒有大於 −5）→ **demo 留 v1**"

    def ch(d):
        return "、".join(f"{g.upper()} {r.top1_v1}→{r.top1_v2}" for g, r in d.iterrows()) or "無"
    text = "\n".join([
        f"### session C 結果（{time.strftime('%F %T')} CST，`scripts/v2msasl_demo_switch.py` → `outputs/v2msasl_demo_switch/`）", "",
        f"| 機率平均（{n} 段） | v1（凍結） | v2-MSASL | v2 − v1 | 以詞 bootstrap 95% 區間 | v2 對 v1 錯／v1 對 v2 錯 |", "|---|---|---|---|---|---|", *table, "",
        f"- **判定**：{dec}",
        f"- 逐詞 top-1（各 {REPS} 段，只描述）：變好 {ch(words[words.top1_diff > 0])}；變差 {ch(words[words.top1_diff < 0])}",
        "- 限制：只有 1 位錄製者（與 session A、demo 同一人），不能說明換人的效果；每詞 3 段，逐詞差異這個樣本量無法判斷；LLM 評估（E5、lattice）用的是 v1 的候選",
        "- 條件 1 成立只代表沒有變差超過 5 點，不等於 v2 比較好；筆電自我檢查結果：（待補）", ""])
    (out / "summary.txt").write_text(text, encoding="utf-8")
    (out / "STATUS_draft.md").write_text(text, encoding="utf-8")
    return text


def evaluate(folder=CLIPS, out=OUT):
    if (out / "DONE").exists():
        raise SystemExit(f"{out / 'DONE'} 已存在：依登記只跑一次")
    from aslcv.msasl import load_msasl
    from demo import load_models
    from webcam_eval import reextract
    v1, v2 = load_models(), load_msasl()  # 都先核對 sha256
    assert next(iter(v1.values()))[4] == next(iter(v2.values()))[4], "詞表順序需一致"
    kps = {f"{g}_{r}": reextract(Path(folder) / f"{g}_{r}.mp4") for g in DEMO30 for r in range(1, REPS + 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").write_text(f"started {time.strftime('%F %T')}\n")  # 開始預測前上鎖
    text = report(predict_all(v1, kps), predict_all(v2, kps), out)
    (out / "DONE").write_text(f"done {time.strftime('%F %T')}\n")
    return text


def watch(folder=CLIPS, out=OUT, deadline=DEADLINE, every=EVERY, now=dt.datetime.now, sleep=time.sleep, run=evaluate):
    out.mkdir(parents=True, exist_ok=True)

    def say(s):
        line = f"{now():%F %T} {s}"
        print(line, flush=True)
        (out / "status.txt").write_text(line + "\n", encoding="utf-8")
    if (out / "DONE").exists():
        say("DONE 已存在，不重跑"); return "done"
    prev = None
    while True:
        try:
            ok, msg, snap = readiness(folder)
        except (OSError, KeyError, csv.Error) as e:  # 同步途中檔案可能不完整，下一輪再看
            ok, msg, snap = False, f"暫時讀不到：{e}", None
        if ok and snap == prev:
            say("收齊且檔案穩定，開始評估")
            try:
                text = run(folder, out)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                traceback.print_exc()
                say(f"評估失敗：{e} → 依登記留 v1，需要人工查看 watch.log"); return "error"
            print(text, flush=True)
            say("評估完成，見 summary.txt、STATUS_draft.md"); return "evaluated"
        if now() >= deadline:
            say(f"到期仍未完成（{msg}）→ 依登記 demo 留 v1，結束"); return "deadline"
        prev = snap if ok else None
        say("等待：" + msg + ("，再確認一次檔案大小" if ok else ""))
        sleep(every)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true"); g.add_argument("--watch", action="store_true")
    if ap.parse_args().check:
        print(readiness(CLIPS)[1])
    else:
        watch()
