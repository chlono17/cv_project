"""E5 正式評估：鎖定的 §7.2 評估集（docs/llm_eval_set.csv，30 組）用定版設定跑「一次」，產生打亂順序的人工評分表。

定版設定（S2，2026-12-04；與 X8 / bench_llm.py --prompt improved --think off 相同）：
  qwen3.5:4b、改良 prompt（sentence.make_sentence_v2，英文 + 繁中）、thinking 關、temperature 0、seed 0、num_ctx 2048；
  不合 §7.1 規則重試一次，兩次都不合 → 退回詞序列（demo 的行為）。

  python scripts/e5_run.py --machine macbook-air --final      # 正式：只能跑一次（在哪台跑要先登記在 STATUS.md）
  python scripts/e5_run.py --machine test --dry-run           # 試跑：只跑 dev 集（docs/llm_dev_set.csv），檢查流程，不碰評估集

防呆：
  1. 跑之前核對 sha256：評估集 = 鎖定值（檔案原樣）；sentence.py = 82ec50d 的版本（換行統一成 LF 再算，Windows 會把它轉成 CRLF）。不同就停止
  2. 正式模式先寫 outputs/e5/STARTED_<machine>.txt；這個檔已存在就拒絕（中斷也算跑過，要不要重跑由使用者決定並記進 STATUS.md）
  3. 暖機只用 demo 句 WANT PIZZA（不在評估集裡），不計入結果
輸出（outputs/e5/，正式；dry-run 寫 outputs/e5_dryrun/）：
  runs_<machine>.csv   每組一列：id、題型、詞序列、en、zh_tw、是否通過 §7.1、重試、是否退回、延遲、與期望英文是否完全相同
  meta_<machine>.json  機器、Ollama 版本、模型 digest、程式 commit、prompt 的 sha256、開始／結束時間
  judge_<machine>.csv  人工評分表：題目用固定種子打亂、只有編號（不給 id 與題型）；en 跟期望英文任一版本完全相同 → 意思預填 1
人工評分（README §7.2、9/28 的同一套原則）：意思 1/0、通順度 1~5、繁中 1/0，寫理由。評完用 scripts/e5_score.py 統計。
"""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv import sentence as S  # noqa: E402

EVAL = ROOT / "docs/llm_eval_set.csv"
DEV = ROOT / "docs/llm_dev_set.csv"
LOCK_EVAL = "ca7ce05910581fbbb2d35f7ece075db3618f214d95b6d9942274aee38efd5b84"   # STATUS.md「§7.2 評估集重新鎖定」
LOCK_SENTENCE = "48a28e2aa3d3297f7a3cb42d15f7a7a33e5b1be990e0e4ecd5e1459772f05601"  # git show 82ec50d:src/aslcv/sentence.py（LF）
MODEL, OPTIONS, THINK = "qwen3.5:4b", dict(temperature=0, seed=0, num_ctx=2048), False
SHUFFLE_SEED = 20261217


def sha(path, lf=False):
    b = Path(path).read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if lf else b).hexdigest()


def check_locks():
    bad = []
    if sha(EVAL) != LOCK_EVAL:
        bad.append(f"評估集 sha256 {sha(EVAL)[:8]}… ≠ 鎖定 {LOCK_EVAL[:8]}…")
    if sha(ROOT / "src/aslcv/sentence.py", lf=True) != LOCK_SENTENCE:
        bad.append(f"sentence.py sha256（LF）{sha(ROOT / 'src/aslcv/sentence.py', lf=True)[:8]}… ≠ 82ec50d 的 {LOCK_SENTENCE[:8]}…")
    return bad


def norm(s):
    return " ".join(s.lower().replace("’", "'").split())


def get(url, body=None):
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "?"
    except OSError:
        return "?（不是 git repo，例如用 rsync 同步的筆電）"


def run_one(words, model, host, make=None):
    make = make or S.make_sentence_v2
    t = time.perf_counter()
    en, zh, log = make(words, model, host, options=OPTIONS, think=THINK)
    return en, zh, log, time.perf_counter() - t


def run(rows, model, host, make=None):
    out = []
    for r in rows:
        words = r["sequence"].lower().split()
        en, zh, log, secs = run_one(words, model, host, make)
        fallback = en is None
        en_out = " ".join(w.upper() for w in words) if fallback else en
        expected = [e for e in r["expected_en"].split("|") if e]
        out.append(dict(id=r["id"], type=r["type"], sequence=r["sequence"], en=en_out, zh_tw=zh or "",
                        rule_ok=int(not fallback), retries=len(log) - 1, fallback=int(fallback), seconds=round(secs, 2),
                        exact=int(not fallback and norm(en_out) in {norm(e) for e in expected}),
                        expected_en=r["expected_en"], expected_zh_tw=r["expected_zh_tw"]))
        print(f"{r['id']:>3} {r['sequence']:22s} {en_out} | {zh or ''}  （重試 {len(log) - 1}{'、退回' if fallback else ''}，{secs:.2f} 秒）", flush=True)
    return out


def judge_sheet(rows):
    order = list(range(len(rows)))
    random.Random(SHUFFLE_SEED).shuffle(order)
    sheet = []
    for k, i in enumerate(order, 1):
        r = rows[i]
        sheet.append(dict(編號=k, 詞序列=r["sequence"], 期望英文=r["expected_en"], 期望繁中=r["expected_zh_tw"],
                          英文輸出=r["en"], 繁中輸出=r["zh_tw"], 退回=r["fallback"],
                          意思=1 if r["exact"] else "", 通順度="", 繁中="",
                          理由="英文與期望完全相同，自動算意思對" if r["exact"] else ""))
    return sheet, order


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None, make=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, help="在哪台跑，例如 macbook-air、win5060；正式要跟 STATUS.md 登記的一致")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--final", action="store_true", help="正式跑評估集（只能一次）")
    g.add_argument("--dry-run", action="store_true", help="只跑 dev 集，檢查流程")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default=None, help="（測試用）輸出資料夾")
    a = ap.parse_args(argv)

    bad = check_locks()
    if bad:
        sys.exit("鎖定核對失敗，停止：\n  " + "\n  ".join(bad))
    print(f"鎖定核對通過：評估集 {LOCK_EVAL[:8]}…、sentence.py（82ec50d）{LOCK_SENTENCE[:8]}…")

    out = Path(a.out) if a.out else ROOT / ("outputs/e5" if a.final else "outputs/e5_dryrun")
    out.mkdir(parents=True, exist_ok=True)
    started = out / f"STARTED_{a.machine}.txt"
    if a.final:
        if started.exists() or (out / f"runs_{a.machine}.csv").exists():
            sys.exit(f"{started} 已存在：E5 在 {a.machine} 已經開始或跑過，只能跑一次。要重跑由使用者決定並記進 STATUS.md")
        started.write_text(f"{datetime.now().isoformat(timespec='seconds')} {a.machine}\n", encoding="utf-8")
    src = EVAL if a.final else DEV
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))

    meta = dict(machine=a.machine, final=a.final, source=str(src.relative_to(ROOT)), model=MODEL, options=OPTIONS, think=THINK,
                prompt_sha256=hashlib.sha256(S.SYSTEM_V2.encode()).hexdigest(), commit=commit(), host=a.host,
                started=datetime.now().isoformat(timespec="seconds"), shuffle_seed=SHUFFLE_SEED)
    if make is None:
        meta["ollama_version"] = get(f"{a.host}/api/version").get("version")
        meta["model_digest"] = next((m["digest"] for m in get(f"{a.host}/api/tags")["models"] if m["name"] == MODEL), None)
        if not meta["model_digest"]:
            sys.exit(f"Ollama 裡沒有 {MODEL}（先 ollama pull {MODEL}）")
    print(f"暖機（WANT PIZZA，不計入）…", flush=True)
    run_one(["want", "pizza"], MODEL, a.host, make)
    res = run(rows, MODEL, a.host, make)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")

    write_csv(out / f"runs_{a.machine}.csv", res)
    sheet, order = judge_sheet(res)
    meta["judge_order_ids"] = [res[i]["id"] for i in order]
    write_csv(out / f"judge_{a.machine}.csv", sheet)
    (out / f"meta_{a.machine}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(res)
    print(f"\n{n} 組：通過 §7.1 {sum(r['rule_ok'] for r in res)}、重試 {sum(r['retries'] > 0 for r in res)}、退回 {sum(r['fallback'] for r in res)}、"
          f"英文與期望完全相同 {sum(r['exact'] for r in res)}（其餘要人工判）")
    print(f"→ {out / f'runs_{a.machine}.csv'}\n→ 評分表 {out / f'judge_{a.machine}.csv'}")
    if make is None:
        try:
            get(f"{a.host}/api/generate", dict(model=MODEL, keep_alive=0))  # 用完卸載
        except OSError:
            pass
    return out


if __name__ == "__main__":
    main()
