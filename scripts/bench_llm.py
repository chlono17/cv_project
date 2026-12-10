"""demo 的 LLM 造句：跑 5 句 demo，回報是否通過規則與延遲；--dev 另跑整個 dev 集，存 CSV 供跟伺服器比對輸出。

  ollama pull qwen3.5:4b                                              # 第一次需要
  python scripts/bench_llm.py                                         # 現行部署：qwen2.5:7b、現行 prompt
  python scripts/bench_llm.py --model qwen3.5:4b --prompt improved --think off
  python scripts/bench_llm.py --model qwen3.5:4b --prompt improved --think off --dev --tag air
延遲分開計：
  第一次呼叫 = 先要求 Ollama 卸載模型（keep_alive=0），再造第 1 句（含載入模型的時間）
  暖機後     = 5 句各再造一次（模型已在記憶體）
兩者都包含重試（不合規則會重問一次）。temperature 0、seed 0，每句只跑 1 次。
num_ctx 跟 scripts/llm_compare.py 相同（thinking 關 2048、開 4096；--think 不指定時用 Ollama 預設）。
--dev：dev 集 20 組（docs/llm_dev_set.csv）各跑 1 次，寫 outputs/llm_compare/bench_<tag>_<model>_<prompt>.csv；
      在伺服器用 --compare 那支 CSV 跟 outputs/llm_compare/runs.csv 的 t0 比對；加 --judge docs/llm_air_judge.csv 另外寫判分表。
"""
import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.sentence import make_sentence, make_sentence_v2  # noqa: E402

DEMO = [["want", "pizza"], ["what", "want"], ["want", "computer"], ["mother", "like", "pizza"], ["who", "go", "school"]]


def unload(model, host):
    body = json.dumps(dict(model=model, keep_alive=0)).encode()
    urllib.request.urlopen(urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"}), timeout=60).read()


def run(words, a):
    think = {"on": True, "off": False, None: None}[a.think]
    opts = None if a.think is None else dict(temperature=0, seed=0, num_ctx=4096 if think else 2048)
    t = time.perf_counter()
    if a.prompt == "current":
        sent, log = make_sentence(words, a.model, a.host, options=opts, think=think, timeout=300); zh = ""
    else:
        sent, zh, log = make_sentence_v2(words, a.model, a.host, options=opts, think=think)
    return sent, zh, log, time.perf_counter() - t


def compare(path, judge=None):
    """伺服器上執行：筆電 --dev 的 CSV 對上 runs.csv 同模型、同 prompt、同 thinking 的 t0。
    judge：另外寫判分表（STATUS.md「X8：筆電 LLM 延遲結果，與筆電／伺服器輸出核對」）——與 9/28 相同，意思、文法看 en，繁中看 zh_tw：
    en 相同 → meaning / grammar 沿用 9/28 的判分（scored.csv）；zh_tw 相同 → zh_ok 沿用；不同的欄位留空，
    由組員照 9/28 的原則判（1 = 對、0 = 錯）並寫 note。已存在的判分表不覆蓋。"""
    b = list(csv.DictReader(open(path)))
    key = lambda r: r["run"] == "t0" and r["model"] == b[0]["model"] and r["prompt"] == b[0]["prompt"] and r["think"] == b[0]["think"]
    srv = {r["sequence"]: r for r in csv.DictReader(open(ROOT / "outputs/llm_compare/runs.csv")) if key(r)}
    scored = {r["sequence"]: r for r in csv.DictReader(open(ROOT / "outputs/llm_compare/scored.csv")) if key(r)}
    same, rows = 0, []
    for r in b:
        s = srv[r["sequence"]]; eq = (r["en"], r["zh_tw"]) == (s["en"], s["zh_tw"]); same += eq
        if not eq:
            print(f"  不同 {r['sequence']:22s} 筆電 {r['en']} | {r['zh_tw']}\n  {'':27s}伺服器 {s['en']} | {s['zh_tw']}")
        j = {k: int(scored[r["sequence"]][k] == "True") for k in ("meaning", "grammar", "zh_ok")}
        rows.append(dict(sequence=r["sequence"], air_en=r["en"], air_zh_tw=r["zh_tw"], server_en=s["en"], server_zh_tw=s["zh_tw"],
                         en_same=int(r["en"] == s["en"]), zh_same=int(r["zh_tw"] == s["zh_tw"]),
                         server_meaning=j["meaning"], server_grammar=j["grammar"], server_zh_ok=j["zh_ok"],
                         meaning=j["meaning"] if r["en"] == s["en"] else "", grammar=j["grammar"] if r["en"] == s["en"] else "",
                         zh_ok=j["zh_ok"] if r["zh_tw"] == s["zh_tw"] else "",
                         note="與伺服器相同，沿用 9/28 判分" if eq else ""))
    print(f"輸出完全相同 {same} / {len(b)}")
    if judge:
        if Path(judge).exists():
            print(f"{judge} 已存在，不覆蓋"); return
        with open(judge, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        todo = sum(v == "" for row in rows for v in (row["meaning"], row["zh_ok"]))
        print(f"判分表 → {judge}（輸出不同 {len(b) - same} 句；待組員判的欄位 {todo} 個：en 不同判意思與文法、zh_tw 不同判繁中）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--prompt", default="current", choices=["current", "improved"])
    ap.add_argument("--think", default=None, choices=["on", "off"])
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--tag", default="local")
    ap.add_argument("--compare", default=None, help="（伺服器）比對筆電 --dev 產生的 CSV")
    ap.add_argument("--judge", default=None, help="（伺服器，配合 --compare）另外寫判分表，例如 docs/llm_air_judge.csv")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare, a.judge); return
    unload(a.model, a.host)
    sent, zh, log, secs = run(DEMO[0], a)
    print(f"第一次呼叫（含載入模型）：{' '.join(DEMO[0]).upper()} → {sent} | {secs:.2f} 秒，嘗試 {len(log)} 次")
    first_ok = retry_ok = fallback = 0
    print("\n暖機後：")
    for w in DEMO:
        sent, zh, log, secs = run(w, a)
        first_ok += log[0]["ok"]; retry_ok += (sent is not None and not log[0]["ok"]); fallback += sent is None
        tries = " → ".join(f"{l['sentence']!r}" + ("" if l["ok"] else f" ✗{l['missing'] or ''}{l['extra'] or ''}") for l in log)
        print(f"  {' '.join(w).upper():18s} {secs:5.2f} 秒  {tries}" + (f"  {zh}" if zh else "")
              + ("   [退回顯示詞序列]" if sent is None else ""))
    print(f"\n第一次就通過 {first_ok}/5、重試後通過 {retry_ok}/5、退回顯示詞序列 {fallback}/5"
          f"（模型 {a.model}、prompt {a.prompt}、thinking {a.think or '預設'}）")
    if a.dev:
        dev = list(csv.DictReader(open(ROOT / "docs/llm_dev_set.csv")))
        out = ROOT / f"outputs/llm_compare/bench_{a.tag}_{a.model.replace(':', '-')}_{a.prompt}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        think = {"on": "True", "off": "False", None: ""}[a.think]
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, ["model", "prompt", "think", "sequence", "en", "zh_tw", "retries", "secs"]); w.writeheader()
            for r in dev:
                sent, zh, log, secs = run(r["sequence"].lower().split(), a)
                w.writerow(dict(model=a.model, prompt=a.prompt, think=think, sequence=r["sequence"], en=sent or "",
                                zh_tw=zh, retries=len(log) - 1, secs=round(secs, 3)))
                print(f"  dev {r['sequence']:22s} {secs:5.2f} 秒  {sent or '[退回詞序列]'} {zh}")
        print(f"已寫 {out.relative_to(ROOT)}")
    unload(a.model, a.host)


if __name__ == "__main__":
    main()
