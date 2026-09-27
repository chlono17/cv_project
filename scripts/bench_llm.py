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
      在伺服器用 --compare 那支 CSV 跟 outputs/llm_compare/runs.csv 的 t0 比對。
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


def compare(path):
    """伺服器上執行：筆電 --dev 的 CSV 對上 runs.csv 同模型、同 prompt、同 thinking 的 t0。"""
    b = list(csv.DictReader(open(path)))
    srv = {(r["sequence"]): r for r in csv.DictReader(open(ROOT / "outputs/llm_compare/runs.csv"))
           if r["run"] == "t0" and r["model"] == b[0]["model"] and r["prompt"] == b[0]["prompt"] and r["think"] == b[0]["think"]}
    same = 0
    for r in b:
        s = srv[r["sequence"]]; eq = (r["en"], r["zh_tw"]) == (s["en"], s["zh_tw"]); same += eq
        if not eq:
            print(f"  不同 {r['sequence']:22s} 筆電 {r['en']} | {r['zh_tw']}\n  {'':27s}伺服器 {s['en']} | {s['zh_tw']}")
    print(f"輸出完全相同 {same} / {len(b)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--prompt", default="current", choices=["current", "improved"])
    ap.add_argument("--think", default=None, choices=["on", "off"])
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--tag", default="local")
    ap.add_argument("--compare", default=None, help="（伺服器）比對筆電 --dev 產生的 CSV")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare); return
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
