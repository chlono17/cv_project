"""demo 的 LLM 造句：跑 5 句 demo，回報是否通過規則與延遲（部署設定：scripts/demo.py 的預設模型、sentence.py 的規則）。

  ollama pull qwen2.5:7b             # 第一次需要
  python scripts/bench_llm.py        # 預設 qwen2.5:7b、http://localhost:11434
延遲分開計：
  第一次呼叫 = 先要求 Ollama 卸載模型（keep_alive=0），再造第 1 句（含載入模型的時間）
  暖機後     = 5 句各再造一次（模型已在記憶體）
兩者都包含重試（make_sentence 內不合規則會重問一次）。temperature = 0，所以每句的輸出是固定的，只跑 1 次。
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.sentence import make_sentence  # noqa: E402

DEMO = [["want", "pizza"], ["what", "want"], ["want", "computer"], ["mother", "like", "pizza"], ["who", "go", "school"]]


def unload(model, host):
    body = json.dumps(dict(model=model, keep_alive=0)).encode()
    urllib.request.urlopen(urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"}), timeout=60).read()


def run(words, model, host):
    t = time.perf_counter(); sent, log = make_sentence(words, model, host); return sent, log, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--host", default="http://localhost:11434")
    a = ap.parse_args()
    unload(a.model, a.host)
    sent, log, secs = run(DEMO[0], a.model, a.host)
    print(f"第一次呼叫（含載入模型）：{' '.join(DEMO[0]).upper()} → {sent} | {secs:.2f} 秒，嘗試 {len(log)} 次")
    first_ok = retry_ok = fallback = 0
    print("\n暖機後：")
    for w in DEMO:
        sent, log, secs = run(w, a.model, a.host)
        first_ok += log[0]["ok"]; retry_ok += (sent is not None and not log[0]["ok"]); fallback += sent is None
        tries = " → ".join(f"{l['sentence']!r}" + ("" if l["ok"] else f" ✗{l['missing'] or ''}{l['extra'] or ''}") for l in log)
        print(f"  {' '.join(w).upper():18s} {secs:5.2f} 秒  {tries}" + ("   [退回顯示詞序列]" if sent is None else ""))
    print(f"\n第一次就通過 {first_ok}/5、重試後通過 {retry_ok}/5、退回顯示詞序列 {fallback}/5（模型 {a.model}）")


if __name__ == "__main__":
    main()
