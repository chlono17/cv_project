"""LLM 模型比較（只用 dev 集 docs/llm_dev_set.csv；§7.2 評估集鎖定，這支腳本不讀）。

  python scripts/llm_compare.py                 # 全部組別
  python scripts/llm_compare.py --only qwen3.5:4b
組別 = 模型 × thinking × prompt（current = 現行 sentence.SYSTEM；improved = SYSTEM_V2，同時輸出 en、zh_tw）。
每組：temperature 0 跑 1 次（demo 設定，seed 0），再用官方建議的取樣參數跑 3 次（seed 1、2、3）看穩定度。
num_ctx：thinking 關 2048、開 4096（所有模型同一設定）。每個模型第一次呼叫後記 /api/ps 的 GPU 比例；換模型前用 keep_alive 0 卸載，
並等 GPU 0 沒有別人使用（nvidia-smi 已用 < 1 GB）才載入。輸出 outputs/llm_compare/runs.csv（每句一列，可續跑）。
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.sentence import make_sentence, make_sentence_v2  # noqa: E402

HOST = "http://localhost:11434"
QWEN3_OFF = dict(temperature=0.7, top_p=0.8, presence_penalty=1.5)  # Qwen3 系列官方建議（thinking 關）
QWEN3_ON = dict(temperature=1.0, top_p=0.95)                        # Qwen3 系列官方建議（thinking 開）
QWEN25 = dict(temperature=0.7, top_p=0.8, top_k=20, repeat_penalty=1.05)  # Qwen2.5 官方 generation_config
GROUPS = [("qwen3.8:27b", False, QWEN3_OFF), ("qwen3.8:27b", True, QWEN3_ON),
          ("qwen3.5:4b", False, QWEN3_OFF), ("qwen2.5:7b", None, QWEN25)]
OUT = ROOT / "outputs/llm_compare/runs.csv"
COLS = ["model", "think", "prompt", "run", "id", "sequence", "en", "zh_tw", "first_ok", "retries", "fallback",
        "attempts", "calls", "secs", "server_secs", "load_secs", "thinking_chars", "gpu_ratio"]


def api(path, body=None):
    req = urllib.request.Request(HOST + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def unload(model):
    api("/api/generate", dict(model=model, keep_alive=0))


def wait_gpu():
    for m in api("/api/ps").get("models", []):  # 先卸載自己之前載入、沒卸掉的模型（例如中斷的執行）
        unload(m["name"])
    time.sleep(3)
    while True:
        used = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits"]).decode().strip())
        if used < 1024:
            return
        print(f"GPU 0 已用 {used} MiB，等 60 秒", flush=True); time.sleep(60)


def gpu_ratio(model):
    for m in api("/api/ps").get("models", []):
        if m["name"] == model:
            return round(m["size_vram"] / m["size"], 3)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    dev = list(csv.DictReader(open(ROOT / "docs/llm_dev_set.csv")))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {(r["model"], r["think"], r["prompt"], r["run"], r["id"]) for r in csv.DictReader(open(OUT))}
    else:
        csv.writer(open(OUT, "w", newline="")).writerow(COLS)
    for model, think, samp in GROUPS:
        if a.only and model != a.only:
            continue
        ctx = 4096 if think else 2048
        runs = [("t0", dict(temperature=0, seed=0, num_ctx=ctx))] + [(f"s{k}", dict(samp, seed=k, num_ctx=ctx)) for k in (1, 2, 3)]
        todo = [(p, rn, o, r) for p in ("current", "improved") for rn, o in runs for r in dev
                if (model, "" if think is None else str(think), p, rn, r["id"]) not in done]
        if not todo:
            continue
        unload(model); wait_gpu()
        ratio = None
        print(f"== {model} think={think}：{len(todo)} 句", flush=True)
        for prompt, rn, opts, r in todo:
            words = r["sequence"].lower().split(); calls = []
            t = time.perf_counter()
            if prompt == "current":
                en, log = make_sentence(words, model, HOST, options=opts, think=think, timeout=300, calls=calls); zh = ""
            else:
                en, zh, log = make_sentence_v2(words, model, HOST, options=opts, think=think, timeout=300, calls=calls)
            secs = time.perf_counter() - t
            if ratio is None:
                ratio = gpu_ratio(model)
                print(f"   /api/ps：GPU 比例 {ratio}", flush=True)
            row = dict(model=model, think=think, prompt=prompt, run=rn, id=r["id"], sequence=r["sequence"],
                       en=en if en is not None else "", zh_tw=zh, first_ok=log[0]["ok"], retries=len(log) - 1,
                       fallback=en is None, attempts=json.dumps(log, ensure_ascii=False), calls=json.dumps(calls), secs=round(secs, 3),
                       server_secs=round(sum((c.get("total_duration") or 0) for c in calls) / 1e9, 3),
                       load_secs=round(sum((c.get("load_duration") or 0) for c in calls) / 1e9, 3),
                       thinking_chars=sum(c.get("thinking_chars", 0) for c in calls), gpu_ratio=ratio)
            with open(OUT, "a", newline="") as f:
                csv.DictWriter(f, COLS).writerow(row)
            print(f"   {prompt:8s} {rn} {r['sequence']:22s} → {row['en'] or '[退回詞序列]'} | {zh} | {secs:.1f}s", flush=True)
        unload(model)
    print("完成")


if __name__ == "__main__":
    main()
