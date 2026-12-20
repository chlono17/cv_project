"""跑 LLM 從前三名造句、算登記的指標（STATUS.md「LLM 從前三名造句：事先登記」）。

  # dev（伺服器，Ollama 只聽 127.0.0.1；先跑 lattice_build.py --set dev）
  python scripts/lattice_eval.py --lattices outputs/lattice/dev_lattices.jsonl --llm-model qwen3.5:4b --baseline
  # 延遲（各部署選項；人工合成的 docs/lattice_latency_set.json，可以送外部 API）
  python scripts/lattice_eval.py --lattices docs/lattice_latency_set.json --llm-model qwen3.5:4b --tag air
  GROQ_API_KEY=... python scripts/lattice_eval.py --lattices docs/lattice_latency_set.json --llm-backend openai \
      --llm-url https://api.groq.com/openai/v1 --llm-model openai/gpt-oss-20b --llm-extra '{"reasoning_effort": "low"}' --tag groq
  # 測試（依登記只跑一次；輸出已存在就拒絕）
  python scripts/lattice_eval.py --lattices outputs/lattice/test_lattices.jsonl --llm-model <選定的模型> --baseline --final

輸出 outputs/lattice/runs_<lattice 名>_<tag>.jsonl（每個 lattice 一列）並印摘要：
  覆蓋率（正確詞序列在 lattice 裡）、詞@1／詞@3（正確的詞出現在第 1 個／前 3 個候選）、退回率（沒有合格候選）、
  對照組詞@1（每個位置直接取第一名）、延遲（暖機後每個 lattice，含重試）中位數／p90／最大。
意思對要人工判：scripts/lattice_score.py。
--baseline：對照組（第一名 → make_sentence_v2，demo 現在的設定），只支援 ollama 後端。
資料規則：外部網址（不是 localhost）只接受 docs/ 裡的 lattice；outputs/ 產生的 lattice 不可送出去。
"""
import argparse
import json
import sys
import time
import urllib.error
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv import lattice as L  # noqa: E402
from aslcv.llm_backend import add_args, from_args, is_external  # noqa: E402


def load(path):
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))["lattices"]
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def allowed_external(path):
    """外部 API 只能收 docs/ 裡人工寫的資料。"""
    try:
        Path(path).resolve().relative_to((ROOT / "docs").resolve())
        return True
    except ValueError:
        return False


def wilson(k, n, z=1.96):
    """比例的 Wilson 95% 區間（把每個 lattice 當獨立；同序列的 5 次抽樣其實相關，所以偏窄）。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summarize(rows, title=""):
    n = len(rows)
    truth = [r["sequence"].split() for r in rows]
    cov = [L.covered(r["positions"], t) for r, t in zip(rows, truth)]
    h = [L.hit_rank(r["cands"], t) for r, t in zip(rows, truth)]
    lat = np.array([r["seconds"] for r in rows if not r.get("warmup") and not r.get("error")])  # 連線錯誤的不算延遲
    def pct(k):
        lo, hi = wilson(k, n)
        return f"{100 * k / max(n, 1):5.1f}%（{k}/{n}，95% 區間 {100 * lo:.0f}～{100 * hi:.0f}%）"
    print(f"== {title}")
    print(f"覆蓋率（正確詞序列在 lattice 裡，LLM 答對的上限）：{pct(sum(cov))}")
    print(f"詞@1（第 1 個候選的詞全對）：{pct(sum(x == 1 for x in h))}")
    print(f"詞@3（前 3 個候選裡有詞全對的）：{pct(sum(x is not None for x in h))}")
    print(f"退回率（沒有合格候選 → 逐詞確認）：{pct(sum(not r['cands'] for r in rows))}；連線錯誤 {sum(bool(r.get('error')) for r in rows)}"
          f"；429 重送 {sum(r.get('n_429', 0) for r in rows)}；格式 {sorted({str(r.get('fmt')) for r in rows})}")
    print(f"對照組詞@1（每個位置取第一名）：{pct(sum(L.same_words(L.top1(r['positions']), t) for r, t in zip(rows, truth)))}")
    if len(lat):
        print(f"延遲（暖機後 {len(lat)} 個，含重試，秒）：中位數 {np.median(lat):.2f}、p90 {np.percentile(lat, 90):.2f}、最大 {lat.max():.2f}")
    seqs = {}
    for r, t, x in zip(rows, truth, h):
        d = seqs.setdefault(r["sequence"], [0, 0, 0, 0])
        d[0] += 1; d[1] += L.covered(r["positions"], t); d[2] += x is not None; d[3] += L.same_words(L.top1(r["positions"]), t)
    print("各序列（抽樣數　覆蓋　詞@3　對照組詞@1）：")
    for s_, (k, c, h3, b1) in seqs.items():
        print(f"  {s_:<22}{k:>3}{c:>6}{h3:>7}{b1:>8}")
    b = [r["baseline"]["seconds"] for r in rows if r.get("baseline") and not r.get("warmup")]
    if b:
        print(f"對照組延遲（秒）：中位數 {np.median(b):.2f}、最大 {max(b):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattices", required=True)
    ap.add_argument("--tag")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--final", action="store_true", help="測試集：依登記只跑一次")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(ROOT / "outputs/lattice"))
    ap.add_argument("--pause", type=float, default=0, help="每個 lattice 之間停幾秒（Groq 免費方案有每分鐘請求數上限；不算進延遲）")
    ap.add_argument("--keep-loaded", action="store_true", help="跑完不卸載 Ollama 模型（預設卸載）")
    add_args(ap)
    a = ap.parse_args()
    backend = from_args(a)
    if is_external(backend.url) and not allowed_external(a.lattices):
        sys.exit(f"拒絕：{backend.url} 不是本機，只能送 docs/ 裡人工寫的 lattice（{a.lattices} 來自 outputs/ 或其他地方）")
    name = Path(a.lattices).stem
    if "test" in name and not a.final:
        sys.exit("測試集依登記只跑一次：確定是正式那一次才加 --final")
    tag = a.tag or a.llm_model.replace("/", "_").replace(":", "-")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / f"runs_{name}_{tag}.jsonl"
    if a.final and f.exists():
        sys.exit(f"拒絕：{f} 已經存在（測試集只跑一次）")
    if a.baseline and backend.kind != "ollama":
        sys.exit("--baseline 只支援 ollama 後端（make_sentence_v2）")
    lat = load(a.lattices)[: a.limit]
    print(f"{backend}　{len(lat)} 個 lattice　prompt {L.PROMPT_VERSION}　→ {f}")
    rows = []
    for i, x in enumerate([lat[0]] + lat):  # 第一個先跑一次暖機（含載入模型），不算延遲
        warm = i == 0
        if i and a.pause:
            time.sleep(a.pause)
        r = dict(x, warmup=warm, model=a.llm_model, backend=repr(backend), prompt=L.PROMPT_VERSION)
        r["n_429"] = 0
        for _ in range(3):  # 429（超過每分鐘額度）：等 20 秒重送，等待不算延遲
            calls, t0 = [], time.perf_counter()
            try:
                cands, log = L.make_candidates(x["positions"], backend, calls=calls)
                r.update(cands=cands, attempts=len(log), problems=[g["problems"] for g in log], raw=[g["raw"] for g in log])
                r.pop("error", None)
                break
            except urllib.error.HTTPError as e:
                r.update(cands=[], attempts=0, error=repr(e))
                if e.code != 429:
                    break
                r["n_429"] += 1
                time.sleep(20)
            except OSError as e:
                r.update(cands=[], attempts=0, error=repr(e))
                break
        r.update(seconds=time.perf_counter() - t0, calls=calls, fmt=getattr(backend, "_fmt", None))
        if warm:
            gpu = backend.ps()
            if gpu:
                print(f"模型 {gpu['size_gb']} GB，GPU 比例 {gpu['gpu_ratio']}")
        else:
            rows.append(r)
        h = L.hit_rank(r["cands"], x["sequence"].split())
        print(f"{'暖機 ' if warm else ''}{x['id']:<8}{x['sequence']:<22} 候選 {len(r['cands'])}  命中 {h or '-'}  {r['seconds']:.2f}s"
              + (f"  {r['error']}" if r.get("error") else ""), flush=True)
    if a.baseline:
        # 對照組在所有 lattice 跑完之後才跑：make_sentence_v2 用 num_ctx 2048、lattice 用 4096，交錯呼叫時 Ollama 每次都重新載入模型，
        # lattice 的延遲會多約 6 秒（2026-12-18 v1 那一輪發現）。輸出不受影響（temperature 0、seed 0）
        from aslcv.sentence import make_sentence_v2
        for r in rows:
            words = [w.lower() for w in L.top1(r["positions"])]
            t1 = time.perf_counter()
            try:
                en, zh, _ = make_sentence_v2(words, a.llm_model, host=backend.url, options=dict(temperature=0, seed=0, num_ctx=2048), think=False)
            except OSError as e:
                en, zh = None, repr(e)
            r["baseline"] = dict(glosses=[w.upper() for w in words], en=en, zh_tw=zh, seconds=time.perf_counter() - t1)
    with open(f, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if not a.keep_loaded:
        backend.unload()
    summarize(rows, f"{name} × {backend}")


if __name__ == "__main__":
    main()
