"""產生延遲量測用的人工 lattice：docs/lattice_latency_set.json（只用來量延遲，不算準確率）。

  python scripts/lattice_latency_set.py

詞序列取 docs/llm_dev_set.csv（人工寫的）；每個位置的干擾詞從 30 詞詞表隨機抽、機率也是隨機產生（seed 0），
正確的詞放在第 1／2／3 名的機率是 0.6／0.25／0.15。完全不讀 data/、models/、outputs/，
所以這份檔案可以送到外部 API（例如 Groq）量延遲；交叉驗證或錄影產生的 lattice 不可以。
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ["want", "pizza", "what", "need", "doctor", "mother", "like", "who", "go", "school",  # = aslcv.data.DEMO30（不 import，免得要 pandas）
         "eat", "drink", "help", "tell", "family", "work", "time", "yes", "no", "later", "before", "man", "dog", "apple", "candy",
         "computer", "play", "walk", "deaf", "basketball"]


def position(word, rng):
    others = rng.sample([v for v in VOCAB if v != word], 2)
    r = rng.choices([0, 1, 2], weights=[0.6, 0.25, 0.15])[0]
    names = others[:r] + [word] + others[r:]
    p1 = rng.uniform(0.3, 0.8); p2 = rng.uniform(0.05, (1 - p1) * 0.8); p3 = rng.uniform(0.01, min(p2, 1 - p1 - p2))
    return [dict(gloss=n.upper(), p=round(p, 2)) for n, p in zip(names, (p1, p2, p3))]


def main():
    rng = random.Random(0)
    rows = list(csv.DictReader(open(ROOT / "docs/llm_dev_set.csv", encoding="utf-8")))
    out = [dict(id=f"lat{r['id']}", sequence=r["sequence"], positions=[position(w.lower(), rng) for w in r["sequence"].split()])
           for r in rows]
    meta = dict(note="人工合成，只用來量延遲；不讀 data/、models/、outputs/，可以送外部 API", source="docs/llm_dev_set.csv", seed=0)
    (ROOT / "docs/lattice_latency_set.json").write_text(json.dumps(dict(meta=meta, lattices=out), ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    print(f"{len(out)} 個 lattice → docs/lattice_latency_set.json")


if __name__ == "__main__":
    main()
