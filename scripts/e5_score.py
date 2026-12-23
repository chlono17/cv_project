"""E5 統計：讀人工評完的評分表（scripts/e5_run.py 產生），算意思對、通順度、繁中正確，附 Wilson 95% 區間與各題型。

  python scripts/e5_score.py --machine macbook-air
評分表每一列都要填：意思 0/1、通順度 1~5、繁中 0/1；有空格就停止並列出編號。
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n}（{100 * k / n:.0f}%，95% 區間 {100 * lo:.0f}～{100 * hi:.0f}%）"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--dir", default=str(ROOT / "outputs/e5"))
    a = ap.parse_args(argv)
    d = Path(a.dir)
    sheet = list(csv.DictReader(open(d / f"judge_{a.machine}.csv", encoding="utf-8-sig")))
    runs = list(csv.DictReader(open(d / f"runs_{a.machine}.csv", encoding="utf-8-sig")))
    order = json.loads((d / f"meta_{a.machine}.json").read_text(encoding="utf-8"))["judge_order_ids"]
    todo = [s["編號"] for s in sheet if any(s[k].strip() == "" for k in ("意思", "通順度", "繁中"))]
    if todo:
        raise SystemExit(f"評分表還有空格（編號 {', '.join(todo)}），評完再統計")
    by_id = {r["id"]: r for r in runs}
    rows = [dict(by_id[i], **{k: int(s[k]) for k in ("意思", "通順度", "繁中")}) for i, s in zip(order, sheet)]
    n = len(rows)
    print(f"== E5（{a.machine}）{n} 組")
    print(f"意思對：{pct(sum(r['意思'] for r in rows), n)}")
    print(f"通順度平均：{sum(r['通順度'] for r in rows) / n:.2f}（1～5）")
    print(f"繁中正確：{pct(sum(r['繁中'] for r in rows), n)}")
    print(f"通過 §7.1：{pct(sum(int(r['rule_ok']) for r in rows), n)}；重試 {sum(int(r['retries']) > 0 for r in rows)}；退回 {sum(int(r['fallback']) for r in rows)}")
    sec = sorted(float(r["seconds"]) for r in rows)
    print(f"延遲（含重試，秒）：中位數 {sec[n // 2]:.2f}、最大 {sec[-1]:.2f}（E5 不以延遲判定，只描述）")
    g = defaultdict(list)
    for r in rows:
        g[r["type"]].append(r)
    print("\n題型            組數  意思對  繁中對  通順度平均")
    for t, rs in g.items():
        print(f"{t:14s} {len(rs):4d} {sum(r['意思'] for r in rs):6d} {sum(r['繁中'] for r in rs):7d} {sum(r['通順度'] for r in rs) / len(rs):9.2f}")
    wrong = [r for r in rows if not r["意思"]]
    if wrong:
        print("\n意思錯的組：")
        for r in wrong:
            print(f"  {r['sequence']:22s} {r['en']}")


if __name__ == "__main__":
    main()
