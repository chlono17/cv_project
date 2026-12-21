"""LLM 從前三名造句：「意思對」的判分表與分數（登記見 STATUS.md「LLM 從前三名造句：事先登記」）。

  python scripts/lattice_score.py --runs outputs/lattice/runs_dev_lattices_qwen3.5-4b.jsonl --judge docs/lattice_judge_dev_qwen3.5-4b.csv

第一次：產生判分表（只列「詞全對」的候選，以及詞全對的對照組句子；英文與期望答案之一相同 → 自動 1，其餘空白待判）。
判分表填完再跑一次：印 意思@1／意思@3（第 1 個／前 3 個候選裡有「詞全對而且意思對」的）與對照組意思@1。
判分原則沿用 9/28（STATUS.md「dev 集比較結果」）：只照抄詞序列 → 錯；主詞換人、否定消失 → 錯；dev 可由 Claude 判，測試集由組員判。
判分表只有詞序列與模型寫的句子，沒有影片或關鍵點。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv import lattice as L  # noqa: E402

COLS = ["id", "sequence", "who", "rank", "en", "zh_tw", "expected_en", "meaning", "reason"]


def expected():
    out = {}
    for f in ("docs/llm_dev_set.csv", "docs/llm_lattice_test_set.csv"):
        for r in csv.DictReader(open(ROOT / f, encoding="utf-8")):
            out.setdefault(r["sequence"], r["expected_en"])
    return out


def norm(s):
    return " ".join(s.lower().replace("’", "'").split())


def sheet_rows(rows, exp):
    out = []
    for r in rows:
        truth = r["sequence"].split()
        e = exp.get(r["sequence"], "")
        auto = lambda en: "1" if en and norm(en) in {norm(x) for x in e.split("|")} else ""  # noqa: E731
        for k, c in enumerate(r["cands"]):
            if L.same_words(c["glosses"], truth):
                out.append(dict(id=r["id"], sequence=r["sequence"], who="lattice", rank=k + 1, en=c["en"], zh_tw=c["zh_tw"],
                                expected_en=e, meaning=auto(c["en"]), reason="與期望答案相同" if auto(c["en"]) else ""))
        b = r.get("baseline")
        if b and b.get("en") and L.same_words(b["glosses"], truth):
            out.append(dict(id=r["id"], sequence=r["sequence"], who="top1", rank=1, en=b["en"], zh_tw=b.get("zh_tw") or "",
                            expected_en=e, meaning=auto(b["en"]), reason="與期望答案相同" if auto(b["en"]) else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--judge", required=True)
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.runs).read_text(encoding="utf-8").splitlines() if x.strip()]
    jf = Path(a.judge)
    if not jf.exists():
        sr = sheet_rows(rows, expected())
        with open(jf, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(sr)
        todo = sum(not r["meaning"] for r in sr)
        print(f"判分表 {jf}：{len(sr)} 列，自動判對 {len(sr) - todo}，待判 {todo}（meaning 填 1 / 0，reason 寫理由）")
        return
    judged = {(r["id"], r["who"], int(r["rank"])): r["meaning"] for r in csv.DictReader(open(jf, encoding="utf-8"))}
    blank = [k for k, v in judged.items() if v not in ("0", "1")]
    if blank:
        sys.exit(f"判分表還有 {len(blank)} 列沒判：{blank[:5]} …")
    n = len(rows)
    m1 = m3 = b1 = 0
    for r in rows:
        ok = [judged.get((r["id"], "lattice", k + 1)) == "1" for k in range(len(r["cands"]))]
        m1 += bool(ok[:1] and ok[0]); m3 += any(ok)
        b1 += judged.get((r["id"], "top1", 1)) == "1"
    pct = lambda k: f"{100 * k / max(n, 1):5.1f}%（{k}/{n}）"  # noqa: E731
    print(f"意思@1（第 1 個候選詞全對而且意思對）：{pct(m1)}")
    print(f"意思@3（前 3 個候選裡有詞全對而且意思對的）：{pct(m3)}")
    print(f"對照組意思@1（第一名詞全對而且意思對）：{pct(b1)}")


if __name__ == "__main__":
    main()
