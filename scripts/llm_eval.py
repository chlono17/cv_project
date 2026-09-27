"""README §7.2 LLM 組句評估：替每組詞序列 × 每個候選模型產生句子，輸出人工評分表。

輸入 docs/llm_eval_sequences.csv（sequence, reference；目前只放 5 句 demo，其餘 25 組由組員補齊到 30 組）。
自動欄位：句子、是否通過 §7.1 規則（含詞形變化、沒有疑問詞不可問句）、重試次數、延遲、缺詞、多出的詞。
人工欄位（空白，評分者填）：
  通順度      1~5
  意思對不對  對 / 錯（例如 Mother is like pizza.、Do you need a doctor?（NEED DOCTOR）都算錯）
  zh-TW      繁體中文翻譯是否正確（加分項，有做才填）
demo 用的 LLM 選法：先比「意思對」的比例，再比通順度平均；必須符合筆電每句 ≤ 3 秒（bench 在筆電上量）。
  python scripts/llm_eval.py --models qwen2.5:7b gemma3:4b
輸出 outputs/llm_eval/scoring_sheet.csv
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.sentence import make_sentence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    a = ap.parse_args()
    seqs = pd.read_csv(ROOT / "docs/llm_eval_sequences.csv")
    rows = []
    for m in a.models:
        make_sentence(["want"], m, a.host)  # 暖機
        for _, r in seqs.iterrows():
            words = r.sequence.lower().split()
            t = time.time(); sent, log = make_sentence(words, m, a.host); secs = time.time() - t
            last = log[-1]
            rows.append(dict(model=m, sequence=r.sequence, reference=r.reference, sentence=sent or last["sentence"],
                             rule_ok=sent is not None, retries=len(log) - 1, secs=round(secs, 2),
                             missing=" ".join(last["missing"]), extra=" ".join(last["extra"]),
                             通順度="", 意思對不對="", zh_TW="", 備註=""))
    out = ROOT / "outputs/llm_eval"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "scoring_sheet.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows)[["model", "sequence", "sentence", "rule_ok", "retries", "secs"]].to_string(index=False))


if __name__ == "__main__":
    main()
