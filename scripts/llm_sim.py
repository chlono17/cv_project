"""LLM 組句模擬：用真實測試影片的辨識結果組成 demo 句子，比較「只用第一名」與「前三名交給 LLM 挑」。

每次試驗：對句子的每個詞，隨機抽一支該詞的測試影片（比劃者獨立 CV 的預測，隨機一個 seed），
取模型給的前三名候選。LLM 每個位置挑一個候選並造句，再跟正確答案比對。
只有名次、沒有信心分數（preds 檔沒存分數），所以提示裡只給排序。

指標（每個句子、每個模型）：
  top1_all   只用第一名時，整句的詞全對的比例（不需要 LLM）
  oracle     正確詞都在前三名的比例（LLM 的上限）
  llm_all    LLM 挑的詞整句全對的比例
  llm_word   LLM 挑對的詞的比例（逐詞）
  valid      合法 JSON、每個位置挑的詞都在該位置的候選裡、句子用到每個挑的詞（不合就重試一次後仍不合 = 無效）
  retried    第一次回覆不合規則、需要重試的比例
  extra_vocab 句子裡出現沒被選中的詞表詞（自己加內容詞的下限估計）

用法：python scripts/llm_sim.py --models qwen2:7b mistral:7b-instruct qwen2.5:14b --trials 40
需要本機 Ollama（預設 http://localhost:11434）。
"""
import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aslcv.data import DEMO30  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = [["want", "pizza"], ["what", "want"], ["need", "doctor"], ["mother", "like", "pizza"], ["who", "go", "school"]]

SYSTEM = (
    "You turn American Sign Language (ASL) gloss recognitions into one natural English sentence. "
    "The signer signed the words in the given slot order. For each slot you get up to 3 candidate glosses "
    "ranked by a recognizer (first = most likely, but it is often wrong). Pick exactly one candidate per slot, "
    "keeping the slot order, choosing the combination that makes the most sense. Then write the sentence. "
    "You may add a subject, articles, auxiliaries, tense and prepositions, but no other content words. "
    "Rule: words[i] MUST be copied from the candidates of slot i+1, and every chosen word must appear in the sentence. "
    'Reply with JSON only: {"words": ["...", ...], "sentence": "..."}\n\n'
    "Example input:\nSlot 1: NEED, NO, DEAF\nSlot 2: LIKE, DOCTOR, WORK\n"
    'Example output: {"words": ["need", "doctor"], "sentence": "I need a doctor."}'
)


def _chat(model, messages, host):
    body = dict(model=model, stream=False, format="json", options=dict(temperature=0, seed=0), messages=messages)
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"]


def check(raw, slots):
    """回傳 (words, sentence, 問題描述或 None)。"""
    try:
        j = json.loads(raw)
        words = [str(w).lower().strip() for w in j["words"]]
        sent = str(j.get("sentence", ""))
    except (ValueError, KeyError, TypeError):
        return [], "", "reply was not the required JSON"
    if len(words) != len(slots):
        return words, sent, f"you gave {len(words)} words but there are {len(slots)} slots"
    bad = [i + 1 for i, (w, c) in enumerate(zip(words, slots)) if w not in c]
    if bad:
        return words, sent, f"the word for slot(s) {bad} is not one of that slot's candidates"
    missing = [w for w in words if not re.search(r"\b" + re.escape(w[:4]), sent.lower())]
    if missing:
        return words, sent, f"the sentence does not use the chosen word(s) {missing}"
    return words, sent, None


def ask(model, slots, host):
    """問一次；不合規則就指出問題再問一次（提案 §7.1 的檢查與重試）。回傳 (words, sentence, ok, retried, 秒數)。"""
    lines = [f"Slot {i + 1}: " + ", ".join(c.upper() for c in cands) for i, cands in enumerate(slots)]
    msgs = [dict(role="system", content=SYSTEM), dict(role="user", content="\n".join(lines))]
    t = time.time()
    raw = _chat(model, msgs, host)
    words, sent, problem = check(raw, slots)
    retried = problem is not None
    if retried:
        msgs += [dict(role="assistant", content=raw),
                 dict(role="user", content=f"Invalid: {problem}. Follow the rules and reply with JSON only.")]
        raw = _chat(model, msgs, host)
        words, sent, problem = check(raw, slots)
    return words, sent, problem is None, retried, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A_local_aug_pt_strict_h256e60")
    ap.add_argument("--models", nargs="+", default=["qwen2:7b"])
    ap.add_argument("--trials", type=int, default=40, help="每個句子的試驗次數")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    p = pd.read_csv(ROOT / f"outputs/improve/preds/{a.variant}.csv", dtype={"video_id": str})
    p = p[p.vocab == "demo30"]
    by_gloss = {g: d for g, d in p.groupby("gloss")}
    rng = np.random.default_rng(a.seed)

    # 先抽好所有試驗，每個模型用同一批，才能公平比較
    trials = []
    for s in SENTENCES:
        for t in range(a.trials):
            rows = [by_gloss[w].iloc[rng.integers(len(by_gloss[w]))] for w in s]
            trials.append(dict(sentence=" ".join(w.upper() for w in s), truth=s, trial=t,
                               slots=[r.top5.split("|")[:3] for r in rows]))

    out_rows = []
    for model in a.models:
        ask(model, [["want"]], a.host)  # 暖機：載入模型
        for tr in trials:
            truth, slots = tr["truth"], tr["slots"]
            words, sent, ok, retried, secs = ask(model, slots, a.host)
            words = (words + [""] * len(truth))[:len(truth)]
            out_rows.append(dict(
                model=model, sentence=tr["sentence"], trial=tr["trial"], secs=round(secs, 2),
                top1_all=all(s[0] == w for s, w in zip(slots, truth)),
                oracle=all(w in s for s, w in zip(slots, truth)),
                llm_all=ok and words == truth,
                llm_word=np.mean([x == w for x, w in zip(words, truth)]) if ok else 0.0,
                valid=ok, retried=retried,
                # 句子裡出現「沒被選中的」詞表詞 = 自己加了內容詞（抓不到詞表外的詞，只是下限）
                extra_vocab=ok and any(re.search(r"\b" + re.escape(v) + r"\b", sent.lower())
                                       for v in DEMO30 if v not in words), slots=" / ".join(",".join(s) for s in slots),
                picked=",".join(words), llm_sentence=sent))
        print(f"{model}: done, mean {np.mean([r['secs'] for r in out_rows if r['model'] == model]):.2f}s per sentence", flush=True)

    df = pd.DataFrame(out_rows)
    out = ROOT / "outputs/llm_sim"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials.csv", index=False)
    cols = ["top1_all", "oracle", "llm_all", "llm_word", "valid", "retried", "extra_vocab", "secs"]
    summ = df.groupby(["model", "sentence"], sort=False)[cols].mean()
    total = df.groupby("model", sort=False)[cols].mean()
    summ.round(3).to_csv(out / "summary_by_sentence.csv")
    total.round(3).to_csv(out / "summary.csv")
    print("\n== overall (5 sentences × trials)"); print(total.round(3).to_string())
    print("\n== by sentence"); print(summ[["top1_all", "oracle", "llm_all"]].round(2).to_string())


if __name__ == "__main__":
    main()
