"""LLM 組句模擬 v2：修正 v1（llm_sim.py）找到的三個問題，並分開測它們的影響。

v1 的問題：提示詞說「第一名常常是錯的」、沒有信心分數、挑詞與造句混在同一個回覆。
v2 把任務拆成兩步：
  1. 挑詞：LLM 只回答每個位置選第幾名（{"choice": [1, 2, ...]}），提示詞改成中性說法。
     條件 rank = 只給排序；條件 prob = 另附辨識模型的機率。
  2. 造句：只對 prob 條件挑出的詞造句，檢查每個詞都有用到、沒有加入其他詞表詞。
試驗抽樣方式與 v1 相同（同一個亂數種子），候選與機率來自比劃者獨立 CV 的真實預測。

用法：python scripts/llm_sim2.py --models qwen2:7b mistral:7b-instruct qwen2.5:14b --trials 40
結果：outputs/llm_sim/v2_trials.csv、v2_summary.csv
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30  # noqa: E402

SENTENCES = [["want", "pizza"], ["what", "want"], ["need", "doctor"], ["mother", "like", "pizza"], ["who", "go", "school"]]

PICK_SYSTEM = (
    "You help decode American Sign Language (ASL). A recognizer watched a person sign some words one by one. "
    "For each word position (slot) it lists its top 3 guesses{prob_note}. Choose one guess per slot so the sequence "
    "is what the person most likely signed. The recognizer's first guess is usually right: keep it unless that "
    "combination makes no sense and another combination makes clearly more sense. ASL word order can differ from "
    'English. Reply with JSON only: {{"choice": [n1, n2, ...]}}, one number (1, 2 or 3) per slot.'
)
SENT_SYSTEM = (
    "Turn an ASL gloss sequence into one natural English sentence. Use every given word (inflection allowed). "
    "You may add a subject, articles, auxiliaries, tense and prepositions, but no other content words. "
    'Reply with JSON only: {"sentence": "..."}'
)


def chat(model, messages, host):
    body = dict(model=model, stream=False, format="json", options=dict(temperature=0, seed=0), messages=messages)
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"]


def ask_json(model, system, user, host, validate):
    """問一次，不合格式就指出問題重問一次。回傳 (結果或 None, 是否重試)。"""
    msgs = [dict(role="system", content=system), dict(role="user", content=user)]
    raw = chat(model, msgs, host)
    res, problem = validate(raw)
    if problem is None:
        return res, False
    msgs += [dict(role="assistant", content=raw), dict(role="user", content=f"Invalid: {problem}. Reply with JSON only.")]
    res, problem = validate(chat(model, msgs, host))
    return (res if problem is None else None), True


def pick_validator(n_slots):
    def v(raw):
        try:
            c = [int(x) for x in json.loads(raw)["choice"]]
        except (ValueError, KeyError, TypeError):
            return None, "reply was not the required JSON"
        if len(c) != n_slots or any(x not in (1, 2, 3) for x in c):
            return None, f"give exactly {n_slots} numbers, each 1, 2 or 3"
        return c, None
    return v


def sent_validator(words):
    def v(raw):
        try:
            s = str(json.loads(raw)["sentence"])
        except (ValueError, KeyError, TypeError):
            return None, "reply was not the required JSON"
        missing = [w for w in words if not re.search(r"\b" + re.escape(w[:4]), s.lower())]
        if missing:
            return None, f"the sentence must use the word(s) {missing}"
        return s, None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A_local_aug_pt_strict_h256e60")
    ap.add_argument("--models", nargs="+", default=["qwen2:7b"])
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    p = pd.read_csv(ROOT / f"outputs/improve/preds/{a.variant}.csv", dtype={"video_id": str})
    p = p[p.vocab == "demo30"]
    by_gloss = {g: d for g, d in p.groupby("gloss")}
    rng = np.random.default_rng(a.seed)
    trials = []
    for s in SENTENCES:
        for t in range(a.trials):
            rows = [by_gloss[w].iloc[rng.integers(len(by_gloss[w]))] for w in s]
            trials.append(dict(sentence=" ".join(w.upper() for w in s), truth=s, trial=t,
                               slots=[r.top5.split("|")[:3] for r in rows],
                               probs=[[float(x) for x in r.top5_p.split("|")[:3]] for r in rows]))

    out = []
    for model in a.models:
        chat(model, [dict(role="user", content="hi")], a.host)  # 暖機
        for tr in trials:
            truth, slots, probs = tr["truth"], tr["slots"], tr["probs"]
            base = dict(model=model, sentence=tr["sentence"], trial=tr["trial"],
                        truth_rank=",".join(str(s.index(w) + 1 if w in s else 0) for s, w in zip(slots, truth)),
                        slots=" / ".join(",".join(s) for s in slots))
            for cond in ["rank", "prob"]:
                if cond == "prob":
                    lines = [f"Slot {i + 1}: " + ", ".join(f"{c.upper()} ({q:.0%})" for c, q in zip(s, pr))
                             for i, (s, pr) in enumerate(zip(slots, probs))]
                    system = PICK_SYSTEM.format(prob_note=" with the recognizer's probability")
                else:
                    lines = [f"Slot {i + 1}: " + ", ".join(c.upper() for c in s) for i, s in enumerate(slots)]
                    system = PICK_SYSTEM.format(prob_note=", best first")
                t0 = time.time()
                choice, retried = ask_json(model, system, "\n".join(lines), a.host, pick_validator(len(slots)))
                words = [s[c - 1] for s, c in zip(slots, choice)] if choice else [""] * len(slots)
                row = dict(base, cond=cond, valid=choice is not None, retried=retried,
                           picked=",".join(words), pick_secs=round(time.time() - t0, 2),
                           all_correct=words == truth,
                           word_acc=np.mean([x == w for x, w in zip(words, truth)]))
                if cond == "prob" and choice:
                    t0 = time.time()
                    sent, sretried = ask_json(model, SENT_SYSTEM, " ".join(w.upper() for w in words), a.host,
                                              sent_validator(words))
                    row.update(sentence_out=sent or "", sent_valid=sent is not None, sent_retried=sretried,
                               sent_secs=round(time.time() - t0, 2),
                               extra_vocab=bool(sent) and any(re.search(r"\b" + re.escape(v) + r"\b", sent.lower())
                                                              for v in DEMO30 if v not in words))
                out.append(row)
        print(f"{model}: done", flush=True)

    df = pd.DataFrame(out)
    d = ROOT / "outputs/llm_sim"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "v2_trials.csv", index=False)

    # 逐詞：依正確答案的名次分類，看 LLM 保留／修正的比例
    words = []
    for _, r in df.iterrows():
        for i, (rk, pk, sl) in enumerate(zip(r.truth_rank.split(","), r.picked.split(","), r.slots.split(" / "))):
            words.append(dict(model=r.model, cond=r.cond, truth_rank=int(rk), ok=pk == r.sentence.lower().split()[i]))
    w = pd.DataFrame(words)
    keep = w[w.truth_rank == 1].groupby(["model", "cond"]).ok.mean().rename("keep_correct_first")
    fix = w[w.truth_rank.isin([2, 3])].groupby(["model", "cond"]).ok.mean().rename("fix_lower")
    summ = df.groupby(["model", "cond"]).agg(all_correct=("all_correct", "mean"), word_acc=("word_acc", "mean"),
                                             invalid=("valid", lambda x: 1 - x.mean()), retried=("retried", "mean"),
                                             pick_secs=("pick_secs", "mean"))
    summ = summ.join(keep).join(fix)
    ref = dict(top1_all=np.mean([all(s[0] == t for s, t in zip(tr["slots"], tr["truth"])) for tr in trials]),
               oracle=np.mean([all(t in s for s, t in zip(tr["slots"], tr["truth"])) for tr in trials]))
    sent = df[df.cond == "prob"].groupby("model").agg(sent_valid=("sent_valid", "mean"), extra_vocab=("extra_vocab", "mean"),
                                                      sent_secs=("sent_secs", "mean"))
    summ.round(3).to_csv(d / "v2_summary.csv")
    sent.round(3).to_csv(d / "v2_sentence_summary.csv")
    print(f"\nreference: top1_all={ref['top1_all']:.3f} oracle={ref['oracle']:.3f}")
    print(summ.round(3).to_string())
    print("\nsentence step (prob condition):")
    print(sent.round(3).to_string())


if __name__ == "__main__":
    main()
