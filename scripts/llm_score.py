"""dev 集比較結果評分（outputs/llm_compare/runs.csv）。

自動：en 跟期望英文的任一個版本相同（小寫、縮寫展開、去標點後比）→ 意思對、文法對；
zh_tw 跟期望繁中的任一個版本相同（去標點）→ 繁中對。
其餘的由人判斷，記在 docs/llm_dev_judge_en.csv（sequence, en, meaning, grammar, note）與
docs/llm_dev_judge_zh.csv（sequence, zh_tw, correct, note）；1 = 對、0 = 錯。還沒判的會附加進檔案（欄位留空）並列出。
退回顯示詞序列（兩次都不合規則）→ 意思、文法、繁中都算錯。
繁體：OpenCC s2tw（簡體 → 台灣標準繁體）轉換後有變 → 含簡體字；例外「台」（s2tw 仍會轉成臺，但台是台灣標準寫法）。被改到的字列在 simp_chars。
"""
import csv
import re
import sys
from pathlib import Path

import opencc
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.sentence import expand  # noqa: E402

S2T = opencc.OpenCC("s2tw")  # s2t 會轉成 喫、牀、羣 等非台灣標準的異體字，改用台灣標準（s2tw）
OK_CHARS = {"台"}
J_EN, J_ZH = ROOT / "docs/llm_dev_judge_en.csv", ROOT / "docs/llm_dev_judge_zh.csv"


def norm_en(s):
    return " ".join(re.sub(r"[^a-z' ]", " ", expand(s)).split())


def norm_zh(s):
    return re.sub(r"[\s，。？！、,.?!]", "", s)


def simp_chars(s):
    t = S2T.convert(s)
    return "".join(sorted({a for a, b in zip(s, t) if a != b and a not in OK_CHARS})) if len(t) == len(s) else "?"


def load_judge(path, cols):
    if not path.exists():
        pd.DataFrame(columns=cols).to_csv(path, index=False)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main():
    d = pd.read_csv(ROOT / "outputs/llm_compare/runs.csv", dtype={"think": str}, keep_default_na=False)
    dev = pd.read_csv(ROOT / "docs/llm_dev_set.csv").set_index("sequence")
    exp_en = {k: {norm_en(v) for v in s.split("|")} for k, s in dev.expected_en.items()}
    exp_zh = {k: {norm_zh(v) for v in s.split("|")} for k, s in dev.expected_zh_tw.items()}
    d["fallback"] = d.fallback.astype(str) == "True"; d["first_ok"] = d.first_ok.astype(str) == "True"
    d["en_auto"] = [(not f) and norm_en(e) in exp_en[q] for q, e, f in zip(d.sequence, d.en, d.fallback)]
    d["has_zh"] = d.prompt == "improved"
    d["zh_auto"] = [h and (not f) and norm_zh(z) in exp_zh[q] for q, z, f, h in zip(d.sequence, d.zh_tw, d.fallback, d.has_zh)]
    d["simp_chars"] = [simp_chars(z) if h else "" for z, h in zip(d.zh_tw, d.has_zh)]

    je = load_judge(J_EN, ["sequence", "en", "meaning", "grammar", "note"])
    jz = load_judge(J_ZH, ["sequence", "zh_tw", "correct", "note"])
    need_en = d[~d.en_auto & ~d.fallback][["sequence", "en"]].drop_duplicates()
    need_en = need_en[~need_en.set_index(["sequence", "en"]).index.isin(je.set_index(["sequence", "en"]).index)]
    need_zh = d[d.has_zh & ~d.zh_auto & ~d.fallback][["sequence", "zh_tw"]].drop_duplicates()
    need_zh = need_zh[~need_zh.set_index(["sequence", "zh_tw"]).index.isin(jz.set_index(["sequence", "zh_tw"]).index)]
    if len(need_en) or len(need_zh):
        pd.concat([je, need_en.assign(meaning="", grammar="", note="")]).to_csv(J_EN, index=False)
        pd.concat([jz, need_zh.assign(correct="", note="")]).to_csv(J_ZH, index=False)
    je = pd.read_csv(J_EN, dtype=str, keep_default_na=False); jz = pd.read_csv(J_ZH, dtype=str, keep_default_na=False)
    blank = (je.meaning == "").sum() + (je.grammar == "").sum() + (jz.correct == "").sum()
    if blank:
        print(f"還有 {blank} 格沒判：{J_EN.name}、{J_ZH.name}"); return
    m = je.set_index(["sequence", "en"]); z = jz.set_index(["sequence", "zh_tw"])
    get = lambda tab, key, col: tab.loc[key, col] == "1" if key in tab.index else False
    d["meaning"] = [a or (not f and get(m, (q, e), "meaning")) for a, f, q, e in zip(d.en_auto, d.fallback, d.sequence, d.en)]
    d["grammar"] = [a or (not f and get(m, (q, e), "grammar")) for a, f, q, e in zip(d.en_auto, d.fallback, d.sequence, d.en)]
    d["zh_ok"] = [h and (a or (not f and get(z, (q, t), "correct"))) and s == ""
                  for h, a, f, q, t, s in zip(d.has_zh, d.zh_auto, d.fallback, d.sequence, d.zh_tw, d.simp_chars)]
    d.to_csv(ROOT / "outputs/llm_compare/scored.csv", index=False)

    rows = []
    for (mo, th, pr), g in d.groupby(["model", "think", "prompt"], sort=False):
        t0 = g[g.run == "t0"]; sm = g[g.run != "t0"].groupby("run")
        warm = g.iloc[1:]  # 第一句含載入模型
        rows.append({"模型": mo, "thinking": {"False": "關", "True": "開", "": "—"}[th], "prompt": pr,
                     "意思對 t0": int(t0.meaning.sum()), "文法對 t0": int(t0.grammar.sum()),
                     "繁中對 t0": int(t0.zh_ok.sum()) if pr == "improved" else None,
                     "含簡體 t0": int((t0.simp_chars != "").sum()) if pr == "improved" else None,
                     "重試 t0": int(t0.retries.sum()), "退回 t0": int(t0.fallback.sum()),
                     "意思對 取樣(3次)": "/".join(str(int(x.meaning.sum())) for _, x in sm),
                     "繁中對 取樣(3次)": "/".join(str(int(x.zh_ok.sum())) for _, x in sm) if pr == "improved" else None,
                     "延遲中位數 s": round(warm.secs.median(), 2), "延遲最大 s": round(warm.secs.max(), 2),
                     "GPU 比例": g.gpu_ratio.iloc[0]})
    S = pd.DataFrame(rows); S.to_csv(ROOT / "outputs/llm_compare/summary.csv", index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
