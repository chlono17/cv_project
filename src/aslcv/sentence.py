"""LLM 造句（README §7.1）：詞序列已由辨識 + 比劃者確認，LLM 只負責造成英文句子。

可以補：主詞、時態、冠詞、介係詞、助動詞（以及代名詞形式的主詞／受詞、所有格、疑問句的語序）。
接受詞形變化：go → goes / going / went / gone，like → likes / liked，want → wanted … 。
不可以：換掉或漏掉確認的詞、加入其他內容詞；詞序列沒有疑問詞（WHAT、WHO…）時不可以輸出問句。
check() 把句子拆成單字：每個字必須是確認詞的詞形變化，或下列允許補的功能詞；不合就重試一次，仍不合回傳 None，
由呼叫端改顯示詞序列。make_sentence() 走本機 Ollama（http://localhost:11434）。
"""
import json
import re
import urllib.request

# 允許 LLM 補的功能詞（README §7.1：主詞、時態、冠詞、介係詞、助動詞）
SUBJECTS = {"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
            "my", "your", "his", "its", "our", "their", "mine", "yours", "someone", "somebody",
            "there"}  # 虛主詞（There is no time.），跟 It is time 的 it 同類；2026-09-27 規則補充
ARTICLES = {"a", "an", "the", "some", "any"}
PREPOSITIONS = {"to", "at", "in", "on", "for", "with", "from", "of", "by", "about", "into", "up"}
AUXILIARIES = {"be", "am", "is", "are", "was", "were", "been", "being", "do", "does", "did", "done",
               "have", "has", "had", "will", "would", "can", "could", "shall", "should", "may", "might", "must",
               "not", "n't", "'s", "'re", "'m", "'ll", "'d", "'ve"}
FUNCTION_WORDS = SUBJECTS | ARTICLES | PREPOSITIONS | AUXILIARIES
WH_WORDS = {"what", "who", "where", "when", "why", "how", "which", "whose", "whom"}
AUX_START = AUXILIARIES - {"not", "n't", "'s", "'re", "'m", "'ll", "'d", "'ve", "be", "been", "being", "done"}
# 不規則變化（其餘用規則：-s、-es、-ed、-ing、去 e 加 ing）
IRREGULAR = {"go": {"goes", "going", "went", "gone"}, "be": {"is", "am", "are", "was", "were", "been", "being"},
             "have": {"has", "had", "having"}, "eat": {"ate", "eaten", "eats", "eating"},
             "drink": {"drank", "drunk", "drinks", "drinking"}, "tell": {"told", "tells", "telling"},
             "man": {"men"}, "woman": {"women"}, "who": {"whom", "whose"}}

SYSTEM = (
    "You turn a sequence of American Sign Language glosses into one natural English sentence. "
    "Keep every gloss, in order, as a word (inflection allowed: tense, plural, -ing, third person -s). "
    "You may add only: a subject or object pronoun, articles, prepositions, auxiliary verbs (do, be, have, will, can…) "
    "and change word order for a question. Make it a question only if the glosses contain a question word "
    "(WHAT, WHO, WHERE, WHEN, WHY, HOW, WHICH); otherwise write a statement. Do not add any other word. "
    'Reply with JSON only: {"sentence": "..."}'
)


def forms(word):
    w = word.lower()
    f = {w, w + "s", w + "es", w + "ed", w + "d", w + "ing", w + "'s"}
    if w.endswith("e"):
        f.add(w[:-1] + "ing")
    if w.endswith("y"):
        f |= {w[:-1] + "ies", w[:-1] + "ied"}
    return f | IRREGULAR.get(w, set())


# 縮寫先展開再檢查（2026-09-27 bug 修正：原本 don't 被拆成 don，算成多出來的詞；規則本身沒變，don't 就是 do not）
CONTRACTIONS = {"won't": "will not", "can't": "can not", "cannot": "can not", "shan't": "shall not", "ain't": "is not",
                "let's": "let us"}
PRONOUN_S = {"it", "he", "she", "that", "there", "what", "who", "where", "when", "why", "how", "here"}  # X's = X is


def expand(sentence):
    s = sentence.lower().replace("’", "'")
    for k, v in CONTRACTIONS.items():
        s = re.sub(rf"\b{k}\b", v, s)
    s = re.sub(r"\b([a-z]+)n't\b", r"\1 not", s)  # don't、doesn't、isn't、wouldn't …
    s = re.sub(r"\b([a-z]+)'m\b", r"\1 am", s)
    s = re.sub(r"\b([a-z]+)'re\b", r"\1 are", s)
    s = re.sub(r"\b([a-z]+)'ll\b", r"\1 will", s)
    s = re.sub(r"\b([a-z]+)'ve\b", r"\1 have", s)
    s = re.sub(r"\b([a-z]+)'d\b", r"\1 would", s)
    s = re.sub(r"\b(" + "|".join(PRONOUN_S) + r")'s\b", r"\1 is", s)  # 其餘的 's 是所有格（mother's），保留
    return s


def tokens(sentence):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", expand(sentence))


def is_question(sentence):
    toks = tokens(sentence)
    return sentence.strip().endswith("?") or bool(toks and toks[0] in AUX_START)


def check(sentence, words):
    """回傳 (ok, 缺少的確認詞, 多出來的非功能詞)。沒有疑問詞卻輸出問句時，extra 會包含 "<question>"。"""
    toks = tokens(sentence)
    missing = [w for w in words if not (forms(w) & set(toks))]
    allowed = set().union(*(forms(w) for w in words)) | FUNCTION_WORDS
    extra = [t for t in toks if t not in allowed and t.split("'")[0] not in allowed]
    if is_question(sentence) and not (set(w.lower() for w in words) & WH_WORDS):
        extra.append("<question>")
    return not missing and not extra, missing, extra


def _chat(messages, model, host):
    body = dict(model=model, stream=False, format="json", options=dict(temperature=0, seed=0), messages=messages)
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["message"]["content"]


def make_sentence(words, model="qwen2.5:14b", host="http://localhost:11434"):
    """回傳 (句子或 None, 紀錄)。None 代表兩次都不合規則，呼叫端應直接顯示詞序列。"""
    msgs = [dict(role="system", content=SYSTEM), dict(role="user", content=" ".join(w.upper() for w in words))]
    log = []
    for attempt in range(2):
        raw = _chat(msgs, model, host)
        try:
            sent = str(json.loads(raw)["sentence"]).strip()
        except (ValueError, KeyError, TypeError):
            sent, ok, missing, extra = "", False, list(words), []
        else:
            ok, missing, extra = check(sent, words)
        log.append(dict(attempt=attempt + 1, sentence=sent, ok=ok, missing=missing, extra=extra))
        if ok:
            return sent, log
        q = "<question>" in extra
        extra = [e for e in extra if e != "<question>"]
        problem = ((f"missing {missing}" if missing else "") + (f" added words not allowed {extra}" if extra else "")
                   + (" it must be a statement, not a question, because there is no question word" if q else ""))
        msgs += [dict(role="assistant", content=raw),
                 dict(role="user", content=f"Invalid: {problem.strip()}. Follow the rules. JSON only.")]
    return None, log
