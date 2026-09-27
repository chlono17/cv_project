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
NEGATION = {"no": {"no", "not"}}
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
    # NO 可以由 no 或 not（縮寫展開後的 n't）滿足：I do not like apples. 保留了 NO 的意思（2026-09-28，依 dev 集結果的檢查程式變更）
    missing = [w for w in words if not ((forms(w) | NEGATION.get(w.lower(), set())) & set(toks))]
    allowed = set().union(*(forms(w) for w in words)) | FUNCTION_WORDS
    extra = [t for t in toks if t not in allowed and t.split("'")[0] not in allowed]
    if is_question(sentence) and not (set(w.lower() for w in words) & WH_WORDS):
        extra.append("<question>")
    return not missing and not extra, missing, extra


def _chat(messages, model, host, options=None, fmt="json", think=None, timeout=60, stats=None):
    """預設 = 現行部署設定（temperature 0、seed 0）。stats 傳 dict 時會填入 Ollama 回傳的計時。"""
    body = dict(model=model, stream=False, format=fmt, options=options or dict(temperature=0, seed=0), messages=messages)
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if stats is not None:
        stats.update({k: out.get(k) for k in ("total_duration", "load_duration", "eval_count")},
                     thinking_chars=len(out["message"].get("thinking") or ""))
    return out["message"]["content"]


def make_sentence(words, model="qwen2.5:14b", host="http://localhost:11434", options=None, think=None, timeout=60, calls=None):
    """回傳 (句子或 None, 紀錄)。None 代表兩次都不合規則，呼叫端應直接顯示詞序列。
    options / think / calls 只給比較實驗用；不傳 = 現行部署設定。"""
    msgs = [dict(role="system", content=SYSTEM), dict(role="user", content=" ".join(w.upper() for w in words))]
    log = []
    for attempt in range(2):
        st = {}
        raw = _chat(msgs, model, host, options=options, think=think, timeout=timeout, stats=st)
        if calls is not None:
            calls.append(st)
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


# ---- 改良 prompt（凍結後的 LLM 變更，候選；只依 dev 集調整，見 STATUS.md）----
# 只放通用規則；例句不取自 §7.2 評估集、demo 句子或 dev 集
SYSTEM_V2 = (
    "You turn a sequence of American Sign Language glosses into one natural, complete, grammatical English sentence, "
    "and translate that sentence into Traditional Chinese as used in Taiwan.\n"
    "Rules:\n"
    "1. Keep every gloss as a word (inflection allowed: tense, plural, -ing, third person -s). "
    "Do not replace a gloss or add any other content word. You may add only pronouns, possessives, articles, "
    "prepositions, auxiliary verbs (do, be, have, will, can...) and the dummy subjects it / there.\n"
    "2. The glosses may be in sign-language order (time words first, question words last). "
    "Rearrange them into natural English word order.\n"
    "3. If the glosses contain no question word (WHAT, WHO, WHERE, WHEN, WHY, HOW, WHICH), write a statement, never a question.\n"
    "4. If a statement has no subject, use \"I\".\n"
    "5. If the glosses contain a question word, write a proper question with the auxiliary it needs "
    "(for example \"What do you ...?\", \"What does the man ...?\"). If there is no subject, use \"you\".\n"
    "6. Never just copy the glosses with punctuation: the result must be a complete sentence a native speaker would write.\n"
    "7. zh_tw: translate the English sentence into natural Traditional Chinese (Taiwan). Traditional characters only.\n"
    "Examples:\n"
    "HELP FAMILY -> {\"en\": \"I help my family.\", \"zh_tw\": \"我幫忙家人。\"}\n"
    "MAN PLAY WHAT -> {\"en\": \"What does the man play?\", \"zh_tw\": \"那個男人玩什麼？\"}\n"
    "LATER WALK DOG -> {\"en\": \"I will walk the dog later.\", \"zh_tw\": \"我等一下要去遛狗。\"}\n"
    'Reply with JSON only: {"en": "...", "zh_tw": "..."}'
)
SCHEMA_V2 = {"type": "object", "properties": {"en": {"type": "string"}, "zh_tw": {"type": "string"}}, "required": ["en", "zh_tw"]}


def is_copy(sentence, words):
    """只是把詞序列照抄加標點（例：WHAT WANT → What want?）。"""
    return len(words) > 1 and tokens(sentence) == [w.lower() for w in words]


def make_sentence_v2(words, model, host="http://localhost:11434", options=None, think=None, timeout=300, calls=None):
    """改良 prompt：一次呼叫同時回傳英文與繁中。回傳 (en 或 None, zh_tw, 紀錄)；只有 en 套 §7.1 檢查，
    照抄詞序列也算不合、重試一次。calls 傳 list 時每次呼叫的計時會附加進去。"""
    msgs = [dict(role="system", content=SYSTEM_V2), dict(role="user", content=" ".join(w.upper() for w in words))]
    log = []
    for attempt in range(2):
        st = {}
        raw = _chat(msgs, model, host, options=options, fmt=SCHEMA_V2, think=think, timeout=timeout, stats=st)
        if calls is not None:
            calls.append(st)
        try:
            d = json.loads(raw); en, zh = str(d["en"]).strip(), str(d["zh_tw"]).strip()
        except (ValueError, KeyError, TypeError):
            en, zh, ok, missing, extra, copy = "", "", False, list(words), [], False
        else:
            ok, missing, extra = check(en, words)
            copy = is_copy(en, words); ok = ok and not copy
        log.append(dict(attempt=attempt + 1, sentence=en, zh_tw=zh, ok=ok, missing=missing, extra=extra, copy=copy))
        if ok:
            return en, zh, log
        q = "<question>" in extra
        extra = [e for e in extra if e != "<question>"]
        problem = ((f"missing {missing}" if missing else "") + (f" added words not allowed {extra}" if extra else "")
                   + (" it must be a statement, not a question, because there is no question word" if q else "")
                   + (" it only copies the glosses; write a complete grammatical sentence" if copy else ""))
        msgs += [dict(role="assistant", content=raw),
                 dict(role="user", content=f"Invalid: {problem.strip()}. Follow the rules. JSON only.")]
    return None, log[-1]["zh_tw"], log
