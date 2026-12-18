"""LLM 從每個位置的前三名直接造句（README §7.2 原本的 top-3 模式）。登記見 STATUS.md「LLM 從前三名造句：事先登記」。

輸入（lattice）：每個位置是辨識的前三名 [{"gloss": "WANT", "p": 0.62}, ...]，位置依比的順序排。
輸出：{"candidates": [{"glosses": [...], "en": "...", "zh_tw": "..."}]}，最多 3 個，最可能的放第一個。
檢查（每個候選各自檢查，不合的丟掉）：
  1. glosses 從每個位置各挑一個前三名，每個位置剛好用一次（順序可以依英文語序調整）
  2. 英文通過 sentence.check()（§7.1：每個詞都要出現、只能補功能詞、沒疑問詞不可問句；sentence.py 鎖定，只 import 不改）
  3. 句子完整：不是照抄詞序列（sentence.is_copy），結尾是 . ? !；繁中不是空的
  4. 同一組詞（不管順序）只留第一個
一個都不合 → 把問題回給模型重試一次；還是沒有 → 回傳空清單，demo 退回逐詞確認。
"""
import json
import threading
import time

from .sentence import check, is_copy

SYSTEM_LATTICE = (
    "You receive the output of a sign-language recognizer for one signed sentence: for each position, its top-3 guesses "
    "(American Sign Language glosses) with probabilities. The recognizer is often wrong. The correct gloss is usually "
    "the first guess, but not always.\n"
    "Task: choose one gloss per position so that together they make a sensible message, write it as one natural, complete, "
    "grammatical English sentence, and translate that sentence into Traditional Chinese as used in Taiwan. "
    "Give 3 candidates that use different glosses, the most likely one first.\n"
    "Rules:\n"
    "1. Each candidate uses exactly one gloss from every position: no position skipped, no position used twice, "
    "no gloss from outside the lists. The number of glosses must equal the number of numbered lines. Put the chosen glosses in \"glosses\". "
    "They may be in sign-language order (time words first, question words last); the English sentence uses English word order.\n"
    "2. Build the candidates like this. Candidate 1: the first guess at every position, unless the message makes no sense (for example \"I read red.\"); then use the second guess at the position that fixes it. Candidates 2 and 3: change one or two positions where the first guess is uncertain (low probability, or close to the second guess) to their second or third guess. Every candidate must be a sensible message.\n"
    "3. Keep every chosen gloss as a word in the English sentence (inflection allowed: tense, plural, -ing, third person -s). "
    "Do not add any other content word. You may add only pronouns, possessives, articles, prepositions, "
    "auxiliary verbs (do, be, have, will, can...) and the dummy subjects it / there. Check each candidate: every gloss in \"glosses\" appears in \"en\", and \"en\" contains no other gloss from the lists.\n"
    "4. If the chosen glosses contain no question word (WHAT, WHO, WHERE, WHEN, WHY, HOW, WHICH), write a statement, never a question (yes/no questions such as \"Do you ...?\" or \"Does she ...?\" are not allowed either).\n"
    "5. If a statement has no subject, use \"I\". If a question has no subject, use \"you\".\n"
    "6. Never just copy the glosses with punctuation: write a complete sentence a native speaker would write.\n"
    "7. zh_tw: translate the English sentence into natural Traditional Chinese (Taiwan). Traditional characters only.\n"
    "Example input:\n"
    "1: READ 0.48 | BOOK 0.30 | RED 0.12\n"
    "2: BOOK 0.41 | CAT 0.33 | READ 0.15\n"
    "Example output:\n"
    '{"candidates": [{"glosses": ["READ", "BOOK"], "en": "I read a book.", "zh_tw": "我看書。"}, '
    '{"glosses": ["READ", "CAT"], "en": "I read to the cat.", "zh_tw": "我唸給貓聽。"}, '
    '{"glosses": ["RED", "BOOK"], "en": "The book is red.", "zh_tw": "這本書是紅色的。"}]}\n'
    "Example input:\n"
    "1: SISTER 0.52 | SHOE 0.20 | SORRY 0.11\n"
    "2: COOK 0.45 | CLEAN 0.35 | COFFEE 0.08\n"
    "3: WHERE 0.60 | WHEN 0.25 | WHY 0.05\n"
    "Example output:\n"
    '{"candidates": [{"glosses": ["SISTER", "COOK", "WHERE"], "en": "Where does your sister cook?", "zh_tw": "你姊姊在哪裡煮飯？"}, '
    '{"glosses": ["SISTER", "CLEAN", "WHERE"], "en": "Where does your sister clean?", "zh_tw": "你姊姊在哪裡打掃？"}, '
    '{"glosses": ["SISTER", "COOK", "WHEN"], "en": "When does your sister cook?", "zh_tw": "你姊姊什麼時候煮飯？"}]}\n'
    "Example input (the first guesses together make no sense, so candidate 1 uses a second guess):\n"
    "1: COOK 0.55 | BOOK 0.20 | LOOK 0.10\n"
    "2: SHOE 0.48 | SOUP 0.31 | SHE 0.09\n"
    "Example output:\n"
    '{"candidates": [{"glosses": ["COOK", "SOUP"], "en": "I cook soup.", "zh_tw": "我煮湯。"}, '
    '{"glosses": ["COOK", "SHE"], "en": "She cooks.", "zh_tw": "她煮飯。"}, '
    '{"glosses": ["LOOK", "SHOE"], "en": "I look at the shoe.", "zh_tw": "我看那隻鞋子。"}]}\n'
    'Reply with JSON only: {"candidates": [{"glosses": [...], "en": "...", "zh_tw": "..."}]}'
)
SCHEMA = {"type": "object", "required": ["candidates"], "properties": {"candidates": {
    "type": "array", "maxItems": 3, "items": {
        "type": "object", "required": ["glosses", "en", "zh_tw"], "properties": {
            "glosses": {"type": "array", "items": {"type": "string"}}, "en": {"type": "string"}, "zh_tw": {"type": "string"}}}}}}
PROMPT_VERSION = "lattice-v4"


# ---------- 輸入 ----------

def from_pending(pending):
    """demo 的 st.pending（names、probs）→ 一個位置。"""
    return [dict(gloss=n.upper(), p=float(p)) for n, p in zip(pending["names"][:3], pending["probs"][:3])]


def fixed(word):
    """已經確認的詞 → 只有一個選項的位置。"""
    return [dict(gloss=word.upper(), p=1.0)]


def format_lattice(positions):
    return "\n".join(f"{i + 1}: " + " | ".join(f"{o['gloss'].upper()} {o['p']:.2f}" for o in pos)
                     for i, pos in enumerate(positions))


# ---------- 檢查 ----------

def assign(glosses, positions):
    """每個 gloss 配到一個不同的位置（該位置的前三名有它）。回傳 [位置索引...]（對應 glosses 順序），配不起來回傳 None。
    用二分圖匹配，所以同一個詞出現在好幾個位置時也能正確配對。"""
    if len(glosses) != len(positions):
        return None
    opts = [[j for j, pos in enumerate(positions) if g.upper() in {o["gloss"].upper() for o in pos}] for g in glosses]
    owner = {}  # 位置 → gloss 索引

    def take(i, seen):
        for j in opts[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or take(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    if not all(take(i, set()) for i in range(len(glosses))):
        return None
    out = [None] * len(glosses)
    for j, i in owner.items():
        out[i] = j
    return out


def rank_of(gloss, pos):
    return 1 + [o["gloss"].upper() for o in pos].index(gloss.upper())


def validate(cand, positions):
    """回傳 (ok, 問題清單, 整理過的候選)。整理過的候選多了 slots（每個詞配到的位置）與 ranks（在該位置的名次）。"""
    problems = []
    try:
        glosses = [str(g).strip().upper() for g in cand["glosses"]]
        en, zh = str(cand["en"]).strip(), str(cand["zh_tw"]).strip()
    except (KeyError, TypeError):
        return False, ["missing glosses / en / zh_tw"], None
    slots = assign(glosses, positions)
    if slots is None:
        problems.append(f"glosses {glosses} must use exactly one gloss from each of the {len(positions)} positions")
    ok, missing, extra = check(en, glosses) if glosses else (False, [], [])
    if not ok:
        q = "<question>" in extra
        extra = [e for e in extra if e != "<question>"]
        problems.append(((f"missing {missing}" if missing else "") + (f" added words not allowed {extra}" if extra else "")
                         + (" must be a statement, not a question, because there is no question word" if q else "")).strip())
    if glosses and is_copy(en, glosses):
        problems.append("only copies the glosses; write a complete grammatical sentence")
    if not en or en[-1] not in ".?!":
        problems.append("the English sentence must end with . ? or !")
    if not zh:
        problems.append("zh_tw is empty")
    out = dict(glosses=glosses, en=en, zh_tw=zh)
    if slots is not None:
        out.update(slots=slots, ranks=[rank_of(g, positions[j]) for g, j in zip(glosses, slots)])
    return not problems, problems, out


def parse(raw, positions):
    """模型輸出 → (合格的候選, 每個候選的問題)。同一組詞（不管順序）只留第一個；最多 3 個。"""
    try:
        cands = json.loads(raw)["candidates"]
        assert isinstance(cands, list)
    except (ValueError, KeyError, TypeError, AssertionError):
        return [], [["output is not JSON of the form {\"candidates\": [...]}"]]
    good, problems, seen = [], [], set()
    for c in cands:
        ok, prob, out = validate(c, positions)
        problems.append(prob)
        key = tuple(sorted(out["glosses"])) if out else None
        if ok and key not in seen:
            seen.add(key)
            good.append(out)
    return good[:3], problems


def make_candidates(positions, backend, calls=None):
    """回傳 (候選清單, 紀錄)。候選清單是空的 → 兩次都沒有合格的候選，呼叫端退回逐詞確認。
    backend.chat 連不到會丟 OSError，由呼叫端決定換下一個後端或退回。"""
    msgs = [dict(role="system", content=SYSTEM_LATTICE), dict(role="user", content=format_lattice(positions))]
    log = []
    for attempt in range(2):
        raw, stats = backend.chat(msgs, SCHEMA)
        if calls is not None:
            calls.append(stats)
        good, problems = parse(raw, positions)
        log.append(dict(attempt=attempt + 1, raw=raw, problems=problems, n_ok=len(good)))
        if good:
            return good, log
        msg = "; ".join(f"candidate {i + 1}: " + ", ".join(p) for i, p in enumerate(problems) if p) or "no candidates"
        msgs += [dict(role="assistant", content=raw),
                 dict(role="user", content=f"Invalid: {msg}. Follow the rules. JSON only.")]
    return [], log


class Prefetcher:
    """demo 的背景造句（STATUS.md「補登記：lattice 提早送出與等待時畫面不凍結」）。
    request(positions)：在背景送這個 lattice；同時最多一個請求在跑，跑的時候又要新的 → 記下最新的那個，跑完再送。
    result(positions)：這個 lattice 的結果回來了 → (候選清單, 說明)；還沒 → None。結果以 lattice 內容為鍵，lattice 變了舊結果就不用。
    backends 依序試：連不到（OSError）換下一個；有回應但沒有合格候選 → 不換，回傳空的候選（呼叫端退回逐詞確認）。"""

    def __init__(self, backends, make=None, keep=8):
        self.backends, self.make, self.keep = list(backends), make or make_candidates, keep
        self.lock = threading.Lock()
        self.busy, self.want, self.done = None, None, {}
        self.started = {}  # 鍵 → 開始送的時間（monotonic），給 log 算「是不是提早送出時已經算好」

    @staticmethod
    def key(positions):
        return json.dumps(positions, sort_keys=True, ensure_ascii=False)

    def request(self, positions):
        """回傳 True = 這次真的開始送（不是已經有結果、也不是正在送同一個）。"""
        k = self.key(positions)
        with self.lock:
            if k in self.done or k == self.busy:
                return False
            if self.busy is not None:
                self.want = (k, positions)
                return False
            self.busy, self.started[k] = k, time.monotonic()
        threading.Thread(target=self._work, args=(k, positions), daemon=True).start()
        return True

    def _call(self, positions):
        reason = "llm unavailable"
        for b in self.backends:
            try:
                cands, _ = self.make(positions, b)
            except OSError as e:
                reason = f"{b} unreachable: {e!r}"
                continue
            return cands, (str(b) if cands else f"{b} no valid candidates")
        return [], reason

    def _work(self, k, positions):
        try:
            res = self._call(positions)
        except Exception as e:  # 背景執行緒不能默默死掉，否則畫面會一直等
            res = [], f"error: {e!r}"
        with self.lock:
            self.done[k] = res
            while len(self.done) > self.keep:
                self.done.pop(next(iter(self.done)))
            self.busy, nxt, self.want = None, self.want, None
        if nxt is not None:
            self.request(nxt[1])

    def result(self, positions):
        with self.lock:
            return self.done.get(self.key(positions))

    def idle(self):
        with self.lock:
            return self.busy is None and self.want is None


# ---------- 評分（登記的指標） ----------

def same_words(a, b):
    """同一組詞（不管順序；候選可以依英文語序重排）。"""
    return sorted(x.upper() for x in a) == sorted(x.upper() for x in b)


def covered(positions, truth):
    """正確的詞序列在 lattice 裡（每個位置的正確詞都在前三名）＝ LLM 有可能答對的上限。"""
    return all(t.upper() in {o["gloss"].upper() for o in pos} for t, pos in zip(truth, positions)) and len(truth) == len(positions)


def top1(positions):
    return [pos[0]["gloss"].upper() for pos in positions]


def hit_rank(cands, truth):
    """正確的詞出現在第幾個候選（1~3），沒有 → None。"""
    for i, c in enumerate(cands):
        if same_words(c["glosses"], truth):
            return i + 1
    return None


# ---------- demo 狀態（與 UI 線約定：st.candidates、st.sel、選句子狀態） ----------

def card(c, positions):
    """候選 → UI 卡片：dict(en, zh, words, ranks)。"""
    return dict(en=c["en"], zh=c["zh_tw"], words=[g.lower() for g in c["glosses"]], ranks=list(c.get("ranks") or []))


def positions_of(st):
    """送 LLM 的 lattice：已確認的詞（固定）＋還沒確認的位置，依比的順序。"""
    return [fixed(w["word"]) for w in st.words] + list(st.lattice)


def offer(st, cands):
    """有候選 → 進入選句子狀態。"""
    pos = positions_of(st)
    st.cand_raw, st.cand_pos = cands, pos
    st.candidates = [card(c, pos) for c in cands]
    st.sel, st.sentence, st.zh = None, None, None


def choose(st, k):
    """選第 k 句（0/1/2）：詞序列換成這句用的詞（名次照該位置算，改選過的會標橘色）、句子直接用這句。回傳選中的候選或 None。"""
    if not st.candidates or k is None or k >= len(st.candidates):
        return None
    c, pos = st.cand_raw[k], st.cand_pos
    st.words = [dict(word=g.lower(), rank=r, top1=pos[j][0]["gloss"].lower()) for g, r, j in zip(c["glosses"], c["ranks"], c["slots"])]
    st.sentence, st.zh = c["en"], c["zh_tw"]
    st.lattice, st.candidates, st.cand_raw, st.cand_pos, st.sel = [], None, None, None, None
    return c


def reject(st):
    """都不對（交叉 ✖、r）或沒有合格的候選 → 退回逐詞確認：還沒確認的位置排進佇列，一個一個確認。"""
    st.queue = list(st.lattice)
    st.lattice, st.candidates, st.cand_raw, st.cand_pos, st.sel = [], None, None, None, None
    return next_pending(st)


def next_pending(st):
    """佇列裡還有位置、而且現在沒有等待確認的詞 → 拿下一個出來等待確認。回傳有沒有拿。"""
    if st.pending is None and st.queue:
        pos = st.queue.pop(0)
        st.set_pending([o["gloss"].lower() for o in pos], [o["p"] for o in pos])
        return True
    return False
