"""LLM 從前三名造句（src/aslcv/lattice.py、llm_backend.py）的單元測試：python tests/test_lattice.py
不需要模型、Ollama、網路或 pytest；LLM 用假的後端代替。"""
import json
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv import lattice as L  # noqa: E402
from aslcv.llm_backend import Backend, is_external  # noqa: E402


def P(*opts):
    return [dict(gloss=g, p=p) for g, p in opts]


WANT_PIZZA = [P(("WANT", 0.43), ("WHAT", 0.30), ("PINK", 0.1)), P(("CANDY", 0.17), ("PIZZA", 0.15), ("APPLE", 0.1))]


def C(glosses, en, zh="中文。"):
    return dict(glosses=glosses, en=en, zh_tw=zh)


class FakeBackend:
    """依序回傳準備好的輸出，記下收到的訊息。"""

    def __init__(self, *outputs):
        self.outputs, self.seen = list(outputs), []

    def chat(self, messages, schema):
        self.seen.append([dict(m) for m in messages])
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return json.dumps(out) if not isinstance(out, str) else out, dict(seconds=0.1)


class FakeState:
    """demo.py DemoState 與 lattice 有關的部分（set_pending、confirm 的行為相同）。"""

    def __init__(self):
        self.words, self.pending, self.sentence, self.zh, self.sel = [], None, None, None, None
        self.lattice, self.candidates, self.cand_raw, self.cand_pos, self.queue = [], None, None, None, []

    def set_pending(self, names, probs):
        self.pending = dict(names=list(names[:3]), probs=[float(p) for p in probs[:3]])
        self.sentence, self.zh, self.sel = None, None, None

    def confirm(self, k):
        self.words.append(dict(word=self.pending["names"][k], rank=k + 1, top1=self.pending["names"][0]))
        self.pending = None


def test_format_and_inputs():
    assert L.format_lattice(WANT_PIZZA) == "1: WANT 0.43 | WHAT 0.30 | PINK 0.10\n2: CANDY 0.17 | PIZZA 0.15 | APPLE 0.10"
    assert L.from_pending(dict(names=["want", "what", "pink"], probs=[0.5, 0.3, 0.1])) == P(("WANT", 0.5), ("WHAT", 0.3), ("PINK", 0.1))
    assert L.fixed("mother") == P(("MOTHER", 1.0))


def test_assign():
    assert L.assign(["WANT", "PIZZA"], WANT_PIZZA) == [0, 1]
    assert L.assign(["PIZZA", "WANT"], WANT_PIZZA) == [1, 0]           # 可以依英文語序重排
    assert L.assign(["want", "pizza"], WANT_PIZZA) == [0, 1]           # 大小寫不拘
    assert L.assign(["WANT"], WANT_PIZZA) is None                      # 少一個位置
    assert L.assign(["WANT", "DOCTOR"], WANT_PIZZA) is None            # 不在前三名
    assert L.assign(["WANT", "WHAT"], WANT_PIZZA) is None              # 同一個位置用兩次
    same = [P(("GO", 0.5), ("SCHOOL", 0.3)), P(("GO", 0.4), ("WHO", 0.2))]
    assert L.assign(["SCHOOL", "GO"], same) == [0, 1]                  # 要靠匹配才配得起來（GO 先佔位置 1 會失敗）


def test_validate():
    ok, prob, out = L.validate(C(["WANT", "PIZZA"], "I want pizza.", "我想要披薩。"), WANT_PIZZA)
    assert ok and prob == [] and out["ranks"] == [1, 2] and out["slots"] == [0, 1]
    assert not L.validate(C(["WANT", "PIZZA"], "I want pizza and candy."), WANT_PIZZA)[0]       # 加內容詞
    assert not L.validate(C(["WANT", "PIZZA"], "I want."), WANT_PIZZA)[0]                       # 漏詞
    assert not L.validate(C(["WANT", "PIZZA"], "Do you want pizza?"), WANT_PIZZA)[0]           # 沒疑問詞不可問句
    assert not L.validate(C(["WANT", "PIZZA"], "Want pizza."), WANT_PIZZA)[0]                   # 照抄詞序列
    assert not L.validate(C(["WANT", "PIZZA"], "I want pizza"), WANT_PIZZA)[0]                  # 沒有句尾標點
    assert not L.validate(C(["WANT", "PIZZA"], "I want pizza.", ""), WANT_PIZZA)[0]             # 沒有繁中
    assert not L.validate(C(["WANT", "DOCTOR"], "I want a doctor."), WANT_PIZZA)[0]             # 不在前三名
    assert not L.validate(dict(en="I want pizza."), WANT_PIZZA)[0]                              # 缺欄位
    ok, _, out = L.validate(C(["WHAT", "CANDY"], "What candy?"), WANT_PIZZA)
    assert not ok  # 照抄（What candy? 只是詞序列加標點）
    ok, _, out = L.validate(C(["PIZZA", "WHAT"], "What pizza do you want?"), WANT_PIZZA)
    assert not ok  # 加了 want（不是這個候選挑的詞）
    ok, _, _ = L.validate(C(["NO", "TIME"], "I do not have time."), [P(("NO", 0.6), ("YES", 0.2)), P(("TIME", 0.5), ("WORK", 0.3))])
    assert ok  # sentence.check 的 NO = no / not 規則照用


def test_parse_dedupe_and_limit():
    raw = json.dumps(dict(candidates=[C(["WANT", "PIZZA"], "I want pizza."), C(["PIZZA", "WANT"], "I want a pizza."),
                                      C(["WANT", "CANDY"], "I want candy."), C(["WHAT", "DOCTOR"], "What doctor?"),
                                      C(["WANT", "APPLE"], "I want an apple."), C(["PINK", "PIZZA"], "The pizza is pink.")]))
    good, problems = L.parse(raw, WANT_PIZZA)
    assert [g["glosses"] for g in good] == [["WANT", "PIZZA"], ["WANT", "CANDY"], ["WANT", "APPLE"]]  # 同一組詞只留第一個、最多 3 個
    assert problems[3] and not problems[0]
    assert L.parse("not json", WANT_PIZZA)[0] == [] and L.parse('{"x": 1}', WANT_PIZZA)[0] == []


def test_make_candidates_retry_and_fallback():
    bad = dict(candidates=[C(["WANT", "PIZZA"], "Want pizza.")])
    good = dict(candidates=[C(["WANT", "PIZZA"], "I want pizza.", "我想要披薩。")])
    fb = FakeBackend(bad, good)
    calls = []
    cands, log = L.make_candidates(WANT_PIZZA, fb, calls=calls)
    assert [c["en"] for c in cands] == ["I want pizza."] and len(log) == 2 and len(calls) == 2
    retry_msg = fb.seen[1][-1]["content"]
    assert retry_msg.startswith("Invalid:") and "copies" in retry_msg
    assert fb.seen[0][1]["content"] == L.format_lattice(WANT_PIZZA) and fb.seen[0][0]["content"] == L.SYSTEM_LATTICE
    cands, log = L.make_candidates(WANT_PIZZA, FakeBackend(bad, bad))
    assert cands == [] and len(log) == 2                                # 兩次都不合 → 空清單（退回逐詞確認）
    try:
        L.make_candidates(WANT_PIZZA, FakeBackend(OSError("down")))
        raise AssertionError("連不到要丟 OSError")
    except OSError:
        pass


def test_scoring():
    truth = ["WANT", "PIZZA"]
    assert L.covered(WANT_PIZZA, truth) and not L.covered(WANT_PIZZA, ["WANT", "DOCTOR"]) and not L.covered(WANT_PIZZA, ["WANT"])
    assert L.top1(WANT_PIZZA) == ["WANT", "CANDY"]
    cands = [dict(glosses=["WANT", "CANDY"]), dict(glosses=["PIZZA", "WANT"])]
    assert L.hit_rank(cands, truth) == 2 and L.hit_rank(cands[:1], truth) is None and L.same_words(["a", "B"], ["b", "A"])


def test_demo_flow_choose():
    st = FakeState()
    st.words = [dict(word="mother", rank=1, top1="mother")]
    st.lattice = [P(("LIKE", 0.5), ("WHO", 0.2), ("GO", 0.1)), P(("CANDY", 0.4), ("PIZZA", 0.35), ("APPLE", 0.1))]
    pos = L.positions_of(st)
    assert pos[0] == P(("MOTHER", 1.0)) and len(pos) == 3
    cands, _ = L.make_candidates(pos, FakeBackend(dict(candidates=[
        C(["MOTHER", "LIKE", "CANDY"], "My mother likes candy.", "我媽媽喜歡糖果。"),
        C(["MOTHER", "LIKE", "PIZZA"], "My mother likes pizza.", "我媽媽喜歡披薩。")])))
    L.offer(st, cands)
    assert st.candidates == [dict(en="My mother likes candy.", zh="我媽媽喜歡糖果。", words=["mother", "like", "candy"], ranks=[1, 1, 1]),
                             dict(en="My mother likes pizza.", zh="我媽媽喜歡披薩。", words=["mother", "like", "pizza"], ranks=[1, 1, 2])]
    assert st.pending is None and st.sentence is None
    assert L.choose(st, 2) is None and st.candidates                    # 只有 2 句，選第 3 句沒反應
    c = L.choose(st, 1)
    assert c["en"] == "My mother likes pizza." and st.sentence == c["en"] and st.zh == "我媽媽喜歡披薩。"
    assert st.words == [dict(word="mother", rank=1, top1="mother"), dict(word="like", rank=1, top1="like"),
                        dict(word="pizza", rank=2, top1="candy")]       # 改選的詞名次 2 → 畫面標橘色
    assert st.lattice == [] and st.candidates is None


def test_demo_flow_reject_to_word_by_word():
    st = FakeState()
    st.lattice = [P(("WANT", 0.4), ("WHAT", 0.3), ("PINK", 0.1)), P(("CANDY", 0.4), ("PIZZA", 0.35), ("APPLE", 0.1))]
    L.offer(st, [dict(glosses=["WANT", "CANDY"], en="I want candy.", zh_tw="我想要糖果。", slots=[0, 1], ranks=[1, 1])])
    assert L.reject(st)                                                  # 都不對 → 第 1 個位置等待確認
    assert st.pending == dict(names=["want", "what", "pink"], probs=[0.4, 0.3, 0.1]) and st.candidates is None and len(st.queue) == 1
    assert not L.next_pending(st)                                        # 還在等確認，不拿下一個
    st.confirm(0)
    assert L.next_pending(st) and st.pending["names"] == ["candy", "pizza", "apple"]
    st.confirm(1)
    assert not L.next_pending(st) and [w["word"] for w in st.words] == ["want", "pizza"]
    st2 = FakeState()
    assert not L.reject(st2)                                             # 沒東西可退


def test_backend_requests():
    b = Backend("ollama", model="qwen3.5:4b")
    url, head, body = b.request([dict(role="user", content="x")], L.SCHEMA)
    assert url == "http://127.0.0.1:11434/api/chat" and body["format"] == L.SCHEMA and body["think"] is False
    assert body["options"] == dict(temperature=0, seed=0, num_ctx=4096) and "Authorization" not in head
    o = Backend("openai", "https://api.groq.com/openai/v1/", "openai/gpt-oss-20b", extra=dict(reasoning_effort="low"), api_key_env="X_TEST_KEY")
    import os
    os.environ.pop("X_TEST_KEY", None); os.environ["GROQ_API_KEY"] = "k-test"
    url, head, body = o.request([], L.SCHEMA)
    assert url == "https://api.groq.com/openai/v1/chat/completions" and head["Authorization"] == "Bearer k-test"
    assert head["User-Agent"] == "aslcv-lattice/1.0"  # Python 預設的 User-Agent 會被 Groq 前面的 Cloudflare 擋（403, error 1010）
    assert body["response_format"]["type"] == "json_schema" and body["reasoning_effort"] == "low" and body["temperature"] == 0
    del os.environ["GROQ_API_KEY"]
    assert "Authorization" not in o.request([], L.SCHEMA)[1]
    try:
        Backend("openai")
        raise AssertionError("openai 沒給網址要報錯")
    except ValueError:
        pass


def _http400(url, err):
    import io
    return urllib.error.HTTPError(url, 400, "bad", {}, io.BytesIO(json.dumps(dict(error=err)).encode()))


def test_backend_json_validate_failed_is_bad_output_not_format_switch():
    """Groq：模型的 JSON 不合 schema 也回 400（json_validate_failed）。不能因此改用 json_object；失敗的輸出交給檢查。"""
    o = Backend("openai", "http://localhost:8080/v1", "m")
    o._post = lambda url, head, body: (_ for _ in ()).throw(_http400(url, dict(code="json_validate_failed", failed_generation='{"x": 1}')))
    text, stats = o.chat([], L.SCHEMA)
    assert text == '{"x": 1}' and stats["json_validate_failed"] and o._fmt == "json_schema"
    o._post = lambda url, head, body: (_ for _ in ()).throw(_http400(url, dict(code="other", message="model busy")))
    try:
        o.chat([], L.SCHEMA)
        raise AssertionError("其他 400 要往上丟")
    except urllib.error.HTTPError:
        assert o._fmt == "json_schema"


def test_backend_json_object_fallback():
    o = Backend("openai", "http://localhost:8080/v1", "m")
    sent = []

    def post(url, head, body):
        sent.append(body["response_format"]["type"])
        if body["response_format"]["type"] == "json_schema":
            raise _http400(url, dict(message="response_format json_schema is not supported"))
        return dict(choices=[dict(message=dict(content='{"candidates": []}'))], usage=dict(total_tokens=5))

    o._post = post
    text, stats = o.chat([], L.SCHEMA)
    assert text == '{"candidates": []}' and sent == ["json_schema", "json_object"] and stats["total_tokens"] == 5
    o.chat([], L.SCHEMA)
    assert sent[-1] == "json_object"                                     # 記住，不再試 json_schema
    ol = Backend("ollama")
    ol._post = lambda u, h, b: dict(message=dict(content="{}"), total_duration=1)
    assert ol.chat([], {})[0] == "{}"


def test_is_external():
    assert not is_external("http://localhost:11434") and not is_external("http://127.0.0.1:8080/v1")
    assert is_external("https://api.groq.com/openai/v1") and is_external("http://192.168.1.5:11434")


def test_prompt_examples_do_not_overlap_sets():
    """prompt 例句的詞不在 30 詞詞表裡，所以跟 dev 集、評估集、測試集都不可能重疊。"""
    import csv
    vocab = set()
    for f in ("docs/llm_dev_set.csv", "docs/llm_lattice_test_set.csv"):
        for r in csv.DictReader(open(ROOT / f, encoding="utf-8")):
            vocab |= set(r["sequence"].split())
    example = {"READ", "BOOK", "RED", "CAT", "SISTER", "SHOE", "SORRY", "COOK", "CLEAN", "COFFEE", "WHERE", "WHEN", "WHY"}
    assert not example & vocab
    assert all(w in L.SYSTEM_LATTICE for w in example)


def _wait(pf, pos, limit=2.0):
    import time
    t = time.monotonic()
    while pf.result(pos) is None:
        assert time.monotonic() - t < limit, f"背景造句沒有在時間內回來 busy={pf.busy is not None} done={list(pf.done.values())}"
        time.sleep(0.005)
    return pf.result(pos)


def test_prefetcher_one_at_a_time_and_latest_wins():
    """同時最多一個請求；跑的時候又要了 B、C → 跑完 A 只接著送最新的 C，B 不送。結果以 lattice 內容為鍵。"""
    import threading
    gate, calls = threading.Event(), []

    def make(pos, backend):
        calls.append(pos[0][0]["gloss"])
        if len(calls) == 1:
            gate.wait(2)
        return [dict(glosses=[pos[0][0]["gloss"]], en="x.", zh_tw="x。")], []

    A, B, C_ = [P(("WANT", 0.5))], [P(("WHAT", 0.5))], [P(("PIZZA", 0.5))]
    pf = L.Prefetcher([object()], make=make)
    assert pf.request(A) is True and pf.request(A) is False  # 同一個正在送 → 不重複
    assert pf.request(B) is False and pf.request(C_) is False and pf.result(A) is None
    gate.set()
    _wait(pf, A); _wait(pf, C_)
    assert calls == ["WANT", "PIZZA"] and pf.result(B) is None
    assert pf.request(A) is False and calls == ["WANT", "PIZZA"]  # 已經有結果 → 不再送
    assert pf.idle()


def test_prefetcher_backend_fallback_and_errors():
    """第一個後端連不到 → 換下一個；有回應但沒有合格候選 → 不換、回傳空的；程式錯誤 → 回傳空的，不會卡住。"""
    ok = [C(["WANT", "PIZZA"], "I want pizza.", "我想要披薩。")]
    pf = L.Prefetcher([FakeBackend(OSError("down")), FakeBackend(dict(candidates=ok))])
    assert pf.request(WANT_PIZZA)
    cands, label = _wait(pf, WANT_PIZZA)
    assert cands and cands[0]["en"] == "I want pizza." and "FakeBackend" in label
    bad = C(["WANT"], "I want.")  # 少了一個位置 → 不合格；重試也一樣
    second = FakeBackend(dict(candidates=ok))
    pf = L.Prefetcher([FakeBackend(dict(candidates=[bad]), dict(candidates=[bad])), second])
    assert pf.request(WANT_PIZZA)
    cands, label = _wait(pf, WANT_PIZZA)
    assert cands == [] and "no valid candidates" in label and second.outputs == [dict(candidates=ok)]  # 沒有換到第二個後端
    pf = L.Prefetcher([object()], make=lambda pos, b: 1 / 0)
    assert pf.request(WANT_PIZZA)
    cands, label = _wait(pf, WANT_PIZZA)
    assert cands == [] and label.startswith("error") and pf.idle()


def test_backend_warm_and_unload():
    """Ollama：warm 送 keep_alive（載入並保留），unload 送 keep_alive 0；雲端後端兩個都不送。"""
    sent = []
    b = Backend("ollama", model="qwen3.5:4b")
    b._post = lambda url, head, body: sent.append((url, body)) or {}
    assert b.warm() is True
    b.unload()
    assert sent == [("http://127.0.0.1:11434/api/generate", dict(model="qwen3.5:4b", keep_alive="30m")),
                    ("http://127.0.0.1:11434/api/generate", dict(model="qwen3.5:4b", keep_alive=0))]
    o = Backend("openai", "https://api.groq.com/openai/v1", "m")
    o._post = lambda *a: (_ for _ in ()).throw(AssertionError("雲端不該送"))
    assert o.warm() is False
    o.unload()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"OK {len(tests)} 組")
