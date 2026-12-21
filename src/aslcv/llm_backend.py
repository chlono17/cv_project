"""LLM 後端抽象：同一套程式切換 Ollama（本機或 ssh 通道）與 OpenAI 相容 API（llama.cpp server、vLLM、Groq）。

  --llm-backend ollama --llm-url http://127.0.0.1:11434 --llm-model qwen3.5:4b          # 預設；筆電本機，或 ssh -L 11434:localhost:11434 at 接實驗室
  --llm-backend openai --llm-url http://localhost:8080/v1 --llm-model qwen3.5-4b          # llama.cpp server / vLLM
  --llm-backend openai --llm-url https://api.groq.com/openai/v1 --llm-model openai/gpt-oss-20b --llm-extra '{"reasoning_effort": "low"}'

API key 只從環境變數讀（預設 LLM_API_KEY；網址含 groq 時也讀 GROQ_API_KEY），不寫進程式、命令列或 git。
取樣設定固定 temperature 0、seed 0（與判過分的 demo 設定相同）；thinking 預設關。
關掉 thinking 的寫法各家不同，OpenAI 相容 API 用 --llm-extra 傳（登記見 STATUS.md「LLM 從前三名造句」）：
  llama.cpp / vLLM 的 Qwen：{"chat_template_kwargs": {"enable_thinking": false}}；Groq 的 Qwen：{"reasoning_effort": "none"}；
  gpt-oss 關不掉，用 {"reasoning_effort": "low"}。

資料規則：outputs/ 產生的資料（例如交叉驗證的前三名）不可送到外部 API。is_external() 判斷網址是不是本機，
呼叫端（scripts/lattice_eval.py）用它擋下「外部網址 + 不是 docs/ 裡人工寫的資料」。
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
DEFAULT_URL = {"ollama": "http://127.0.0.1:11434", "openai": None}  # 不用 localhost：Windows 會先試 IPv6 ::1，Ollama 只聽 127.0.0.1，每次多約 2 秒


def is_external(url):
    """網址不是本機 → True（ssh -L 通道接到 localhost 的算本機：資料只經過自己的 ssh 連線到伺服器）。"""
    return (urllib.parse.urlparse(url).hostname or "") not in LOCAL_HOSTS


class Backend:
    def __init__(self, kind="ollama", url=None, model="qwen3.5:4b", think=False, num_ctx=4096, timeout=60,
                 api_key_env="LLM_API_KEY", extra=None):
        if kind not in DEFAULT_URL:
            raise ValueError(f"未知的後端 {kind}（ollama / openai）")
        self.kind, self.model, self.think, self.num_ctx, self.timeout = kind, model, think, num_ctx, timeout
        self.url = (url or DEFAULT_URL[kind] or "").rstrip("/")
        if not self.url:
            raise ValueError("openai 後端要給 --llm-url（例如 http://localhost:8080/v1）")
        self.api_key_env, self.extra = api_key_env, dict(extra or {})
        self._fmt = "json_schema"  # OpenAI 相容 API 不支援 json_schema 時退回 json_object（記住，不再試）

    def __repr__(self):
        return f"{self.kind}:{self.model}@{self.url}" + (f" think={self.think}" if self.think else "")

    def api_key(self):
        key = os.environ.get(self.api_key_env)
        if not key and "groq" in self.url:
            key = os.environ.get("GROQ_API_KEY")
        return key

    def request(self, messages, schema):
        """回傳 (網址, 標頭, body)；拆出來方便單元測試檢查送出去的內容。"""
        if self.kind == "ollama":
            body = dict(model=self.model, stream=False, format=schema, think=self.think, messages=messages,
                        options=dict(temperature=0, seed=0, num_ctx=self.num_ctx))
            return f"{self.url}/api/chat", {"Content-Type": "application/json"}, body
        fmt = (dict(type="json_schema", json_schema=dict(name="output", schema=schema)) if self._fmt == "json_schema"
               else dict(type="json_object"))
        body = dict(model=self.model, messages=messages, temperature=0, seed=0, response_format=fmt, **self.extra)
        head = {"Content-Type": "application/json", "User-Agent": "aslcv-lattice/1.0"}  # Groq 前面的 Cloudflare 會擋 Python 預設的 User-Agent（403, error 1010）
        key = self.api_key()
        if key:
            head["Authorization"] = f"Bearer {key}"
        return f"{self.url}/chat/completions", head, body

    def _post(self, url, head, body):
        req = urllib.request.Request(url, json.dumps(body).encode(), head)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def chat(self, messages, schema):
        """回傳 (模型輸出的文字, 計時與用量)。連不到、逾時會丟 OSError（urllib 的錯誤都是 OSError 的子類別）。"""
        t0 = time.perf_counter()
        url, head, body = self.request(messages, schema)
        try:
            out = self._post(url, head, body)
        except urllib.error.HTTPError as e:
            if self.kind != "openai" or e.code != 400:
                raise
            try:
                err = json.loads(e.read() or b"{}").get("error", {})
            except ValueError:
                err = {}
            if err.get("code") == "json_validate_failed":
                # 模型產生的 JSON 不合 schema（Groq 回 400）：把它失敗的輸出交給呼叫端的檢查，當成一次不合格的回答
                return str(err.get("failed_generation") or ""), dict(seconds=time.perf_counter() - t0, json_validate_failed=True)
            msg = str(err.get("message", "")).lower()
            if self._fmt == "json_schema" and ("response_format" in msg or "json_schema" in msg):
                self._fmt = "json_object"  # 這個伺服器或模型不支援 json_schema（只在錯誤訊息這樣說時才換，並記住）
                url, head, body = self.request(messages, schema)
                out = self._post(url, head, body)
            else:
                raise
        stats = dict(seconds=time.perf_counter() - t0)
        if self.kind == "ollama":
            stats.update({k: out.get(k) for k in ("total_duration", "load_duration", "eval_count", "prompt_eval_count")})
            return out["message"]["content"], stats
        stats.update(out.get("usage") or {})
        return out["choices"][0]["message"]["content"], stats


    def ps(self):
        """Ollama：載入中的模型有多少在 GPU（size_vram / size）。其他後端回傳 None。"""
        if self.kind != "ollama":
            return None
        try:
            req = urllib.request.Request(f"{self.url}/api/ps")
            with urllib.request.urlopen(req, timeout=10) as r:
                ms = json.loads(r.read()).get("models", [])
        except OSError:
            return None
        m = next((m for m in ms if m.get("name", "").split(":latest")[0] == self.model.split(":latest")[0]), None)
        return None if not m else dict(size_gb=round(m["size"] / 2**30, 2), gpu_ratio=round(m.get("size_vram", 0) / max(m["size"], 1), 3))

    def warm(self, keep="30m"):
        """Ollama：先把模型載進記憶體並保留 keep 這麼久（demo 開始時在背景呼叫，第一次造句才不會多等載入）。
        回傳 True = 有送出。其他後端（雲端）不做事。用完要 unload()。"""
        if self.kind != "ollama":
            return False
        try:
            self._post(f"{self.url}/api/generate", {"Content-Type": "application/json"}, dict(model=self.model, keep_alive=keep))
            return True
        except OSError:
            return False

    def unload(self):
        """Ollama：卸載模型（keep_alive 0），用完 GPU 要還（共用伺服器的規則）。其他後端不做事。"""
        if self.kind == "ollama":
            try:
                self._post(f"{self.url}/api/generate", {"Content-Type": "application/json"}, dict(model=self.model, keep_alive=0))
            except OSError:
                pass


def add_args(ap, default_model="qwen3.5:4b", model=True):
    """model=False：呼叫端已經有 --llm-model（demo.py）。"""
    ap.add_argument("--llm-backend", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--llm-url", help="預設 ollama = http://127.0.0.1:11434；openai 必填（例如 http://127.0.0.1:8080/v1）")
    if model:
        ap.add_argument("--llm-model", default=default_model)
    ap.add_argument("--llm-extra", default="{}", help="OpenAI 相容 API 額外參數（JSON），例如關 thinking")
    ap.add_argument("--llm-timeout", type=float, default=60)
    ap.add_argument("--llm-think", default="off", help="Ollama 的 think：off（預設）；gpt-oss 關不掉，用 low")


def from_args(a, **kw):
    think = False if getattr(a, "llm_think", "off") == "off" else a.llm_think
    return Backend(a.llm_backend, a.llm_url, a.llm_model, think=think, extra=json.loads(a.llm_extra), timeout=a.llm_timeout, **kw)
