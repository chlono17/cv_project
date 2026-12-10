"""demo 語音輸出（--speak）：用 macOS 內建的 say 指令，在背景念出 LLM 造好的句子（先英文、再繁中）。

- 只念已經造好的句子；LLM 連不到時（畫面顯示 [LLM unavailable] ...）不念
- 不影響辨識與 LLM 的輸出：念的是 send() 已經決定好的 st.sentence 與 st.zh
- 在背景執行緒播放，不會卡住畫面；新句子送出時，先停掉還沒念完的舊句子
- 找不到 say（不是 macOS）時自動停用；指定的聲音沒裝時，改用系統預設聲音再念一次
"""
import shutil
import subprocess
import threading

EN_VOICE = "Samantha"  # macOS 內建的美式英文聲音
ZH_VOICE = "Meijia"    # macOS 內建的台灣中文聲音（美佳）


def plan(sentence, zh, en_voice=EN_VOICE, zh_voice=ZH_VOICE):
    """要念的內容：[(聲音, 文字), ...]。沒有可用的英文句子時回傳空清單。"""
    if not sentence or sentence.startswith("[LLM unavailable]"):
        return []
    out = [(en_voice, sentence)]
    if zh:
        out.append((zh_voice, zh))
    return out


def _run_say(voice, text, proc_box):
    """念一句；指定的聲音失敗（例如沒裝）時，用系統預設聲音再念一次。回傳 return code。"""
    for args in ([["-v", voice]] if voice else []) + [[]]:
        p = subprocess.Popen(["say", *args, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proc_box[0] = p
        rc = p.wait()
        if rc == 0 or rc < 0:  # 成功，或被 stop() 終止（負值 = 被訊號結束）
            return rc
    return rc


class Speaker:
    """runner 可以替換成假的函式（單元測試用）：runner(voice, text) 會依序被呼叫。"""

    def __init__(self, enabled=True, en_voice=EN_VOICE, zh_voice=ZH_VOICE, runner=None):
        self.en_voice, self.zh_voice = en_voice, zh_voice
        self.runner = runner
        self.enabled = bool(enabled) and (runner is not None or shutil.which("say") is not None)
        self._proc = [None]
        self._cancel = threading.Event()
        self._thread = None
        if enabled and not self.enabled:
            print("--speak：找不到 say 指令（不是 macOS？），不念出句子")

    def speak(self, sentence, zh):
        """在背景依序念出英文與繁中；回傳這次要念的清單（方便測試與記錄）。"""
        items = plan(sentence, zh, self.en_voice, self.zh_voice) if self.enabled else []
        if not items:
            return items
        self.stop()
        self._cancel = cancel = threading.Event()
        self._thread = threading.Thread(target=self._play, args=(items, cancel), daemon=True)
        self._thread.start()
        return items

    def _play(self, items, cancel):
        for voice, text in items:
            if cancel.is_set():
                return
            if self.runner is not None:
                self.runner(voice, text)
            else:
                _run_say(voice, text, self._proc)

    def stop(self):
        """停掉還在念的句子（新句子送出、或離開 demo 時）。"""
        self._cancel.set()
        p = self._proc[0]
        if p is not None and p.poll() is None:
            p.terminate()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
