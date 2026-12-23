"""手機錄製試辦版的伺服器：提供錄製網頁、接收手機上傳的關鍵點（不收影片），存到 data/crowd/pending/。

  python scripts/crowd_server.py                    # 只聽 127.0.0.1:8765（本機測試）
  python scripts/crowd_server.py --host 0.0.0.0     # 讓同網段的手機連（先經組員同意，見 STATUS.md 試辦版登記）

啟動時印出網址（含通行碼 t=...）；只有帶正確通行碼的上傳才會收。通行碼可用 --token 或環境變數 CROWD_TOKEN 指定。
只用 Python 內建套件。網頁在 web/crowd/，MediaPipe 模型檔從 models/mediapipe/ 提供（與伺服器抽關鍵點用同一份）。
"""
import argparse
import json
import os
import secrets
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.crowd import UploadError, parse_upload, save_upload  # noqa: E402
from aslcv.data import DEMO30  # noqa: E402

MAX_BODY = 5 * 1024 * 1024
WEB = ROOT / "web/crowd"
STATIC = {  # 只提供這幾個檔案
    "/": (WEB / "index.html", "text/html; charset=utf-8"),
    "/app.js": (WEB / "app.js", "text/javascript; charset=utf-8"),
    "/models/hand_landmarker.task": (ROOT / "models/mediapipe/hand_landmarker.task", "application/octet-stream"),
    "/models/pose_landmarker_full.task": (ROOT / "models/mediapipe/pose_landmarker_full.task", "application/octet-stream"),
}


def make_handler(token, data_root, words, extra=(), extra_root=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "crowd/0"

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            q = parse_qs(urlparse(self.path).query)
            got = self.headers.get("X-Crowd-Token") or (q.get("t") or [""])[0]
            return secrets.compare_digest(got, token)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/words":
                if not self._authorized():
                    return self._send(HTTPStatus.FORBIDDEN, {"error": "通行碼錯誤"})
                return self._send(HTTPStatus.OK, {"words": list(words) + list(extra)})
            if path in STATIC:
                f, ctype = STATIC[path]
                if f.exists():
                    return self._send(HTTPStatus.OK, f.read_bytes(), ctype)
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/upload":
                return self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            if not self._authorized():
                return self._send(HTTPStatus.FORBIDDEN, {"error": "通行碼錯誤"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if not 0 < n <= MAX_BODY:
                return self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "資料大小不合理"})
            try:
                obj = json.loads(self.rfile.read(n).decode("utf-8"))
                kp, meta = parse_upload(obj, list(words) + list(extra))
            except (UploadError, ValueError) as e:
                return self._send(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            # 彩蛋詞（不在 30 詞表）另外存，不進訓練池 data/crowd/
            cid = save_upload(extra_root if meta["word"] in extra else data_root, kp, meta)
            self.log_message("saved %s", cid)
            self._send(HTTPStatus.OK, {"id": cid, "frames": meta["frames"], "hand_rate": meta["hand_rate"]})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("CROWD_TOKEN"))
    ap.add_argument("--data", default=str(ROOT / "data/crowd"))
    ap.add_argument("--extra-words", default="",
                    help="臨時多加的詞（逗號分隔，例如彩蛋用）；這些詞存到 --extra-data，不進訓練池")
    ap.add_argument("--extra-data", default=str(ROOT / "data/crowd_extra"))
    a = ap.parse_args()
    extra = [w.strip().lower() for w in a.extra_words.split(",") if w.strip()]
    extra = [w for w in extra if w not in DEMO30]
    token = a.token or secrets.token_urlsafe(9)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(token, a.data, list(DEMO30), extra, a.extra_data))
    shown = a.host if a.host not in ("0.0.0.0", "") else "<伺服器 IP>"
    print(f"錄製網頁：http://{shown}:{a.port}/?t={token}")
    print(f"資料存到 {a.data}/pending/；Ctrl+C 結束")
    if extra:
        print(f"彩蛋詞 {', '.join(extra)} 存到 {a.extra_data}/pending/（不進訓練池）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    srv.server_close()


if __name__ == "__main__":
    main()
