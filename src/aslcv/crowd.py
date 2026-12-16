"""手機錄製試辦版（crowd）共用：上傳資料的檢查與存檔、審核紀錄。

手機網頁在瀏覽器裡用 MediaPipe 抽關鍵點，只上傳座標（不上傳影片）。存檔格式與 keypoints.Extractor 相同
（hands、hand_score、pose、fps、size），preprocess 可以直接讀。
資料放在 data/crowd/（不進 git）：pending/ → 審核後移到 approved/ 或 rejected/，審核紀錄 review_log.csv。
"""
import csv
import json
import re
import secrets
import time
from pathlib import Path

import numpy as np

CODE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
MIN_FRAMES, MAX_FRAMES = 10, 600
MIN_HAND_RATE = 0.2  # 與 webcam_record.py 的品質檢查相同：偵測到手的幀不到 20% 不收
STATES = ("pending", "approved", "rejected")


class UploadError(ValueError):
    pass


def _array(obj, key, shape_tail):
    """JSON 的巢狀 list（null 代表沒偵測到）轉成 float32 陣列並檢查形狀。"""
    try:
        a = np.array(obj[key], dtype=np.float32)  # None → nan
    except (KeyError, TypeError, ValueError) as e:
        raise UploadError(f"{key} 格式錯誤") from e
    if a.ndim != 1 + len(shape_tail) or a.shape[1:] != shape_tail:
        raise UploadError(f"{key} 形狀應為 (T, {', '.join(map(str, shape_tail))})，收到 {a.shape}")
    if np.isinf(a).any():
        raise UploadError(f"{key} 含無限大")
    return a


def parse_upload(obj, words):
    """檢查一筆上傳，回傳 (kp dict, meta dict)。不合格時丟 UploadError（訊息給使用者看）。"""
    if not isinstance(obj, dict):
        raise UploadError("資料格式錯誤")
    if obj.get("consent") is not True:
        raise UploadError("需要先勾選同意")
    code = str(obj.get("contributor", ""))
    if not CODE_RE.match(code):
        raise UploadError("代號只能用英數字、底線、減號，最多 32 字")
    word = str(obj.get("word", ""))
    if word not in words:
        raise UploadError(f"不在詞表裡的詞：{word}")
    hands = _array(obj, "hands", (2, 21, 3))
    score = _array(obj, "hand_score", (2,))
    pose = _array(obj, "pose", (33, 4))
    T = len(hands)
    if not (len(score) == len(pose) == T):
        raise UploadError("各陣列幀數不一致")
    if not MIN_FRAMES <= T <= MAX_FRAMES:
        raise UploadError(f"幀數 {T} 不在 {MIN_FRAMES}~{MAX_FRAMES} 之間")
    try:
        fps = float(obj["fps"])
        size = np.array(obj["size"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as e:
        raise UploadError("fps 或 size 格式錯誤") from e
    if not 1 <= fps <= 120 or size.shape != (2,) or (size <= 0).any():
        raise UploadError("fps 或 size 數值不合理")
    hand_rate = float((~np.isnan(hands[:, :, 0, 0])).any(1).mean())
    if hand_rate < MIN_HAND_RATE:
        raise UploadError(f"只有 {hand_rate:.0%} 的幀偵測到手，請讓雙手留在畫面內重錄")
    kp = dict(hands=hands, hand_score=score, pose=pose, fps=np.float32(fps), size=size)
    meta = dict(contributor=code, word=word, frames=T, fps=fps, width=float(size[0]), height=float(size[1]),
                hand_rate=round(hand_rate, 3), client=str(obj.get("client", ""))[:200],
                mediapipe_js=str(obj.get("mediapipe_js", ""))[:40])
    return kp, meta


def save_upload(root, kp, meta):
    """存到 root/pending/<id>.npz 與 <id>.json，回傳 id。"""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    cid = f"{stamp}_{meta['word']}_{meta['contributor']}_{secrets.token_hex(3)}"
    d = Path(root) / "pending"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{cid}.npz", **kp)
    (d / f"{cid}.json").write_text(json.dumps(dict(meta, id=cid, received=time.strftime("%Y-%m-%d %H:%M:%S")),
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    return cid


def list_clips(root, state="pending"):
    d = Path(root) / state
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.exists() else []


def find_clip(root, cid):
    for s in STATES:
        if (Path(root) / s / f"{cid}.json").exists():
            return s
    return None


def review(root, cid, decision, reviewer, reason=""):
    """把 pending 的片段移到 approved/ 或 rejected/，並記到 review_log.csv。"""
    if decision not in ("approved", "rejected"):
        raise ValueError(decision)
    if decision == "rejected" and not reason:
        raise ValueError("退回需要寫原因")
    state = find_clip(root, cid)
    if state != "pending":
        raise ValueError(f"{cid} 不在 pending（目前：{state}）")
    root = Path(root)
    (root / decision).mkdir(parents=True, exist_ok=True)
    for ext in (".npz", ".json"):
        (root / "pending" / f"{cid}{ext}").rename(root / decision / f"{cid}{ext}")
    log = root / "review_log.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "id", "decision", "reviewer", "reason"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), cid, decision, reviewer, reason])


def load_approved(root, words):
    """讀已核准、詞在 words 裡的片段：回傳 [(kp dict, meta dict)]。"""
    out = []
    for m in list_clips(root, "approved"):
        if m["word"] in words:
            out.append((dict(np.load(Path(root) / "approved" / f"{m['id']}.npz")), m))
    return out
