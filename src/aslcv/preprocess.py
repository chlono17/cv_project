"""關鍵點序列前處理（訓練與 demo 共用）。

流程：裁掉頭尾休息幀 → 座標轉成像素比例 → 以肩中心/肩寬正規化 → 補值 → 依時間重取樣成固定長度。
輸入為 keypoints.Extractor.process_video() 的輸出（或讀回的 .npz）。
"""
from dataclasses import dataclass

import numpy as np

# 上半身 Pose 點組合
POSE_SETS = {
    "upper9": [0, 2, 5, 11, 12, 13, 14, 15, 16],  # 鼻、左右眼、左右肩、左右肘、左右腕
    "arms6": [11, 12, 13, 14, 15, 16],            # 只有肩、肘、腕（不含臉）
}
POSE_IDX = POSE_SETS["upper9"]
L_SH, R_SH = 11, 12
WRIST, MIDDLE_MCP = 0, 9


@dataclass(frozen=True)
class PrepConfig:
    length: int = 32          # 重取樣後的幀數
    use_pose: bool = True     # False = 特徵 A（Hands only）；True = 特徵 B（Hands + Pose）
    normalize: bool = True    # 肩中心/肩寬正規化開關
    trim: bool = True         # 依手的出現區段裁掉休息幀
    trim_margin: int = 2      # 裁切時前後各多留幾幀
    pose_set: str = "upper9"  # use_pose=True 時用哪組 Pose 點（見 POSE_SETS）
    hand_local: bool = False  # 另加手形特徵：以手腕為原點、手掌長度為單位的 21 點座標
    # 3D 訊號（用 MediaPipe normalized landmarks 的 z；world landmarks 目前沒有存）
    hand_angles: bool = False  # (a) 手形：每隻手 15 個手指關節角度 + 掌心法向量（3 維）
    angles_2d: bool = False    # (a) 的對照組：同樣的角度但 z 設為 0，用來分辨進步來自 3D 還是來自角度表示
    wrist_depth: bool = False  # (b) 整隻手前後移動：Pose 手腕 z − 肩膀中點 z（除以肩寬）
    palm_width: bool = False   # 掌寬：食指 MCP 到小指 MCP 的 2D 距離（÷ 肩寬），手掌轉向時會變窄；手指彎曲不影響


# 每根手指由手腕往指尖的關節鏈；角度取在中間三個關節
FINGER_CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
L_WR, R_WR = 15, 16


def _hand_angles(h3):
    """h3: (T, 21, 3) → (T, 18)：15 個關節角度（0~1，= 角度 / π）+ 掌心法向量。沒有手（全 0）時輸出 0。"""
    out = []
    for ch in FINGER_CHAINS:
        for j in range(1, 4):
            u = h3[:, ch[j - 1]] - h3[:, ch[j]]
            v = h3[:, ch[j + 1]] - h3[:, ch[j]]
            nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
            cos = np.einsum("td,td->t", u, v) / np.maximum(nu * nv, 1e-8)
            ang = np.arccos(np.clip(cos, -1, 1)) / np.pi
            out.append(np.where((nu > 1e-6) & (nv > 1e-6), ang, 0))
    n = np.cross(h3[:, 5] - h3[:, 0], h3[:, 17] - h3[:, 0])
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(nn > 1e-8, n / np.maximum(nn, 1e-8), 0)
    return np.concatenate([np.stack(out, 1), n], 1).astype(np.float32)


def _interp_missing(x, valid):
    """x: (T, ...)，valid: (T,)。內部缺口線性插值，頭尾沿用最近值；完全沒有有效幀回傳 0。"""
    if not valid.any():
        return np.zeros_like(x)
    t = np.arange(len(x))
    flat = x.reshape(len(x), -1)
    out = np.empty_like(flat)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(t, t[valid], flat[valid, j])
    return out.reshape(x.shape)


def _resample(x, length):
    """依時間把 (T, ...) 線性重取樣成 (length, ...)。"""
    T = len(x)
    if T == 1:
        return np.repeat(x, length, 0)
    src = np.linspace(0, T - 1, length)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo).reshape(-1, *([1] * (x.ndim - 1)))
    return x[lo] * (1 - w) + x[hi] * w


def preprocess(kp, cfg=PrepConfig()):
    """回傳 (length, D) float32 特徵。

    每幀特徵依序為：兩隻手 21 點 (x, y)、2 個手部出現旗標、[手形 2×21 點 (x, y)]、[Pose 點 (x, y)]。
    """
    hands = kp["hands"][..., :2].astype(np.float32)          # (T, 2, 21, 2)
    pose = kp["pose"][:, :, :2].astype(np.float32)           # (T, 33, 2)
    hands_z = kp["hands"][..., 2].astype(np.float32)          # (T, 2, 21)，相對手腕的深度
    pose_z = kp["pose"][:, :, 2].astype(np.float32)           # (T, 33)
    w, h = (float(v) for v in kp["size"])
    present = ~np.isnan(hands[:, :, 0, 0])                   # (T, 2)

    if cfg.trim and present.any():
        idx = np.flatnonzero(present.any(1))
        a, b = max(idx[0] - cfg.trim_margin, 0), min(idx[-1] + cfg.trim_margin + 1, len(hands))
        hands, pose, present = hands[a:b], pose[a:b], present[a:b]
        hands_z, pose_z = hands_z[a:b], pose_z[a:b]

    # MediaPipe 的 x、y 分別除以寬、高；乘回去才有一致的長寬比
    scale_xy = np.array([w / h, 1.0], np.float32)
    hands = hands * scale_xy
    pose = pose * scale_xy
    # MediaPipe 的 z 與 x 大致同尺度（以畫面寬為單位），一起換成以畫面高為單位
    hands_z = hands_z * scale_xy[0]
    pose_z = pose_z * scale_xy[0]
    width = 1.0

    if cfg.normalize:
        sh = pose[:, [L_SH, R_SH]]                            # (T, 2, 2)
        ok = ~np.isnan(sh).any((1, 2))
        if ok.any():
            # 用整段影片的中位數，避免肩膀抖動造成逐幀雜訊
            center = np.median(sh[ok].mean(1), 0)
            width = np.median(np.linalg.norm(sh[ok, 0] - sh[ok, 1], axis=-1))
            width = width if width > 1e-3 else 1.0
        else:
            center, width = np.array([scale_xy[0] / 2, 0.5], np.float32), 1.0
        hands = (hands - center) / width
        pose = (pose - center) / width

    for s in range(2):
        hands[:, s] = _interp_missing(hands[:, s], present[:, s])
    pidx = POSE_SETS[cfg.pose_set]
    pose_valid = ~np.isnan(pose[:, pidx]).any((1, 2))
    pose_sel = _interp_missing(pose[:, pidx], pose_valid)

    extra = []
    if cfg.hand_angles:
        for s in range(2):  # 角度對平移、等比縮放不變，用補值後的 3D 座標計算
            hz = _interp_missing(hands_z[:, s], present[:, s])
            h3 = np.concatenate([hands[:, s], (np.zeros_like(hz) if cfg.angles_2d else hz)[..., None]], -1)
            extra.append(_hand_angles(h3))
    if cfg.palm_width:  # hands 已補值、已除以肩寬
        extra.append(np.linalg.norm(hands[:, :, 5] - hands[:, :, 17], axis=-1).astype(np.float32))
    if cfg.wrist_depth:
        zz = pose_z[:, [L_WR, R_WR, L_SH, R_SH]]
        ok = ~np.isnan(zz).any(1)
        zz = _interp_missing(zz, ok)
        extra.append(((zz[:, :2] - zz[:, 2:].mean(1, keepdims=True)) / width).astype(np.float32))

    parts = [hands.reshape(len(hands), -1), present.astype(np.float32)]
    if cfg.hand_local:
        rel = hands - hands[:, :, WRIST:WRIST + 1]
        size = np.linalg.norm(rel[:, :, MIDDLE_MCP], axis=-1)[..., None, None]
        local = np.where(size > 1e-4, rel / np.maximum(size, 1e-4), 0)
        parts.append(np.clip(local, -4, 4).reshape(len(hands), -1))  # 偵測錯誤的極小手會爆值
    if cfg.use_pose:
        parts.append(pose_sel.reshape(len(pose_sel), -1))
    feat = np.concatenate(parts + extra, 1)
    return _resample(feat, cfg.length).astype(np.float32)


def feature_dim(cfg=PrepConfig()):
    return (2 * 21 * 2 + 2 + (2 * 21 * 2 if cfg.hand_local else 0)
            + (len(POSE_SETS[cfg.pose_set]) * 2 if cfg.use_pose else 0)
            + (2 * 18 if cfg.hand_angles else 0) + (2 if cfg.wrist_depth else 0) + (2 if cfg.palm_width else 0))


# 3D 消融用的特徵組合（都以目前最好的 2D 設定為底：雙手 + 手形，不含身體點）
FEATURE_SETS = {
    "2d":  PrepConfig(use_pose=False, hand_local=True),
    "a":   PrepConfig(use_pose=False, hand_local=True, hand_angles=True),
    "a2d": PrepConfig(use_pose=False, hand_local=True, hand_angles=True, angles_2d=True),
    "b":   PrepConfig(use_pose=False, hand_local=True, wrist_depth=True),
    "ab":  PrepConfig(use_pose=False, hand_local=True, hand_angles=True, wrist_depth=True),
    "p":    PrepConfig(use_pose=False, hand_local=True, palm_width=True),
    "a2dp": PrepConfig(use_pose=False, hand_local=True, hand_angles=True, angles_2d=True, palm_width=True),
    "a2db": PrepConfig(use_pose=False, hand_local=True, hand_angles=True, angles_2d=True, wrist_depth=True),
}
