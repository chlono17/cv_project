"""關鍵點層級的資料增強，作用在原始 keypoints dict（preprocess 之前），只用於訓練。"""
import numpy as np

# MediaPipe Pose 33 點的左右對應
POSE_MIRROR = np.arange(33)
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
             (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    POSE_MIRROR[a], POSE_MIRROR[b] = b, a


def augment(kp, rng, p_mirror=0.5, rot_deg=10, scale=(0.9, 1.1), shear=0.1,
            crop=0.1, keep_frames=(0.8, 1.0), noise=0.004, p_drop=0.1):
    hands = kp["hands"].copy()
    pose = kp["pose"].copy()
    score = kp["hand_score"].copy()
    w, h = (float(v) for v in kp["size"])
    T = len(hands)

    # 左右鏡像：讓左撇子與右撇子比劃者互相補足；手的 slot 與 Pose 左右點一起交換
    if rng.random() < p_mirror:
        hands[..., 0] = 1 - hands[..., 0]
        pose[..., 0] = 1 - pose[..., 0]
        hands, score = hands[:, ::-1].copy(), score[:, ::-1].copy()
        pose = pose[:, POSE_MIRROR]

    # 在像素比例座標下做旋轉、縮放、錯切（以畫面中心為原點）
    th = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[1, rng.uniform(-shear, shear)], [0, 1]])
    A = A * rng.uniform(*scale)
    ar = np.array([w / h, 1.0])
    for arr in (hands, pose):
        xy = arr[..., :2] * ar - ar / 2
        arr[..., :2] = ((xy @ A.T) + ar / 2) / ar
        arr[..., :2] += rng.normal(0, noise, arr[..., :2].shape)

    # 時間：頭尾隨機裁掉一小段，再隨機抽掉部分幀（模擬速度與幀率差異）
    a = rng.integers(0, max(1, int(T * crop)) + 1)
    b = T - rng.integers(0, max(1, int(T * crop)) + 1)
    idx = np.arange(a, max(b, a + 2))
    keep = rng.random(len(idx)) < rng.uniform(*keep_frames)
    idx = idx[keep] if keep.sum() >= 2 else idx
    hands, pose, score = hands[idx], pose[idx], score[idx]

    # 模擬漏抓：隨機讓部分幀的某隻手消失
    drop = rng.random(hands.shape[:2]) < p_drop
    hands[drop] = np.nan
    score[drop] = 0
    return dict(hands=hands, pose=pose, hand_score=score, fps=kp["fps"], size=kp["size"])
