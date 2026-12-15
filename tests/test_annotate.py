"""標註工具的單元測試：python tests/test_annotate.py（不開視窗、不需要 MediaPipe 或模型）"""
import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import annotate_hands as ah  # noqa: E402


def test_pack_is_blind_and_keeps_key_on_server():
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "annotate", Path(t) / "annotation"
        (src / "frames").mkdir(parents=True)
        rows = [dict(video_id=str(100 + i), frame=i, category=c, image=f"{c}_{100 + i}_{i:04d}.png")
                for i, c in enumerate(["dropped", "fast", "blur", "normal"] * 3)]
        for r in rows:
            (src / "frames" / r["image"]).write_bytes(r["image"].encode())
        with open(src / "frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        ah.pack(src, dst, seed=0)
        blind = list(csv.DictReader(open(dst / "frames_blind.csv")))
        assert len(blind) == 12 and set(blind[0]) == {"order", "image"}  # 不含分類
        assert not (dst / "key.csv").exists() and (src / "key.csv").exists()
        assert all(not any(c in p.name for c in ["dropped", "fast", "blur", "normal"]) for p in (dst / "images").iterdir())
        key = {r["image"]: r for r in csv.DictReader(open(src / "key.csv"))}
        for b in blind:  # 對照表能還原原圖
            assert (dst / "images" / b["image"]).read_bytes() == key[b["image"]]["original"].encode()
        assert [key[b["image"]]["category"] for b in blind] != [r["category"] for r in rows]  # 順序有打亂


def test_save_and_resume():
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "annotations.csv"
        done = {"a001.png": [dict(image="a001.png", status="hands", hand=0, wrist_x=1, wrist_y=2, mcp_x=3, mcp_y=4),
                             dict(image="a001.png", status="hands", hand=1, wrist_x=5, wrist_y=6, mcp_x=7, mcp_y=8)],
                "a002.png": [dict(image="a002.png", status="no_hand", hand="")]}
        ah.save_all(f, done)
        back = ah.load_done(f)
        assert set(back) == {"a001.png", "a002.png"} and len(back["a001.png"]) == 2
        assert back["a002.png"][0]["status"] == "no_hand"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok {name}")
