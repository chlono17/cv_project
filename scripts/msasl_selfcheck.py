"""v2-MSASL 的筆電自我檢查（STATUS.md「v2-MSASL demo 切換：事先登記」的條件 2）。不開攝影機、不開視窗、不需要網路。

  python scripts/msasl_selfcheck.py
檢查：v2-MSASL 兩個模型檔的 sha256、v1 兩個模型檔仍是凍結點、用 demo.py 的載入程式載入、跑一段固定假輸入並和伺服器的結果比對。
全部通過才印「自我檢查通過」並回傳 0；結果另存 outputs/v2msasl_demo_switch/laptop_selfcheck.txt。
"""
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def compare(names, probs, expected, tol):
    """前三名的詞與順序相同、機率差都在 tol 內。"""
    return [str(n) for n in names[:3]] == [n for n, _ in expected] and all(abs(float(p) - q) <= tol for p, (_, q) in zip(probs, expected))


def run_checks():
    lines, ok = [], True

    def item(name, fn):
        nonlocal ok
        try:
            lines.append(f"[OK]   {name}：{fn()}")
        except (Exception, SystemExit) as e:  # noqa: BLE001  一次列出所有問題（demo 的檢查用 sys.exit）
            ok = False
            lines.append(f"[FAIL] {name}：{e}")
    import demo
    from aslcv import msasl
    state = {}

    def load():
        state["m"] = demo.load_msasl_set()
        return f"{' + '.join(state['m'])}，{len(next(iter(state['m'].values()))[4])} 詞"

    def fake():
        t0 = time.perf_counter()
        names, probs = demo.predict(state["m"], msasl.fake_kp())
        got = "、".join(f"{n} {p:.4f}" for n, p in zip(names[:3], probs[:3]))
        if not compare(names, probs, msasl.EXPECTED, msasl.TOL):
            raise ValueError(f"得到 {got}；伺服器是 {msasl.EXPECTED}")
        return f"{got}，與伺服器相符（{(time.perf_counter() - t0) * 1000:.0f} ms）"
    item("v2-MSASL 模型 sha256", lambda: msasl.check_msasl() or "2 個檔案相符")
    item("v2-MSASL 載入", load)
    item("假輸入", fake)
    item("v1 凍結模型（沒有被動到）", lambda: demo.load_models() and "sha256 與凍結點相符、載得起來")
    lines.append(("自我檢查通過" if ok else "自我檢查失敗：demo 留 v1") + f"（{time.strftime('%F %T')}，{platform.system()} {platform.machine()}）")
    return ok, lines


if __name__ == "__main__":
    good, out = run_checks()
    print("\n".join(out))
    d = ROOT / "outputs/v2msasl_demo_switch"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{'laptop' if platform.system() == 'Darwin' else 'server'}_selfcheck.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    sys.exit(0 if good else 1)
