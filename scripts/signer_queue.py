"""依比劃者分折交叉驗證的 GPU 佇列（STATUS.md「signer CV：事先登記」）。

- 一次一折，GPU 0 上連續 ≥ 5 分鐘沒有使用者的程序才開始；跑到一半出現使用者的程序就停掉那一折、之後重跑（不搶 GPU）；不碰 GPU 1
- 2026-12-22 09:00 還沒跑完的折標「未完成」並停止；最後用已完成的折跑 --summary
- 一律 nice -n 19、OMP 4 執行緒。狀態 outputs/signer_cv/queue_state.json、進度 progress.md、log logs/
  nohup setsid python scripts/signer_queue.py > /home/chuyi/cv_project/outputs/signer_cv/logs/queue.log 2>&1 &
"""
import datetime as dt
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/home/chuyi/cv_project/outputs/signer_cv")
LOG, STATE, PROG = OUT / "logs", OUT / "queue_state.json", OUT / "progress.md"
PY = "/home/chuyi/.conda/envs/aslcv/bin/python"
FREE_SECONDS = 300
DEADLINE = dt.datetime(2026, 12, 22, 9, 0)


def progress(msg):
    with open(PROG, "a") as f:
        f.write(f"- {dt.datetime.now():%F %T} {msg}\n")


def gpu0_pids():
    q = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    return {int(x) for x in q.stdout.split() if x.strip().isdigit()}


def group_pids(pgid):
    return {int(x) for x in subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True).stdout.split()}


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    save = lambda: STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1))  # noqa: E731
    progress(f"佇列啟動（pid {os.getpid()}）")
    free_since = None
    for k in range(5):
        n = f"fold{k}"
        if (OUT / f"cv/base_fold{k}.npz").exists():
            st[n] = dict(status="done"); save(); continue
        attempts = st.get(n, {}).get("attempts", 0)
        failures = 0  # 被讓出 GPU 不算失敗；真的出錯才算，同設定最多重跑一次
        while True:
            while True:  # 等 GPU 0 連續空 5 分鐘
                if dt.datetime.now() >= DEADLINE:
                    break
                if gpu0_pids():
                    free_since = None
                elif free_since is None:
                    free_since = time.time()
                if free_since and time.time() - free_since >= FREE_SECONDS:
                    break
                time.sleep(30)
            if dt.datetime.now() >= DEADLINE:
                st[n] = dict(status="未完成", attempts=attempts); progress(f"{n}：到 12/22 09:00 還沒跑完，標「未完成」"); save()
                break
            attempts += 1
            log = LOG / f"{n}_try{attempts}.log"
            env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0",
                       CUDA_DEVICE_ORDER="PCI_BUS_ID")
            p = subprocess.Popen(["nice", "-n", "19", PY, "scripts/signer_cv.py", "--fold", str(k)], cwd=ROOT, env=env,
                                 stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
            st[n] = dict(status="running", pid=p.pid, attempts=attempts, start=f"{dt.datetime.now():%F %T}", log=str(log)); save()
            progress(f"開始 {n}（第 {attempts} 次）")
            stopped = None
            while p.poll() is None:
                time.sleep(30)
                foreign = gpu0_pids() - group_pids(p.pid)
                if foreign or dt.datetime.now() >= DEADLINE:
                    os.killpg(p.pid, signal.SIGTERM); p.wait()
                    stopped = "deadline" if dt.datetime.now() >= DEADLINE else f"GPU 0 出現使用者的程序 {sorted(foreign)}"
                    break
            if stopped == "deadline":
                st[n] = dict(status="未完成", attempts=attempts); progress(f"{n}：12/22 09:00 到，停掉、標「未完成」"); save()
                break
            if stopped:
                free_since = None
                progress(f"{n}：{stopped}，停掉、等 GPU 空出來再重跑"); continue
            if p.returncode == 0:
                st[n] = dict(status="done", attempts=attempts, end=f"{dt.datetime.now():%F %T}"); progress(f"完成 {n}"); save()
                break
            failures += 1
            if failures >= 2:
                st[n] = dict(status="failed", attempts=attempts, rc=p.returncode); progress(f"{n} 失敗（rc {p.returncode}），跳過；log {log}"); save()
                break
            progress(f"{n} 失敗（rc {p.returncode}），同設定重跑一次")
        if dt.datetime.now() >= DEADLINE:
            for j in range(k + 1, 5):
                if not (OUT / f"cv/base_fold{j}.npz").exists():
                    st[f"fold{j}"] = dict(status="未完成"); progress(f"fold{j}：到 12/22 09:00 還沒開始，標「未完成」")
            save()
            break
    if any((OUT / f"cv/base_fold{k}.npz").exists() for k in range(5)):
        r = subprocess.run(["nice", "-n", "19", PY, "scripts/signer_cv.py", "--summary"], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                           stdout=open(LOG / "summary.log", "w"), stderr=subprocess.STDOUT)
        progress(f"彙整 --summary（rc {r.returncode}）")
    progress("佇列結束")


if __name__ == "__main__":
    main()
