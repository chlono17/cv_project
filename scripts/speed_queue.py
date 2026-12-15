"""速度稽核的交叉驗證佇列（使用者 2026-12-15 選 A）：GPU 0 上沒有使用者的程序、連續 ≥ 5 分鐘才開始一折；
跑到一半 GPU 0 出現使用者的程序（例如 vLLM）就停掉自己這一折、之後重跑（不搶 GPU）。不碰 GPU 1。
順序：基準 5 折 → 彙整（第 2、3(a) 節）→ 重算第 4 節（加上交叉驗證的 pizza 混淆詞）→ 只有 3(a) 判定「支持」時才做改進版（增強快取 + 5 折 + 比較）。
用 nohup setsid 執行；狀態 outputs/speed_audit/queue_state.json、進度 outputs/speed_audit/progress.md、log outputs/speed_audit/logs/。
  nohup setsid python scripts/speed_queue.py > /home/chuyi/cv_project/outputs/speed_audit/logs/queue.log 2>&1 &
"""
import datetime as dt
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/home/chuyi/cv_project/outputs/speed_audit")
LOG, STATE, PROG = OUT / "logs", OUT / "queue_state.json", OUT / "progress.md"
PY = "/home/chuyi/.conda/envs/aslcv/bin/python"
FREE_SECONDS = 300


def now():
    return dt.datetime.now().strftime("%F %T")


def progress(msg):
    with open(PROG, "a") as f:
        f.write(f"- {now()} {msg}\n")


def gpu0_pids():
    q = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    return {int(x) for x in q.stdout.split() if x.strip().isdigit()}


def descendants(pid):
    out = subprocess.run(["pgrep", "-g", str(os.getpgid(pid))], capture_output=True, text=True).stdout.split() if pid else []
    return {int(x) for x in out}


JOBS = ([dict(name=f"base_fold{k}", gpu=True, cmd=f"scripts/speed_cv.py --fold {k}") for k in range(5)]
        + [dict(name="summary", gpu=False, cmd="scripts/speed_cv.py --summary"),
           dict(name="shape_rerun", gpu=False, cmd="scripts/speed_audit.py --shape"),
           dict(name="prep_aug", gpu=False, cmd="scripts/speed_cv.py --prep-aug", only_if_supported=True)]
        + [dict(name=f"aug_fold{k}", gpu=True, cmd=f"scripts/speed_cv.py --fold {k} --variant aug", only_if_supported=True) for k in range(5)]
        + [dict(name="compare", gpu=False, cmd="scripts/speed_cv.py --compare", only_if_supported=True)])


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    progress(f"佇列啟動（pid {os.getpid()}）")
    free_since = None
    for job in JOBS:
        n = job["name"]
        if st.get(n, {}).get("status") in ("done", "skipped"):
            continue
        if job.get("only_if_supported"):
            v = json.loads((OUT / "speed_verdict.json").read_text()).get("verdict", "") if (OUT / "speed_verdict.json").exists() else ""
            if not v.startswith("支持"):
                st[n] = dict(status="skipped", note=f"3(a) 判定為「{v}」，依登記不做改進版")
                progress(f"跳過 {n}：3(a) 判定「{v}」"); STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1)); continue
        attempts = 0
        while True:
            if job["gpu"]:
                while True:  # 等 GPU 0 連續空 5 分鐘
                    if gpu0_pids():
                        free_since = None
                    elif free_since is None:
                        free_since = time.time()
                    if free_since and time.time() - free_since >= FREE_SECONDS:
                        break
                    time.sleep(30)
            attempts += 1
            log = LOG / f"{n}_try{attempts}.log"
            env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1",
                       CUDA_VISIBLE_DEVICES="0" if job["gpu"] else "", CUDA_DEVICE_ORDER="PCI_BUS_ID")
            p = subprocess.Popen(["nice", "-n", "19", PY, *job["cmd"].split()], cwd=ROOT, env=env, stdout=open(log, "w"),
                                 stderr=subprocess.STDOUT, start_new_session=True)
            st[n] = dict(status="running", pid=p.pid, start=now(), attempts=attempts, log=str(log))
            STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1))
            progress(f"開始 {n}（第 {attempts} 次）")
            preempted = False
            while p.poll() is None:
                time.sleep(30)
                if job["gpu"]:
                    foreign = gpu0_pids() - descendants(p.pid)
                    if foreign:
                        os.killpg(p.pid, signal.SIGTERM); p.wait(); preempted = True
                        progress(f"{n}：GPU 0 出現使用者的程序 {sorted(foreign)}，停掉這一折、等 GPU 空出來再重跑")
                        free_since = None
                        break
            if preempted:
                continue
            if p.returncode == 0:
                st[n].update(status="done", end=now()); progress(f"完成 {n}")
                break
            if attempts >= 2:
                st[n].update(status="failed", end=now(), rc=p.returncode); progress(f"{n} 兩次失敗（rc {p.returncode}），跳過；log {log}")
                break
            progress(f"{n} 失敗（rc {p.returncode}），同設定重跑一次")
        STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    progress("佇列結束")


if __name__ == "__main__":
    main()
