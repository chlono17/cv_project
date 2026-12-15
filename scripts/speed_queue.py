"""速度稽核的交叉驗證佇列（混合 CPU／GPU；使用者 2026-12-15 說 vLLM 約 15:00 結束，請我評估並監測）。

- Transformer 5 折：立刻在 CPU 跑，每個工作 1 個執行緒（CPU 上 Transformer 相對快，每折約 2.6 小時）
- GRU 5 折：等 GPU 0 上沒有使用者的程序、連續 ≥ 5 分鐘才上 GPU，一次一折；跑到一半使用者程序出現就停掉、之後重跑（不搶 GPU）。
  到 GRU_CPU_FALLBACK（16:00）GPU 還沒空過，就改在 CPU 跑（每個 1 個執行緒）
- 同一折兩個模型都好了就合併；5 折都合併後：彙整（第 2、3(a) 節）→ 重算第 4 節 → 只有 3(a)「支持」時才做改進版（第 5 節）
- CPU 執行緒合計不超過 12（核心數的四分之一）；一律 nice -n 19；不碰 GPU 1
用 nohup setsid 執行；狀態 outputs/speed_audit/queue_state.json、進度 progress.md、log logs/；重開會接著做。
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
FREE_SECONDS, CPU_CAP = 300, 12
GRU_CPU_FALLBACK = dt.datetime(2026, 12, 15, 16, 0)


def now():
    return dt.datetime.now()


def progress(msg):
    with open(PROG, "a") as f:
        f.write(f"- {now():%F %T} {msg}\n")


def gpu0_pids():
    q = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    return {int(x) for x in q.stdout.split() if x.strip().isdigit()}


def group_pids(pgid):
    return {int(x) for x in subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True).stdout.split()}


def verdict():
    f = OUT / "speed_verdict.json"
    return json.loads(f.read_text()).get("verdict", "") if f.exists() else ""


JOBS = (
    [dict(name=f"tf_fold{k}", res="cpu", threads=1, cmd=f"scripts/speed_cv.py --fold {k} --net transformer --threads 1") for k in range(5)]
    + [dict(name=f"gru_fold{k}", res="gpu_or_cpu", threads=1, cmd=f"scripts/speed_cv.py --fold {k} --net gru --threads 1") for k in range(5)]
    + [dict(name=f"combine{k}", res="cpu", threads=1, cmd=f"scripts/speed_cv.py --combine {k}", deps=[f"tf_fold{k}", f"gru_fold{k}"]) for k in range(5)]
    + [dict(name="summary", res="cpu", threads=1, cmd="scripts/speed_cv.py --summary", deps=[f"combine{k}" for k in range(5)]),
       dict(name="shape_rerun", res="cpu", threads=1, cmd="scripts/speed_audit.py --shape", deps=["summary"]),
       dict(name="prep_aug", res="cpu", threads=12, cmd="scripts/speed_cv.py --prep-aug", deps=["summary"], gated=True)]
    + [dict(name=f"aug_fold{k}", res="gpu", threads=1, cmd=f"scripts/speed_cv.py --fold {k} --variant aug", deps=["prep_aug"], gated=True)
       for k in range(5)]
    + [dict(name="compare", res="cpu", threads=1, cmd="scripts/speed_cv.py --compare", deps=[f"aug_fold{k}" for k in range(5)], gated=True)])


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    for v in st.values():  # 重開時，上次還在跑的工作當作沒跑完
        if v.get("status") == "running":
            v["status"] = "pending"
    progress(f"混合佇列啟動（pid {os.getpid()}）")
    procs, free_since, gpu_ever_free = {}, None, False
    jobs = {j["name"]: j for j in JOBS}

    def status(n):
        return st.get(n, {}).get("status", "pending")

    def save():
        STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1))

    while True:
        mine = set().union(*[group_pids(p.pid) for p in procs.values()]) if procs else set()
        foreign = gpu0_pids() - mine
        if foreign:
            free_since = None
        elif free_since is None:
            free_since = time.time()
        gpu_ok = free_since is not None and time.time() - free_since >= FREE_SECONDS
        gpu_ever_free |= gpu_ok
        # 收尾／搶占
        for n, p in list(procs.items()):
            js = st[n]
            if js.get("device") == "gpu" and foreign:
                os.killpg(p.pid, signal.SIGTERM); p.wait(); procs.pop(n)
                js["status"] = "pending"; progress(f"{n}：GPU 0 出現使用者的程序 {sorted(foreign)}，停掉、等 GPU 空出來再重跑"); continue
            rc = p.poll()
            if rc is None:
                continue
            procs.pop(n)
            js["end"] = f"{now():%F %T}"
            if rc == 0:
                js["status"] = "done"; progress(f"完成 {n}（{js['device']}，{js['start']} → {js['end']}）")
            elif js.get("attempts", 0) < 2:
                js["status"] = "pending"; progress(f"{n} 失敗（rc {rc}），同設定重跑一次；log {js['log']}")
            else:
                js["status"] = "failed"; progress(f"{n} 兩次失敗（rc {rc}），跳過；log {js['log']}")
        save()
        # 開新工作
        cpu_used = sum(jobs[n]["threads"] for n, js in st.items() if js.get("status") == "running" and js.get("device") == "cpu")
        gpu_busy = any(js.get("status") == "running" and js.get("device") == "gpu" for js in st.values())
        for j in JOBS:
            n = j["name"]
            if status(n) != "pending":
                continue
            if any(status(d) in ("failed", "skipped") for d in j.get("deps", [])):
                st[n] = dict(status="skipped", note="前置工作沒有完成"); progress(f"跳過 {n}：前置工作沒有完成"); continue
            if any(status(d) != "done" for d in j.get("deps", [])):
                continue
            if j.get("gated") and not verdict().startswith("支持"):
                if verdict():
                    st[n] = dict(status="skipped", note=f"3(a) 判定「{verdict()}」，依登記不做改進版"); progress(f"跳過 {n}：3(a) 判定「{verdict()}」")
                continue
            dev = None
            if j["res"] in ("gpu", "gpu_or_cpu") and gpu_ok and not gpu_busy:
                dev = "gpu"
            elif j["res"] == "cpu" or (j["res"] == "gpu_or_cpu" and not gpu_ever_free and now() >= GRU_CPU_FALLBACK):
                if cpu_used + j["threads"] <= CPU_CAP:
                    dev = "cpu"
            if dev is None:
                continue
            js = st.setdefault(n, {})
            js["attempts"] = js.get("attempts", 0) + 1
            log = LOG / f"{n}_try{js['attempts']}.log"
            env = dict(os.environ, OMP_NUM_THREADS=str(j["threads"]), MKL_NUM_THREADS=str(j["threads"]), PYTHONUNBUFFERED="1",
                       CUDA_VISIBLE_DEVICES="0" if dev == "gpu" else "", CUDA_DEVICE_ORDER="PCI_BUS_ID")
            procs[n] = subprocess.Popen(["nice", "-n", "19", PY, *j["cmd"].split()], cwd=ROOT, env=env, stdout=open(log, "w"),
                                        stderr=subprocess.STDOUT, start_new_session=True)
            js.update(status="running", device=dev, pid=procs[n].pid, start=f"{now():%F %T}", log=str(log))
            progress(f"開始 {n}（{dev}，第 {js['attempts']} 次）")
            if dev == "gpu":
                gpu_busy = True
            else:
                cpu_used += j["threads"]
        save()
        if all(status(j["name"]) in ("done", "failed", "skipped") for j in JOBS):
            progress("佇列結束"); break
        time.sleep(30)


if __name__ == "__main__":
    main()
