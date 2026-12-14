"""夜間佇列（2026-12-15）：依使用者同意的 prompt §3、§7、§10 自己判斷何時開哪個工作；session 中斷也會照規則跑完。
用 nohup setsid 執行；狀態存 outputs/overnight_1215/queue_state.json，重開會接著做；log 在 outputs/overnight_1215/logs/。
規則：
- 輕量模式：使用者的 agents.py（或 grid5_test.sh）還在跑 → 不開任何 CPU 重工作或訓練；要連續 5 分鐘不在才算結束
- GPU 可用：GPU 0 上沒有使用者（非本佇列）的程序，連續 ≥ 5 分鐘；兩個 GPU 工作同時跑時，開第二個前 GPU 0 要有 ≥ 4 GB 空記憶體
- 05:30 前 GPU 從沒可用過 → GPU 工作全部「未執行」；08:30 後不開新工作；預計結束超過 08:30 不開；09:00 結束
- 失敗：OOM → batch 減半重試一次，再 OOM → 等另一條 GPU 線空了單獨跑；其他失敗（含 NaN）→ 同設定重跑一次，再失敗就跳過
"""
import datetime as dt
import json
import os
import re
import subprocess
import time
from pathlib import Path

W = Path("/home/chuyi/overnight_1215_worktrees")
A, B = W / "vocab", W / "yolo"
O = Path("/home/chuyi/cv_project/outputs/overnight_1215")
LOG, STATE, PROG = O / "logs", O / "queue_state.json", O / "progress.md"
PY, PYY = "/home/chuyi/.conda/envs/aslcv/bin/python", "/home/chuyi/.conda/envs/aslcv-yolo/bin/python"
YCFG = "/home/chuyi/cv_project/models/yolo/config"
VS = Path("/home/chuyi/cv_project/outputs/vocab_scale")
BEST_N = "/home/chuyi/cv_project/models/yolo/runs/pose/n640/weights/best.pt"
BEST_S = "/home/chuyi/cv_project/models/yolo/runs/pose/s640/weights/best.pt"
OFFICIAL_N = "/home/chuyi/cv_project/models/yolo/weights/yolo26n-pose.pt"
NTRAIN = {100: 744, 300: 1877, 1000: 4955, 2000: 8243}
TODAY = dt.date(2026, 12, 15)
T = lambda h, m: dt.datetime.combine(TODAY, dt.time(h, m))
NO_NEW, END, GPU_GIVEUP = T(8, 30), T(9, 0), T(5, 30)


def a_job(rung, seed, pt, prio):
    args = f"scripts/vocab_scale.py --rung {rung} --seed {seed}" + (" --pretrain" if pt else "")
    return dict(name=f"A_{rung}_{'pt' if pt else 'nopt'}_s{seed}", lane="A", prio=prio, cwd=str(A), cmd=f"{PY} {args}",
                rung=rung, pt=pt, needs=["A_prep", "A_timing"], batch_arg=32, after=f"{PY} scripts/vocab_scale.py --summary")


JOBS = [
    # CPU 線（輕量模式結束後）
    dict(name="A_prep", lane="CPU", prio=1, cwd=str(A), cmd=f"{PY} scripts/vocab_scale.py --prep --workers 12", est=900),
    dict(name="B_mp_video", lane="CPU2", prio=2, cwd=str(B), cmd=f"{PY} scripts/yolo_mediapipe.py --video --workers 4", est=900),
    dict(name="B_mp_blur", lane="CPU2", prio=2, cwd=str(B), cmd=f"{PY} scripts/yolo_mediapipe.py --blur", needs=["B_mp_video"], est=900),
    dict(name="B_annot", lane="CPU2", prio=2, cwd=str(B), cmd=f"{PY} scripts/yolo_mediapipe.py --annot", needs=["B_mp_video"], est=900),
    # B 線 GPU
    dict(name="B_bench0", lane="B", prio=0, cwd=str(B), gpu_idle=True, est=600, yolo=True,
         cmd=f"{PYY} scripts/yolo_speed.py --backend yolo --weights {OFFICIAL_N} --device 0 && "
             f"{PYY} scripts/yolo_speed.py --backend yolo --weights {OFFICIAL_N} --device cpu && {PY} scripts/yolo_speed.py --backend mediapipe"),
    dict(name="B_train_n", lane="B", prio=2, cwd=str(B), yolo=True, latest_start=T(6, 35), est=0,
         cmd=f"{PYY} scripts/yolo_train.py --model yolo26n-pose.pt --name n640", batch_arg=16),
    dict(name="B_infer_n", lane="B", prio=3, cwd=str(B), yolo=True, needs=["B_train_n", "B_mp_blur"], est=1200,
         cmd=f"{PYY} scripts/yolo_infer.py --weights {BEST_N} --tag n640 --videos --blur"),
    dict(name="B_metrics_n", lane="B", prio=3, cwd=str(B), needs=["B_infer_n", "B_mp_video"], est=300, cpu_only=True,
         cmd=f"{PY} scripts/yolo_metrics.py --tag n640"),
    dict(name="B_train_s", lane="B", prio=8, cwd=str(B), yolo=True, latest_start=T(6, 20), est=0, needs=["B_metrics_n"],
         cmd=f"{PYY} scripts/yolo_train.py --model yolo26s-pose.pt --name s640", batch_arg=16),
    dict(name="B_infer_s", lane="B", prio=8, cwd=str(B), yolo=True, needs=["B_train_s"], est=1200,
         cmd=f"{PYY} scripts/yolo_infer.py --weights {BEST_S} --tag s640 --videos --blur"),
    dict(name="B_metrics_s", lane="B", prio=8, cwd=str(B), needs=["B_infer_s"], est=300, cpu_only=True,
         cmd=f"{PY} scripts/yolo_metrics.py --tag s640"),
    dict(name="B_bench_final", lane="B", prio=9, cwd=str(B), gpu_idle=True, needs=["B_train_n"], est=600, yolo=True, final=True,
         cmd=f"{PYY} scripts/yolo_speed.py --backend yolo --weights {BEST_N} --device 0 && "
             f"{PYY} scripts/yolo_speed.py --backend yolo --weights {BEST_N} --device cpu && {PY} scripts/yolo_speed.py --backend mediapipe"),
    # A 線 GPU
    dict(name="A_timing", lane="A", prio=1, cwd=str(A), cmd=f"{PY} scripts/vocab_scale.py --timing", needs=["A_prep"], est=300),
    a_job(100, 0, False, 2), a_job(300, 0, False, 2), a_job(1000, 0, False, 4), a_job(2000, 0, False, 5), a_job(100, 0, True, 6),
    *[a_job(r, s, pt, 7) for r, pt in [(100, False), (300, False), (100, True)] for s in (1, 2)],
    *[a_job(r, s, False, 9) for r in (1000, 2000) for s in (1, 2)],
    # GPU 一直不能用時的 CPU 估計
    dict(name="A_timing_cpu", lane="CPU", prio=9, cwd=str(A), cmd=f"{PY} scripts/vocab_scale.py --timing --cpu",
         needs=["A_prep"], est=600, only_if_gpu_never=True),
]


def now():
    return dt.datetime.now()


def progress(msg):
    with open(PROG, "a") as f:
        f.write(f"- {now():%F %T} [佇列] {msg}\n")


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"jobs": {}, "gpu_ever_ok": False, "free_since": None, "light_off_since": None}


def save_state(s):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1, ensure_ascii=False))
    os.replace(tmp, STATE)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def light_mode():
    r = subprocess.run(["pgrep", "-u", "chuyi", "-f", r"^(\S*/)?python3? agents\.py|^(\S*/)?bash grid5_test\.sh"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def ancestors(pid):
    out = []
    for _ in range(20):
        try:
            ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        except Exception:
            break
        out.append(ppid)
        if ppid <= 1:
            break
        pid = ppid
    return out


def gpu0():
    q = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    pids = [int(x) for x in q.stdout.split() if x.strip().isdigit()]
    m = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return pids, int(m.stdout.strip() or 0)


def est_seconds(job, st):
    if "rung" in job:
        tm = VS / "timing.csv"
        per = 30.0
        if tm.exists():
            rows = [l.split(",") for l in tm.read_text().splitlines()[1:]]
            gpu = [float(r[3]) for r in rows if r[0] == "cuda"]
            per = sum(gpu[-2:]) if len(gpu) >= 2 else per
        ep = 100 if job["pt"] else 150
        return per * ep * NTRAIN[job["rung"]] / 744 * 1.6 + 120
    return job.get("est", 600)


def start(job, st, batch=None):
    js = st["jobs"].setdefault(job["name"], {"attempts": 0})
    cmd = job["cmd"]
    if batch is not None:
        cmd += f" --batch {batch}"
    if job.get("after"):
        cmd = f"{cmd} && ({job['after']} || true)"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONUNBUFFERED="1")
    if job.get("yolo"):
        env["YOLO_CONFIG_DIR"] = YCFG
    if job["lane"].startswith("CPU") or job.get("cpu_only"):
        env["CUDA_VISIBLE_DEVICES"] = ""
        pre = "nice -n 19 ionice -c3"
    else:
        pre = "nice -n 10"
    js["attempts"] += 1
    log = LOG / f"{job['name']}_try{js['attempts']}.log"
    full = f"cd {job['cwd']} && {pre} bash -c {json.dumps(cmd)}"
    p = subprocess.Popen(["bash", "-c", full], stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True, env=env)
    js.update(status="running", pid=p.pid, start=f"{now():%F %T}", log=str(log), batch=batch, cmd=full)
    progress(f"開始 {job['name']}（第 {js['attempts']} 次；預估 {est_seconds(job, st) / 60:.0f} 分）log {log.name}")
    save_state(st)
    return p


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    st = load_state()
    progress("佇列啟動（pid %d）" % os.getpid())
    procs = {}
    jobs = {j["name"]: j for j in JOBS}
    while now() < END:
        t = now()
        light = light_mode()
        if light:
            st["light_off_since"] = None
        elif st["light_off_since"] is None:
            st["light_off_since"] = f"{t:%F %T}"
        light_ok = st["light_off_since"] is not None and (t - dt.datetime.fromisoformat(st["light_off_since"])).total_seconds() >= 300
        pids, free_mb = gpu0()
        mine = {js["pid"] for js in st["jobs"].values() if js.get("status") == "running"}
        foreign = [p for p in pids if p not in mine and not (set(ancestors(p)) & mine)]
        if foreign:
            st["free_since"] = None
        elif st["free_since"] is None:
            st["free_since"] = f"{t:%F %T}"
        gpu_ok = st["free_since"] is not None and (t - dt.datetime.fromisoformat(st["free_since"])).total_seconds() >= 300
        if gpu_ok and not st["gpu_ever_ok"]:
            st["gpu_ever_ok"] = True
            progress(f"GPU 0 可用（使用者程序消失於 {st['free_since']}，連續 ≥5 分鐘）")
        gpu_dead = not st["gpu_ever_ok"] and t >= GPU_GIVEUP

        # 收尾已結束的工作
        for name, js in st["jobs"].items():
            if js.get("status") != "running":
                continue
            p = procs.get(name)
            rc = p.poll() if p else (None if alive(js["pid"]) else -999)
            if rc is None:
                continue
            js["end"], js["rc"] = f"{t:%F %T}", rc
            txt = Path(js["log"]).read_text(errors="ignore")[-20000:] if Path(js["log"]).exists() else ""
            job = jobs[name]
            if rc == 0:
                js["status"] = "done"
                progress(f"完成 {name}（{js['start']} → {js['end']}）")
            elif rc == 3 and "SKIP" in txt:
                js["status"] = "skipped"; js["note"] = "距截止不到 15 分鐘"
                progress(f"跳過 {name}：距截止不到 15 分鐘")
            elif re.search(r"out of memory|OutOfMemoryError", txt, re.I) and js.get("batch_tries", 0) < 2 and job.get("batch_arg"):
                js["batch_tries"] = js.get("batch_tries", 0) + 1
                js["status"] = "retry_oom"
                js["next_batch"] = (js.get("batch") or job["batch_arg"]) // (2 if js["batch_tries"] == 1 else 1)
                js["solo"] = js["batch_tries"] == 2
                progress(f"{name} GPU 記憶體不足 → batch {js['next_batch']} 重試" + ("（單獨跑）" if js["solo"] else ""))
            elif js["attempts"] < 2:
                js["status"] = "retry"
                progress(f"{name} 失敗（rc {rc}）→ 同設定重跑一次")
            else:
                js["status"] = "failed"
                progress(f"{name} 第二次失敗（rc {rc}），跳過；log {js['log']}")
            procs.pop(name, None)
            save_state(st)

        running = [n for n, js in st["jobs"].items() if js.get("status") == "running"]
        lanes_busy = {jobs[n]["lane"] for n in running}
        gpu_running = [n for n in running if jobs[n]["lane"] in ("A", "B") and not jobs[n].get("cpu_only")]

        def status(n):
            return st["jobs"].get(n, {}).get("status", "pending")

        for job in sorted(JOBS, key=lambda j: j["prio"]):
            n = job["name"]
            s = status(n)
            if s not in ("pending", "retry", "retry_oom"):
                continue
            if job["lane"] in lanes_busy:
                continue
            if any(status(d) in ("failed", "skipped", "not_run") for d in job.get("needs", [])):
                st["jobs"].setdefault(n, {"attempts": 0}).update(status="not_run", note="前置工作沒有完成")
                progress(f"未執行 {n}：前置工作沒有完成"); continue
            if any(status(d) != "done" for d in job.get("needs", [])):
                continue
            is_gpu = job["lane"] in ("A", "B") and not job.get("cpu_only")
            if job.get("only_if_gpu_never") and not gpu_dead:
                continue
            if is_gpu and gpu_dead:
                st["jobs"].setdefault(n, {"attempts": 0}).update(status="not_run", note="05:30 前 GPU 0 一直被佔用")
                progress(f"未執行 {n}：05:30 前 GPU 0 一直不能用"); continue
            if t >= NO_NEW and not job.get("final"):
                st["jobs"].setdefault(n, {"attempts": 0}).update(status="not_run", note="08:30 後不開新工作")
                progress(f"未執行 {n}：08:30 後不開新工作"); continue
            if job.get("final") and t >= T(8, 45):
                st["jobs"].setdefault(n, {"attempts": 0}).update(status="not_run", note="08:45 前 GPU 0 沒有完全空閒")
                progress(f"未執行 {n}：08:45 前 GPU 0 沒有完全空閒"); continue
            if not light_ok:
                continue
            if job.get("latest_start") and t >= job["latest_start"]:
                st["jobs"].setdefault(n, {"attempts": 0}).update(status="not_run", note="來不及在 07:00 前訓練")
                progress(f"未執行 {n}：來不及在 07:00 前完成訓練"); continue
            if not job.get("final") and job.get("est") != 0 and t + dt.timedelta(seconds=est_seconds(job, st)) > NO_NEW:
                st["jobs"].setdefault(n, {"attempts": 0}).update(status="not_run", note="預計結束超過 08:30")
                progress(f"未執行 {n}：預計結束超過 08:30"); continue
            if is_gpu:
                if not gpu_ok:
                    continue
                if job.get("gpu_idle"):
                    if pids or running and any(not jobs[r]["lane"].startswith("CPU") for r in running):
                        continue
                elif status("B_bench0") in ("pending", "running", "retry"):
                    continue  # 第一次完全空閒先量速度
                js = st["jobs"].get(n, {})
                if js.get("solo") and gpu_running:
                    continue
                if gpu_running and (free_mb < 4096 or any(st["jobs"][r].get("solo") for r in gpu_running)):
                    continue
            batch = st["jobs"].get(n, {}).get("next_batch") if s == "retry_oom" else st["jobs"].get(n, {}).get("batch")
            procs[n] = start(job, st, batch)
            lanes_busy.add(job["lane"])
            if is_gpu:
                gpu_running.append(n)
                time.sleep(20)  # 讓 GPU 記憶體用量反映出來
                pids, free_mb = gpu0()
        save_state(st)
        pending = [j["name"] for j in JOBS if status(j["name"]) in ("pending", "retry", "retry_oom", "running")]
        if not pending:
            progress("全部工作都已結束或跳過，佇列結束")
            break
        time.sleep(60)
    else:
        progress("09:00 到，佇列結束（還在跑的工作不會被中止）")
    save_state(st)


if __name__ == "__main__":
    main()
