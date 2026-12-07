# -*- coding: utf-8 -*-
"""Run the jobs in jobs_all.txt on several GPUs (Windows or Linux), skipping finished ones.

    python run_jobs.py --gpus 0,1,2,3                 # all jobs, one at a time per GPU
    python run_jobs.py --gpus 0,1 --per_gpu 2         # two jobs share each GPU
    python run_jobs.py --gpus 0 --shard 0/2           # this machine takes jobs 0,2,4,...
    python run_jobs.py --gpus 0,1,2 --shard 1/2       # the other machine takes jobs 1,3,5,...
    python run_jobs.py --list                         # show every job and its state
    python run_jobs.py --gpus 0 --retrain             # also retrain no_weights / broken / conflict runs (never complete ones)

A job's state is integrity.run_status, the same test grpo.py applies before training:
  complete              skipped
  absent / partial      trained (an interrupted run restarts; grpo.py sets the old files aside)
  no_weights            final json but no .pt: unzip rl_ffgs_policies.zip, or --retrain to train it again
  broken / conflict     .pt invalid or not the one recorded, or saved with other settings than the job line asks for:
                        reported and not run unless --retrain (grpo.py --overwrite: the old files are set aside)
Every flag of a job line must be a grpo.py option (checked before anything runs).  Logs: runs/train_<name>.log.
A job counts as done only when grpo.py exits with 0 and the run is then complete; otherwise it is listed at the end
and run_jobs.py exits with 1.
Several machines can share the work through --shard; afterwards copy runs/*.json and runs/*.pt into one folder
and run eval130.py and summarize130.py.
"""
import argparse, os, subprocess, sys, time
from integrity import NEED_OVERWRITE, RUNS, STATES, requested_args, run_name, run_status

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNABLE = tuple(s for s in STATES if s not in NEED_OVERWRITE)          # what grpo.py trains without --overwrite
NEEDS_OVERWRITE = tuple(s for s in NEED_OVERWRITE if s != "complete")    # complete runs are skipped


def jobs(path):
    out = []
    for raw in open(path, encoding="utf-8"):
        ln = raw.strip()
        if ln and not ln.startswith("#"):
            out.append(ln.split())
    return out


def job_info(tokens):
    """(name, requested settings) of a job line; an unknown flag stops run_jobs before anything runs"""
    try:
        want = requested_args(tokens)
    except SystemExit:
        raise SystemExit("bad job line: %s" % " ".join(tokens)) from None
    return run_name(want), want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=os.path.join(HERE, "jobs_all.txt"))
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--per_gpu", type=int, default=1)
    ap.add_argument("--shard", default="0/1", help="k/N or k1,k2,../N: take jobs whose index %% N is in the list")
    ap.add_argument("--range", default=None, help="a-b: only job indices a..b (see --list)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--script", default="grpo.py", help="training script run for every job")
    ap.add_argument("--retrain", action="store_true", help="also run no_weights / broken / conflict jobs, with "
                                                           "--overwrite (grpo.py sets the old files aside)")
    a = ap.parse_args()
    ks, N = a.shard.split("/"); N = int(N); K = {int(x) for x in ks.split(",")}   # e.g. "1,2,3/4"
    J = [(i, j) + job_info(j) for i, j in enumerate(jobs(a.jobs))]
    if a.list:
        for i, j, n, want in J:
            st, why = run_status(n, want)
            print("%3d %-10s shard%d  %-36s %s%s" % (i, st, i % N, n, " ".join(j), ("  [%s]" % why) if why else ""))
        return
    lo, hi = (map(int, a.range.split("-")) if a.range else (0, 10 ** 9))
    todo, blocked = [], []
    for i, j, n, want in J:
        if not (i % N in K and lo <= i <= hi):
            continue
        st, why = run_status(n, want)
        if st in RUNNABLE:
            todo.append((i, j, n, want))
        elif st in NEEDS_OVERWRITE:
            if a.retrain:
                todo.append((i, j + ["--overwrite"], n, want))
            else:
                blocked.append("%s (%s: %s)" % (n, st, why))
    print("shard %s: %d jobs to run, %d need --retrain" % (a.shard, len(todo), len(blocked)), flush=True)
    os.makedirs(RUNS, exist_ok=True)
    slots = [g for g in a.gpus.split(",") for _ in range(a.per_gpu)]
    running = {}                                       # slot index -> (Popen, name, settings, t0, log file)
    failed = []
    env0 = dict(os.environ, PYTHONUTF8="1")
    if os.path.isdir(os.path.join(HERE, "torch_home")):     # optional local cache for the LPIPS-VGG weights; otherwise torch downloads them once to its default cache
        env0["TORCH_HOME"] = os.path.join(HERE, "torch_home")
    while todo or running:
        for s in range(len(slots)):
            if s not in running and todo:
                i, j, n, want = todo.pop(0)
                env = dict(env0, CUDA_VISIBLE_DEVICES=slots[s])
                log = open(os.path.join(RUNS, "train_%s.log" % n), "w")
                pr = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, a.script)] + j, cwd=HERE, env=env,
                                      stdout=log, stderr=subprocess.STDOUT)
                running[s] = (pr, n, want, time.time(), log)
                print("[%s] start  gpu %s  %s" % (time.strftime("%H:%M:%S"), slots[s], n), flush=True)
        for s, (pr, n, want, t0, log) in list(running.items()):
            if pr.poll() is not None:
                st, why = run_status(n, want)
                ok = pr.returncode == 0 and st == "complete"
                print("[%s] %s  %s  (%.0f min)" % (time.strftime("%H:%M:%S"), "done" if ok else "FAILED rc=%d %s %s" % (
                    pr.returncode, st, why), n, (time.time() - t0) / 60), flush=True)
                log.close(); del running[s]
                if not ok:
                    failed.append(n)
        if todo or running:
            time.sleep(10)
    if blocked:
        print("NOT RUN (%d), need --retrain or the policy zip:\n  %s" % (len(blocked), "\n  ".join(blocked)), flush=True)
    if failed:
        print("FAILED (%d): %s  -- see runs/train_<name>.log" % (len(failed), " ".join(failed)), flush=True)
    if failed or blocked:
        sys.exit(1)
    print("all jobs of this shard finished", flush=True)


if __name__ == "__main__":
    main()
