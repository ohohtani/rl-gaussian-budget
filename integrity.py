# -*- coding: utf-8 -*-
"""Result integrity, shared by training (grpo.py), the job runner (run_jobs.py), the evaluations (eval130.py,
eval_budget.py, eval_dtu.py) and the tables (summarize*.py).  Light: needs torch only to read checkpoints.

1. Run state.  One definition of "finished" for grpo.py, run_jobs.py and the evaluations (run_status):
     absent      no runs/<name>.json and no .pt
     partial     the json has not reached its final step (or only the .pt exists): an interrupted run, restart it
     complete    final step, the .pt loads as a policy state_dict (keys, shapes, finite) and, for runs saved since
                 the checkpoint hash was recorded, its SHA-256 and step match the json
     no_weights  final json but no .pt (the weights live in rl_ffgs_policies.zip; unzip it into the repository)
     broken      final json but the .pt does not load / is not a policy / does not match the recorded hash or step;
                 or the json itself does not parse (never an interrupted write: jsons are written whole and renamed)
     conflict    the json was trained with other settings than the ones requested under the same name
   "legacy": runs saved before the hash was recorded are complete when the .pt is a valid policy.  That the .pt is the
   final step's is not visible in their files (they were saved .pt first, then the json); the tables establish it,
   for every run, with final_step_provenance: the evaluated .pt must reproduce the json's final in-training
   evaluation on the 40 scenes that evaluation used (bit for bit for the official caches, which were computed on the
   machine that trained; within PROV_TOL for a re-evaluation elsewhere).  Only these 40 scenes and the policy rows
   are covered: the other 90 scenes, the other budgets, DTU and the rule rows rest on the cache manifests alone.
2. Evaluation caches.  runs/<eval>_manifest.json holds the SHA-256 of every policy whose results are in the cache.
   Only the policy weights are tracked: after a change to the evaluation code, the MVSplat checkpoint or the data,
   evaluate into a new --out (eval130.py --out ...; summarize130.py --res ...) instead of reusing the cache.
   check_cache drops (in memory) the results of a policy whose weights changed; commit_cache then writes the results
   BEFORE the manifest, so an interruption can never leave old results under a new hash.  An evaluation holds an
   exclusive lock on its output file (one writer per cache).
3. Tables.  verify_manifest (read-only) and require_complete check that a table is computed from every registered seed
   on exactly the registered evaluation set (runs/eval_ids.json, written by make_eval_ids.py from the data).
"""
import contextlib, hashlib, json, math, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")

# grpo.py's command-line defaults (test_integrity.py checks that they are equal to grpo.build_parser()'s)
DEFAULTS = dict(mode="lgrpo", local=False, ppo_epochs=4, ppo_clip=0.2, ema=0.95, m=0.75, steps=2000, G=8, lr=3e-4,
                seed=0, eval_every=250, n_eval=40, win=9, lpips_w=0.0, kappa=2.0, scene_reward="psnr", tag="")
# options added to grpo.py after some runs were trained; those runs' json lacks the key and the script that trained them
# behaved as the default.  A missing key is read as that default ONLY (a) where the option has no effect in the run's
# mode (grpo.check_args refuses it there or the mode never reads it), or (b) for the runs listed in LEGACY_PREDATES,
# which were trained before the option existed (checked over every run in jobs_all.txt).  Anywhere else a missing key is
# a conflict, so a json that silently lacks, e.g., ppo_epochs for a PPO run is never taken for the default.
LEGACY_MISSING = dict(local=False, ppo_epochs=4, ppo_clip=0.2, ema=0.95, lpips_w=0.0, scene_reward="psnr")
_SCENE_ALG = ["%s_m0.75_s%d_alg" % (md, s) for md in ("ppo", "reinforce") for s in range(5)]
LEGACY_PREDATES = {
    "local": frozenset("%s_m0.75_s%d_alg" % (md, s) for md in ("ppo", "reinforce") for s in range(3)),   # seeds 0-2
    "lpips_w": frozenset(["lgrpo_m0.75_s0_fix", "lgrpo_m0.75_s1_fix_s1", "lgrpo_m0.75_s2_fix_s2"]),
    "scene_reward": frozenset(_SCENE_ALG + ["grpo_m0.75_s0_fix_plain", "grpo_m0.75_s1_fix_plain_s1",
                                            "grpo_m0.75_s2_fix_plain_s2", "grpo_m0.75_s3_x", "grpo_m0.75_s4_x"]),
}


def option_unused(k, want):
    """True if option k has no effect on a run with settings want (so its absence from an old json is harmless)"""
    md, loc = want["mode"], want["local"]
    block = md == "lgrpo" or loc                                 # block reward
    return {"local": md in ("grpo", "lgrpo"), "ppo_epochs": md != "ppo", "ppo_clip": md != "ppo",
            "ema": md != "reinforce", "lpips_w": not block, "scene_reward": block}.get(k, False)
LEGACY_NOOP = dict(temp=1.0, init=None, feat2=False)   # recorded by an earlier script version, always at their no-op
STATES = ("absent", "partial", "complete", "no_weights", "broken", "conflict")
NEED_OVERWRITE = ("complete", "no_weights", "broken", "conflict")   # grpo.py refuses these without --overwrite


def run_name(args):
    return "%s_m%.2f_s%d%s" % (args["mode"], args["m"], args["seed"], args["tag"])


def requested_args(tokens):
    """the grpo.py settings a job line asks for: DEFAULTS overridden by the flags in tokens (unknown flags: error)"""
    import argparse
    p = argparse.ArgumentParser(prog="job line", add_help=False)
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            p.add_argument("--" + k, action="store_true")
        else:
            p.add_argument("--" + k, type=type(v), default=v)
    p.add_argument("--overwrite", action="store_true")
    a = vars(p.parse_args(tokens)); a.pop("overwrite")
    return a


def policy_shapes(c=24, h=64):
    """state_dict shapes of grpo.Policy (checked against the real class in test_integrity.py)"""
    s = {"net.0.weight": (h, c, 3, 3), "net.0.bias": (h,)}
    for i in (2, 4, 6, 8, 10):
        s["net.%d.weight" % i] = (h, h, 3, 3); s["net.%d.bias" % i] = (h,)
    s["net.12.weight"] = (1, h, 1, 1); s["net.12.bias"] = (1,)
    return s


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def replace(src, dst):
    """os.replace, retried: on Windows a reader (editor, indexer, antivirus) can hold the target for a moment"""
    for _ in range(20):
        try:
            os.replace(src, dst); return
        except PermissionError:
            time.sleep(0.5)
    os.replace(src, dst)


def save_json(obj, path):
    """write to a temp file of this process and rename it into place: an interrupted run never leaves a truncated json"""
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    replace(tmp, path)


def check_policy_file(pt):
    """'' if pt holds a finite grpo.Policy state_dict, else the reason"""
    import torch
    try:
        sd = torch.load(pt, map_location="cpu", weights_only=True)
    except Exception as e:
        return "does not load (%s)" % type(e).__name__
    if not isinstance(sd, dict):
        return "not a state_dict"
    want = policy_shapes()
    if set(sd) != set(want):
        return "keys differ from grpo.Policy"
    for k, shp in want.items():
        t = sd[k]
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != shp or not t.is_floating_point():
            return "%s: not a float tensor of shape %s" % (k, shp)
        if not torch.isfinite(t).all():
            return "%s: non-finite values" % k
    return ""


def args_conflict(saved, want, name=None):
    """'' if a run saved with args `saved` is the run `want` asks for, else the first difference.
    name: the run's name (for LEGACY_PREDATES; default: derived from want)"""
    name = run_name(want) if name is None else name
    for k, v in saved.items():
        if k not in want:
            if k in LEGACY_NOOP and v == LEGACY_NOOP[k]:
                continue
            return "saved setting %s=%r is not a grpo.py option" % (k, v)
    for k, v in want.items():
        if k in saved:
            s = saved[k]
        elif k in LEGACY_MISSING and (option_unused(k, want) or name in LEGACY_PREDATES.get(k, ())):
            s = LEGACY_MISSING[k]
        else:
            return "%s: not in the saved settings (requested %r)" % (k, v)
        if s != v:
            return "%s: saved %r, requested %r" % (k, s, v)
    return ""


def _read_json(path, tries=10):
    """json.load, retried when Windows briefly locks the file (an editor, indexer or antivirus reading it)"""
    for i in range(tries):
        try:
            with open(path) as fh:
                return json.load(fh)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.5)


def run_status(name, want=None, runs=RUNS):
    """(state, detail) of runs/<name>; see the module docstring.  want = requested settings (dict) or None.
    The json is always written whole (temp file + rename), so an unparsable or malformed json is not an interrupted
    write: it is 'broken' (set aside only with --overwrite).  A file that stays locked raises instead of being guessed."""
    js, pt = os.path.join(runs, name + ".json"), os.path.join(runs, name + ".pt")
    if not os.path.exists(js):
        return ("partial", "only the .pt exists") if os.path.exists(pt) else ("absent", "")
    try:
        j = _read_json(js)
        args, last = j["args"], (j["curve"][-1]["step"] if j["curve"] else 0)
        if not isinstance(args, dict) or not {"steps", "mode"} <= set(args):
            raise KeyError("args")
    except (ValueError, KeyError, TypeError, IndexError) as e:      # ValueError includes json.JSONDecodeError
        return "broken", "json unreadable or malformed (%s)" % type(e).__name__
    if want is not None:
        why = args_conflict(args, want, name)
        if why:
            return "conflict", why
    if last < args["steps"]:
        return "partial", "step %d of %d" % (last, args["steps"])
    if not os.path.exists(pt):
        return "no_weights", ("final json but no .pt (the table policies are in rl_ffgs_policies.zip; the hyper-parameter "
                              "study weights are not distributed, their json holds the results)")
    bad = check_policy_file(pt)
    if bad:
        return "broken", ".pt " + bad
    ck = j.get("ckpt")
    if ck is None:
        return "complete", "legacy (saved before checkpoint hashes were recorded)"
    if ck.get("step") != last:
        return "broken", "checkpoint step %s != final step %d" % (ck.get("step"), last)
    if sha256(pt) != ck.get("sha256"):
        return "broken", ".pt SHA-256 differs from the one recorded with the final step"
    return "complete", ""


JOBS_ALL = os.path.join(HERE, "jobs_all.txt")


def registered(path=JOBS_ALL):
    """{run name: settings} of every line of jobs_all.txt, the settings each reported run is registered with"""
    reg = {}
    for ln in open(path, encoding="utf-8"):
        t = ln.split()
        if t and not t[0].startswith("#"):
            w = requested_args(t); reg[run_name(w)] = w
    return reg


def run_problems(names, reg, runs=RUNS, json_only=False):
    """problems of runs that are not complete under the settings jobs_all.txt registers for them (empty = all fine).
    json_only: a table read from the training jsons alone also accepts no_weights (final json, no .pt)"""
    out = []
    ok = ("complete", "no_weights") if json_only else ("complete",)
    for n in names:
        st, why = run_status(n, reg[n], runs=runs) if n in reg else ("unregistered", "no line of jobs_all.txt")
        if st not in ok:
            out.append("run %s: %s (%s)" % (n, st, why))
    return out


PROV_TOL = (0.01, 1e-3, 1e-3)   # PSNR (dB), SSIM, LPIPS: allowed per-scene difference when re-evaluated elsewhere


def final_step_provenance(names, res, old40, runs=RUNS, exact=True):
    """Ties every evaluated .pt to its run's final step, whether or not the json records a checkpoint hash (a hash in
    the json only proves that the json and .pt agree, not where the evaluated file came from): the result of each
    policy on the 40 scenes of the in-training evaluation (res = eval130.json, computed with the .pt whose hash the
    manifest holds) must equal what training recorded for its final step (json "test").  A .pt from any other step or
    run gives other numbers.  exact=True (the official caches, evaluated on the machine that trained): bit for bit.
    exact=False (a re-evaluation from scratch, possibly on another GPU / torch build): within PROV_TOL per scene and
    metric; a swapped policy differs by far more on most of the 40 scenes.
    Returns the problems (empty = every policy is the final-step policy of its run)."""
    def same(a, b):
        if a is None or b is None or len(a) != len(b):
            return False
        if exact:
            return a == b
        return len(a) == len(PROV_TOL) and all(abs(x - y) <= t for x, y, t in zip(a, b, PROV_TOL, strict=True))
    bad = []
    for n in names:
        test = _read_json(os.path.join(runs, n + ".json")).get("test", {})
        diff = [s for s in old40 if not same(res.get(s, {}).get(n), test.get(s))]
        if diff:
            bad.append("run %s: evaluated .pt differs from its final in-training evaluation on %d of %d scenes (e.g. %s, %s):"
                       " not the final-step policy" % (n, len(diff), len(old40), diff[0],
                                                       "bit for bit" if exact else "tolerance %s" % (PROV_TOL,)))
    return bad


def runs_named(problems, names):
    """the runs a list of problems names (run_problems / final_step_provenance: "run <n>: ...",
    verify_manifest: "<manifest>: <n> (...)"): a --partial table leaves their cached results out"""
    return {n for n in names for p in problems if p.startswith("run %s:" % n) or (": %s (" % n) in p}


def partial_header(problems, left_out):
    """first lines of a --partial table: every problem, and the runs whose results are not used"""
    return "\n".join(["PARTIAL TABLE: %d problem(s)%s" % (len(problems), "" if problems else " (none)")] +
                     ["  - " + p for p in problems] +
                     (["  left out of this table: " + " ".join(sorted(left_out))] if left_out else []))


def load_policy(pt):
    """(state_dict, SHA-256) from ONE read of the file: the hash is the hash of exactly the weights that are evaluated,
    even if training replaces the file in the meantime"""
    import io, torch
    with open(pt, "rb") as fh:
        b = fh.read()
    return torch.load(io.BytesIO(b), map_location="cuda", weights_only=True), hashlib.sha256(b).hexdigest()


def set_aside(name, why, runs=RUNS):
    """move runs/<name>.json/.pt to runs/_set_aside/<name>.<time>.<why>.* (never deleted); returns the moved paths"""
    d = os.path.join(runs, "_set_aside"); os.makedirs(d, exist_ok=True); moved = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for ext in (".json", ".pt"):
        src = os.path.join(runs, name + ext)
        if os.path.exists(src):
            dst = os.path.join(d, "%s.%s.%s%s" % (name, stamp, why, ext)); replace(src, dst); moved.append(dst)
    return moved


# ---- evaluation caches ---------------------------------------------------------------------------------------------
@contextlib.contextmanager
def exclusive(path):
    """one writer per file: a second evaluation of the same output, or a second training of the same run name, stops
    instead of interleaving its writes (the lock is removed on exit, exceptions and Ctrl+C included)"""
    lock = path + ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("%s exists: another process is writing %s (delete the lock if that process is dead)" % (lock, path)) from None
    try:
        os.write(fd, str(os.getpid()).encode()); os.close(fd)
        yield
    finally:
        os.remove(lock)


def check_cache(res, man_path, names, cells=lambda res: res.values(), runs=RUNS, hashes=None):
    """drop (in memory) the cached results of policies whose weights changed since they were evaluated; returns the new
    manifest.  cells(res) yields the dicts that hold one result per policy name (one per scene in eval130/eval_dtu,
    one per scene x budget in eval_budget).  hashes: {name: SHA-256} of the weights actually loaded (load_policy);
    default: hash the files now.  Persist with commit_cache, never by saving the manifest alone."""
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    for n in names:
        h = hashes[n] if hashes is not None else sha256(os.path.join(runs, n + ".pt"))
        if n in man and man[n] != h:
            print("policy changed since it was evaluated, re-evaluating:", n, flush=True)
            for c in cells(res):
                c.pop(n, None)
        elif n not in man and any(n in c for c in cells(res)):
            raise SystemExit("cached results of %s have no recorded hash in %s; delete them or the cache" % (n, man_path))
        man[n] = h
    return man


def commit_cache(res, out, man, man_path):
    """results first (the dropped entries reach the disk), then the manifest with the new hashes"""
    save_json(res, out)
    save_json(man, man_path)


def assert_unchanged(man, names, runs=RUNS):
    """after an evaluation: the policy files must still be the ones whose hashes were recorded at its start"""
    changed = [n for n in names if sha256(os.path.join(runs, n + ".pt")) != man[n]]
    if changed:
        raise SystemExit("policy files changed during the evaluation: %s; run it again (their results are re-evaluated)"
                         % " ".join(changed))


# ---- tables --------------------------------------------------------------------------------------------------------
def verify_manifest(man_path, names, runs=RUNS):
    """read-only: every policy's current .pt must match the hash its cached results were computed with.
    Returns a list of problems (empty = verified); nothing is written."""
    if not os.path.exists(man_path):
        return ["%s missing: the cached results have no provenance" % os.path.basename(man_path)]
    man = json.load(open(man_path)); bad = []
    for n in names:
        pt = os.path.join(runs, n + ".pt")
        if not os.path.exists(pt):
            bad.append("%s (no .pt: unzip rl_ffgs_policies.zip)" % n)
        elif n not in man:
            bad.append("%s (no recorded hash)" % n)
        elif sha256(pt) != man[n]:
            bad.append("%s (weights changed since evaluation)" % n)
    return ["%s: %s" % (os.path.basename(man_path), b) for b in bad]


def eval_ids(runs=RUNS):
    return json.load(open(os.path.join(runs, "eval_ids.json")))


def require_complete(cells, units, keys, what):
    """cells: {unit: {key: [PSNR, SSIM, LPIPS]}}.  The units must be exactly `units` and every unit must hold every key
    with three finite metrics.  Returns a list of problems (empty = complete)."""
    bad = []
    got, want = set(cells), set(units)
    if got != want:
        bad.append("%s: %d units, expected %d (missing %s, unexpected %s)" % (
            what, len(got), len(want), sorted(want - got)[:5], sorted(got - want)[:5]))
    for u in sorted(got & want):
        for k in keys:
            v = cells[u].get(k)
            if v is None:
                bad.append("%s: %s has no result for %s" % (what, u, k))
            elif len(v) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
                bad.append("%s: %s / %s is not three finite metrics: %r" % (what, u, k, v))
    return bad


def fail_or_partial(problems, partial):
    """strict tables stop on any problem; --partial prints them and goes on (the output is then marked partial)"""
    if problems:
        msg = "\n  ".join(problems[:20]) + ("\n  ... %d more" % (len(problems) - 20) if len(problems) > 20 else "")
        if not partial:
            raise SystemExit("incomplete or unverifiable results:\n  " + msg + "\n(complete them, or run with --partial)")
        print("PARTIAL: " + msg)
