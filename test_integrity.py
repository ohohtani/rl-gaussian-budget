# -*- coding: utf-8 -*-
"""Integrity tests on CPU with small synthetic files in a temporary folder (no GPU, no data, no MVSplat):
  1. evaluation caches: a changed policy loses only its own results (flat and scene x budget caches), results without a
     recorded hash are refused, and an interruption at any point of the save never leaves old results under a new hash
     (the old order -- manifest first -- is shown to fail the same test); one writer per cache
  2. run state: absent / partial / complete / no_weights / broken / conflict for every combination of json and .pt the
     audit lists, including a crash while a complete run is being retrained, and that grpo.py and run_jobs.py act on
     the same states
     settings: a key missing from an old json counts as the default only where the option has no effect or for the
     runs known to predate it; every evaluated .pt must reproduce its run's final in-training evaluation, bit for bit
     or within PROV_TOL for a re-evaluation (final_step_provenance), with or without a recorded checkpoint hash
  3. table checks: missing seed / scene, extra scene, NaN metric, missing rule, changed or unrecorded policy weights,
     and the registered evaluation sets in runs/eval_ids.json (130 = old 40 + new 90, DTU 15 scans x 4, all budgets);
     the evaluations stop when a registered run is incomplete unless --allow_missing (registry.require_all); a --partial
     table lists every problem and leaves the runs they name out (runs_named, partial_header); the json-only table
     (summarize40.py) checks registered settings but accepts no_weights (run_problems json_only)
    python test_integrity.py        (or: python -m pytest test_integrity.py)
"""
import json, os, shutil, sys, tempfile
import torch
import integrity as I

HERE = os.path.dirname(os.path.abspath(__file__))


class _Tmp:
    def __enter__(self):
        self.d = tempfile.mkdtemp(); return self.d

    def __exit__(self, *e):
        shutil.rmtree(self.d, ignore_errors=True)


def _policy(v=0.0):
    return {k: torch.full(s, v) for k, s in I.policy_shapes().items()}


def _save_pt(d, n, v=0.0):
    torch.save(_policy(v), os.path.join(d, n + ".pt"))


def _raises(f, exc=SystemExit):
    try:
        f()
    except exc:
        return True
    return False


# ---- 1. evaluation caches ------------------------------------------------------------------------------------------
def _cache_fixture(d):
    for n, v in (("a", 0.0), ("b", 1.0)):
        _save_pt(d, n, v)
    res = {s: {"a": [20.0, .8, .2], "b": [21.0, .8, .2], "colvar": [19.0, .7, .3]} for s in ("s1", "s2")}
    man = {n: I.sha256(os.path.join(d, n + ".pt")) for n in ("a", "b")}
    out, mp = os.path.join(d, "eval.json"), os.path.join(d, "eval_manifest.json")
    I.save_json(res, out); I.save_json(man, mp)
    return out, mp


def test_cache_drops_only_the_changed_policy():
    with _Tmp() as d:
        out, mp = _cache_fixture(d)
        _save_pt(d, "a", 5.0)                                     # policy a retrained under the same name
        res = json.load(open(out))
        man = I.check_cache(res, mp, ["a", "b"], runs=d)
        assert all("a" not in c and "b" in c and "colvar" in c for c in res.values())
        assert man["a"] == I.sha256(os.path.join(d, "a.pt")) and man["b"] == json.load(open(mp))["b"]
        # nested scene x budget cache (eval_budget.py)
        nested = {s: {m: {"a": [1, 1, 1], "b": [1, 1, 1], "random": [1, 1, 1]} for m in ("0.50", "0.90")} for s in ("s1", "s2")}
        I.save_json({"a": "old", "b": man["b"]}, mp)
        I.check_cache(nested, mp, ["a", "b"], cells=lambda r: [c for sc in r.values() for c in sc.values()], runs=d)
        assert all("a" not in c and "b" in c and "random" in c for sc in nested.values() for c in sc.values())


def test_cache_without_hash_is_refused():
    with _Tmp() as d:
        out, mp = _cache_fixture(d)
        I.save_json({"b": json.load(open(mp))["b"]}, mp)           # results of a but no hash for a
        assert _raises(lambda: I.check_cache(json.load(open(out)), mp, ["a", "b"], runs=d))


def _restart_has_stale(d, out, mp):
    """what a restarted evaluation sees: True if any result of the OLD policy a survives under a's current hash"""
    res = json.load(open(out))
    I.check_cache(res, mp, ["a", "b"], runs=d)
    return any(c.get("a") == [20.0, .8, .2] for c in res.values())


def test_cache_interrupted_save_never_keeps_old_results():
    real = I.save_json
    for crash_at in (0, 1, 2):          # 0: before the results, 1: after the results / before the manifest, 2: none
        with _Tmp() as d:
            out, mp = _cache_fixture(d)
            _save_pt(d, "a", 5.0)
            res = json.load(open(out)); man = I.check_cache(res, mp, ["a", "b"], runs=d)
            calls = []

            def flaky(obj, path, calls=calls, crash_at=crash_at):
                if len(calls) == crash_at:
                    raise KeyboardInterrupt
                calls.append(path); real(obj, path)
            I.save_json = flaky
            try:
                I.commit_cache(res, out, man, mp)
            except KeyboardInterrupt:
                pass
            finally:
                I.save_json = real
            assert not _restart_has_stale(d, out, mp), crash_at
    # the order the audit flagged (manifest first, crash before the results) does leave stale results: the test bites
    with _Tmp() as d:
        out, mp = _cache_fixture(d)
        _save_pt(d, "a", 5.0)
        res = json.load(open(out)); man = I.check_cache(res, mp, ["a", "b"], runs=d)
        real(man, mp)                                              # ...and the process dies here
        assert _restart_has_stale(d, out, mp)


def test_cache_commit_without_new_scenes():
    """--n 0: nothing evaluated, the dropped results still reach the disk"""
    with _Tmp() as d:
        out, mp = _cache_fixture(d)
        _save_pt(d, "a", 5.0)
        res = json.load(open(out)); man = I.check_cache(res, mp, ["a", "b"], runs=d); I.commit_cache(res, out, man, mp)
        assert all("a" not in c for c in json.load(open(out)).values())


def test_single_writer_and_unchanged_weights():
    with _Tmp() as d:
        out, mp = _cache_fixture(d)
        with I.exclusive(out):
            assert _raises(lambda: I.exclusive(out).__enter__())
        assert not os.path.exists(out + ".lock")
        man = json.load(open(mp)); I.assert_unchanged(man, ["a", "b"], runs=d)
        _save_pt(d, "b", 7.0)
        assert _raises(lambda: I.assert_unchanged(man, ["a", "b"], runs=d))


# ---- 2. run state --------------------------------------------------------------------------------------------------
ARGS = dict(I.DEFAULTS, mode="lgrpo", seed=0, tag="_t")
NAME = I.run_name(ARGS)


def _json(d, step=2000, args=None, ckpt="auto", n=NAME):
    j = {"args": dict(args or ARGS), "curve": [{"step": step, "psnr": 23.0, "ssim": .8, "lpips": .2}], "test": {}}
    if ckpt == "auto":
        ckpt = {"step": step, "sha256": I.sha256(os.path.join(d, n + ".pt"))} if os.path.exists(os.path.join(d, n + ".pt")) else None
    if ckpt is not None:
        j["ckpt"] = ckpt
    I.save_json(j, os.path.join(d, n + ".json"))


def st(d, want=ARGS):
    return I.run_status(NAME, want, runs=d)[0]


def test_run_states():
    with _Tmp() as d:
        assert st(d) == "absent"
        _save_pt(d, NAME); assert st(d) == "partial"                              # .pt only
        _json(d); assert st(d) == "complete"                                      # final step, hash recorded
        _json(d, step=1000); assert st(d) == "partial"                            # intermediate step
        _json(d, ckpt=None); assert I.run_status(NAME, ARGS, runs=d) == (
            "complete", "legacy (saved before checkpoint hashes were recorded)")
        _json(d, ckpt={"step": 1750, "sha256": I.sha256(os.path.join(d, NAME + ".pt"))}); assert st(d) == "broken"
        _json(d, ckpt={"step": 2000, "sha256": "0" * 64}); assert st(d) == "broken"  # hash mismatch
        _json(d, ckpt=None)
        os.remove(os.path.join(d, NAME + ".pt")); assert st(d) == "no_weights"   # json only
        open(os.path.join(d, NAME + ".pt"), "wb").write(b"not a checkpoint"); assert st(d) == "broken"
        torch.save({"w": torch.zeros(3)}, os.path.join(d, NAME + ".pt")); assert st(d) == "broken"   # wrong dict
        torch.save(_policy(float("nan")), os.path.join(d, NAME + ".pt")); assert st(d) == "broken"   # non-finite
        torch.save([1, 2], os.path.join(d, NAME + ".pt")); assert st(d) == "broken"                  # not a dict
        open(os.path.join(d, NAME + ".json"), "w").write("{trunc"); assert st(d) == "broken"        # unparsable json
        I.save_json({"args": ARGS}, os.path.join(d, NAME + ".json")); assert st(d) == "broken"     # no curve


def test_settings_conflict_and_legacy():
    with _Tmp() as d:
        _save_pt(d, NAME); _json(d)
        assert st(d, dict(ARGS, lr=1e-3)) == "conflict"                          # same name, other settings
        assert st(d, dict(ARGS, steps=3000)) == "conflict"
        legacy = {k: v for k, v in ARGS.items() if k != "scene_reward"}; legacy.update(I.LEGACY_NOOP)
        _json(d, args=legacy, ckpt=None); assert st(d) == "complete"             # older json: missing default, no-op keys
        _json(d, args=dict(legacy, temp=0.5), ckpt=None); assert st(d) == "conflict"   # a non-default legacy value
        assert I.run_status(NAME, None, runs=d)[0] == "complete"                   # the evaluations do not compare settings


def test_legacy_missing_keys_are_scoped():
    """a key missing from an old json is read as the default only where the option has no effect in that mode, or
    for the runs known to predate the option (LEGACY_PREDATES); anywhere else it is a conflict"""
    def saved_without(want, *keys):
        return {k: v for k, v in want.items() if k not in keys}
    ppo = dict(I.DEFAULTS, mode="ppo", seed=0, tag="_t")
    assert I.args_conflict(saved_without(ppo, "ppo_epochs"), ppo) != ""          # PPO without its epoch count
    assert I.args_conflict(saved_without(ppo, "ema"), ppo) == ""                 # EMA is not used by PPO
    grpo = dict(I.DEFAULTS, mode="grpo", seed=0, tag="_t")
    assert I.args_conflict(saved_without(grpo, "ppo_epochs", "ppo_clip", "ema", "local", "lpips_w"), grpo) == ""
    assert I.args_conflict(saved_without(grpo, "scene_reward"), grpo) != ""      # matters for grpo, not a known old run
    old = dict(I.DEFAULTS, mode="grpo", seed=0, tag="_fix_plain")                # a run trained before --scene_reward
    assert I.run_name(old) in I.LEGACY_PREDATES["scene_reward"]
    assert I.args_conflict(saved_without(old, "scene_reward"), old) == ""
    alg = dict(I.DEFAULTS, mode="reinforce", seed=0, tag="_alg")                 # trained before --local existed
    assert I.args_conflict(saved_without(alg, "local"), alg) == ""
    assert I.args_conflict(saved_without(dict(alg, seed=3), "local"), dict(alg, seed=3)) != ""   # seed 3 has the key


def test_final_step_provenance():
    """a .pt is accepted only if its evaluation reproduces the json's final in-training evaluation: bit for bit for the
    official cache, within PROV_TOL for a re-evaluation; runs with a recorded checkpoint hash are checked as well"""
    with _Tmp() as d:
        _save_pt(d, NAME)
        test = {"s1": [21.5, 0.81, 0.22], "s2": [23.25, 0.85, 0.19]}
        j = {"args": ARGS, "curve": [{"step": 2000}], "test": test}
        I.save_json(j, os.path.join(d, NAME + ".json"))
        same = {s: {NAME: list(v), "colvar": [1, 1, 1]} for s, v in test.items()}
        assert I.final_step_provenance([NAME], same, ["s1", "s2"], runs=d) == []
        other = {s: dict(c) for s, c in same.items()}; other["s2"][NAME] = [23.25, 0.85, 0.1900001]   # another .pt
        assert I.final_step_provenance([NAME], other, ["s1", "s2"], runs=d)                 # exact: refused
        assert I.final_step_provenance([NAME], other, ["s1", "s2"], runs=d, exact=False) == []   # re-evaluation: within tol
        swapped = {s: dict(c) for s, c in same.items()}; swapped["s1"][NAME] = [21.6, 0.81, 0.22]   # 0.1 dB: another policy
        assert I.final_step_provenance([NAME], swapped, ["s1", "s2"], runs=d, exact=False)
        missing = {"s1": same["s1"], "s2": {"colvar": [1, 1, 1]}}
        assert I.final_step_provenance([NAME], missing, ["s1", "s2"], runs=d)
        assert I.final_step_provenance([NAME], missing, ["s1", "s2"], runs=d, exact=False)
        I.save_json(dict(j, ckpt={"step": 2000, "sha256": "x"}), os.path.join(d, NAME + ".json"))
        assert I.final_step_provenance([NAME], swapped, ["s1", "s2"], runs=d)   # a recorded hash does not exempt a run


def test_partial_tables_name_and_drop_problem_runs():
    """--partial: the header lists every problem; runs named by any of them are left out of the table"""
    a, b, c = "lgrpo_m0.75_s0_fix", "lgrpo_m0.75_s1_fix_s1", "lgrpo_m0.75_s0_fix_x"
    probs = ["run %s: partial (step 5 of 2000)" % a, "eval130_manifest.json: %s (weights changed since evaluation)" % b,
             "eval130.json: 129 units, expected 130 (missing ['x'], unexpected [])"]
    assert I.runs_named(probs, [a, b, c]) == {a, b}                 # c only shares a prefix with a
    h = I.partial_header(probs, {a, b})
    assert all(p in h for p in probs) and h.startswith("PARTIAL TABLE: 3 problem(s)") and (a in h.splitlines()[-1])
    assert I.partial_header([], set()) == "PARTIAL TABLE: 0 problem(s) (none)"


def test_json_only_table_checks_settings():
    """summarize40.py reads training jsons: no_weights is fine there, other settings than registered are not"""
    with _Tmp() as d:
        _json(d, ckpt=None)                                            # final json, no .pt
        assert I.run_problems([NAME], {NAME: ARGS}, runs=d)              # a table of .pt files refuses it
        assert I.run_problems([NAME], {NAME: ARGS}, runs=d, json_only=True) == []
        assert I.run_problems([NAME], {NAME: dict(ARGS, lr=1e-3)}, runs=d, json_only=True)   # conflict
        assert I.run_problems([NAME], {}, runs=d, json_only=True)        # unregistered


def test_evaluations_refuse_incomplete_registry():
    import registry as RG
    saved = RG.EXCLUDED
    try:
        RG.EXCLUDED = {"x": "run x: absent ()"}
        assert _raises(lambda: RG.require_all(False))                            # stops by default
        RG.require_all(True)                                                     # --allow_missing: goes on
        RG.EXCLUDED = {}
        RG.require_all(False)
    finally:
        RG.EXCLUDED = saved


def test_crash_while_retraining_a_complete_run():
    """--overwrite sets the old files aside first; even without that, a new .pt next to the old final json is broken"""
    with _Tmp() as d:
        _save_pt(d, NAME); _json(d); assert st(d) == "complete"
        _save_pt(d, NAME, 3.0)                     # new training's first .pt replaced, crash before its json
        assert st(d) == "broken"
        moved = I.set_aside(NAME, "broken", runs=d)
        assert len(moved) == 2 and all(os.path.exists(p) for p in moved) and st(d) == "absent"


def test_grpo_and_run_jobs_agree():
    import run_jobs as RJ
    assert set(RJ.RUNNABLE) | set(I.NEED_OVERWRITE) == set(I.STATES)
    assert not set(RJ.RUNNABLE) & set(I.NEED_OVERWRITE)          # run_jobs starts exactly what grpo.py will train
    assert set(RJ.NEEDS_OVERWRITE) == set(I.NEED_OVERWRITE) - {"complete"}
    n, want = RJ.job_info("--mode ppo --local --seed 3 --tag _loc".split())
    assert n == "ppo_m0.75_s3_loc" and want["local"] and want["steps"] == 2000
    assert _raises(lambda: RJ.job_info("--mode ppo --no_such_flag 1".split()))


def test_job_lines_match_saved_runs():
    """every line of jobs_all.txt names a run whose json was trained with exactly those settings (release folder)"""
    jf = os.path.join(HERE, "jobs_all.txt")
    if not os.path.exists(jf):
        return _skip("jobs_all.txt is generated in the release folder")
    import run_jobs as RJ
    for tokens in RJ.jobs(jf):
        n, want = RJ.job_info(tokens)
        js = os.path.join(I.RUNS, n + ".json")
        assert os.path.exists(js), n
        assert I.args_conflict(json.load(open(js))["args"], want, n) == "", n


# ---- 3. table checks -----------------------------------------------------------------------------------------------
def test_require_complete():
    full = {s: {"a": [1.0, .5, .5], "r": [1.0, .5, .5]} for s in ("s1", "s2", "s3")}
    ok = lambda c, u=("s1", "s2", "s3"), k=("a", "r"): I.require_complete(c, u, list(k), "t")   # noqa: E731
    assert ok(full) == []
    assert ok({s: v for s, v in full.items() if s != "s3"})                      # missing scene
    assert ok(dict(full, s4=full["s1"]))                                          # extra scene
    assert ok(full, k=("a", "r", "b"))                                            # missing seed / rule
    assert ok(dict(full, s2={"a": [float("nan"), .5, .5], "r": [1.0, .5, .5]}))   # NaN metric
    assert ok(dict(full, s2={"a": [1.0, .5], "r": [1.0, .5, .5]}))                # not three metrics


def test_verify_manifest():
    with _Tmp() as d:
        _cache_fixture(d); mp = os.path.join(d, "eval_manifest.json")
        assert I.verify_manifest(mp, ["a", "b"], runs=d) == []
        before = open(mp).read()
        _save_pt(d, "a", 9.0); assert I.verify_manifest(mp, ["a", "b"], runs=d)         # weights changed
        _save_pt(d, "c"); assert I.verify_manifest(mp, ["c"], runs=d)                   # no recorded hash
        assert I.verify_manifest(mp, ["zz"], runs=d)                                     # no .pt
        assert I.verify_manifest(os.path.join(d, "none.json"), ["a"], runs=d)            # no manifest
        assert open(mp).read() == before                                                 # read-only


def test_registered_evaluation_sets():
    ids = I.eval_ids()
    re, old, dtu = ids["re10k130"], ids["old40"], ids["dtu60"]
    assert len(re) == len(set(re)) == 130 and old == re[:40]
    assert len(set(re) - set(old)) == 90
    scans = {}
    for e in dtu:
        scans.setdefault(e.rsplit("_", 2)[0], []).append(e)
    assert len(dtu) == len(set(dtu)) == 60 and len(scans) == 15 and all(len(v) == 4 for v in scans.values())
    res = os.path.join(I.RUNS, "eval_budget.json")
    if os.path.exists(res):
        b = json.load(open(res))
        for m in ("0.50", "0.90"):
            assert {s for s in b if m in b[s]} == set(re), m                              # same scenes at every budget
        assert set(json.load(open(os.path.join(I.RUNS, "eval130.json")))) == set(re)


# ---- runner --------------------------------------------------------------------------------------------------------
class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    skipped = []
    for k, f in tests:
        try:
            f(); print("ok  ", k)
        except Skip as e:
            print("SKIP", k, "-", e); skipped.append(k)
    if skipped:
        print("%d test(s) skipped: %s" % (len(skipped), " ".join(skipped))); sys.exit(1)
    print("all %d tests passed" % len(tests))
