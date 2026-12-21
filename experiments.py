"""Every run in the project, and a runner that spreads them over the available GPUs.

    python experiments.py --list                 # print every run and its command
    python experiments.py --workers_per_gpu 2    # run everything not yet finished (skips runs with a log.json)
    python experiments.py --only grid            # run one group
    python experiments.py --round 2              # run the second round only

Each run is one call of grok.py. Runs in the "intervene" group rescale the weights to the norm that the baseline runs
have when they first reach 99% test accuracy, so they start after the baseline runs finish.
"""
import argparse, json, os, statistics, subprocess, sys, time

SEEDS = [0, 1, 2]
BASE = dict(lr=1e-3, wd=1.0, frac=0.3, init_scale=1.0, steps=40000)


BASELINE_NORM = 39.8   # median norm at which the three baseline runs first reached 99% test accuracy (round 1)


def runs():
    R = []
    def add(group, name, seeds=SEEDS, round=1, **kw):
        cfg = dict(BASE); cfg.update(kw)
        for s in seeds:
            R.append(dict(group=group, name=f"{name}_s{s}", seed=s, round=round, **cfg))
    # 1. Learning rate x weight decay grid. The baseline (lr 1e-3, wd 1) is one cell.
    for lr in [3e-4, 1e-3, 3e-3]:
        for wd in [0.1, 0.3, 1.0, 3.0]:
            add("grid", f"lr{lr:g}_wd{wd:g}", lr=lr, wd=wd, steps=60000)
    add("grid", "lr0.001_wd0", lr=1e-3, wd=0.0, steps=60000)
    # 2. Fraction of the p^2 pairs used for training.
    for frac in [0.2, 0.4, 0.5, 0.7]:
        add("frac", f"frac{frac:g}", frac=frac)
    # 3. Initialization scale (Liu et al. 2023; Lyu et al. 2024 predict a delay growing with log of the scale).
    for a in [0.5, 2.0, 4.0]:
        add("init", f"init{a:g}", init_scale=a, steps=60000)
    # 4. Model width.
    for d in [64, 256]:
        add("width", f"d{d}", d_model=d, d_mlp=4 * d)
    # 5. Interventions after the model has memorized the training set.
    add("intervene", "wdoff1000", wd_off_at=1000)
    add("intervene", "wdon5000", wd_on_at=5000)
    add("intervene", "rescale1500", rescale_at=1500, rescale_to="baseline")
    add("intervene", "rescale1500_wdoff", rescale_at=1500, rescale_to="baseline", wd_off_at=1500)

    # Round 2.
    # 6. Two more learning rates, so the learning rate effect does not rest on two values.
    for lr in [2e-3, 5e-3]:
        for wd in [0.3, 1.0]:
            add("grid", f"lr{lr:g}_wd{wd:g}", lr=lr, wd=wd, steps=60000, round=2)
    # 7. Seeds 3 and 4 for the cells the learning rate fit uses most.
    for lr in [1e-3, 3e-3]:
        for wd in [0.3, 1.0, 3.0]:
            add("grid", f"lr{lr:g}_wd{wd:g}", lr=lr, wd=wd, steps=60000, seeds=[3, 4], round=2)
    # 8. The smallest learning rate, run long enough to finish.
    for wd in [1.0, 3.0]:
        add("long", f"lr0.0003_wd{wd:g}", lr=3e-4, wd=wd, steps=150000, round=2)
    # 9. Hold the total norm fixed at the baseline's norm at generalizing, every step.
    add("fixnorm", "fix1500", fix_norm_at=1500, fix_norm_to=BASELINE_NORM, round=2)
    add("fixnorm", "fix1500_wdoff", fix_norm_at=1500, fix_norm_to=BASELINE_NORM, wd_off_at=1500, round=2)
    add("fixnorm", "fix0_wd0", fix_norm_at=0, fix_norm_to=BASELINE_NORM, wd=0.0, round=2)
    # 10. Other operations.
    for op in ["sub", "mul"]:
        add("ops", op, op=op, round=2)

    # Round 3.
    # 11. Norm held fixed from step 0 (no weight decay) at a range of values.
    for n in [15, 25, 32, 50, 60, 80]:
        add("fixnorm", f"fix0_wd0_n{n}", fix_norm_at=0, fix_norm_to=n, wd=0.0, steps=20000, round=3)
    # 12. Norm held fixed from step 1,500, after memorizing (no weight decay), at a range of values.
    for n in [25, 32, 50, 60]:
        add("fixnorm", f"fix1500_wdoff_n{n}", fix_norm_at=1500, fix_norm_to=n, wd_off_at=1500, steps=20000, round=3)
    # 13. Subtraction run longer, and the fixed norm on the other operations.
    add("ops", "sub_long", op="sub", steps=100000, round=3)
    for op in ["sub", "mul"]:
        add("ops", f"{op}_fix0_wd0", op=op, fix_norm_at=0, fix_norm_to=BASELINE_NORM, wd=0.0, steps=20000, round=3)
    return R


ARG_KEYS = ["lr", "wd", "frac", "init_scale", "steps", "seed", "d_model", "d_mlp", "wd_off_at", "wd_on_at",
            "rescale_at", "rescale_to", "fix_norm_at", "fix_norm_to", "op"]


def baseline_norm(root):
    """Median total weight norm of the baseline runs at the first logged step with 99% test accuracy."""
    vals = []
    for s in SEEDS:
        f = os.path.join(root, "grid", f"lr0.001_wd1_s{s}", "log.json")
        if not os.path.exists(f): return None
        L = json.load(open(f))
        hit = [h for h in L["history"] if h["test_acc"] >= 0.99]
        if hit: vals.append(hit[0]["norm"])
    return statistics.median(vals) if vals else None


def command(r, root):
    out = os.path.join(root, r["group"], r["name"])
    cmd = [sys.executable, "grok.py", "--out", out]
    for k in ARG_KEYS:
        if k in r and r[k] is not None:
            v = r[k]
            if k == "rescale_to" and v == "baseline":
                v = baseline_norm(root)
                if v is None: return None
                v = round(v, 3)
            cmd += [f"--{k}", str(v)]
    return cmd


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--root", default="runs")
    a.add_argument("--only", default=None, help="comma separated groups")
    a.add_argument("--workers_per_gpu", type=int, default=2)
    a.add_argument("--round", type=int, default=None, help="only runs of this round (1, 2 or 3)")
    a.add_argument("--list", action="store_true")
    args = a.parse_args()
    R = [r for r in runs() if (args.only is None or r["group"] in args.only.split(","))
         and (args.round is None or r["round"] == args.round)]
    if args.list:
        for r in R: print(r["group"], r["name"], " ".join((command(r, args.root) or ["(waits for baseline)"])[2:]))
        print(len(R), "runs"); return

    import torch
    n_gpu = max(1, torch.cuda.device_count())
    slots = [(g, w) for g in range(n_gpu) for w in range(args.workers_per_gpu)]
    todo = [r for r in R if not os.path.exists(os.path.join(args.root, r["group"], r["name"], "log.json"))]
    # long runs first so they do not hold up the end; interventions last because they need the baseline norm
    todo.sort(key=lambda r: (r["group"] != "long" and r["name"].split("_s")[0] != "sub_long", r["group"] == "intervene"))
    running, t0, done = {}, time.time(), 0
    print(f"{len(todo)} runs to do on {n_gpu} GPU(s), {len(slots)} at a time", flush=True)
    while todo or running:
        for slot in slots:
            if slot in running or not todo: continue
            for i, r in enumerate(todo):
                cmd = command(r, args.root)
                if cmd is None: continue                       # waits for the baseline runs
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(slot[0]))
                os.makedirs(os.path.join(args.root, r["group"], r["name"]), exist_ok=True)
                logf = open(os.path.join(args.root, r["group"], r["name"], "stdout.txt"), "w")
                running[slot] = (subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT), r, logf)
                todo.pop(i); break
        for slot, (p, r, logf) in list(running.items()):
            if p.poll() is not None:
                logf.close(); done += 1; del running[slot]
                msg = open(logf.name).read().strip().splitlines()
                print(f"[{(time.time()-t0)/60:5.1f} min] {done:3d} done | {msg[-1] if msg else 'no output'}", flush=True)
        if todo and not running and all(command(r, args.root) is None for r in todo):
            print(f"{len(todo)} runs could not start: the baseline runs never reached 99% test accuracy", flush=True)
            break
        time.sleep(2)
    print(f"all done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
