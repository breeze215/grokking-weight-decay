"""Builds the self contained Kaggle notebooks. Each writes the code, runs one round of experiments on the two T4s and
saves the logs as a zip in /kaggle/working.

    python build_kaggle.py 1    # kaggle_runs/kaggle_grokking.ipynb (round 1, 78 runs)
    python build_kaggle.py 2    # kaggle_runs/kaggle_grokking_round2.ipynb (round 2, 45 runs)
    python build_kaggle.py 3    # kaggle_runs/kaggle_grokking_round3.ipynb (round 3, 39 runs)
"""
import nbformat as nbf, sys
ROUND = int(sys.argv[1]) if len(sys.argv) > 1 else 1
NAME = {1: "kaggle_grokking", 2: "kaggle_grokking_round2", 3: "kaggle_grokking_round3"}[ROUND]
ZIP = {1: "p3_runs.zip", 2: "p3_runs_round2.zip", 3: "p3_runs_round3.zip"}[ROUND]

FILES = {n: open(n).read() for n in ["grok.py", "experiments.py"]}
nb = nbf.v4.new_notebook()
C = nb.cells
C.append(nbf.v4.new_markdown_cell(f"# Grokking experiments (Project 3), round {ROUND}\nWrites `grok.py` and `experiments.py`, "
    f"checks the GPUs, runs every round {ROUND} run (two at a time on each T4) and zips the logs to `/kaggle/working/{ZIP}`. "
    "Turn on **GPU T4 x2**, then **Save Version → Save & Run All**."))
C.append(nbf.v4.new_code_cell("import os\nos.chdir('/kaggle/working')\nFILES = " + repr(FILES) +
    "\nfor n, s in FILES.items():\n    open(n, 'w').write(s)\nprint('wrote', list(FILES))"))
C.append(nbf.v4.new_code_cell("!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
    "import torch, os; print(torch.__version__, torch.cuda.device_count(), 'GPUs', os.cpu_count(), 'CPUs')\n"
    "# speed check: 1,000 steps of the baseline\n!python grok.py --out /tmp/speed --steps 1000 --log_every 500"))
C.append(nbf.v4.new_code_cell(f"!python experiments.py --round {ROUND} --list | tail -1\n!python experiments.py --round {ROUND} --workers_per_gpu 2"))
C.append(nbf.v4.new_code_cell(
"import json, glob, pandas as pd\n"
"rows = []\n"
"for f in sorted(glob.glob('runs/*/*/log.json')):\n"
"    L = json.load(open(f)); c = L['config']; h = L['final']\n"
"    rows.append(dict(group=f.split('/')[1], run=f.split('/')[2], lr=c['lr'], wd=c['wd'], frac=c['frac'],\n"
"                     init=c['init_scale'], d_model=c['d_model'], seed=c['seed'], memorize=L['memorize_step'],\n"
"                     grok=L['grok_step'], final_train=round(h['train_acc'], 4), final_test=round(h['test_acc'], 4),\n"
"                     final_norm=round(h['norm'], 1), seconds=L['seconds']))\n"
"df = pd.DataFrame(rows); df.to_csv('runs/summary.csv', index=False)\n"
"pd.set_option('display.max_rows', 200); print(df.to_string(index=False))\n"
f"!cd /kaggle/working && zip -qr {ZIP} runs grok.py experiments.py && ls -la {ZIP}"))
nbf.write(nb, f"kaggle_runs/{NAME}.ipynb")
print(f"wrote kaggle_runs/{NAME}.ipynb")
