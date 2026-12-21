# What Sets the Delay in Grokking?

NYU Tandon Deep Learning (Fall 2026), Project 3

**Team:** Uvindu Salgado (uis202@nyu.edu) and Michael Wang (mzw2010@nyu.edu). 
Report: [`report/report.pdf`](report/report.pdf)

A small transformer trained on a + b mod 113 memorizes its training pairs within a few hundred steps, then sits near
chance on the test pairs for thousands of steps before it suddenly generalizes. This is grokking (Power et al., 2022).
We reproduce it in the setup of Nanda et al. (2023) and ask what sets the length of that delay, in particular whether
it is the time weight decay needs to shrink the weights (Liu et al., 2023; Lyu et al., 2024).

**What we found (162 runs in three rounds, at least 3 seeds per setting):**

| Question | Result |
|---|---|
| Does it grok? | Yes. The baseline memorizes by step 300 and reaches 99% test accuracy at steps 7,300 to 23,900 over 5 seeds (median 16,300). |
| Is weight decay needed? | Yes. With weight decay 0, or switched off after memorizing, none of 6 runs generalized. Switching it on at step 5,000 delayed generalizing by about 4,200 steps. |
| Does the weight norm matter? | Yes, it controls the delay. Holding the total norm at 39.8 from step 0, with no weight decay, the model generalizes at steps 600 to 700, and this also works for subtraction and multiplication. Holding it at 25 or below, the model cannot fit its training data; at 60 or above, it memorizes and never generalizes; at 50 it is slow. A one time rescaling does nothing, because the model pushes the norm back up within 100 steps. |
| Is the delay set by learning rate × weight decay alone? | No. At the same product, the run with the larger learning rate was faster in 88 of 119 pairs (permutation p = 0.004). A fit gives steps ∝ lr^-1.48 × wd^-0.98, but with this much seed variation the interval for the difference of the exponents (-0.87 to 0.19) does not rule out equal exponents by itself. |
| What else changes the delay? | More training data (none of 3 runs generalized at 20% of the pairs; median 600 steps at 50%), a wider model, and a larger initial weight scale. The last is the opposite of what theory for simpler networks predicts. |
| Can we see it coming? | Mostly. The share of the embedding held by its 10 largest Fourier frequencies passes 0.5 before test accuracy reaches 99% in 73 of 74 plain addition runs that generalized, and needs only the weights. It fails for multiplication and for a small initial scale. |

## What's in this repository

| Path | Contents |
|---|---|
| `results.ipynb` | **Start here.** Reads `runs/`, prints every number in the report and makes every figure. Runs on a CPU in about a minute. |
| `grok.py` | Trains one model and writes its log and weights. Every setting is a command line flag. |
| `experiments.py` | Lists all 162 runs and runs them over the available GPUs (`--list` prints every command, `--round` picks one round). |
| `kaggle_runs/` | The three Kaggle notebooks that ran everything, with their output. `build_kaggle.py` builds them from the two scripts above. |
| `runs/<group>/<run>/` | For each run: `log.json` (settings, and train and test loss and accuracy, weight norm and Fourier measures every 100 steps), `model.pt` (final weights) and `stdout.txt`. `runs/summary_round*.csv` have one row per run as printed on Kaggle. |
| `results/all_runs.csv` | One row per run with every measure used in the report. |
| `extra/cpu_check/` | The baseline, seed 0, run again on a CPU. |
| `figures/` | The figures, as PDF and PNG. |
| `tools/build_results_nb.py` | Builds `results.ipynb`. |
| `report/` | The LaTeX source and PDF of the report. |

## Quick start

```bash
git clone https://github.com/breeze215/grokking-weight-decay.git
cd grokking-weight-decay
pip install -r requirements.txt

# Every number and figure, from the saved logs (CPU, about a minute)
jupyter nbconvert --to notebook --execute --inplace results.ipynb

# One baseline run (a few minutes on a GPU, about 40 minutes on a CPU)
python grok.py --out runs_new/baseline_s0 --seed 0

# The norm held at 39.8 from the start, with no weight decay (generalizes within about 700 steps)
python grok.py --out runs_new/held_s0 --seed 0 --wd 0 --fix_norm_at 0 --fix_norm_to 39.8 --steps 20000

# Every run of one round (round 1 took 2 h 42 min, round 2 1 h 12 min, round 3 1 h 3 min on two T4s)
python experiments.py --root runs_new --round 1 --workers_per_gpu 2
```

## Setup

| | |
|---|---|
| Task | a + b mod 113 (and a minus b, a times b in a few runs), as the three tokens `a b =`; the model predicts the answer at the last position |
| Data | all 113² = 12,769 pairs; 30% (3,831) for training and the other 8,938 for testing, split at random by the seed |
| Model | one layer transformer without LayerNorm (Nanda et al., 2023): width 128, 4 heads, MLP 512, ReLU, learned positions; 226,688 parameters (64,192 at width 64, 846,592 at width 256) |
| Training | full batch AdamW, learning rate 1e-3, weight decay 1, betas 0.9 and 0.98, 10 warmup steps |
| Steps | 20,000 to 150,000 depending on the experiment; a run stops 2,000 steps after reaching 99% test accuracy |
| Seeds | 0, 1 and 2 for every setting (0 to 4 for the main grid cells); the seed sets both the initialization and the train/test split |
| Compute | Kaggle, two NVIDIA T4s and 4 CPUs (PyTorch 2.11, CUDA 13.0), two runs at a time on each GPU; 19.0 run hours in total |

**Evaluation.** Test accuracy is measured on the 70% of pairs the model never trains on. We use no separate
validation set because we don't tune or select anything: every setting was fixed before its round ran, and we report
every run.

## Experiments

| Round | Group | Runs | What changes |
|---|---|---|---|
| 1 | `grid` | 39 | learning rate 3e-4, 1e-3, 3e-3 × weight decay 0.1, 0.3, 1, 3, plus weight decay 0. The baseline is learning rate 1e-3, weight decay 1. |
| 1 | `frac` | 12 | training fraction 0.2, 0.4, 0.5, 0.7 |
| 1 | `init` | 9 | every initial weight multiplied by 0.5, 2 or 4 |
| 1 | `width` | 6 | width 64 or 256 (MLP 4 × width) |
| 1 | `intervene` | 12 | weight decay off at step 1,000; weight decay only from step 5,000; all weights scaled once at step 1,500 to norm 39.8, with and without weight decay afterwards |
| 2 | `grid` | 24 | learning rates 2e-3 and 5e-3; seeds 3 and 4 for six cells |
| 2 | `long` | 6 | learning rate 3e-4, weight decay 1 and 3, up to 150,000 steps |
| 2 | `fixnorm` | 9 | norm held at 39.8 after every update: from step 1,500 with and without weight decay, and from step 0 without weight decay |
| 2 | `ops` | 6 | subtraction and multiplication |
| 3 | `fixnorm` | 30 | norm held at 15, 25, 32, 50, 60 or 80 from step 0, and at 25, 32, 50 or 60 from step 1,500, without weight decay |
| 3 | `ops` | 9 | subtraction to 100,000 steps; norm held at 39.8 on subtraction and multiplication |

## References

- Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, 2022.
- Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability*, ICLR 2023.
- Liu, Michaud and Tegmark, *Omnigrok: Grokking Beyond Algorithmic Data*, ICLR 2023.
- Lyu et al., *Dichotomy of Early and Late Phase Implicit Biases Can Provably Induce Grokking*, ICLR 2024.
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019.
- The full list is in the report.

## License

MIT (see `LICENSE`).
