"""Builds results.ipynb, which reads runs/ and prints every number and makes every figure in the report."""
import nbformat as nbf

nb = nbf.v4.new_notebook(); C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Results: what sets the delay in grokking?

This notebook only reads the logs in `runs/` (made by `experiments.py` in three rounds on Kaggle, see `kaggle_runs/`),
and it prints every number and makes every figure in the report. It runs on a CPU in about a minute.

A run **memorizes** at the first logged step with at least 99% training accuracy and **generalizes** (groks) at the
first logged step with at least 99% test accuracy. Steps are logged every 100. A run that never reaches 99% test
accuracy within its step limit counts as "did not generalize".
""")
code(r"""
import json, glob, os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
os.makedirs('figures', exist_ok=True); os.makedirs('results', exist_ok=True)
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#222222', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False,
                     'lines.linewidth': 1.6, 'savefig.bbox': 'tight', 'savefig.dpi': 200})
def save(fig, name):
    for ext in ['pdf', 'png']: fig.savefig(f'figures/{name}.{ext}')
    plt.show()
fmt = lambda v: 'none' if v != v else f'{int(v):,}'

L = {}
for f in sorted(glob.glob('runs/*/*/log.json')):
    L[f.split('/')[1] + '/' + f.split('/')[2]] = json.load(open(f))
def H(run): return pd.DataFrame(L[run]['history'])
rows = []
for k, l in L.items():
    c, h = l['config'], pd.DataFrame(l['history'])
    g, m = l['grok_step'], l['memorize_step']
    first = lambda col, t: next((int(s) for s, v in zip(h.step, h[col]) if v >= t), None)
    rows.append(dict(run=k, group=k.split('/')[0], config=k.split('/')[1].rsplit('_s', 1)[0], seed=c['seed'],
                     op=c.get('op', 'add'), lr=c['lr'], wd=c['wd'], frac=c['frac'], init=c['init_scale'],
                     d_model=c['d_model'], fix_norm_at=c.get('fix_norm_at'), fix_norm_to=c.get('fix_norm_to'),
                     steps=c['steps'], memorize=m, grok=g, delay=(g - m) if g else None,
                     norm_at_grok=round(float(h[h.step == g].norm.iloc[0]), 1) if g else None,
                     final_train=round(h.train_acc.iloc[-1], 4), final_test=round(h.test_acc.iloc[-1], 4),
                     fourier_end=round(h.fourier_top10.iloc[-1], 3), fourier_max=round(h.fourier_top10.max(), 3),
                     fourier_0p5=first('fourier_top10', 0.5), fourier_0p6=first('fourier_top10', 0.6),
                     test_0p1=first('test_acc', 0.1), params=l['n_params'], seconds=l['seconds']))
R = pd.DataFrame(rows)
R.to_csv('results/all_runs.csv', index=False)
print(len(R), 'runs;', R.grok.notna().sum(), 'generalized;', 'parameters by width:', dict(R.groupby('d_model').params.first()))
print(R.group.value_counts().to_dict())
L0 = L['grid/lr0.001_wd1_s0']
print(f"modulus p = {L0['config']['p']}, {L0['n_train']} training pairs and {L0['n_test']} test pairs")
# plain runs: AdamW training with no norm holding or rescaling
NAT = R[~R.group.isin(['intervene', 'fixnorm']) & ~R.config.str.contains('fix')]
""")

md("""
## 1. Reproducing grokking (baseline)
a + b mod 113, one layer transformer (width 128, 4 heads, MLP 512), full batch AdamW with learning rate 1e-3 and weight
decay 1, 30% of the pairs for training. Seeds 0 to 4 (each seed also changes the train/test split).
""")
code(r"""
base = [f'grid/lr0.001_wd1_s{s}' for s in range(3)]
b5 = R[R.config.eq('lr0.001_wd1') & R.group.eq('grid')].sort_values('seed')
print(b5[['run', 'memorize', 'grok', 'delay', 'norm_at_grok', 'final_test']].to_string(index=False))
print(f'median step of generalizing over the 5 seeds: {b5.grok.median():,.0f}')
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
for i, r in enumerate(base):
    h = H(r); c = SERIES[i]
    ax[0].plot(h.step, h.train_acc, color=c, lw=1, ls=':'); ax[0].plot(h.step, h.test_acc, color=c, label=f'seed {i}')
    ax[1].plot(h.step, h.norm, color=c)
    ax[2].plot(h.step, h.fourier_top10, color=c)
ax[0].set(xscale='log', xlabel='step', ylabel='accuracy', title='Train (dotted) and test accuracy')
ax[1].set(xscale='log', xlabel='step', ylabel='total weight norm', title='Weight norm')
ax[2].set(xscale='log', xlabel='step', ylabel='share of embedding power', title='Top 10 Fourier frequencies')
ax[0].legend(loc='center left'); fig.tight_layout(); save(fig, 'fig_baseline')
""")

md("""
## 2. Learning rate × weight decay
If the delay were set only by how fast weight decay shrinks the weights, it would depend on the product
learning rate × weight decay (AdamW shrinks every weight by that fraction each step). For learning rate 3e-4 with
weight decay 1 and 3 we use the 150,000 step runs (group `long`) in place of the 60,000 step ones; the same seeds behave
the same way in both. A cell's median is defined when more than half of its seeds generalized (a run that did not
generalize counts as slower than any that did).
""")
code(r"""
G = NAT[(NAT.group.isin(['grid', 'long'])) & (NAT.op == 'add')].copy()
G = G[~((G.group == 'grid') & (G.lr == 3e-4) & G.wd.isin([1.0, 3.0]))]          # replaced by the long runs
G['product'] = G.lr * G.wd
def cell_median(v):
    v = np.sort(np.where(np.isnan(v), np.inf, v)); m = v[len(v) // 2] if len(v) % 2 else np.inf
    return m if np.isfinite(m) and (np.isfinite(v).sum() > len(v) / 2) else np.nan
cells = G.groupby(['lr', 'wd']).grok.agg(lambda s: cell_median(s.values.astype(float))).rename('median')
counts = G.groupby(['lr', 'wd']).grok.agg(lambda s: f'{s.notna().sum()}/{len(s)}')
tab = pd.DataFrame({'median': cells, 'n': counts}).apply(lambda r: f"{fmt(r['median'])} ({r.n})", axis=1).unstack()
print('median step of generalizing (runs that generalized / runs):'); print(tab.to_string())

ok = cells[cells.notna() & (cells.index.get_level_values('wd') > 0)]
X = np.c_[np.ones(len(ok)), np.log(ok.index.get_level_values('lr')), np.log(ok.index.get_level_values('wd'))]
coef = np.linalg.lstsq(X, np.log(ok.values.astype(float)), rcond=None)[0]
rng = np.random.default_rng(0); B = []
groups = {k: d.grok.values.astype(float) for k, d in G.groupby(['lr', 'wd'])}
for _ in range(5000):
    y = np.array([cell_median(rng.choice(groups[k], len(groups[k]))) for k in ok.index])
    keep = np.isfinite(y)
    if keep.sum() >= 4: B.append(np.linalg.lstsq(X[keep], np.log(y[keep]), rcond=None)[0])
B = np.array(B); ci = lambda v: np.percentile(v, [2.5, 97.5]).round(2)
print(f'\nfit on the medians of the {len(ok)} cells where more than half the seeds generalized:')
print(f'  steps to generalize ~ lr^{coef[1]:.2f} x wd^{coef[2]:.2f}')
print(f'  95% intervals (seeds resampled within each cell, {len(B)} resamples): lr exponent {ci(B[:, 1])}, '
      f'wd exponent {ci(B[:, 2])}, difference {ci(B[:, 1] - B[:, 2])}')
print('  If only the product mattered, the two exponents would be equal.')
print('\nruns per cell:', G.groupby(['lr', 'wd']).size().to_dict())

# Direct test: within groups of cells with (nearly) the same product, is the larger learning rate faster?
DIAG = {'about 3e-4': [(3e-3, 0.1), (1e-3, 0.3), (3e-4, 1.0)], 'about 1e-3': [(3e-3, 0.3), (1e-3, 1.0), (3e-4, 3.0)],
        'about 3e-3': [(3e-3, 1.0), (1e-3, 3.0)]}
D = []
for name, cs in DIAG.items():
    d = G[[(a, b) in cs for a, b in zip(G.lr, G.wd)]]
    D.append((d.lr.values, d.grok.fillna(1e9).values))       # a run that did not generalize counts as slowest
    print(f'product {name}:', {f'lr {a:g}, wd {b:g}': sorted(int(v) if v == v else -1 for v in G[(G.lr == a) & (G.wd == b)].grok) for a, b in cs})
def net(D):
    return sum(int((np.sign(y[None, :] - y[:, None]) * (x[:, None] > x[None, :])).sum()) for x, y in D)
pairs = sum(int((x[:, None] > x[None, :]).sum()) for x, _ in D); obs = net(D)
perm = np.array([net([(x, rng.permutation(y)) for x, y in D]) for _ in range(20000)])
print(f'pairs of runs with different learning rates in the same group: {pairs}; the larger learning rate was faster in '
      f'{(pairs + obs) // 2} and slower in {(pairs - obs) // 2}; one sided permutation p = {((perm >= obs).sum() + 1) / (len(perm) + 1):.4f}')

LRS = sorted(G.lr.unique())
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for i, lr in enumerate(LRS):
    d = G[(G.lr == lr) & (G.wd > 0)]; c = SERIES[i]
    gr, ng = d[d.grok.notna()], d[d.grok.isna()]
    ax[0].scatter(gr['product'], gr.grok, color=c, s=14, label=f'lr {lr:g}', zorder=3)
    ax[0].scatter(ng['product'] * np.exp(rng.uniform(-.08, .08, len(ng))), [2.3e5] * len(ng), facecolor='none',
                  edgecolor=c, s=14, zorder=3)
    med = cells.xs(lr, level='lr'); med = med[med.index > 0].dropna()
    ax[1].plot(med.index, med.values, marker='o', ms=3.5, color=c, label=f'lr {lr:g}')
ax[0].axhline(1.6e5, color=INK2, lw=0.6, ls='--'); ax[0].text(3.2e-5, 2.6e5, 'did not generalize', color=INK2, fontsize=7)
ax[0].set(xscale='log', yscale='log', xlabel='learning rate × weight decay', ylabel='step of generalizing',
          title='Each run, by learning rate', ylim=(300, 4e5))
ax[1].set(xscale='log', yscale='log', xlabel='weight decay', ylabel='median step of generalizing',
          title='Median over seeds, by learning rate')
ax[0].legend(loc='lower left', fontsize=6.5); ax[1].legend(loc='lower left', fontsize=6.5); fig.tight_layout(); save(fig, 'fig_grid')
""")

md("## 3. Training fraction, initial weight scale and width")
code(r"""
def summary(group, key):
    d = pd.concat([R[R.group == group], R[R.run.isin(base)]])
    return d.groupby(key).agg(generalized=('grok', lambda s: f'{s.notna().sum()}/{len(s)}'), median_step=('grok', 'median'),
                              steps=('grok', lambda s: sorted(int(v) if v == v else -1 for v in s)))
for group, key in [('frac', 'frac'), ('init', 'init'), ('width', 'd_model')]:
    print(f'--- {key} (the baseline is frac 0.3, init 1, width 128; -1 = did not generalize; baseline seeds 0 to 2)')
    print(summary(group, key).to_string(), '\n')
for a in [0.5, 1, 2, 4]:
    runs = [f'init/init{a:g}_s{s}' for s in range(3)] if a != 1 else base
    print(f'init {a}: norm at step 0 {np.mean([H(r).norm.iloc[0] for r in runs]):.1f}, at step 3,000 '
          f'{[round(float(H(r).set_index("step").norm[3000]), 1) for r in runs]}')

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
for a, (group, key, label) in zip(ax, [('frac', 'frac', 'training fraction'), ('init', 'init', 'initial weight scale'),
                                       ('width', 'd_model', 'model width')]):
    d = pd.concat([R[R.group == group], R[R.run.isin(base)]])
    for _, r in d.iterrows():
        if r.grok == r.grok: a.scatter(r[key], r.grok, color=SERIES[0], s=14, zorder=3)
        else: a.scatter(r[key], 7e4, facecolor='none', edgecolor=SERIES[1], s=14, zorder=3)
    med = d.groupby(key).grok.median(); a.plot(med.index, med.values, color=SERIES[0], lw=1)
    a.axhline(6e4, color=INK2, lw=0.6, ls='--')
    a.set(yscale='log', xlabel=label, ylim=(100, 1.1e5))
    if key in ('init', 'd_model'): a.set_xscale('log', base=2)
ax[0].set_ylabel('step of generalizing'); ax[0].set_title('Training fraction'); ax[1].set_title('Initial weight scale')
ax[2].set_title('Model width'); ax[0].text(0.21, 6e4 * 1.15, 'did not generalize', color=INK2, fontsize=7)
fig.tight_layout(); save(fig, 'fig_frac_init_width')
""")

md("""
## 4. Weight decay switches, rescaling once, and holding the norm fixed
All runs use the baseline settings, seeds 0 to 2. **wd off at 1,000**: weight decay set to 0 after the model has
memorized. **wd on at 5,000**: no weight decay until step 5,000. **rescale at 1,500**: at step 1,500 every weight is
multiplied by one factor so the total norm equals 39.8, the median norm at which the baseline runs generalized.
**hold at 1,500**: from step 1,500 the weights are rescaled to norm 39.8 after every update. **hold from 0, no wd**:
the norm is held at 39.8 from the first step and weight decay is never used.
""")
code(r"""
target = np.median([R.set_index('run').norm_at_grok[r] for r in base])
print(f'norm the baseline runs (seeds 0 to 2) have when they generalize (median): {target:.1f}')
names = {'grid/lr0.001_wd1': 'baseline', 'intervene/wdoff1000': 'wd off at 1,000', 'intervene/wdon5000': 'wd on at 5,000',
         'intervene/rescale1500': 'rescale at 1,500', 'intervene/rescale1500_wdoff': 'rescale at 1,500, then wd off',
         'fixnorm/fix1500': 'hold norm from 1,500', 'fixnorm/fix1500_wdoff': 'hold norm from 1,500, wd off',
         'fixnorm/fix0_wd0': 'hold norm from 0, no wd'}
t = []
for k, n in names.items():
    d = R[R.run.isin([f'{k}_s{s}' for s in range(3)])]
    t.append(dict(setting=n, generalized=f'{d.grok.notna().sum()}/3', memorized=sorted(int(v) for v in d.memorize),
                  generalized_at=sorted(int(v) if v == v else -1 for v in d.grok),
                  mean_step=round(d.grok.mean()) if d.grok.notna().all() else None,
                  final_norm=round(d.apply(lambda r: L[r.run]['final']['norm'], axis=1).mean(), 1)))
print(pd.DataFrame(t).to_string(index=False))
for s in range(3):
    h0 = H(f'intervene/rescale1500_s{s}').set_index('step')
    print(f'rescale seed {s}: norm at 1,400 {h0.norm[1400]:.1f}; right after rescaling {h0.norm[1500]:.1f} '
          f'(train accuracy {h0.train_acc[1500]:.2f}); 100 steps later {h0.norm[1600]:.1f} (train accuracy {h0.train_acc[1600]:.2f}); '
          f'step 3,000 {h0.norm[3000]:.1f}')
for s in range(3):
    h1 = H(f'fixnorm/fix1500_wdoff_s{s}').set_index('step')
    print(f'hold from 1,500, wd off, seed {s}: train accuracy at 1,500 {h1.train_acc[1500]:.2f}, 1,600 {h1.train_acc[1600]:.2f}; '
          f'test accuracy at 1,600 {h1.test_acc[1600]:.2f}, 1,800 {h1.test_acc[1800]:.2f}, 2,000 {h1.test_acc[2000]:.2f}')

show = ['grid/lr0.001_wd1', 'intervene/wdoff1000', 'intervene/wdon5000', 'intervene/rescale1500',
        'fixnorm/fix1500_wdoff', 'fixnorm/fix0_wd0']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for i, k in enumerate(show):
    h = H(k + '_s0'); c = SERIES[i]
    ax[0].plot(h.step, h.test_acc, color=c, label=names[k]); ax[1].plot(h.step, h.norm, color=c)
ax[1].axhline(target, color=INK2, lw=0.6, ls='--'); ax[1].text(120, target - 6, 'norm 39.8', color=INK2, fontsize=7)
ax[0].set(xscale='log', xlabel='step', ylabel='test accuracy', title='Test accuracy (seed 0)')
ax[1].set(xscale='log', xlabel='step', ylabel='total weight norm', title='Weight norm (seed 0)')
ax[0].legend(loc='upper left', fontsize=6.5); fig.tight_layout(); save(fig, 'fig_interventions')
""")

md("""
## 5. Which norms work? (round 3)
The norm is held fixed at one value, without weight decay, either from the first step or from step 1,500 (after the
model has memorized). The value 39.8 comes from round 2.
""")
code(r"""
F = R[R.group.eq('fixnorm') & R.op.eq('add')].copy()
F = F[(F.fix_norm_at == 0) | F.config.str.contains('wdoff')]
F['start'] = np.where(F.fix_norm_at == 0, 'from step 0', 'from step 1,500')
sweep = F.groupby(['start', 'fix_norm_to']).agg(generalized=('grok', lambda s: f'{s.notna().sum()}/{len(s)}'),
        memorized=('memorize', lambda s: sorted(int(v) if v == v else -1 for v in s)),
        generalized_at=('grok', lambda s: sorted(int(v) if v == v else -1 for v in s)),
        final_train=('final_train', 'mean'), final_test=('final_test', 'mean'))
print(sweep.to_string())
if F.fix_norm_to.nunique() > 1:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for i, (st, d) in enumerate(F.groupby('start')):
        c = SERIES[i]
        for _, r in d.iterrows():
            if r.grok == r.grok: ax[0].scatter(r.fix_norm_to, r.grok, color=c, s=14, zorder=3)
            else: ax[0].scatter(r.fix_norm_to, 3e4, facecolor='none', edgecolor=c, s=14, zorder=3)
        med = d.groupby('fix_norm_to').grok.median(); ax[0].plot(med.index, med.values, color=c, lw=1, label=st)
        acc = d.groupby('fix_norm_to').final_test.mean(); ax[1].plot(acc.index, acc.values, color=c, marker='o', ms=3.5, label=st)
        tr = d.groupby('fix_norm_to').final_train.mean(); ax[1].plot(tr.index, tr.values, color=c, lw=1, ls=':')
    ax[0].axhline(2.2e4, color=INK2, lw=0.6, ls='--'); ax[0].text(52, 3.9e4, 'did not generalize', color=INK2, fontsize=7)
    ax[0].set(yscale='log', xlabel='norm held fixed', ylabel='step of generalizing', title='When it generalizes', ylim=(200, 6e4))
    ax[1].set(xlabel='norm held fixed', ylabel='accuracy at the end', title='Final train (dotted) and test accuracy', ylim=(-0.03, 1.03))
    ax[0].legend(loc='lower right', fontsize=7); fig.tight_layout(); save(fig, 'fig_norm_sweep')
""")

md("## 6. The norm when runs generalize on their own")
code(r"""
g = NAT[NAT.grok.notna()]
print(f'norm at the step of generalizing, over all {len(g)} plain AdamW runs that generalized: min {g.norm_at_grok.min()}, '
      f'median {g.norm_at_grok.median()}, max {g.norm_at_grok.max()}')
print(g[g.group.isin(['grid', 'long'])].groupby('wd').norm_at_grok.median().rename('median norm at generalizing, by weight decay').to_string())
p = NAT[NAT.group.eq('grid') & NAT.lr.eq(1e-3)]
for wd, d in p.groupby('wd'):
    v = [float(H(r).set_index('step').norm.get(3000, np.nan)) for r in d.run]
    print(f'lr 1e-3, wd {wd:g}: norm at step 3,000 (during the wait), mean {np.nanmean(v):.1f}')
""")

md("## 7. Other operations")
code(r"""
O = R[(R.group == 'ops') | R.run.isin(base)].copy()
O['setting'] = O.op + np.where(O.config.str.contains('fix'), ', norm held at 39.8 from 0, no wd',
                               np.where(O.config.str.contains('long'), ', 100,000 steps', ''))
print(O.groupby('setting').agg(generalized=('grok', lambda s: f'{s.notna().sum()}/{len(s)}'),
      generalized_at=('grok', lambda s: sorted(int(v) if v == v else -1 for v in s)),
      step_limit=('steps', 'max')).to_string())
""")

md("""
## 8. Seeing it coming: Fourier concentration of the embedding
Nanda et al. (2023) showed the model ends up representing each number through a few Fourier frequencies. We track
the share of the embedding's power in its 10 largest frequencies, which needs only the weights, and compare when it
passes 0.5 with when test accuracy reaches 99%, and with an indicator that needs test data (test accuracy passing
10%). We use the plain AdamW runs on addition (no norm holding or rescaling).
""")
code(r"""
A = NAT[NAT.op.eq('add')]
g = A[A.grok.notna()].copy(); n = A[A.grok.isna()]
print(f'runs that did not generalize: {len(n)}; highest Fourier share any of them reached: {n.fourier_max.max()}')
print(f'runs that generalized: {len(g)}; lowest Fourier share at the end: {g.fourier_end.min()}')
for col, name in [('fourier_0p5', 'Fourier share passes 0.5'), ('fourier_0p6', 'Fourier share passes 0.6'), ('test_0p1', 'test accuracy passes 10%')]:
    lead = g.grok - g[col]
    r = np.corrcoef(np.log(g[col].clip(lower=100)), np.log(g.grok))[0, 1]
    print(f'{name:28s}: before the 99% step in {(lead > 0).sum()}/{len(g)} runs, median {int(lead.median())} steps '
          f'({(lead / g.grok).median():.0%} of the time to generalize) earlier, correlation of log steps {r:.2f}')
print('initial scale 0.5:'); print(g[g.init < 1][['run', 'fourier_0p5', 'grok']].to_string(index=False))
oth = R[R.group.eq('ops') & ~R.config.str.contains('fix')]
print('other operations (plain AdamW):'); print(oth[['run', 'grok', 'fourier_0p5', 'fourier_max']].to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
small = g.init < 1
ax[0].scatter(g[~small].fourier_0p5, g[~small].grok, s=10, color=SERIES[0], zorder=3, label='all other runs')
ax[0].scatter(g[small].fourier_0p5, g[small].grok, s=14, color=SERIES[1], marker='D', zorder=3, label='initial scale 0.5')
ax[0].legend(loc='upper left', fontsize=7)
lim = [100, 2e5]; ax[0].plot(lim, lim, color=INK2, lw=0.8, ls='--'); ax[0].text(2e2, 1.3e2, 'same step', color=INK2, fontsize=7)
ax[0].set(xscale='log', yscale='log', xlim=lim, ylim=lim, xlabel='step when Fourier share passes 0.5',
          ylabel='step of 99% test accuracy', title=f'Every plain run that generalized ({len(g)})')
for i, rr in enumerate(['grid/lr0.001_wd1_s0', 'grid/lr0.001_wd0.3_s0', 'grid/lr0.001_wd0.1_s0', 'grid/lr0.001_wd0_s0']):
    h = H(rr); ax[1].plot(h.step, h.fourier_top10, color=SERIES[i], label=rr.split('/')[1].replace('lr0.001_', '').replace('_s0', '').replace('wd', 'wd '))
ax[1].axhline(0.5, color=INK2, lw=0.6, ls='--')
ax[1].set(xscale='log', xlabel='step', ylabel='top 10 Fourier share', title='Learning rate 0.001, seed 0, by weight decay')
ax[1].legend(loc='upper left', fontsize=7); fig.tight_layout(); save(fig, 'fig_fourier')
""")

md("## 9. Failures and instabilities")
code(r"""
print('plain AdamW runs that did not generalize, by setting:')
print(NAT[NAT.grok.isna()].groupby(['group', 'config']).size().to_string())
bad = R[(R.grok.notna()) & (R.final_test < 0.99)]
print('\nruns that generalized but ended below 99% test accuracy:'); print(bad[['run', 'grok', 'final_train', 'final_test']].to_string(index=False))
drops = NAT.apply(lambda r: int((np.diff(H(r.run).train_acc) < -0.2).sum()), axis=1)
print(f'\nplain runs whose training accuracy dropped by more than 0.2 between two logged steps: {int((drops > 0).sum())} of {len(NAT)}')
print(NAT[drops > 0].config.value_counts().to_dict())
""")

md("""
## 10. Reproducibility
To see how much the exact step of generalizing can move, we ran the baseline (seed 0) a second time on a CPU, with
the same code. Its log is in `extra/cpu_check/log.json`. We also have two GPU runs of each seed at learning rate 3e-4
with weight decay 1 and 3: the first in round 1 with a 60,000 step limit, and the second in round 2 with a 150,000
step limit. Below we compare the two runs in each case.
""")
code(r"""
c = json.load(open('extra/cpu_check/log.json')); g0 = L['grid/lr0.001_wd1_s0']
print(f"CPU: memorized at {c['memorize_step']}, generalized at {c['grok_step']}; GPU (Kaggle T4): memorized at {g0['memorize_step']}, generalized at {g0['grok_step']}")
for wd in [1, 3]:
    for s in range(3):
        a, b = L[f'grid/lr0.0003_wd{wd}_s{s}']['grok_step'], L[f'long/lr0.0003_wd{wd}_s{s}']['grok_step']
        print(f'lr 3e-4, wd {wd}, seed {s}: first run {fmt(a if a else np.nan)} (limit 60,000), second run {fmt(b if b else np.nan)} (limit 150,000)')
""")

md("## 11. Every run")
code(r"""
print(R[['run', 'memorize', 'grok', 'delay', 'norm_at_grok', 'final_train', 'final_test', 'fourier_end', 'seconds']].to_string(index=False))
print(f"\ntotal GPU time: {R.seconds.sum() / 3600:.1f} run hours on Kaggle, which gives two T4 GPUs; we ran two runs on each GPU at the same time, so four ran at once")
""")

nbf.write(nb, 'results.ipynb'); print('wrote results.ipynb')
