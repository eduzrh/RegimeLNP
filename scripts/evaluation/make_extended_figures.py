import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import WORK_ROOT, PRED
R = Path(WORK_ROOT) / 'results'; FIG = Path(WORK_ROOT) / 'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})

ed = pd.read_csv(R / 'extended_metrics_selected.csv')
protos = ['cross_amine', 'strict_headgroup', 'agile', 'loso', 'cross_scaffold']
plabs = ['Cross-amine', 'Strict', 'AGILE', 'LOSO', 'Cross-scaffold']

fig = plt.figure(figsize=(13.2, 3.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.75], wspace=0.30)
# panel A: fractional NDCG cutoff curves (protocol macro average)
ax = fig.add_subplot(gs[0, 0])
xs = [5, 10, 20, 30]
for col, label, color, ls in [('final', 'RegimeLNP-final', '#2b6cb0', '-'),
                              ('reference', 'RegimeLNP-reference', '#718096', '--'),
                              ('refit_best', 'Best matched refit', '#dd6b20', '-.')]:
    ys = [ed[ed.metric == f'ndcg{s}p'][col].mean() for s in xs]
    ax.plot(xs, ys, marker='o', ms=4, lw=1.6, color=color, ls=ls, label=label)
    for x, yy in zip(xs, ys):
        if col == 'final':
            ax.text(x, yy + 0.012, f'{yy:.3f}', ha='center', fontsize=6.5, color=color)
ax.set_xticks(xs); ax.set_xticklabels([f'{x}%' for x in xs])
ax.set_xlabel('Within-group top-tail cutoff'); ax.set_ylabel('NDCG (protocol macro)')
ax.set_title('(a) NDCG@cutoff sensitivity', fontsize=9)
ax.set_ylim(0.55, 0.88); ax.legend(frameon=False, fontsize=6.5, loc='lower right')

# panel B: fixed top-k item NDCG (protocol macro average)
ax = fig.add_subplot(gs[0, 1])
xs = [5, 10, 20]
for col, label, color, ls in [('final', 'RegimeLNP-final', '#2b6cb0', '-'),
                              ('reference', 'RegimeLNP-reference', '#718096', '--'),
                              ('refit_best', 'Best matched refit', '#dd6b20', '-.')]:
    ys = [ed[ed.metric == f'ndcg{s}k'][col].mean() for s in xs]
    ax.plot(xs, ys, marker='s', ms=4, lw=1.6, color=color, ls=ls, label=label)
    for x, yy in zip(xs, ys):
        if col == 'final':
            ax.text(x, yy + 0.012, f'{yy:.3f}', ha='center', fontsize=6.5, color=color)
ax.set_xticks(xs); ax.set_xticklabels([f'@{x}' for x in xs])
ax.set_xlabel('Fixed top-k items'); ax.set_ylabel('NDCG (protocol macro)')
ax.set_title('(b) Fixed top-k NDCG', fontsize=9)
ax.set_ylim(0.55, 0.88); ax.legend(frameon=False, fontsize=6.5, loc='lower right')

# panel C: relative improvement over best matched refit (%)
ax = fig.add_subplot(gs[0, 2])
mets = ['ndcg5p', 'ndcg10p', 'ndcg20p', 'ndcg30p', 'ndcg5k', 'ndcg20k',
        'hr10p', 'hr20p', 'ef20p', 'kendall', 'mae']
mlabs = ['NDCG\n@5%', 'NDCG\n@10%', 'NDCG\n@20%', 'NDCG\n@30%', 'NDCG\n@5', 'NDCG\n@20',
         'HR\n@10%', 'HR\n@20%', 'EF\n@20%', 'Kendall\nτ', 'z-MAE\n(↓)']
mat = np.zeros((len(protos), len(mets)))
for i, p in enumerate(protos):
    for j, m in enumerate(mets):
        r = ed[(ed.protocol == p) & (ed.metric == m)].iloc[0]
        if m in ['rmse', 'mae']:
            mat[i, j] = 100 * (r.refit_best - r.final) / r.refit_best
        else:
            mat[i, j] = 100 * (r.final - r.refit_best) / r.refit_best
im = ax.imshow(mat, aspect='auto', cmap='Greens', vmin=0, vmax=max(10, np.nanmax(mat)))
ax.set_xticks(range(len(mets))); ax.set_xticklabels(mlabs, fontsize=6.2)
ax.set_yticks(range(len(protos))); ax.set_yticklabels(plabs, fontsize=7.5)
for i in range(len(protos)):
    for j in range(len(mets)):
        ax.text(j, i, f'+{mat[i,j]:.1f}%', ha='center', va='center', fontsize=5.6,
                color='white' if mat[i, j] > np.nanmax(mat) * 0.62 else 'black')
ax.set_title('(c) final relative gain over best matched refit (%)', fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label='relative gain (%)')
plt.tight_layout()
plt.savefig(FIG / 'fig_extended_metrics.png', dpi=300, bbox_inches='tight')
plt.savefig(FIG / 'fig_extended_metrics.pdf', bbox_inches='tight')
plt.close()
print('written', FIG / 'fig_extended_metrics.png')
