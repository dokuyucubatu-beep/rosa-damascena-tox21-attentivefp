# -*- coding: utf-8 -*-
"""Adim 7: calisma bilesikleri icin tahmin tablosu (Table 5 yerine), AD notlari, sekiller."""
import os, sys, json, glob
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import TASKS, RUNS, OUT, DATA, ROOT, STUDY_ORDER, load_split

FIG = f'{ROOT}/figures'; os.makedirs(FIG, exist_ok=True)
OI = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442', blue='#0072B2', verm='#D55E00', pink='#CC79A7')
DCOL = dict(scaffold=OI['blue'], random=OI['orange'], cluster=OI['green'])
DLAB = dict(scaffold='Scaffold-balanced split', random='Random split', cluster='Similarity-cluster split')
SHORT = [t.replace('NR-', '').replace('SR-', '') for t in TASKS]


def study_predictions(design):
    comp = pd.read_csv(f'{DATA}/compounds.csv'); study = pd.read_csv(f'{DATA}/study_compounds.csv')
    key2idx = {k: i for i, k in enumerate(comp['key'])}
    Y = comp[TASKS].to_numpy(np.float32)
    runs = sorted(glob.glob(f'{RUNS}/{design}_s*/study.npz'))
    probs, parts = [], []
    for f in runs:
        seed = int(os.path.basename(os.path.dirname(f)).split('_s')[1]); sp = load_split(design, seed)
        pos = {**{i: 'train' for i in sp['train']}, **{i: 'valid' for i in sp['valid']}, **{i: 'test' for i in sp['test']}}
        probs.append(np.load(f)['prob'])
        parts.append([pos.get(key2idx.get(k), 'not_in_tox21') if k in key2idx else 'not_in_tox21' for k in study['key']])
    return np.array(probs), np.array(parts), study, comp, Y, key2idx


def main():
    perf = pd.read_csv(f'{OUT}/performance_summary.csv'); bytask = pd.read_csv(f'{OUT}/performance_by_task.csv')
    roc = json.load(open(f'{OUT}/roc_curves_mean_sd.json'))
    ad = pd.read_csv(f'{OUT}/ad_study_compounds.csv')
    # ---- tahmin tablosu
    md = ['# Predicted Tox21 activity scores (probability scale) for the eight phytochemicals', '',
          'Values: mean ± SD over the 7 independent model runs of each partitioning design (SD = spread across runs, ddof=1; it describes model-run variability, not a statistical replicate). '
          'The output is a model score on the probability scale of the Tox21 assay-activity label; it is not a probability of toxicity, a potency or a safety statement.', '',
          '"AD consensus" = number of runs (of 7) in which the compound lies inside both the similarity-based and the embedding-based applicability domain, each defined from that run\'s own training set. '
          '"in Tox21" = whether the standardized structure occurs in the Tox21 data and, if so, in how many runs it was a training / validation / test compound.', '']
    for design in ['scaffold', 'random', 'cluster']:
        if not glob.glob(f'{RUNS}/{design}_s*/study.npz'):
            continue
        P, parts, study, comp, Y, key2idx = study_predictions(design)
        rows = []
        for i, name in enumerate(study['name']):
            for t, task in enumerate(TASKS):
                rows.append(dict(design=design, compound=name, task=task, mean=float(P[:, i, t].mean()), sd=float(P[:, i, t].std(ddof=1)),
                                 min=float(P[:, i, t].min()), max=float(P[:, i, t].max()), n_runs=len(P)))
        long = pd.DataFrame(rows); long.to_csv(f'{OUT}/study_predictions_{design}_long.csv', index=False)
        wide = long.assign(txt=lambda d: d['mean'].map('{:.2f}'.format) + '±' + d['sd'].map('{:.2f}'.format)).pivot(index='compound', columns='task', values='txt').loc[STUDY_ORDER, TASKS]
        wide.to_csv(f'{OUT}/study_predictions_{design}_table.csv')
        a = ad[ad.design == design].set_index('compound')
        md += [f'## {DLAB[design]}', '', '| Compound | ' + ' | '.join(SHORT) + ' | AD consensus (runs inside) | in Tox21 |', '|' + '---|' * (len(TASKS) + 3)]
        for name in STUDY_ORDER:
            i = list(study['name']).index(name)
            inn = f"{int(a.loc[name, 'consensus_in_runs'])}/{int(a.loc[name, 'n_runs'])}" if name in a.index else 'n/a'
            part_counts = pd.Series(parts[:, i]).value_counts().to_dict()
            tox = 'no' if 'not_in_tox21' in part_counts else 'yes (' + ', '.join(f'{k} {part_counts[k]}/{len(parts)}' for k in ('train', 'valid', 'test') if k in part_counts) + ')'
            md.append(f'| {name.replace("_", " ")} | ' + ' | '.join(wide.loc[name, TASKS]) + f' | {inn} | {tox} |')
        lc = pd.read_csv(f'{DATA}/label_counts.csv').set_index('task')
        md.append('| *Tox21 active fraction (all labelled compounds)* | ' + ' | '.join(f"{lc.loc[t, 'pos_fraction']:.2f}" for t in TASKS) + ' | | |')
        md.append('')
        # Tox21'de bulunan bilesikler: deneysel etiket + tahminin bolme durumu
        for i, k in enumerate(study['key']):
            if k in key2idx:
                j = key2idx[k]; lab = {t: ('NA' if np.isnan(Y[j, c]) else int(Y[j, c])) for c, t in enumerate(TASKS)}
                held = parts[:, i] != 'train'
                md += [f'*{study["name"][i].replace("_", " ")}* is present in Tox21 (after standardization); in {int((~held).sum())}/{len(parts)} runs it was a training compound '
                       f'(its prediction is then not an out-of-sample prediction). Tox21 experimental labels: ' + ', '.join(f'{t.replace("NR-", "").replace("SR-", "")}={v}' for t, v in lab.items()) + '.', '']
        if design == 'scaffold':
            fig, ax = plt.subplots(figsize=(10.5, 4.6))
            M = np.array([[long[(long.compound == n) & (long.task == t)]['mean'].iloc[0] for t in TASKS] for n in STUDY_ORDER])
            Sd = np.array([[long[(long.compound == n) & (long.task == t)]['sd'].iloc[0] for t in TASKS] for n in STUDY_ORDER])
            im = ax.imshow(M, cmap='viridis', vmin=0, vmax=1, aspect='auto')
            ax.set_xticks(range(len(TASKS)), SHORT, rotation=35, ha='right'); ax.set_yticks(range(len(STUDY_ORDER)), [n.replace('_', ' ') for n in STUDY_ORDER])
            for r in range(M.shape[0]):
                for c in range(M.shape[1]):
                    ax.text(c, r, f'{M[r, c]:.2f}', ha='center', va='center', fontsize=7.5, color='white' if M[r, c] < 0.6 else 'black')
            for r, n in enumerate(STUDY_ORDER):
                if n in a.index:
                    ax.annotate(f"{int(a.loc[n, 'consensus_in_runs'])}/{int(a.loc[n, 'n_runs'])}", xy=(1.012, r), xycoords=('axes fraction', 'data'), ha='left', va='center', fontsize=9, annotation_clip=False)
            ax.annotate('inside AD', xy=(1.012, -0.95), xycoords=('axes fraction', 'data'), ha='left', va='center', fontsize=8, annotation_clip=False)
            cb = fig.colorbar(im, ax=ax, pad=0.13); cb.set_label('Predicted activity score (mean of 7 runs)')
            ax.set_title('Right column: number of runs (of 7) in which the compound is inside the consensus applicability domain', fontsize=8.5, loc='left')
            fig.tight_layout(); fig.savefig(f'{FIG}/fig_predictions_heatmap_scaffold.png', dpi=300); fig.savefig(f'{FIG}/fig_predictions_heatmap_scaffold.pdf'); plt.close(fig)
    open(f'{OUT}/study_predictions_tables.md', 'w', encoding='utf-8').write('\n'.join(md))
    # ---- ROC egrileri (birincil tasarim) + rastgele bolme karsilastirmasi
    fig, axs = plt.subplots(3, 4, figsize=(11, 8.2), sharex=True, sharey=True)
    for ax, task in zip(axs.ravel(), TASKS):
        for design in ['random', 'scaffold']:
            if design in roc and task in roc[design]['tasks']:
                g = roc[design]['tasks'][task]; x = np.array(roc[design]['fpr']); m, s = np.array(g['mean']), np.array(g['sd'])
                ax.plot(x, m, color=DCOL[design], lw=1.6, ls='-' if design == 'scaffold' else '--', label=DLAB[design])
                ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=DCOL[design], alpha=0.18, lw=0)
        ax.plot([0, 1], [0, 1], color='0.6', lw=0.8, ls=':')
        r = bytask[bytask.task == task].set_index('design')
        txt = '\n'.join(f"{d[:4].capitalize()}: {r.loc[d, 'test_auc_mean']:.2f}±{r.loc[d, 'test_auc_sd']:.2f}" for d in ['scaffold', 'random'] if d in r.index)
        ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5)
        ax.set_title(task, fontsize=9)
    for ax in axs[-1]:
        ax.set_xlabel('False positive rate', fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel('True positive rate', fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f'{FIG}/fig_roc_scaffold_vs_random.png', dpi=300); fig.savefig(f'{FIG}/fig_roc_scaffold_vs_random.pdf'); plt.close(fig)
    # ---- tasarimlar arasi gorev bazli AUC
    fig, ax = plt.subplots(figsize=(10.5, 4.2)); w = 0.26
    for k, design in enumerate(['scaffold', 'random', 'cluster']):
        r = bytask[bytask.design == design]
        if r.empty:
            continue
        r = r.set_index('task').loc[TASKS]
        ax.bar(np.arange(len(TASKS)) + (k - 1) * w, r['test_auc_mean'], w, yerr=r['test_auc_sd'], color=DCOL[design], label=DLAB[design], capsize=2, error_kw=dict(lw=0.8))
    ax.set_xticks(range(len(TASKS)), SHORT, rotation=35, ha='right'); ax.set_ylim(0.5, 1.0); ax.set_ylabel('Test ROC-AUC (mean ± SD, 7 runs)')
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.12)); fig.tight_layout()
    fig.savefig(f'{FIG}/fig_auc_by_task_designs.png', dpi=300); fig.savefig(f'{FIG}/fig_auc_by_task_designs.pdf'); plt.close(fig)
    # benzerlik-AUC sekli (fig_auc_vs_similarity) 10_supplementary_analyses.py'de, makaledeki Tablo Y ile ayni gorev-eslestirmeli degerlerle uretilir
    print('tamam'); print(open(f'{OUT}/study_predictions_tables.md', encoding='utf-8').read()[:3000])


if __name__ == '__main__':
    main()
